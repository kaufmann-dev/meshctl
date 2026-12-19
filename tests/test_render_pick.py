"""Headless rendering, contact-sheet picking accuracy, ID labels and slices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import dull_cone, icosphere
from PIL import Image

from meshctl.core import api
from meshctl.core.camera import Camera
from meshctl.core.geometry import RayCaster
from meshctl.core.mesh import Mesh
from meshctl.core.render import (
    BG,
    Style,
    overview_cameras,
    render_tiles,
    single_camera,
)
from meshctl.core.workspace import Workspace


def ws_of(tmp_path: Path) -> Workspace:
    return Workspace.open(tmp_path / ".meshwork")


@pytest.mark.parametrize(
    ("args", "tiles"),
    [
        (["--view", "overview"], 6),
        (["--view", "overview", "--mode", "flat", "--ticks"], 6),
        (["--view", "orbit", "--target", "0", "0", "5", "--mode", "wire"], 9),
        (["--view", "view", "--azimuth", "30", "--elevation", "20", "--perspective"], 1),
        (["--view", "view", "--selection", "cap", "--mode", "selection"], 1),
        (["--view", "orbit", "--selection", "cap", "--mode", "diff"], 9),
    ],
)
def test_render_modes_headless(cli, stl, patch, args, tiles) -> None:
    cli("init", stl(dull_cone()))
    cli("select", "cap", "--sphere", "0", "0", "5", "3")
    cli("move", "--file", patch([{"id": 0, "dz": 0.2}]))
    code, out = cli("render", *args, "--size", "160")
    assert code == 0, out
    img = Image.open(out["image"])
    assert (img.width, img.height) == (out["width"], out["height"])
    meta = json.loads(Path(out["meta"]).read_text())
    assert len(meta["tiles"]) == tiles
    for t in meta["tiles"]:
        x0, y0, w, h = t["viewport"]
        assert x0 + w <= img.width and y0 + h <= img.height
        assert {"position", "focal_point", "view_up", "parallel_scale"} <= set(t["camera"])
    tile = np.asarray(img)[y0 : y0 + h, x0 : x0 + w]
    assert (np.abs(tile.astype(int) - BG).sum(axis=2) > 30).mean() > 0.02  # mesh is visible


def test_pick_hits_known_points_on_every_tile(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0, subdivisions=3)))
    code, out = cli("render", "--size", "256")
    ws = ws_of(tmp_path)
    mesh = ws.load()
    meta_path = Path(out["meta"])
    meta = json.loads(meta_path.read_text())
    normals = mesh.vertex_normals()
    for tile in meta["tiles"]:
        cam = Camera.from_dict(tile["camera"])
        vid = int(np.argmin(normals @ cam.basis[2]))  # vertex facing this camera
        u, v, _ = cam.project(mesh.vertices[vid])
        x0, y0 = tile["viewport"][:2]
        # exact sub-pixel position (pick casts through pixel centre: subtract 0.5)
        exact = api.pick(ws, meta_path, [x0 + u[0] - 0.5, y0 + v[0] - 0.5])["picks"][0]
        assert exact["tile"] == tile["name"]
        assert np.allclose(exact["point"], mesh.vertices[vid], atol=1e-9)
        assert exact["vertex"] == vid
        # integer pixel (what an LLM reads off the image): within one pixel of the target
        code, res = cli("pick", str(meta_path), str(int(x0 + u[0])), str(int(y0 + v[0])))
        hit = res["picks"][0]
        assert hit["hit"] is True
        assert np.linalg.norm(np.array(hit["point"]) - mesh.vertices[vid]) < 1.5 * hit["pixel_size"]


def test_pick_perspective_and_background(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0, subdivisions=3)))
    code, out = cli(
        "render",
        "--view",
        "view",
        "--perspective",
        "--azimuth",
        "40",
        "--elevation",
        "25",
        "--size",
        "200",
        "--ticks",
    )
    ws = ws_of(tmp_path)
    mesh = ws.load()
    meta = json.loads(Path(out["meta"]).read_text())
    tile = meta["tiles"][0]
    cam = Camera.from_dict(tile["camera"])
    assert cam.parallel is False
    vid = int(np.argmin(mesh.vertex_normals() @ cam.basis[2]))
    u, v, _ = cam.project(mesh.vertices[vid])
    x0, y0 = tile["viewport"][:2]
    res = api.pick(ws, Path(out["meta"]), [x0 + u[0] - 0.5, y0 + v[0] - 0.5, x0 + 1, y0 + 1, 0, 0])
    assert np.allclose(res["picks"][0]["point"], mesh.vertices[vid], atol=1e-8)
    assert res["picks"][1] == {
        "pixel": [x0 + 1, y0 + 1],
        "tile": "view",
        "hit": False,
        "reason": "background",
    }
    assert res["picks"][2]["reason"] == "outside every tile"


def test_clip_cuts_away_occluders_and_pick_follows(cli, stl, tmp_path: Path) -> None:
    """Viewed from -Y, a clip around the far (+Y) cap shows that cap instead of the near side."""
    cli("init", stl(icosphere(radius=10.0, subdivisions=3)))
    view = ["--view", "view", "--target", "0", "10", "0", "--azimuth", "0", "--elevation", "0"]
    code, out = cli("render", *view, "--clip", "4", "--size", "200", "--radius", "6")
    assert code == 0 and out["clip"] == {"center": [0.0, 10.0, 0.0], "radius": 4.0}
    tile = out["tiles"][0]
    x0, y0, w, h = tile["viewport"]
    ws = ws_of(tmp_path)
    res = api.pick(ws, Path(out["meta"]), [x0 + w / 2, y0 + h / 2, x0 + 2, y0 + 2])
    hit, corner = res["picks"]
    assert hit["hit"] and hit["point"][1] > 9.0  # far cap, not the near side at y = -10
    mesh = ws.load()
    assert np.linalg.norm(mesh.vertices[mesh.faces[hit["face"]]].mean(axis=0) - [0, 10, 0]) <= 4
    assert corner["reason"] == "background"  # everything outside the clip sphere is gone
    code, out = cli("render", *view, "--clip", "0.01")
    assert code == 2 and "no faces within" in out["error"]["message"]


def test_vtk_tiles_match_ray_caster() -> None:
    """What VTK draws in every tile (RGB and depth) agrees with the camera model `pick` inverts.

    Uses an asymmetric two-shell mesh so a tile showing the wrong view cannot pass.
    """
    big, small = icosphere(radius=10.0, subdivisions=3), icosphere(radius=3.0, subdivisions=2)
    v = np.vstack([big.vertices, small.vertices + [16.0, -4.0, 7.0]])
    mesh = Mesh(v, np.vstack([big.faces, small.faces + len(big.vertices)]))
    caster = RayCaster(mesh.vertices, mesh.faces)
    views = (
        overview_cameras(mesh, 120),
        single_camera(mesh, np.array([5.0, 0, 2]), 35, 20, 18.0, 120, 100, False),
    )
    for cams in views:
        for want_depth in (False, True):
            for tile in render_tiles(mesh, cams, Style(), want_depth=want_depth):
                cam = tile.camera
                agree = total = 0
                for py in range(3, cam.height, 7):
                    for px in range(3, cam.width, 7):
                        origin, direction = cam.ray(px + 0.5, py + 0.5)
                        hit = caster.cast(origin, direction)
                        drawn = np.abs(tile.image[py, px].astype(int) - BG).sum() > 12
                        ok = drawn == (hit is not None)
                        if ok and hit is not None and tile.depth is not None:
                            z = float((origin + hit[0] * direction - cam.position) @ cam.basis[2])
                            ok = abs(z - tile.depth[py, px]) < 0.5
                        agree += ok
                        total += 1
                assert agree / total > 0.97, (tile.name, want_depth, agree, total)


def test_render_ids_labels_visible_vertices(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0, subdivisions=3)))
    cli("select", "band", "--box", "-0.8", "-20", "-0.4", "0.8", "20", "0.4")
    code, out = cli("render-ids", "band", "--azimuth", "0", "--elevation", "0", "--size", "400")
    assert code == 0, out
    mesh = ws_of(tmp_path).load()
    front = [i for i in out["visible"]]
    back = [i for i in out["hidden"]]
    assert front and back
    assert all(mesh.vertices[i, 1] < 0 for i in front)  # camera looks from -Y
    assert all(mesh.vertices[i, 1] > 0 for i in back)
    meta = json.loads(Path(out["meta"]).read_text())
    assert {lab["id"] for lab in meta["labels"]} == set(front) | set(back)
    code, out = cli("select", "big", "--all")
    code, out = cli("render-ids", "big")
    assert code == 2 and "capped" in out["error"]["message"]


def test_slice_and_pick_on_slice(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0, subdivisions=4)))
    code, out = cli("slice", "--axis", "x", "--through", "0", "0", "0", "--size", "400")
    assert code == 0, out
    assert out["loops"] == 1
    assert out["contour_length"] == pytest.approx(2 * np.pi * 10, rel=0.01)
    meta = json.loads(Path(out["meta"]).read_text())
    mp = meta["mapping"]
    # pixel at plane coordinate (u=+Y=10, v=+Z=0) lies on the contour
    px = mp["left"] + (10.0 - mp["u_min"]) * mp["px_per_unit"] - 0.5
    py = mp["top"] + (mp["v_max"] - 0.0) * mp["px_per_unit"] - 0.5
    res = api.pick(ws_of(tmp_path), Path(out["meta"]), [px, py])["picks"][0]
    assert np.allclose(res["plane_point"], [0, 10, 0], atol=1e-9)
    assert res["contour_distance"] < 0.1
    assert abs(res["point"][1] - 10) < 0.1 and res["normal"][1] > 0.9
    code, out = cli("slice", "--normal", "1", "1", "0", "--extent", "5", "--size", "200")
    assert code == 0 and out["loops"] >= 1
    code, out = cli("slice", "--axis", "z", "--through", "0", "0", "50")
    assert code == 2


def test_slice_fill_is_exact_for_loops_far_outside_the_image() -> None:
    from meshctl.core import render as rnd

    def square(c: float, r: float, n: int) -> tuple[np.ndarray, np.ndarray]:
        t = np.linspace(0, 1, n, endpoint=False)
        side = np.concatenate([t, np.ones(n), 1 - t, np.zeros(n)]) * 2 * r - r + c
        other = np.concatenate([np.zeros(n), t, np.ones(n), 1 - t]) * 2 * r - r + c
        pts = np.stack([side, other], axis=1)
        return pts, np.roll(pts, -1, axis=0)

    # an outer outline thousands of pixels outside the image around a 20-pixel hole in it
    a0, a1 = square(50.0, 6000.0, 400)
    b0, b1 = square(50.0, 10.0, 7)
    p0, p1 = np.vstack([a0, b0]), np.vstack([a1, b1])
    x = np.stack([p0[:, 0], p1[:, 0]], axis=1)
    y = np.stack([p0[:, 1], p1[:, 1]], axis=1)
    mask = rnd.even_odd_mask(x, y, 100, 100)
    assert not mask[50, 50] and mask[5, 5] and mask[95, 50]
    assert mask.sum() == 100 * 100 - 20 * 20
