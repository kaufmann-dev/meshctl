"""find and report on procedural meshes with known defects."""

from __future__ import annotations

import numpy as np
import trimesh
from conftest import icosphere, slit_sphere, torus


def _moved(mesh: trimesh.Trimesh, dx: float) -> trimesh.Trimesh:
    out = mesh.copy()
    out.apply_translation([dx, 0, 0])
    return out


def test_find_handles_on_torus_sphere_and_two_tori(cli, stl) -> None:
    cli("init", stl(torus()))
    code, out = cli("find", "handles")
    assert code == 0 and out["count"] == 1
    item = out["items"][0]
    assert item["selection"] == "find.handles.1" and not item["separates"]
    assert item["next"] == "meshctl close-handle --selection find.handles.1"
    assert cli("query", "find.handles.1")[1]["count"] == item["vertices"]

    cli("init", stl(icosphere(), "ball"), "--force")
    assert cli("find", "handles")[1]["count"] == 0

    two = trimesh.util.concatenate([torus(), _moved(torus(), 40)])
    cli("init", stl(two, "two"), "--force")
    assert cli("find", "shells")[1]["count"] == 2
    code, out = cli("find", "handles")
    assert out["count"] == 2
    code, out = cli("find", "handles", "--sphere", "40", "0", "0", "15")
    assert out["count"] == 1 and out["items"][0]["centroid"][0] > 20

    thin = trimesh.util.concatenate([torus(), _moved(torus(minor=1.0), 40)])
    cli("init", stl(thin, "thin"), "--force")
    code, out = cli("find", "handles", "--max-girth", "10")
    assert out["count"] == 1 and out["items"][0]["girth"] < 10 < 2 * np.pi * 3
    code, out = cli("find", "pockets", "--max-girth", "10")
    assert code == 2


def test_find_pockets_locates_the_slit_as_a_disc(cli, stl) -> None:
    cli("init", stl(slit_sphere()))
    code, out = cli("find", "pockets", "--width", "1.0")
    assert code == 0 and out["count"] == 1, out
    top = out["items"][0]
    assert top["centroid"][2] > 5 and abs(top["centroid"][0]) < 0.1
    assert top["disc"] and top["depth"] > 2.0 and 0.5 < top["min_width"] < 0.7
    assert top["next"] == "meshctl fill-pocket --selection find.pockets.1"


def test_find_thin_plate_slivers_and_debris(cli, stl) -> None:
    plate = trimesh.creation.box(extents=[20, 20, 0.5])
    for _ in range(3):
        plate = plate.subdivide()
    cli("init", stl(plate))
    code, out = cli("find", "thin")
    assert out["count"] == 2  # top and bottom faces; the 0.5 mm rim joins them only by edges
    assert all(it["min_thickness"] < 0.6 for it in out["items"])

    m = icosphere(10.0, 2)
    v = m.vertices.copy()
    a, b = m.faces[0][:2]
    v[a] = v[a] + 0.9 * (v[b] - v[a])  # slide a vertex along an edge: two faces go thin
    cli("init", stl(trimesh.Trimesh(v, m.faces, process=False), "sliver"), "--force")
    code, out = cli("find", "slivers")
    assert out["count"] >= 1 and out["items"][0]["min_angle"] < 10, out

    tiny = icosphere(0.5, 1)
    tiny.apply_translation([30, 0, 0])
    cli("init", stl(trimesh.util.concatenate([icosphere(), tiny]), "debris"), "--force")
    code, out = cli("find", "shells")
    first = out["items"][0]
    assert first["debris"] and first["centroid"][0] > 25 and "delete-shell" in first["next"]
    assert not out["items"][1]["debris"]
    # the fragment floats 19.5 from the sphere (vertex to vertex, icosphere radii 10 and 0.5)
    assert all(abs(i["gap"] - 19.5) < 0.01 for i in out["items"])


def test_select_shell_takes_the_shell_nearest_a_point(cli, stl) -> None:
    cli("init", stl(trimesh.util.concatenate([icosphere(5.0, 2), _moved(icosphere(5.0, 2), 12)])))
    code, out = cli("select", "right", "--shell", "20", "0", "0")
    assert code == 0 and out["count"] == 162 and out["bbox"][0][0] > 6.9
    code, out = cli("select", "right", "--mode", "add", "--shell", "0", "0", "0")
    assert out["count"] == 324


def test_select_facing_keeps_vertices_whose_normal_points_that_way(cli, stl) -> None:
    sphere = icosphere(5.0, 3)
    cli("init", stl(sphere))
    code, out = cli("select", "top", "--all", "--facing", "0", "0", "1", "30")
    assert code == 0, out
    v = np.asarray(sphere.vertices)
    within = [int((v[:, 2] / 5.0 >= np.cos(np.radians(a))).sum()) for a in (27, 33)]
    assert within[0] <= out["count"] <= within[1]
    assert out["bbox"][0][2] > 4.0
    code, out = cli(
        "select",
        "top",
        "--mode",
        "add",
        "--box",
        "-9",
        "-9",
        "-9",
        "9",
        "9",
        "0",
        "--facing",
        "0",
        "0",
        "-1",
        "30",
    )
    assert out["bbox"][0][2] < -4.0 and out["bbox"][1][2] > 4.0  # top cap plus bottom cap
    assert cli("select", "top", "--rerun")[1]["count"] == out["count"]
    code, out = cli("select", "x", "--facing", "0", "0", "0", "30", "--all")
    assert code == 2


def test_find_replaces_old_items_and_cannot_rerun(cli, stl) -> None:
    two = trimesh.util.concatenate([torus(), _moved(torus(), 40)])
    cli("init", stl(two))
    cli("find", "handles")
    names = {s["name"] for s in cli("selections")[1]["selections"]}
    assert {"find.handles.1", "find.handles.2"} <= names
    cli("find", "handles", "--limit", "1")
    names = {s["name"] for s in cli("selections")[1]["selections"]}
    assert "find.handles.2" not in names
    code, out = cli("select", "find.handles.1", "--rerun")
    assert code == 2 and "find" in out["error"]["message"]
    code, out = cli("find", "handles", "--width", "1")
    assert code == 2


def test_report_counts_defects_and_deviation(cli, stl) -> None:
    two = trimesh.util.concatenate([torus(), _moved(torus(), 40)])
    cli("init", stl(two))
    code, out = cli("report")
    assert code == 0
    assert out["validation"]["valid"] and out["shells"]["count"] == 2
    assert out["handles"]["count"] == 2 and out["info"]["genus"] == 2
    assert 0 < out["quality"]["min_angle"]["p50"] < 60
    cli("transform", "--translate", "0", "0", "0.25")
    code, out = cli("report", "--reference", "0")
    assert 0.2 < out["deviation"]["head_to_reference"]["max"] < 0.3
