"""find and report on procedural meshes with known defects."""

from __future__ import annotations

import numpy as np
import trimesh
from conftest import icosphere, torus


def _moved(mesh: trimesh.Trimesh, dx: float) -> trimesh.Trimesh:
    out = mesh.copy()
    out.apply_translation([dx, 0, 0])
    return out


def _slit_sphere() -> trimesh.Trimesh:
    """A sphere with a 0.6 mm slit cut 4 mm deep into its top (MeshLib boolean)."""
    import meshlib.mrmeshpy as mm

    from meshctl.core import mr
    from meshctl.core.mesh import Mesh, to_float32_grid

    def conv(t: trimesh.Trimesh) -> mm.Mesh:
        return mr.to_mr(Mesh(to_float32_grid(t.vertices), np.asarray(t.faces)))

    blade = trimesh.creation.box(extents=[0.6, 12, 8])
    blade.apply_translation([0, 0, 10])
    for _ in range(5):
        blade = blade.subdivide()
    res = mm.boolean(conv(icosphere(10.0, 4)), conv(blade), mm.BooleanOperation.DifferenceAB)
    out, _ = mr.from_mr(res.mesh, 0)
    return trimesh.Trimesh(out.vertices, out.faces, process=False)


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


def test_find_pockets_locates_the_slit_as_a_disc(cli, stl) -> None:
    cli("init", stl(_slit_sphere()))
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
