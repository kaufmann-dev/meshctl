"""Undo/redo/checkout/diff, export and query caps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import icosphere

from meshctl.core.workspace import Workspace


def test_undo_redo_diff(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0)))
    m0 = Workspace.open(tmp_path / ".meshwork").load()
    top = int(np.argmax(m0.vertices[:, 2]))
    code, out = cli("move", "--file", patch([{"id": top, "dz": 0.5}, {"id": 3, "dx": 0.25}]))
    assert code == 0, out

    code, d = cli("diff", "0", "1")
    assert code == 0
    assert d["method"] == "vertex_displacement" and d["moved_vertices"] == 2
    assert d["displacement"]["max"] == pytest.approx(0.5, abs=1e-6)
    assert d["displacement"]["min"] == 0.0
    expected_rms = np.sqrt((0.5**2 + 0.25**2) / m0.n_vertices)
    assert d["displacement"]["rms"] == pytest.approx(expected_rms, rel=1e-5)
    assert d["top_moved"][0]["id"] == top

    assert cli("undo")[1]["head"] == 0
    assert cli("undo")[0] == 1  # nothing left to undo
    assert cli("redo")[1]["head"] == 1
    assert cli("redo")[0] == 1

    # topology change -> symmetric surface distance
    f = m0.faces[0]
    code, _ = cli("split-edge", "--file", patch([{"v1": int(f[0]), "v2": int(f[1])}]))
    assert code == 0
    code, d = cli("diff", "1", "2")
    assert d["method"] == "surface_distance" and d["vertex_delta"] == 1 and d["face_delta"] == 2
    assert d["symmetric"]["hausdorff"] < 1e-5

    # branching: checkout 0, edit -> new revision 3 with parent 0, redo stack cleared
    assert cli("checkout", "0")[1]["head"] == 0
    code, out = cli("move", "--file", patch([{"id": 5, "dz": 0.1}]))
    assert out["revision"] == 3 and out["parent"] == 0
    _, log = cli("log", "--all")
    assert [r["rev"] for r in log["revisions"]] == [0, 1, 2, 3]
    _, log = cli("log")
    assert [r["rev"] for r in log["revisions"]] == [0, 3]


def test_export_roundtrip(cli, stl, patch, tmp_path: Path) -> None:
    src = icosphere()
    cli("init", stl(src))
    cli("move", "--file", patch([{"id": 0, "dx": 0.123456789}]))
    out_path = tmp_path / "out.stl"
    code, out = cli("export", str(out_path))
    assert code == 0, out
    back = trimesh.load_mesh(out_path, process=True)
    assert back.is_watertight and back.is_winding_consistent
    assert back.volume == pytest.approx(
        Workspace.open(tmp_path / ".meshwork").load().volume(), rel=1e-6
    )
    code, out = cli("export", str(tmp_path / "out_ascii.stl"), "--ascii", "--rev", "0")
    assert code == 0 and out["format"] == "stl ascii"
    assert (tmp_path / "out_ascii.stl").read_text().startswith("solid")


def test_query_caps_and_edges(cli, stl) -> None:
    cli("init", stl(icosphere(subdivisions=3)))  # 642 vertices
    code, out = cli("select", "all", "--all")
    assert out["count"] == 642
    code, q = cli("query", "all")
    assert code == 0 and q["returned"] == 300 and q["truncated"] is True and q["count"] == 642
    code, q = cli("query", "all", "--limit", "1000")
    assert q["returned"] == 642 and q["truncated"] is False
    code, q = cli("query", "all", "--limit", "2", "--with-edges")
    assert q["columns"][-1] == "neighbors"
    assert len(q["rows"]) == 2
    vid, *_, nbrs = q["rows"][0]
    assert len(nbrs) in (5, 6) and vid not in nbrs
    x, y, z, nx, ny, nz = q["rows"][0][1:7]
    assert np.dot([x, y, z], [nx, ny, nz]) > 0  # outward normal on a sphere


def test_select_modes_and_rings(cli, stl) -> None:
    cli("init", stl(icosphere(radius=10.0, subdivisions=3)))
    _, a = cli("select", "s", "--sphere", "0", "0", "10", "2")
    _, b = cli("select", "s", "--sphere", "0", "0", "-10", "2", "--mode", "add")
    assert b["count"] == 2 * a["count"]
    _, c = cli("select", "s", "--box", "-20", "-20", "0", "20", "20", "20", "--mode", "subtract")
    assert c["count"] == a["count"]
    _, d = cli("select", "s", "--expand-rings", "1")
    assert d["count"] > c["count"]
    _, e = cli("select", "s", "--ids", "0,1,2", "--mode", "intersect")
    assert e["count"] <= 3
    _, lst = cli("selections")
    assert lst["selections"][0]["name"] == "s" and len(lst["selections"][0]["ops"]) == 5
    code, _ = cli("select", "bad/name", "--all")
    assert code == 2
