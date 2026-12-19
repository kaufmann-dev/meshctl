"""Operators on procedural meshes with known defects, and the anatomy lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from conftest import drilled_plate, dumbbell, icosphere, slit_sphere, torus

from meshctl.core.workspace import Workspace


def _mesh(tmp_path: Path):
    ws = Workspace.open(tmp_path / ".meshwork")
    return ws.load()


def test_fill_pocket_closes_slit_and_keeps_the_rest(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(slit_sphere()))
    before = _mesh(tmp_path)
    code, out = cli("find", "pockets")
    assert code == 0 and out["items"][0]["disc"]
    code, out = cli("fill-pocket", "--selection", "find.pockets.1")
    assert code == 0, out
    assert out["genus_delta"] == 0 and out["shells_delta"] == 0 and out["ids_remapped"]
    after = _mesh(tmp_path)
    # Away from the slit every vertex is where it was.
    far = np.flatnonzero(np.abs(before.vertices[:, 0]) > 3)
    near = np.isin(after.vertices.view("f8,f8,f8"), before.vertices[far].view("f8,f8,f8"))
    assert near.sum() == len(far)
    assert cli("find", "pockets")[1]["count"] == 0
    assert cli("validate")[0] == 0


def test_fill_pocket_rejects_a_region_that_is_not_a_disc(cli, stl) -> None:
    cli("init", stl(torus()))
    cli("select", "ring", "--box", "-20", "-20", "-1", "20", "20", "20")
    code, out = cli("fill-pocket", "--selection", "ring", "--grow", "0")
    assert code == 3 and out["error"]["reason"] == "not_a_disc"


def test_close_handle_on_torus_and_drilled_plate(cli, stl) -> None:
    cli("init", stl(torus(nu=48, nv=24)))
    cli("find", "handles")
    code, out = cli("close-handle", "--selection", "find.handles.1")
    assert code == 0, out
    assert out["genus_delta"] == -1 and out["holes_filled"] == 2
    assert cli("info")[1]["genus"] == 0 and cli("validate")[0] == 0

    cli("init", stl(drilled_plate(), "plate"), "--force")
    assert cli("info")[1]["genus"] == 1
    code, out = cli("find", "handles")
    assert out["count"] == 1
    code, out = cli("close-handle", "--selection", "find.handles.1")
    assert code == 0, out
    assert out["holes_filled"] == 2
    info = cli("info")[1]
    assert info["genus"] == 0 and info["components"] == 1
    assert cli("validate")[0] == 0


def test_separate_cuts_all_three_necks(cli, stl) -> None:
    cli("init", stl(dumbbell()))
    info = cli("info")[1]
    assert info["components"] == 1 and info["genus"] == 2
    cli("select", "a", "--sphere", "-5", "0", "0", "1.5")
    cli("select", "b", "--sphere", "17", "0", "0", "1.5")
    code, out = cli("separate", "--seed-a", "a", "--seed-b", "b")
    assert code == 0, out
    assert out["shells_delta"] == 1 and out["contacts"] == 3
    info = cli("info")[1]
    assert info["components"] == 2 and info["genus"] == 0
    assert cli("validate")[0] == 0


def test_coarsen_stays_within_error_and_smooth_keeps_topology(cli, stl, tmp_path) -> None:
    cli("init", stl(icosphere(10.0, 5)))
    cli("select", "cap", "--sphere", "0", "0", "10", "5")
    n0 = cli("info")[1]["n_faces"]
    code, out = cli("coarsen", "--selection", "cap", "--max-error", "0.05")
    assert code == 0, out
    assert out["max_deviation"] <= 0.05 and cli("info")[1]["n_faces"] < n0
    code, out = cli("report", "--reference", "0")
    assert out["deviation"]["head_to_reference"]["max"] <= 0.05
    cli("select", "cap", "--rerun")
    code, out = cli("smooth", "--selection", "cap", "--iterations", "3")
    assert code == 0 and out["genus_delta"] == 0 and not out["ids_remapped"]
    code, out = cli("remesh", "--selection", "cap", "--edge", "0.8", "--max-deviation", "0.1")
    assert code == 0, out


def test_lock_limits_moves_and_protects(cli, stl, patch) -> None:
    cli("init", stl(icosphere()))
    code, out = cli("lock", "--max-deviation", "0.2")
    assert code == 0 and out["lock"]["reference"] == 0
    cli("select", "all", "--all")
    rows = cli("query", "all", "--limit", "1000")[1]["rows"]
    vid, *_, nz = max(rows, key=lambda r: r[3])
    code, out = cli("move", "--file", patch([{"id": vid, "dz": 1.0}]))
    assert code == 3 and out["error"]["reason"] == "deviation_exceeded"
    code, out = cli("move", "--file", patch([{"id": vid, "dz": 0.1}]))
    assert code == 0 and out["lock"]["max_deviation"] < 0.2
    cli("select", "tip", "--ids", str(vid))
    code, out = cli("move", "--file", patch([{"id": vid, "dz": 1.0}]), "--allow", "tip")
    assert code == 0, out
    cli("lock", "--max-deviation", "0.2", "--protect", "tip")
    code, out = cli("move", "--file", patch([{"id": vid, "dz": 0.05}]), "--allow", "tip")
    assert code == 3 and out["error"]["reason"] == "protected_vertex"
    code, out = cli("transform", "--translate", "1", "0", "0")
    assert code == 2
    assert cli("lock", "--off")[1]["lock"] is None
    assert cli("transform", "--translate", "1", "0", "0")[0] == 0
