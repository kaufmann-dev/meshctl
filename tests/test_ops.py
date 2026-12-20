"""Operators on procedural meshes with known defects, and the anatomy lock."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from conftest import boolean, cube, drilled_plate, dumbbell, icosphere, slit_sphere, torus

from meshctl.core import selection as sel_mod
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
    # the tube is cut by one band of faces (about pi * 3^2 * 1.3 = 37), not reshaped around it
    assert -60 < out["volume_delta"] < 0, out

    cli("init", stl(drilled_plate(), "plate"), "--force")
    assert cli("info")[1]["genus"] == 1
    code, out = cli("find", "handles")
    assert out["count"] == 1
    code, out = cli("close-handle", "--selection", "find.handles.1")
    assert code == 0, out
    assert out["holes_filled"] == 2
    assert out["volume_delta"] > 0  # the hole is filled with plate, not the plate cut
    info = cli("info")[1]
    assert info["genus"] == 0 and info["components"] == 1
    assert cli("validate")[0] == 0


def test_separate_cuts_all_three_necks(cli, stl) -> None:
    cli("init", stl(dumbbell()))
    info = cli("info")[1]
    assert info["components"] == 1 and info["genus"] == 2
    cli("select", "a", "--box", "-6", "-6", "-6", "3", "6", "6")
    cli("select", "b", "--box", "9", "-6", "-6", "18", "6", "6")
    code, out = cli("separate", "--seed-a", "a", "--seed-b", "b", "--voxel", "0.1", "--margin", "1")
    assert code == 0, out
    assert out["shells_delta"] == 1 and out["contacts"] == 3
    info = cli("info")[1]
    assert info["components"] == 2 and info["genus"] == 0
    assert cli("validate")[0] == 0


def test_separate_splits_parts_fused_over_an_area(cli, stl, tmp_path) -> None:
    """Two spheres overlapping in a 6 mm wide disc: no surface loop to patch, cut by volume."""
    b = icosphere(5.0, 4)
    b.apply_translation([8, 0, 0])
    cli("init", stl(boolean(icosphere(5.0, 4), b, "union")))
    cli("select", "a", "--box", "-6", "-6", "-6", "2", "6", "6")
    cli("select", "b", "--box", "6", "-6", "-6", "14", "6", "6")
    code, out = cli("separate", "--seed-a", "a", "--seed-b", "b", "--gap", "0.3", "--voxel", "0.1")
    assert code == 0, out
    assert out["shells_delta"] == 1 and out["chips_removed"] == 0
    assert cli("validate")[0] == 0
    # the cut is saved for the clean-up: only the disc around x = 4 (radius 3)
    assert out["selections"] == ["separate.cut", "separate.rim"]
    ws = Workspace.open(tmp_path / ".meshwork")
    pts = ws.load().vertices[sel_mod.resolve(ws, "separate.cut").ids]
    assert len(pts) and 3 < pts[:, 0].min() and pts[:, 0].max() < 5 and np.ptp(pts[:, 1]) < 7.5
    rim = ws.load().vertices[sel_mod.resolve(ws, "separate.rim").ids]
    assert 0 < len(rim) < len(pts)
    code, shells = cli("find", "shells")
    assert [i["debris"] for i in shells["items"]] == [False, False]
    # the parts met at x = 4 (the plane of the fused disc); now 0.3 apart
    xs = sorted((i["bbox"][1][0], i["bbox"][0][0]) for i in shells["items"])
    assert abs((xs[1][1] - xs[0][0]) - 0.3) < 0.08
    # the cut faces are reshaped: marching cubes and the boolean seams leave no needles
    code, slivers = cli("find", "slivers", "--angle", "1", "--all")
    assert slivers["count"] == 0, slivers["items"][:3]


def test_separate_ignores_a_stray_strip_of_seed_on_the_other_part(cli, stl) -> None:
    """A narrow strip of seed A on B's flat face would flood a wafer of A straight into B,
    cut on both sides: the wafer goes to B and the block still splits in two."""
    cli("init", stl(cube(10.0, 4)))
    cli("select", "a", "--box", "-6", "-6", "-6", "-3", "6", "6")
    cli("select", "a", "--mode", "add", "--box", "1.5", "-3", "4.9", "2.5", "3", "5.1")
    cli("select", "b", "--box", "3", "-6", "-6", "6", "6", "6")
    code, out = cli("separate", "--seed-a", "a", "--seed-b", "b", "--gap", "0.3", "--voxel", "0.1")
    assert code == 0 and out["shells_delta"] == 1, out
    assert cli("find", "thin", "--min", "0.8")[1]["count"] == 0


def test_separate_cuts_bridges_only(cli, stl, tmp_path) -> None:
    """Two blocks 0.2 apart joined by one rod: the rod is cut, the facing sides (closer than
    the 0.3 gap but not joined) keep every vertex."""
    a = cube(10.0, 3)
    a.apply_translation([-5, 0, 0])
    b = cube(10.0, 3)
    b.apply_translation([5.2, 0, 0])
    rod = trimesh.creation.cylinder(radius=1.0, height=2.0, sections=24)
    rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    cli("init", stl(boolean(a, b, "union", rod)))
    before = Workspace.open(tmp_path / ".meshwork").load()
    facing = np.flatnonzero(
        (np.abs(before.vertices[:, 0] - 0.1) < 0.2) & (np.abs(before.vertices[:, 1:]) > 2.5).any(1)
    )
    assert len(facing) > 20
    cli("select", "a", "--box", "-11", "-6", "-6", "-3", "6", "6")
    cli("select", "b", "--box", "3", "-6", "-6", "11", "6", "6")
    code, out = cli("separate", "--seed-a", "a", "--seed-b", "b", "--gap", "0.3", "--voxel", "0.05")
    assert code == 0, out
    assert out["shells_delta"] == 1 and out["contacts"] == 1
    after = Workspace.open(tmp_path / ".meshwork").load()
    kept = {tuple(p) for p in after.vertices.round(5).tolist()}
    assert all(tuple(p) in kept for p in before.vertices[facing].round(5).tolist())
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


def test_tidy_removes_a_needle_the_find_points_at(cli, stl, tmp_path) -> None:
    plate = trimesh.creation.box(extents=[20, 20, 2])
    for _ in range(3):
        plate = plate.subdivide()
    v = plate.vertices.copy()
    top = np.flatnonzero((v[:, 2] > 0.9) & (np.abs(v[:, :2]).max(axis=1) < 5))
    a = int(top[0])
    b = next(int(j) for e in plate.edges if a in e for j in e if j != a and j in top)
    v[a] += 0.95 * (v[b] - v[a])  # slide a vertex almost onto its neighbour: needles
    cli("init", stl(trimesh.Trimesh(v, plate.faces, process=False)))
    code, found = cli("find", "slivers", "--angle", "5")
    assert found["count"] == 1, found
    cmd = found["items"][0]["next"].split()[1:]
    assert cmd[0] == "tidy"
    before = Workspace.open(tmp_path / ".meshwork").load()
    code, out = cli(*cmd)
    assert code == 0 and out["genus_delta"] == 0 and out["shells_delta"] == 0, out
    assert cli("find", "slivers", "--angle", "5")[1]["count"] == 0
    after = Workspace.open(tmp_path / ".meshwork").load()
    assert abs(after.volume() - before.volume()) < 1e-6


def test_an_operator_that_changes_nothing_is_refused(cli, stl) -> None:
    plate = trimesh.creation.box(extents=[20, 20, 2])
    for _ in range(2):
        plate = plate.subdivide()
    cli("init", stl(plate))
    cli("select", "top", "--box", "-5", "-5", "0.9", "5", "5", "1.1")
    code, out = cli("tidy", "-s", "top", "--max-error", "0.01")
    assert code == 3 and out["error"]["reason"] == "no_change", out
    assert cli("log")[1]["head"] == 0
