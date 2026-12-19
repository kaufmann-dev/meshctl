"""Edit batches: atomic validation, rollback and manifold-preserving edge operations."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import cube, icosphere, tetrahedron, torus

from meshctl.core.errors import EXIT_INVALID, EXIT_USAGE
from meshctl.core.mesh import Mesh
from meshctl.core.validate import validate_full
from meshctl.core.workspace import Workspace


def head_mesh(tmp_path: Path) -> Mesh:
    return Workspace.open(tmp_path / ".meshwork").load()


def assert_clean(mesh: Mesh) -> None:
    report = validate_full(mesh)
    assert report.valid, report.to_dict()


def interior_edge(mesh: Mesh, z: float = 5.0) -> tuple[int, int, int, int]:
    """An edge on the +Z cube face whose endpoints and opposite vertices are all strictly
    inside that face (so every incident face is coplanar). Returns (v1, v2, a, b)."""
    v = mesh.vertices
    inside = (np.abs(v[:, 2] - z) < 1e-9) & (np.abs(v[:, 0]) < 4.99) & (np.abs(v[:, 1]) < 4.99)
    f = mesh.faces
    for face in f:
        for k in range(3):
            v1, v2 = int(face[k]), int(face[(k + 1) % 3])
            if inside[v1] and inside[v2]:
                ring = f[(f == v1).any(axis=1) | (f == v2).any(axis=1)]
                if np.all(np.abs(v[ring.ravel(), 2] - z) < 1e-9):
                    a = int(face[(k + 2) % 3])
                    other = f[((f == v1) | (f == v2)).sum(axis=1) == 2]
                    b = int(next(x for t in other for x in t if x not in (v1, v2, a)))
                    return v1, v2, a, b
    raise AssertionError("no interior edge found")


# --------------------------------------------------------------------------- move


def test_move_through_opposite_wall_rolls_back(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0)))
    before = head_mesh(tmp_path)
    top = int(np.argmax(before.vertices[:, 2]))
    code, out = cli("move", "--file", patch([{"id": top, "dz": -25.0}]))
    assert code == EXIT_INVALID
    assert out["error"]["code"] == "edit_rejected"
    checks = [i["check"] for i in out["error"]["validation"]["issues"]]
    assert "self_intersections" in checks
    assert out["error"]["items"] == [0]
    _, log = cli("log")
    assert log["head"] == 0 and len(log["revisions"]) == 1
    assert np.array_equal(head_mesh(tmp_path).vertices, before.vertices)


def test_move_relative_and_absolute(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(radius=10.0)))
    m0 = head_mesh(tmp_path)
    top = int(np.argmax(m0.vertices[:, 2]))
    new_x = float(m0.vertices[0, 0]) * 1.02  # outward along x
    code, out = cli("move", "--file", patch([{"id": top, "dz": 0.5}, {"id": 0, "x": new_x}]))
    assert code == 0, out
    assert out["revision"] == 1 and out["moved"] == 2
    m1 = head_mesh(tmp_path)
    assert m1.vertices[top, 2] == pytest.approx(m0.vertices[top, 2] + 0.5, abs=1e-6)
    assert m1.vertices[0, 0] == pytest.approx(new_x, abs=1e-6)
    assert m1.vertices[0, 1:].tolist() == m0.vertices[0, 1:].tolist()
    assert m1.volume() > m0.volume()


def test_move_stdin_and_bad_input(cli, stl) -> None:
    cli("init", stl(icosphere()))
    code, out = cli("move", "--stdin", stdin='[{"id": 1, "dx": 0.01}]')
    assert code == 0, out
    code, out = cli("move", "--stdin", stdin='[{"id": 1, "dx": 0.1, "x": 3}]')
    assert code == EXIT_USAGE
    code, out = cli("move", "--stdin", stdin='[{"id": 1, "dx": NaN}]')
    assert code == EXIT_USAGE
    code, out = cli("move", "--stdin", stdin='[{"id": 999999, "dx": 0.1}]')
    assert code == EXIT_INVALID and out["error"]["reason"] == "unknown_vertex"


def test_in_plane_fold_is_rejected(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(cube(subdivisions=2)))
    v1, v2, _, _ = interior_edge(head_mesh(tmp_path))
    m = head_mesh(tmp_path)
    delta = 2.5 * (m.vertices[v2] - m.vertices[v1])  # slide v1 across v2 within the face
    code, out = cli("move", "--file", patch([{"id": v1, "dx": delta[0], "dy": delta[1]}]))
    assert code == EXIT_INVALID
    kinds = out["error"]["validation"]["issues"][0]["kinds"]
    assert set(kinds) & {"vertex_fold", "edge_fold"}


# --------------------------------------------------------------------------- split


def test_split_edge_preserves_validity_and_volume(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(cube(subdivisions=1)))
    m0 = head_mesh(tmp_path)
    v1, v2 = (int(x) for x in m0.faces[0][:2])
    code, out = cli(
        "split-edge",
        "--file",
        patch([{"v1": v1, "v2": v2}, {"v1": v1, "v2": m0.n_vertices, "t": 0.25}]),
    )
    assert code == 0, out
    assert out["new_vertex_ids"] == [m0.n_vertices, m0.n_vertices + 1]
    m1 = head_mesh(tmp_path)
    assert (m1.n_vertices, m1.n_faces) == (m0.n_vertices + 2, m0.n_faces + 4)
    assert np.array_equal(m1.vertices[: m0.n_vertices], m0.vertices)  # IDs preserved
    assert_clean(m1)
    assert m1.volume() == pytest.approx(m0.volume(), rel=1e-9)
    mid = m1.vertices[m0.n_vertices]
    assert np.allclose(mid, 0.5 * (m0.vertices[v1] + m0.vertices[v2]), atol=1e-6)


def test_split_rejects_non_edge(cli, stl, patch) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    code, out = cli("split-edge", "--file", patch([{"v1": 0, "v2": 100}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "not_an_edge" and out["error"]["item"] == 0


# --------------------------------------------------------------------------- collapse


def test_collapse_on_coplanar_faces(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(cube(subdivisions=2)))
    m0 = head_mesh(tmp_path)
    v1, v2, _, _ = interior_edge(m0)
    code, out = cli("collapse-edge", "--file", patch([{"v1": v1, "v2": v2, "keep": "midpoint"}]))
    assert code == 0, out
    m1 = head_mesh(tmp_path)
    assert (m1.n_vertices, m1.n_faces) == (m0.n_vertices - 1, m0.n_faces - 2)
    assert_clean(m1)
    assert m1.volume() == pytest.approx(m0.volume(), rel=1e-9)
    assert out["removed_ids"] == [v2]
    entry = out["collapsed"][0]
    assert entry["survivor_old"] == v1
    assert entry["survivor_new"] == (v1 if v1 < v2 else v1 - 1)
    # remap: every old id above v2 shifts down by one
    if v2 < m0.n_vertices - 1:
        assert out["remap"] == [{"old_from": v2 + 1, "old_to": m0.n_vertices - 1, "shift": -1}]
    _, log = cli("log")
    assert log["revisions"][-1]["ids_remapped"] is True


def test_collapse_link_condition_on_tetrahedron(cli, stl, patch) -> None:
    cli("init", stl(tetrahedron()))
    code, out = cli("collapse-edge", "--file", patch([{"v1": 0, "v2": 1}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "link_condition"
    _, log = cli("log")
    assert log["head"] == 0


def test_collapse_link_condition_common_neighbor(cli, stl, patch, tmp_path: Path) -> None:
    # Triangular bipyramid: base edge (A, B) has opposite apexes N, S, but A and B also share
    # the third base vertex C, so collapsing would create a non-manifold edge.
    pts = np.array([[10, 0, 0], [-5, 8.66, 0], [-5, -8.66, 0], [0, 0, 10], [0, 0, -10]])
    cli("init", stl(trimesh.convex.convex_hull(pts)))
    m = head_mesh(tmp_path)
    base = np.flatnonzero(np.abs(m.vertices[:, 2]) < 1e-9)
    code, out = cli("collapse-edge", "--file", patch([{"v1": int(base[0]), "v2": int(base[1])}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "link_condition"
    assert out["error"]["common_neighbors"] == sorted(
        [int(x) for x in range(5) if x not in base[:2]]
    )


def test_collapse_rejects_removed_vertex_reuse(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    m = head_mesh(tmp_path)
    v1, v2, a = (int(x) for x in m.faces[0])
    code, out = cli("collapse-edge", "--file", patch([{"v1": v1, "v2": v2}, {"v1": v2, "v2": a}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "removed_vertex" and out["error"]["item"] == 1


# --------------------------------------------------------------------------- flip


def test_flip_on_coplanar_quad(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(cube(subdivisions=2)))
    m0 = head_mesh(tmp_path)
    v1, v2, a, b = interior_edge(m0)
    code, out = cli("flip-edge", "--file", patch([{"v1": v1, "v2": v2}]))
    assert code == 0, out
    assert sorted(out["flipped"][0]["new"]) == sorted([a, b])
    m1 = head_mesh(tmp_path)
    assert (m1.n_vertices, m1.n_faces) == (m0.n_vertices, m0.n_faces)
    assert np.array_equal(m1.vertices, m0.vertices)
    assert_clean(m1)
    assert m1.volume() == pytest.approx(m0.volume(), rel=1e-12)
    edges = {tuple(e) for e in m1.edges().tolist()}
    assert tuple(sorted((a, b))) in edges and tuple(sorted((v1, v2))) not in edges
    # flipping back restores the original diagonal
    code, _ = cli("flip-edge", "--file", patch([{"v1": a, "v2": b}]))
    assert code == 0
    assert tuple(sorted((v1, v2))) in {tuple(e) for e in head_mesh(tmp_path).edges().tolist()}


def test_flip_rejects_existing_edge(cli, stl, patch) -> None:
    cli("init", stl(tetrahedron()))
    code, out = cli("flip-edge", "--file", patch([{"v1": 0, "v2": 1}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "edge_exists"


def test_flip_rejects_inverted_quad(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(cube(subdivisions=2)))
    m = head_mesh(tmp_path)
    v1, v2, a, b = interior_edge(m)
    # Slide v1 (in-plane) just across line a-b towards v2: still a valid mesh, but the quad
    # (v1, b, v2, a) is now non-convex, so the new diagonal (a, b) would invert a face.
    p = m.vertices
    mid = 0.5 * (p[a] + p[b])
    target = mid + 0.3 * (p[v2] - mid)
    code, out = cli("move", "--file", patch([{"id": v1, "x": target[0], "y": target[1]}]))
    assert code == 0, out
    code, out = cli("flip-edge", "--file", patch([{"v1": v1, "v2": v2}]))
    assert code == EXIT_INVALID
    assert out["error"]["reason"] == "inverted"
    assert_clean(head_mesh(tmp_path))


# --------------------------------------------------------------------------- selections


def test_selection_follows_collapse_and_reruns_on_other_branch(
    cli, stl, patch, tmp_path: Path
) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    code, out = cli("select", "cap", "--sphere", "0", "0", "10", "3")
    assert code == 0 and out["count"] > 0
    before = {tuple(r[1:4]) for r in cli("query", "cap")[1]["rows"]}
    m = head_mesh(tmp_path)
    inside = [r[0] for r in cli("query", "cap")[1]["rows"]]
    v1 = inside[0]
    v2 = next(int(x) for f in m.faces if v1 in f for x in f if int(x) != v1 and int(x) in inside)
    code, _ = cli("collapse-edge", "--file", patch([{"v1": v1, "v2": v2, "keep": "v1"}]))
    assert code == 0
    code, out = cli("query", "cap")
    assert code == 0 and out["ids"] == "remapped" and out["dropped"] == 1
    after = {tuple(r[1:4]) for r in out["rows"]}
    assert after < before  # same vertices, one fewer
    # An ID selection made after the collapse cannot follow an undo onto the old branch...
    cli("select", "pick", "--ids", str(m.n_vertices - 2))
    cli("undo")
    code, out = cli("query", "pick")
    assert code == 1 and out["error"]["code"] == "stale_selection"
    # ...but a geometric one is simply re-evaluated there.
    code, out = cli("query", "cap")
    assert code == 0 and {tuple(r[1:4]) for r in out["rows"]} == before


def test_split_keeps_selection_valid(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    cli("select", "cap", "--sphere", "0", "0", "10", "3")
    m = head_mesh(tmp_path)
    v1, v2, _ = (int(x) for x in m.faces[0])
    cli("split-edge", "--file", patch([{"v1": v1, "v2": v2}]))
    code, out = cli("query", "cap")
    assert code == 0


def _torus_rings(cli, rings: range) -> list[int]:
    """Workspace IDs of torus vertices on the given 15-degree major-angle rings."""
    cli("select", "all", "--all")
    rows = cli("query", "all", "--limit", "100000")[1]["rows"]
    out = []
    for vid, x, y, *_ in rows:
        k = round(math.degrees(math.atan2(y, x)) / 15.0) % 24
        if k in rings:
            out.append(vid)
    return out


def test_cap_band_removes_torus_handle(cli, stl, patch) -> None:
    code, out = cli("init", stl(torus()))
    assert code == 0, out
    vol0 = cli("info")[1]["volume"]
    band = _torus_rings(cli, range(0, 3))
    middle = _torus_rings(cli, range(1, 2))
    code, out = cli("cap-band", "--file", patch([{"vertices": band}]))
    assert code == 0, out
    assert out["topology_changed"] and out["capped"][0]["loop_lengths"] == [12, 12]
    assert out["capped"][0]["band_faces"] == 2 * 2 * 12
    assert out["removed_ids"] == sorted(middle)
    info = cli("info")[1]
    assert info["genus"] == 0 and info["components"] == 1
    assert info["n_vertices"] == 24 * 12 - 12 and info["volume"] < vol0
    assert out["capped"][0]["cap_faces"] == 2 * (12 - 2)
    assert cli("validate")[0] == 0


def test_cap_band_rejects_non_rings(cli, stl, patch) -> None:
    cli("init", stl(torus()))
    # the outer half of the tube over a few rings is a disc, not a ring
    cli("select", "outer", "--box", "11", "-4", "-4", "14", "4", "4")
    strip = [r[0] for r in cli("query", "outer", "--limit", "1000")[1]["rows"]]
    code, out = cli("cap-band", "--file", patch([{"vertices": strip}]))
    assert code == 3 and out["error"]["reason"] == "not_an_annulus"
    # a single ring of vertices carries no face at all
    code, out = cli("cap-band", "--file", patch([{"vertices": _torus_rings(cli, range(0, 1))}]))
    assert code == 3 and out["error"]["reason"] == "not_an_annulus"
    code, out = cli("cap-band", "--file", patch([{"vertices": [1, 2, 3]}]))
    assert code == 2
    assert cli("log")[1]["head"] == 0


def test_cap_band_separating_ring_makes_two_shells(cli, stl, patch) -> None:
    """A ring around a rod separates it: one more shell instead of one handle fewer."""
    neck = trimesh.creation.cylinder(radius=2.0, height=20.0, sections=16)
    for _ in range(4):
        neck = neck.subdivide()
    code, out = cli("init", stl(neck))
    assert code == 0, out
    cli("select", "mid", "--box", "-3", "-3", "-2", "3", "3", "2")
    ids = cli("query", "mid", "--limit", "100000")[1]["rows"]
    code, out = cli("cap-band", "--file", patch([{"vertices": [r[0] for r in ids]}]))
    assert code == 0, out
    info = cli("info")[1]
    assert info["components"] == 2 and info["genus"] == 0
    assert cli("validate")[0] == 0


def test_ear_clip_handles_crescent_and_rejects_figure_eight() -> None:
    """Caps follow non-convex loops exactly and refuse loops that overlap themselves."""
    from types import SimpleNamespace

    from meshctl.core.edits import _ear_clip, _ItemError

    t = np.linspace(0, np.pi, 12)
    outer = np.column_stack([np.cos(t), np.sin(t)])
    inner = 0.6 * outer[::-1]
    ring = np.vstack([outer, inner])  # crescent: centroid lies outside the shape
    ed = SimpleNamespace(V=np.column_stack([ring, 0.01 * ring[:, 0] ** 2]))
    loop = list(range(len(ring)))
    tris = _ear_clip(ed, loop)  # type: ignore[arg-type]
    assert len(tris) == len(loop) - 2

    def signed(a: int, b: int, c: int) -> float:
        (x0, y0), (x1, y1), (x2, y2) = ring[a], ring[b], ring[c]
        return 0.5 * ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0))

    areas = [signed(*t) for t in tris]
    assert all(a > 0 for a in areas)  # same winding as the (counter-clockwise) loop
    assert sum(areas) == pytest.approx(0.5 * np.pi * (1 - 0.36), rel=0.05)
    s = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    eight = SimpleNamespace(V=np.column_stack([np.sin(2 * s), np.sin(s), 0 * s]))
    with pytest.raises(_ItemError) as exc:
        _ear_clip(eight, list(range(16)))  # type: ignore[arg-type]
    assert exc.value.details["reason"] == "cap_not_simple"


# ------------------------------------------------------------------------ delete-shell, transform


def _two_spheres() -> trimesh.Trimesh:
    far = icosphere(radius=2.0, subdivisions=2)
    far.apply_translation([30.0, 0, 0])
    return trimesh.util.concatenate([icosphere(), far])


def test_delete_shell_removes_debris_and_compacts(cli, stl, patch) -> None:
    cli("init", stl(_two_spheres()))
    cli("select", "far", "--sphere", "30", "0", "0", "3")
    vid = cli("query", "far")[1]["rows"][0][0]
    big_before = cli("info")[1]["n_vertices"] - cli("query", "far")[1]["count"]
    code, out = cli("delete-shell", "--file", patch([{"vertex": vid}]))
    assert code == 0, out
    assert len(out["deleted_shells"]) == 1 and out["deleted_shells"][0]["volume"] > 0
    info = cli("info")[1]
    assert info["components"] == 1 and info["n_vertices"] == big_before
    assert cli("validate")[0] == 0


def test_delete_shell_refuses_last_shell(cli, stl, patch) -> None:
    cli("init", stl(icosphere()))
    code, out = cli("delete-shell", "--file", patch([{"vertex": 0}]))
    assert code == 3 and out["error"]["reason"] == "last_shell"
    code, out = cli("delete-shell", "--file", patch([{"vertex": 10**6}]))
    assert code == 3 and out["error"]["reason"] == "unknown_vertex"


def test_transform_rotates_rigidly_and_rejects_reflection(cli, stl) -> None:
    cli("init", stl(_two_spheres()))
    before = cli("info")[1]
    code, out = cli("transform", "--rotate", "z", "90")
    assert code == 0, out
    after = cli("info")[1]
    assert after["volume"] == pytest.approx(before["volume"], rel=1e-5)
    assert after["center"][1] == pytest.approx(before["center"][0], abs=1e-3)
    code, out = cli("transform", "--translate", "1", "2", "3", "--scale", "2")
    assert code == 0 and out["scale"] == pytest.approx(2.0)
    mirror = "-1 0 0 0  0 1 0 0  0 0 1 0  0 0 0 1"
    code, out = cli("transform", "--matrix", mirror)
    assert code == 3 and out["error"]["reason"] == "not_rigid"
    code, out = cli("transform", "--translate", "1", "0", "0", "--rotate", "x", "10")
    assert code == 2
