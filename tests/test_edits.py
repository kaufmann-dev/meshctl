"""Edit batches: atomic validation, rollback and manifold-preserving edge operations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import cube, icosphere, tetrahedron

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


def test_selection_goes_stale_after_collapse(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    code, out = cli("select", "cap", "--sphere", "0", "0", "10", "3")
    assert code == 0 and out["count"] > 0
    m = head_mesh(tmp_path)
    v1, v2, _ = (int(x) for x in m.faces[0])
    code, _ = cli("collapse-edge", "--file", patch([{"v1": v1, "v2": v2}]))
    assert code == 0
    code, out = cli("query", "cap")
    assert code == 1 and out["error"]["code"] == "stale_selection"
    code, out = cli("select", "cap", "--rerun")
    assert code == 0
    code, out = cli("query", "cap")
    assert code == 0
    cli("undo")
    code, out = cli("query", "cap")  # selection now belongs to the undone branch
    assert out["error"]["code"] == "stale_selection"


def test_split_keeps_selection_valid(cli, stl, patch, tmp_path: Path) -> None:
    cli("init", stl(icosphere(subdivisions=2)))
    cli("select", "cap", "--sphere", "0", "0", "10", "3")
    m = head_mesh(tmp_path)
    v1, v2, _ = (int(x) for x in m.faces[0])
    cli("split-edge", "--file", patch([{"v1": v1, "v2": v2}]))
    code, out = cli("query", "cap")
    assert code == 0
