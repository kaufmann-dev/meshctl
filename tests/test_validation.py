"""`init` accepts clean meshes, rejects broken ones; the validity gate reports element IDs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import cube, dull_cone, icosphere, tetrahedron

from meshctl.core.errors import EXIT_INVALID
from meshctl.core.mesh import Mesh
from meshctl.core.stlio import load_stl_soup, weld
from meshctl.core.validate import validate_full


@pytest.mark.parametrize(
    "make", [cube, icosphere, dull_cone, tetrahedron], ids=["cube", "icosphere", "cone", "tet"]
)
def test_init_accepts_clean(cli, stl, make) -> None:
    mesh = make()
    code, out = cli("init", stl(mesh))
    assert code == 0, out
    assert out["n_faces"] == len(mesh.faces)
    assert out["n_vertices"] == len(mesh.vertices)
    code, info = cli("info")
    assert code == 0
    assert info["volume"] == pytest.approx(mesh.volume, rel=1e-6)
    assert info["components"] == 1
    assert info["genus"] == 0
    assert info["n_edges"] == len(mesh.faces) * 3 // 2


def _broken(kind: str) -> trimesh.Trimesh:
    m = icosphere(subdivisions=2)
    v, f = m.vertices.copy(), m.faces.copy()
    if kind == "missing_face":
        f = f[1:]
    elif kind == "flipped_face":
        f[7] = f[7][::-1]
    elif kind == "inverted":
        f = f[:, ::-1]
    elif kind == "self_intersection":
        other = icosphere(subdivisions=2)
        v = np.vstack([v, other.vertices + [8.0, 0.0, 0.0]])
        f = np.vstack([f, other.faces + len(m.vertices)])
    return trimesh.Trimesh(v, f, process=False)


@pytest.mark.parametrize(
    ("kind", "check"),
    [
        ("missing_face", "boundary_edges"),
        ("flipped_face", "winding"),
        ("inverted", "orientation"),
        ("self_intersection", "self_intersections"),
    ],
)
def test_init_rejects_broken(cli, stl, tmp_path: Path, kind: str, check: str) -> None:
    code, out = cli("init", stl(_broken(kind)))
    assert code == EXIT_INVALID
    assert out["ok"] is False
    issues = {i["check"]: i for i in out["error"]["validation"]["issues"]}
    assert check in issues, issues
    assert issues[check]["count"] > 0
    assert not (tmp_path / ".meshwork").exists()


def test_flipped_face_reports_face_id(cli, stl) -> None:
    code, out = cli("init", stl(_broken("flipped_face")))
    issue = next(i for i in out["error"]["validation"]["issues"] if i["check"] == "winding")
    assert 7 in issue["faces"]


def test_cavity_shell_must_point_inward(tmp_path: Path) -> None:
    outer = icosphere(radius=10.0, subdivisions=2)
    inner = icosphere(radius=4.0, subdivisions=2)
    v = np.vstack([outer.vertices, inner.vertices])
    cavity = Mesh(v, np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)]))
    assert validate_full(cavity).valid
    wrong = Mesh(v, np.vstack([outer.faces, inner.faces + len(outer.vertices)]))
    report = validate_full(wrong)
    assert [i.check for i in report.issues] == ["orientation"]


def test_pinched_vertex_is_nonmanifold() -> None:
    # Two tetrahedra touching tip to tip at the origin (vertex 0 is shared by two fans).
    a = tetrahedron()
    v = np.vstack([a.vertices, -a.vertices[1:]])
    b_faces = a.faces[:, ::-1]  # point reflection flips orientation; flip back
    b_faces = np.where(b_faces == 0, 0, b_faces + 3)
    report = validate_full(Mesh(v, np.vstack([a.faces, b_faces])))
    assert "nonmanifold_vertices" in [i.check for i in report.issues]


def test_weld_is_exact(tmp_path: Path) -> None:
    path = tmp_path / "c.stl"
    cube().export(path)
    soup = load_stl_soup(path)
    mesh = weld(soup)
    assert mesh.n_vertices == len(cube().vertices)
    assert np.array_equal(mesh.vertices[mesh.faces].astype(np.float32), soup)


def test_validate_command_reports_ok(cli, stl) -> None:
    cli("init", stl(icosphere()))
    code, out = cli("validate")
    assert code == 0
    assert out["valid"] is True
    assert out["scope"] == "full"
