"""MeshLib bridge: ID-preserving conversion, compaction, bitsets and distances."""

from __future__ import annotations

import meshlib.mrmeshpy as mm
import numpy as np
import pytest
from conftest import icosphere, torus

from meshctl.core import mr
from meshctl.core.diff import deviation
from meshctl.core.edits import CollapseItem, apply_collapse
from meshctl.core.mesh import Mesh, to_float32_grid


def _mesh(t) -> Mesh:
    return Mesh(to_float32_grid(np.asarray(t.vertices)), np.asarray(t.faces))


@pytest.mark.parametrize("make", [icosphere, torus])
def test_round_trip_keeps_ids(make) -> None:
    mesh = _mesh(make())
    back, old_to_new = mr.from_mr(mr.to_mr(mesh), mesh.n_vertices)
    assert np.array_equal(back.vertices, mesh.vertices)
    assert np.array_equal(back.faces, mesh.faces)
    assert np.array_equal(old_to_new, np.arange(mesh.n_vertices))


def test_from_mr_compacts_like_collapse() -> None:
    mesh = _mesh(torus())
    keep, gone = 5, 6  # neighbours on the same minor ring
    expected = apply_collapse(mesh, [CollapseItem(v1=keep, v2=gone, keep="v1")])
    m = mr.to_mr(mesh)
    e = m.topology.findEdge(mm.VertId(keep), mm.VertId(gone))  # collapseEdge keeps org(e)
    m.topology.collapseEdge(e, lambda *_: None)
    m.invalidateCaches()
    got, old_to_new = mr.from_mr(m, mesh.n_vertices)
    assert got.n_vertices == expected.mesh.n_vertices == mesh.n_vertices - 1
    assert old_to_new[gone] == -1
    assert old_to_new[gone + 1] == gone
    assert np.array_equal(got.vertices, expected.mesh.vertices)
    assert got.n_faces == expected.mesh.n_faces


def test_bitsets_round_trip() -> None:
    picked = np.array([0, 3, 7, 99])
    assert np.array_equal(mr.ids(mr.vert_bits(picked, 120)), picked)
    assert np.array_equal(mr.ids(mr.face_bits(picked, 100)), picked)


def test_signed_distance_of_moved_sphere() -> None:
    ref = _mesh(icosphere(radius=10.0, subdivisions=5))
    pts = np.array([[0, 0, 12.0], [0, 0, 7.0], [13.0, 0, 0]])
    d = mr.signed_distances(ref, pts)
    assert np.allclose(d, [2.0, -3.0, 3.0], atol=0.02)
    # A different-topology comparison goes through the same distance code.
    moved = _mesh(icosphere(radius=10.5, subdivisions=3))
    dev, method = deviation(moved, ref)
    assert method == "surface_distance"
    assert np.allclose(dev, 0.5, atol=0.05)
