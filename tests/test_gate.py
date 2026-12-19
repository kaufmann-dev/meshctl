"""The local edit gate must reach the same verdict as full validation, and storage round-trips."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import icosphere, torus

from meshctl.core.edits import (
    CapBandItem,
    CollapseItem,
    EditOutcome,
    FlipItem,
    SplitItem,
    apply_cap_band,
    apply_collapse,
    apply_flip,
    apply_split,
)
from meshctl.core.mesh import Mesh, to_float32_grid
from meshctl.core.validate import shell_state, validate_full, validate_local
from meshctl.core.workspace import MAX_DELTA_CHAIN, Workspace


def _mesh(*parts: trimesh.Trimesh) -> Mesh:
    m = trimesh.util.concatenate(list(parts)) if len(parts) > 1 else parts[0]
    return Mesh(to_float32_grid(np.asarray(m.vertices)), np.asarray(m.faces))


def _moved(parent: Mesh, ids, new_xyz) -> EditOutcome:
    ids = np.asarray(ids, dtype=np.int64)
    out = parent.copy()
    out.vertices[ids] = to_float32_grid(np.asarray(new_xyz, dtype=float).reshape(-1, 3))
    return EditOutcome(out, parent.faces_touching(ids), False, False, {}, touched=ids)


def _refaced(parent: Mesh, faces: np.ndarray) -> EditOutcome:
    """Same vertices, new face array (a crafted topology edit)."""
    faces = np.asarray(faces)
    changed = np.flatnonzero((faces != parent.faces).any(axis=1))
    touched = np.unique(np.concatenate([faces[changed].ravel(), parent.faces[changed].ravel()]))
    return EditOutcome(Mesh(parent.vertices, faces), changed, True, False, {}, touched=touched)


def _agree(parent: Mesh, outcome: EditOutcome) -> bool:
    local = validate_local(
        outcome.mesh,
        outcome.affected_faces,
        outcome.topology_changed,
        parent=parent,
        prior=shell_state(parent),
        touched=outcome.touched,
        old_to_new=outcome.old_to_new,
    )
    full = validate_full(outcome.mesh)
    assert local.valid == full.valid, (local.summary(), full.summary())
    if full.valid:
        assert local.shells is not None and full.shells is not None
        assert np.allclose(np.sort(local.shells.volume), np.sort(full.shells.volume))
        assert sorted(local.shells.depth) == sorted(full.shells.depth)
    return full.valid


def _cases():
    sphere = _mesh(icosphere(10.0, 2))
    far = icosphere(1.0, 1)
    far.apply_translation([30, 0, 0])
    two = _mesh(icosphere(10.0, 2), far)
    small = np.arange(sphere.n_vertices, two.n_vertices)
    cavity_parts = icosphere(1.0, 1)
    cavity_parts.invert()
    nested = _mesh(icosphere(10.0, 2), cavity_parts)
    cav = np.arange(sphere.n_vertices, nested.n_vertices)

    top = int(np.argmax(sphere.vertices[:, 2]))
    yield "small move", sphere, _moved(sphere, [top], sphere.vertices[top] * 1.02), True
    yield (
        "through opposite wall",
        sphere,
        _moved(sphere, [top], sphere.vertices[top] * -1.2),
        False,
    )
    yield "pulled to centre", sphere, _moved(sphere, [top], [0, 0, 0]), None
    # Mirror the small shell in place: consistent winding but inside-out.
    c = two.vertices[small].mean(axis=0)
    mirrored = two.vertices[small].copy()
    mirrored[:, 0] = 2 * c[0] - mirrored[:, 0]
    yield "mirrored shell", two, _moved(two, small, mirrored), False
    # Teleport the small shell into the big one: now an outward cavity, which is invalid.
    yield "shell moved inside", two, _moved(two, small, two.vertices[small] - [30, 0, 0]), False
    # Move a valid cavity out of its sphere: it stays inward, now invalid.
    yield "cavity moved out", nested, _moved(nested, cav, nested.vertices[cav] + [40, 0, 0]), False
    yield "cavity nudged", nested, _moved(nested, cav, nested.vertices[cav] + [0.5, 0, 0]), True

    faces = sphere.faces.copy()
    faces[0] = faces[0][::-1]
    yield "one face flipped", sphere, _refaced(sphere, faces), False
    faces = sphere.faces.copy()
    faces[1] = faces[0]
    yield "duplicated face", sphere, _refaced(sphere, faces), False
    # Pinch: two far-apart vertices merged into one (two fans), vertex b left unreferenced too.
    a, b = int(np.argmax(sphere.vertices[:, 2])), int(np.argmin(sphere.vertices[:, 2]))
    faces = np.where(sphere.faces == b, a, sphere.faces)
    yield "pinched vertex", sphere, _refaced(sphere, faces), False

    tor = _mesh(torus())
    f0 = tor.faces[0]
    yield "split", tor, apply_split(tor, [SplitItem(v1=int(f0[0]), v2=int(f0[1]))]), True
    yield "flip", tor, apply_flip(tor, [FlipItem(v1=int(f0[0]), v2=int(f0[2]))]), True
    yield "collapse", tor, apply_collapse(tor, [CollapseItem(v1=5, v2=6)]), True
    ring = [i * 12 + j for i in (11, 12, 13) for j in range(12)]
    yield "cap-band", tor, apply_cap_band(tor, [CapBandItem(vertices=ring)]), True


@pytest.mark.parametrize(
    "name,parent,outcome,expected", list(_cases()), ids=[c[0] for c in _cases()]
)
def test_local_gate_matches_full(name, parent, outcome, expected) -> None:
    valid = _agree(parent, outcome)
    if expected is not None:
        assert valid == expected, name


def test_separating_cap_band_agrees() -> None:
    cyl = trimesh.creation.cylinder(radius=2.0, height=20.0, sections=16)
    for _ in range(4):
        cyl = cyl.subdivide()
    cyl.merge_vertices()
    m = _mesh(cyl)
    band = np.flatnonzero(np.abs(m.vertices[:, 2]) < 2)
    outcome = apply_cap_band(m, [CapBandItem(vertices=band.tolist())])
    assert _agree(m, outcome)
    assert outcome.mesh.n_vertices < m.n_vertices


def test_delta_chain_reloads_exactly(tmp_path: Path) -> None:
    mesh = _mesh(icosphere(10.0, 2))
    ws = Workspace.create(tmp_path / ".meshwork", mesh, tmp_path / "in.stl", "mm", False)
    expected = [mesh]
    cur = mesh
    rng = np.random.default_rng(0)
    for k in range(MAX_DELTA_CHAIN + 3):
        nxt = cur.copy()
        ids = rng.choice(cur.n_vertices, 3, replace=False)
        nxt.vertices[ids] = to_float32_grid(nxt.vertices[ids] * 1.001)
        meta = ws.commit(nxt, "move", {}, topology_changed=False, parent_mesh=cur)
        assert (meta.vertices_rev is None) == (k + 1 == MAX_DELTA_CHAIN)
        expected.append(nxt)
        cur = nxt
    for rev, want in enumerate(expected):
        got = ws.load(rev)
        assert np.array_equal(got.vertices, want.vertices) and np.array_equal(got.faces, want.faces)
    size = (tmp_path / ".meshwork" / "revs" / "3" / "mesh.npz").stat().st_size
    assert size < 1000


def test_non_float32_vertices_are_refused(tmp_path: Path) -> None:
    mesh = _mesh(icosphere(10.0, 1))
    ws = Workspace.create(tmp_path / ".meshwork", mesh, tmp_path / "in.stl", "mm", False)
    bad = mesh.copy()
    bad.vertices[0, 0] += 1e-12
    with pytest.raises(ValueError, match="float32"):
        ws.commit(bad, "move", {}, topology_changed=False, parent_mesh=mesh)
