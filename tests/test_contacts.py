"""Voxel helpers of the volumetric separate."""

from __future__ import annotations

import numpy as np

from meshctl.core import contacts


def test_pieces_enclosed_in_the_zone_join_the_surrounding_part() -> None:
    part = np.full((9, 9, 9), 2, dtype=np.int8)
    part[:3] = 1  # part A, reaching the walls
    part[6, 6, 6] = 1  # an island of A inside B: would become a pit or a chip
    part[1, 4, 4] = 2  # an island of B inside A
    contacts._join_strays(part)
    assert (part[:3] == 1).all() and (part[3:] == 2).all()
    inner = np.zeros((9, 9, 9), dtype=np.int8)
    inner[1:8, 1:8, 1:8] = 2
    inner[2:5, 2:5, 2:5] = 1  # a part wholly inside the zone keeps its largest piece
    inner[6, 6, 6] = 1
    contacts._join_strays(inner)
    assert (inner == 1).sum() == 27


def test_signed_distance_has_unit_slope_through_the_boundary() -> None:
    region = np.zeros((20, 3, 3), dtype=bool)
    region[:10] = True  # boundary half way between voxel 9 and voxel 10
    s = contacts._signed(region, 0.1)[:, 1, 1]
    assert np.allclose(np.diff(s), 0.1) and np.isclose(s[9], -0.05) and np.isclose(s[10], 0.05)


def _zone_cut(part: np.ndarray) -> contacts.ZoneCut:
    zone = contacts.Zone(np.zeros(3), np.array(part.shape, dtype=float) - 1, 1)
    return contacts.ZoneCut(zone, 1.0, part > 0, part.astype(np.int8), {})


def test_open_walls_name_the_walls_the_interface_reaches() -> None:
    part = np.ones((12, 12, 12), dtype=np.int8)
    part[:, :, 6:] = 2  # A below B across the whole box: the contact leaves every side wall
    assert sorted(_zone_cut(part).open_walls()) == [(0, -1), (0, 1), (1, -1), (1, 1)]
    part[:, :, :] = 1
    part[4:8, 4:8, 6:] = 2  # a contact well inside the box
    part[:, :, 9:] = 0
    assert _zone_cut(part).open_walls() == []


def test_flip_gives_a_chip_to_the_other_part() -> None:
    import meshlib.mrmeshpy as mm

    part = np.full((12, 12, 12), 2, dtype=np.int8)
    part[3:7, 3:7, 3:7] = 1  # bone labelled A, inside B
    zc = _zone_cut(part)
    box = mm.makeCube(mm.Vector3f(4, 4, 4), mm.Vector3f(2.5, 2.5, 2.5))
    piece = contacts.Piece(box, np.full(3, 2.5), np.full(3, 6.5))
    assert zc.flip(piece) == 64 and (zc.part == 2).all()


def test_restore_coordinates_undoes_ulp_rounding_only() -> None:
    old = np.array([[0.1, 0.2, 0.3], [1.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
    old = old.astype(np.float32).astype(np.float64)
    new = old.copy()
    new[0, 0] = np.nextafter(np.float32(0.1), np.float32(1))  # an untouched vertex, one ulp off
    new = np.vstack([new, [[5.0, 5.0, 5.0 + 1e-3]]])  # a cut vertex near an exact original
    out, n = contacts.restore_coordinates(old, new, 1e-5)
    assert n == 1 and (out[:3] == old).all() and out[3, 2] == new[3, 2]


def test_slivers_thinner_than_the_gap_join_the_other_part() -> None:
    part = np.zeros((30, 30, 30), dtype=np.int8)
    part[2:28, 2:28, 2:28] = 2
    part[2:28, 2:28, 2:14] = 1  # A below B, meeting at z = 14
    part[10:20, 14:16, 14:24] = 1  # a fin of A two voxels thick rising into B
    plate = np.zeros((30, 30, 30), dtype=np.int8)
    plate[2:28, 2:4, 2:28] = 1  # thin bone between air and nothing else: kept
    plate[2:28, 4:28, 2:28] = 2
    contacts._drop_thin(part, 1.5)
    assert (part[10:20, 14:16, 16:24] == 2).all() and (part[5:25, 5:25, 5:12] == 1).all()
    contacts._drop_thin(plate, 1.5)
    assert (plate[5:25, 2:4, 5:25] == 1).all()


def test_a_seeded_piece_cut_off_from_its_part_is_loose() -> None:
    import trimesh

    from meshctl.core.mesh import Mesh

    boxes = [trimesh.creation.box(extents=(1, 1, 1)) for _ in range(4)]
    for i, b in enumerate(boxes):
        b.apply_translation((3.0 * i, 0, 0))
    whole = trimesh.util.concatenate(boxes)
    mesh = Mesh(np.asarray(whole.vertices), np.asarray(whole.faces))
    seed_a = np.array([0, 1, 2, 16])  # box 0, and one vertex of box 2 (the seed reached past)
    seed_b = np.array([8, 9, 10])  # box 1; box 3 holds no seed: untouched, kept
    loose = contacts.chips(mesh, mesh.vertices, mesh.faces, seed_a, seed_b)
    assert len(loose) == 1
    assert set(np.unique(mesh.faces[loose[0]]).tolist()) == set(range(16, 24))


def test_finish_refuses_to_drop_a_large_loose_piece() -> None:
    import pytest
    import trimesh

    from meshctl.core import mr
    from meshctl.core.errors import EditRejectedError
    from meshctl.core.mesh import Mesh

    boxes = [trimesh.creation.box(extents=(1, 1, 1)) for _ in range(3)]
    for i, b in enumerate(boxes):
        b.apply_translation((3.0 * i, 0, 0))
    whole = trimesh.util.concatenate(boxes)
    mesh = Mesh(np.asarray(whole.vertices), np.asarray(whole.faces))
    cut = contacts.Cut(mr.to_mr(mesh), {"gap": 0.2})
    with pytest.raises(EditRejectedError) as err:
        contacts.finish(mesh, cut, np.array([0, 1, 16]), np.array([8, 9]), 0.0, 0.1)
    assert err.value.details["reason"] == "loose_pieces"
    assert err.value.details["pieces"][0]["volume"] == pytest.approx(1.0)


def test_slab_swallows_a_membrane_left_against_a_pocket() -> None:
    from meshctl.core import mr

    vx = 0.05
    part = np.full((24, 24, 52), 2, dtype=np.int8)
    part[:, :, :20] = 1  # A below B: interface at z = 1.0
    part[:, :, 26:29] = 0  # a pocket leaving a 0.2 wall of B above the slab
    zone = contacts.Zone(np.zeros(3), (np.array(part.shape) - 1) * vx, 1)
    zc = contacts.ZoneCut(zone, vx, part > 0, part, {})
    slab = zc.slab(0.2)
    assert slab is not None
    probe = np.array([[0.6, 0.6, 24.5 * vx], [0.6, 0.6, 1.0], [0.6, 0.6, 34.0 * vx]])
    inside = mr.signed_distances(slab, probe) < 0
    # the membrane between slab and pocket is cut away with the slab; bone beyond stays
    assert inside.tolist() == [True, True, False]


def test_fold_islands_hands_a_stray_seed_patch_to_the_part_around_it() -> None:
    import trimesh

    from meshctl.core.mesh import Mesh

    ball = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
    mesh = Mesh(np.asarray(ball.vertices), np.asarray(ball.faces))
    x = mesh.vertices[mesh.faces].mean(axis=1)[:, 0]
    source = np.flatnonzero(x < -5)
    stray = int(np.argmax(x))  # a seed face that reached onto the other part
    source = np.append(source, stray)
    sink = np.flatnonzero((x > 5) & (np.arange(len(x)) != stray))
    side = x < 0
    side[stray] = True  # the cut honours the stray seed as an island
    folded, n = contacts.fold_islands(mesh, side, source, sink)
    assert n == 1 and not folded[stray]
    assert (folded == (x < 0)).all()
