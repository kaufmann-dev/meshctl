"""Separate two parts of one shell through the solid, wherever they touch or are fused.

A surface cut cannot split parts that are fused over an area (teeth in occlusion, a jaw joint
without joint space): there is no edge loop to cut along, and patching both sides of a wide cut
makes the patches cross. This works in the volume instead:

1. The shortest closed cut on the surface between the two seed regions marks the contacts;
   each contact plus ``margin`` is a zone.
2. Each zone is voxelized. Seed vertices pushed inward mark solid voxels of part A or B, and a
   watershed on the inner distance fills the rest of the solid, so the two labels meet at the
   narrowest bridges.
3. ``phi`` is half the difference of the signed distances to B's and to A's solid (unit
   slope everywhere). The slab ``|phi| < gap / 2`` along the A/B interface (the fused or
   touching bridges), running out a little into air past each bridge's rim, is subtracted from
   the mesh: every bridge is cut through with ``gap`` clearance, and surfaces that are merely
   close stay untouched.
4. A contact that runs out of its zone grows the zone; a piece cut loose from both parts (bone
   labelled with the part it is not joined to) is given to the other part and re-cut.
5. The cut surfaces (marching-cubes fine) are decimated, and any face that folds when rounded
   to float32 is reworked locally.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import KDTree

from . import analyze as an
from . import validate
from .errors import EditRejectedError
from .mesh import FloatArray, IndexArray, IntArray, Mesh, to_float32_grid

MAX_VOXELS = 40_000_000  # per zone; coarser voxels beyond this
MARKER_DEPTHS = (0.5, 1.5, 3.0)  # seed vertices pushed inward by these many voxels
QUALITY_PASSES = 3  # needle-removing passes over the cut faces
SEAM_FLIP_ANGLE = 10.0  # degrees a seam flip may turn a face
REPAIR_ROUNDS = 4  # local reworks of cut faces that fold after rounding
BASIN_SHARE = 0.9  # share of a basin's markers one part needs to claim the whole basin
GROW_ROUNDS = 2  # times a zone grows when its contact reaches the zone's walls
LOOSE_LIMIT = 50  # loose pieces above this many gap**3 are refused, not dropped
CHIP_ROUNDS = 2  # times loose chips are given to the other part and their zones re-cut
ISLAND_ROUNDS = 4  # passes folding islands of the surface cut (islands within islands)
FIN_GAPS = 2.5  # a part's fins thinner than twice this many gaps go to the other part


@dataclass
class Zone:
    lo: FloatArray
    hi: FloatArray
    contacts: int

    def overlaps(self, other: Zone) -> bool:
        return bool(np.all(self.lo <= other.hi) and np.all(other.lo <= self.hi))

    def contains(self, points: FloatArray) -> np.ndarray:
        return np.all((points >= self.lo) & (points <= self.hi), axis=1)


def cut_vertices(mesh: Mesh, side: np.ndarray) -> IntArray:
    """Vertices on both sides of a face partition."""
    a = np.zeros(mesh.n_vertices, dtype=bool)
    b = np.zeros(mesh.n_vertices, dtype=bool)
    a[mesh.faces[side].ravel()] = True
    b[mesh.faces[~side].ravel()] = True
    return np.flatnonzero(a & b)


def fold_islands(
    mesh: Mesh, side: np.ndarray, source: IndexArray, sink: IndexArray
) -> tuple[np.ndarray, int]:
    """``side`` with every patch that is not its side's main patch (the one holding most of
    that side's seed faces) handed to the other side, and the number of patches handed over.

    The cut honours every seed face, so a seed that strays onto the other part (a box that
    reaches past a joint space) comes back as a small island of the cut; labelled as its seed
    says, it would flood a wafer or a peg of that part into the other one."""
    side = side.copy()
    folded = 0
    for _ in range(ISLAND_ROUNDS):
        moved = False
        for value, seeds in ((True, source), (False, sink)):
            patches = an.face_clusters(mesh.faces, np.flatnonzero(side == value))
            if len(patches) < 2:
                continue
            held = [np.isin(p, seeds).sum() for p in patches]
            main = int(np.argmax(held))
            for i, p in enumerate(patches):
                if i != main:
                    side[p] = not value
                    folded += 1
                    moved = True
        if not moved:
            break
    return side, folded


def zones(mesh: Mesh, side: np.ndarray, margin: float) -> list[Zone]:
    """One box per contact of the partition (grown by ``margin``); overlapping boxes merge."""
    cut = cut_vertices(mesh, side)
    out: list[Zone] = []
    for c in an.face_clusters(mesh.faces, mesh.faces_touching(cut)):
        pts = mesh.vertices[np.unique(mesh.faces[c])]
        out.append(Zone(pts.min(axis=0) - margin, pts.max(axis=0) + margin, 1))
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                if out[i].overlaps(out[j]):
                    a, b = out[i], out.pop(j)
                    out[i] = Zone(
                        np.minimum(a.lo, b.lo), np.maximum(a.hi, b.hi), a.contacts + b.contacts
                    )
                    merged = True
                    break
            if merged:
                break
    return out


def zone_voxel(zone: Zone, voxel: float) -> float:
    """``voxel``, or coarser if the zone would exceed :data:`MAX_VOXELS`."""
    volume = float(np.prod(zone.hi - zone.lo))
    return max(voxel, (volume / MAX_VOXELS) ** (1 / 3))


def _markers(
    mesh: Mesh,
    normals: FloatArray,
    labels: IntArray,
    solid: np.ndarray,
    lo: FloatArray,
    voxel: float,
) -> np.ndarray:
    """Solid voxels just inside labelled surface vertices (1 = A, 2 = B); voxels claimed by
    both labels stay unmarked."""
    shape = np.array(solid.shape)
    out = np.zeros(solid.shape, dtype=np.int8)
    ids = np.flatnonzero(labels > 0)
    for depth in MARKER_DEPTHS:
        p = mesh.vertices[ids] - normals[ids] * depth * voxel
        idx = np.rint((p - lo) / voxel).astype(np.int64)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        idx, lab = idx[ok], labels[ids[ok]].astype(np.int8)
        keep = solid[idx[:, 0], idx[:, 1], idx[:, 2]]
        idx, lab = idx[keep], lab[keep]
        cur = out[idx[:, 0], idx[:, 1], idx[:, 2]]
        out[idx[:, 0], idx[:, 1], idx[:, 2]] = np.where((cur != 0) & (cur != lab), -1, lab)
    out[out < 0] = 0
    return out


def _edt(region: np.ndarray) -> np.ndarray:
    """Euclidean distance (in voxels) from each voxel of ``region`` to the nearest voxel outside."""
    return np.asarray(ndi.distance_transform_edt(region), dtype=np.float32)


def _join_strays(part: np.ndarray) -> None:
    """Give every piece of a part that does not reach the zone's walls to the other part, in
    place. Each part goes on beyond the zone, so a piece enclosed in the zone is an island of
    stray labels; cutting around it would carve a pit or a loose chip out of the bone. A part
    with no piece at the walls lies wholly in the zone and keeps its largest piece."""
    wall = np.zeros(part.shape, dtype=bool)
    wall[[0, -1], :, :] = wall[:, [0, -1], :] = wall[:, :, [0, -1]] = True
    for label in (1, 2):
        pieces, n = cast(tuple[np.ndarray, int], ndi.label(part == label))
        if n == 0:
            continue
        keep = np.zeros(n + 1, dtype=bool)
        keep[np.unique(pieces[wall & (pieces > 0)])] = True
        if not keep.any():
            keep[int(np.argmax(np.bincount(pieces.ravel())[1:])) + 1] = True
        keep[0] = True
        part[~keep[pieces]] = 3 - label


def _drop_thin(part: np.ndarray, radius: float) -> None:
    """Give the parts of each label that are thinner than ``2 * radius`` voxels between voxels
    of the other label to that label, in place (an opening of label-or-air). Inside such a
    sliver the slab condition holds throughout, so the cut would widen over it, or sever
    the neck it hangs on and leave a loose chip. Thin bone against air is kept."""
    for label in (1, 2):
        own = part != 3 - label  # the label and air
        core = _edt(own) > radius
        opened = _edt(~core) <= radius
        part[(part == label) & ~opened] = 3 - label


def _interface(part: np.ndarray) -> np.ndarray:
    """Voxels of either part with a 6-neighbour of the other part."""
    out = np.zeros(part.shape, dtype=bool)
    for axis in range(3):
        n = part.shape[axis]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, n - 1), slice(1, n)
        a, b = part[tuple(lo)], part[tuple(hi)]
        meet = ((a == 1) & (b == 2)) | ((a == 2) & (b == 1))
        out[tuple(lo)] |= meet
        out[tuple(hi)] |= meet
    return out


def _signed(region: np.ndarray, voxel: float) -> np.ndarray:
    """Signed distance to the boundary of ``region`` (negative inside)."""
    outside = _edt(~region)
    inside = _edt(region)
    # voxel-centre distances: the boundary lies half a voxel from the last voxel on each side
    return np.where(region, 0.5 - inside, outside - 0.5) * voxel


def _basin_markers(depth: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """Spread each marker label over the whole depth basin it lies in.

    Every solid voxel climbs to its deepest 26-neighbour until no neighbour is deeper; voxels
    that reach the same top form a basin, and a basin takes the label most of its markers
    carry, if nearly all do (:data:`BASIN_SHARE`). Seeds near the surface thereby claim the
    thick interior behind them, so the watershed boundaries end up at saddles (the narrowest
    bridges) instead of wherever the flooding fronts happened to meet. A basin with markers of
    both parts (two parts fused into one thick mass) stays unclaimed: the flooding from both
    marker sets divides it."""
    shape = depth.shape
    d = np.where(depth > 0, depth, -1.0).astype(np.float32)
    best = d.copy()
    index = np.arange(d.size, dtype=np.int64).reshape(shape)
    parent = index.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                dst = tuple(
                    slice(max(0, -o), n - max(0, o))
                    for o, n in zip((dx, dy, dz), shape, strict=True)
                )
                src = tuple(
                    slice(max(0, o), n - max(0, -o))
                    for o, n in zip((dx, dy, dz), shape, strict=True)
                )
                better = d[src] > best[dst]
                best[dst] = np.where(better, d[src], best[dst])
                parent[dst] = np.where(better, index[src], parent[dst])
    del best, index
    root = parent.ravel()
    while True:
        nxt = root[root]
        if np.array_equal(nxt, root):
            break
        root = nxt
    flat = markers.ravel()
    out = flat.copy()
    tops, inverse = np.unique(root[flat > 0], return_inverse=True)
    votes = np.zeros((len(tops), 3), dtype=np.int64)
    np.add.at(votes, (inverse, flat[flat > 0]), 1)
    # a basin holding markers of both parts is where they are fused: leave it to the watershed
    share = votes[:, 1:].max(axis=1) / np.maximum(votes[:, 1:].sum(axis=1), 1)
    label = np.where(share >= BASIN_SHARE, np.argmax(votes[:, 1:], axis=1) + 1, 0)
    solid = np.flatnonzero(d.ravel() > 0)
    pos = np.clip(np.searchsorted(tops, root[solid]), 0, max(len(tops) - 1, 0))
    hit = (tops[pos] == root[solid]) if len(tops) else np.zeros(len(solid), dtype=bool)
    claim = np.zeros(len(solid), dtype=np.int8)
    claim[hit] = label[pos[hit]]
    free = out[solid] == 0
    out[solid[free]] = claim[free]
    return out.reshape(shape)


@dataclass
class ZoneCut:
    """One zone's voxel grid with the bone labelled by part (0 air, 1 = A, 2 = B)."""

    zone: Zone
    voxel: float
    solid: np.ndarray
    part: np.ndarray
    info: dict[str, Any]

    def open_walls(self) -> list[tuple[int, int]]:
        """Zone walls (axis, -1 low / +1 high) the A/B interface reaches: the contact goes on
        beyond the zone, so a slab clipped there would not cut it through."""
        joined = _interface(self.part)
        out = []
        for axis in range(3):
            n = joined.shape[axis]
            for side, sl in ((-1, slice(0, 3)), (1, slice(n - 3, n))):
                index: list[slice] = [slice(None)] * 3
                index[axis] = sl
                if joined[tuple(index)].any():
                    out.append((axis, side))
        return out

    def flip(self, inside: Any) -> int:
        """Give the bone inside a closed mesh (a chip) to the part it was not labelled with;
        returns the voxels changed."""
        from . import mr

        lo_i = np.maximum(np.floor((inside.lo - self.zone.lo) / self.voxel).astype(int) - 1, 0)
        hi_i = np.minimum(
            np.ceil((inside.hi - self.zone.lo) / self.voxel).astype(int) + 2, self.part.shape
        )
        if np.any(hi_i <= lo_i):
            return 0
        shape = (int(hi_i[0] - lo_i[0]), int(hi_i[1] - lo_i[1]), int(hi_i[2] - lo_i[2]))
        sub = (
            mr.signed_distance_grid(
                inside.mesh, self.zone.lo + lo_i * self.voxel, shape, self.voxel
            )
            < 0
        )
        box = tuple(slice(int(lo_i[k]), int(hi_i[k])) for k in range(3))
        part = self.part[box]
        held = part[sub & (part > 0)]
        if not len(held):
            return 0
        label = int(np.bincount(held, minlength=3)[1:].argmax()) + 1
        change = sub & (part == label)
        part[change] = 3 - label
        return int(change.sum())

    def _membranes(self, slab: np.ndarray, gap: float) -> np.ndarray:
        """Signed distance (negative inside) to the bone the slab would leave thinner than
        ``gap`` against air, together with that air (a closing of slab-or-air, kept within a
        gap of the slab). A cut passing beside a pocket would otherwise leave its wall as a
        membrane, often thinner than a voxel, that tears into tiny tunnels. The region ends in
        the air beyond each membrane, so no thicker bone is touched."""
        voxel = self.voxel
        r = gap / 2 / voxel + 0.5
        open_ = slab | ~self.solid
        closed = _edt(_edt(~open_) <= r) > r
        region = closed & (_edt(~slab) <= gap / voxel + 1) & ~slab
        if not region.any():
            return np.full(slab.shape, np.inf, dtype=np.float32)
        return _signed(region, voxel)

    def slab(self, gap: float) -> Any | None:
        """The closed slab cutting every A/B bridge of the zone with ``gap`` clearance."""
        from . import mr

        part, voxel = self.part, self.voxel
        # half the signed-distance difference: unit slope in the solid and in air alike
        phi = ndi.gaussian_filter((_signed(part == 2, voxel) - _signed(part == 1, voxel)) / 2, 1.5)
        # Cut only where the parts are joined: the slab follows the interface between A's and
        # B's solid (the fused or touching bridges) and runs out a little into air past each
        # bridge's rim. Surfaces that are merely close (less than gap apart) stay untouched.
        joined = _interface(part)
        if not joined.any():
            return None
        reach = max(0.3, gap)
        near = _edt(~joined) * voxel
        air = _edt(~self.solid) * voxel
        field = np.maximum(np.abs(phi) - gap / 2, np.maximum(near - (gap + reach), air - reach))
        del phi, air, near
        field = np.minimum(field, self._membranes(field < 0, gap))
        # clip to the zone, two voxels in from its walls
        walls = [np.minimum(np.arange(n), n - 1 - np.arange(n)) for n in part.shape]
        inset = np.minimum(
            np.minimum(walls[0][:, None, None], walls[1][None, :, None]), walls[2][None, None, :]
        )
        field = np.maximum(field, (2 - inset) * voxel).astype(np.float32)
        slab = mr.iso_surface(field, self.zone.lo, voxel)
        return slab if slab.topology.numValidFaces() else None


def label_zone(
    ref: Any,
    mesh: Mesh,
    normals: FloatArray,
    labels: IntArray,
    zone: Zone,
    voxel: float,
    gap: float,
) -> ZoneCut | None:
    """Voxelize a zone and label its bone, or ``None`` when it holds no bone of both parts.
    No part keeps a sliver thinner than about ``2 * gap`` between bone of the other."""
    from skimage.segmentation import watershed

    from . import mr

    voxel = zone_voxel(zone, voxel)
    nx, ny, nz = (int(n) for n in np.ceil((zone.hi - zone.lo) / voxel).astype(int) + 1)
    shape = (nx, ny, nz)
    solid = mr.signed_distance_grid(ref, zone.lo, shape, voxel) < 0
    inside = zone.contains(mesh.vertices)
    markers = _markers(mesh, normals, np.where(inside, labels, 0), solid, zone.lo, voxel)
    if not ((markers == 1).any() and (markers == 2).any()):
        return None
    depth = ndi.gaussian_filter(_edt(solid), 1.0)
    depth[~solid] = 0
    markers = _basin_markers(depth, markers)
    part = watershed(-depth, markers.astype(np.int32), mask=solid).astype(np.int8)
    # flooding can run a finger of one part along a ridge of depth into the other, and a few
    # stray markers on a flat face grow a wafer straight inward: the slab would cut both of
    # its sides and leave a fragile sheet of bone between two slots
    _drop_thin(part, FIN_GAPS * gap / voxel)
    _join_strays(part)
    return ZoneCut(zone, voxel, solid, part, {"voxel": round(voxel, 4), "voxels": int(solid.size)})


@dataclass
class Piece:
    """A closed piece of a mesh (MeshLib) with its bounding box."""

    mesh: Any
    lo: FloatArray
    hi: FloatArray


def chips(
    mesh: Mesh, v: FloatArray, f: IndexArray, seed_a: IndexArray, seed_b: IndexArray
) -> list[IntArray]:
    """Faces of each loose shell of the cut mesh ``(v, f)``: every shell except the main shell
    of each part (the one holding most of its seed) and the shells the cut did not touch. A
    seeded piece cut off from its part is loose too: the seed reached past the contact."""
    cut = Mesh(v, f)
    o2n = coordinate_map(mesh.vertices, v)
    n, shell = cut.shells()
    vshell = np.full(len(v), -1, dtype=np.int64)
    vshell[cut.faces.ravel()] = np.repeat(shell, 3)
    keep = np.zeros(n, dtype=bool)
    for seed in (seed_a, seed_b):
        held = o2n[np.asarray(seed, dtype=np.int64)]
        on = vshell[held[held >= 0]]
        if len(on[on >= 0]):
            keep[int(np.bincount(on[on >= 0], minlength=n).argmax())] = True
    _, old_shell = mesh.shells()
    seeds = np.concatenate([seed_a, seed_b]).astype(np.int64)
    touched = np.isin(old_shell, old_shell[mesh.faces_touching(seeds)])
    other = np.ones(mesh.n_vertices, dtype=bool)
    other[np.unique(mesh.faces[touched])] = False
    held = o2n[np.flatnonzero(other)]
    on = vshell[held[held >= 0]]
    keep[np.unique(on[on >= 0])] = True
    return [np.flatnonzero(shell == s) for s in np.flatnonzero(~keep)]


def coordinate_map(old: FloatArray, new: FloatArray) -> IntArray:
    """``old_to_new`` for vertices whose float32 coordinates survive exactly (else -1)."""
    o = np.ascontiguousarray(old, dtype=np.float32).view("V12").ravel()
    n = np.ascontiguousarray(new, dtype=np.float32).view("V12").ravel()
    order = np.argsort(n)
    pos = np.clip(np.searchsorted(n[order], o), 0, len(n) - 1)
    return np.where(n[order][pos] == o, order[pos], -1).astype(np.int64)


def restore_coordinates(old: FloatArray, new: FloatArray, tol: float) -> tuple[FloatArray, int]:
    """``new`` with every vertex that lies within ``tol`` of an otherwise unmatched ``old``
    vertex set to that vertex exactly, and the count restored.

    Booleans may round untouched vertices by an ulp (they compute in shifted coordinates);
    restored, those vertices keep their IDs and stay out of the cut's rework."""
    o = np.asarray(old, dtype=np.float32).astype(np.float64)
    out = np.asarray(new, dtype=np.float64).copy()
    exact = coordinate_map(o, out)
    free = np.flatnonzero(exact < 0)
    taken = np.zeros(len(out), dtype=bool)
    taken[exact[exact >= 0]] = True
    cand = np.flatnonzero(~taken)
    if not len(free) or not len(cand):
        return out, 0
    d, j = KDTree(o[free]).query(out[cand], distance_upper_bound=tol)
    hit = np.isfinite(d)
    cand, j = cand[hit], j[hit]
    # one claimant per old vertex, or neither moves
    unique, counts = np.unique(j, return_counts=True)
    ok = np.isin(j, unique[counts == 1])
    out[cand[ok]] = o[free[j[ok]]]
    return out, int(ok.sum())


def _restored(mesh: Mesh, result: Any) -> tuple[Any, int]:
    from . import mr

    v, f = mr.arrays(result)
    tol = 1e-6 * float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
    v, n = restore_coordinates(mesh.vertices, v, tol)
    return (mr.to_mr(Mesh(v, f)) if n else result), n


@dataclass
class Cut:
    """The mesh with every slab subtracted (MeshLib, before decimation and rounding)."""

    mesh: Any
    info: dict[str, Any]


def cut_apart(
    mesh: Mesh,
    side: np.ndarray,
    seed_a: IndexArray,
    seed_b: IndexArray,
    found: list[Zone],
    gap: float,
    voxel: float,
    margin: float,
) -> Cut:
    """Subtract the slab of every zone from ``mesh`` (the expensive part, done once).

    A zone whose A/B interface reaches its walls grows by ``margin`` on those sides and is
    labelled again. A piece the slabs cut loose from both parts (a chip: bone labelled with
    the part it is not joined to) is given to the other part and its zone re-cut, so no bone
    is lost."""
    from . import mr

    labels = np.zeros(mesh.n_vertices, dtype=np.int64)
    # Every vertex takes the side of the surface cut except right at the cut, where a contact's
    # rim is uncertain; the seeds always win. Both walls of a joint space or bite gap thereby
    # mark their own part, so the solid behind each is labelled from its own surface.
    cut = cut_vertices(mesh, side)
    far = KDTree(mesh.vertices[cut]).query(mesh.vertices)[0] > gap + 2 * voxel
    on_a = np.zeros(mesh.n_vertices, dtype=bool)
    on_a[mesh.faces[side].ravel()] = True
    on_b = np.zeros(mesh.n_vertices, dtype=bool)
    on_b[mesh.faces[~side].ravel()] = True
    labels[far & on_a & ~on_b] = 1
    labels[far & on_b & ~on_a] = 2
    # a seed wins where its vertex is on its side (seeds folded into the other side as
    # islands of the cut are a box reaching too far)
    labels[seed_a[on_a[seed_a]]] = 1
    labels[seed_b[on_b[seed_b]]] = 2

    ref = mr.to_mr(mesh)
    normals = mesh.vertex_normals()
    zcs: list[ZoneCut] = []
    grown = 0
    for z in found:
        zc: ZoneCut | None = None
        for attempt in range(GROW_ROUNDS + 1):
            zc = label_zone(ref, mesh, normals, labels, z, voxel, gap)
            walls = zc.open_walls() if zc is not None else []
            if zc is None or not walls or attempt == GROW_ROUNDS:
                break
            lo, hi = z.lo.copy(), z.hi.copy()
            for axis, sign in walls:
                if sign < 0:
                    lo[axis] -= margin
                else:
                    hi[axis] += margin
            z = Zone(lo, hi, z.contacts)
            grown += 1
        if zc is not None:
            zcs.append(zc)
    slabs = [zc.slab(gap) for zc in zcs]
    result, restored = _restored(mesh, mr.subtract(ref, [s for s in slabs if s is not None]))
    flipped = 0
    for _ in range(CHIP_ROUNDS):
        v, f = mr.arrays(result)
        loose = chips(mesh, v, f, seed_a, seed_b)
        if not loose:
            break
        dirty = set()
        for faces in loose:
            piece_mesh, used = Mesh(v, f).submesh(faces)
            p = v[used]
            piece = Piece(mr.to_mr(piece_mesh), p.min(axis=0), p.max(axis=0))
            for i, zc in enumerate(zcs):
                if np.all(piece.lo <= zc.zone.hi) and np.all(zc.zone.lo <= piece.hi):
                    n = zc.flip(piece)
                    if n:
                        flipped += 1
                        dirty.add(i)
        if not dirty:
            break
        for i in dirty:
            slabs[i] = zcs[i].slab(gap)
        result, restored = _restored(mesh, mr.subtract(ref, [s for s in slabs if s is not None]))
    info = {
        "zones": [
            {
                "lo": np.round(zc.zone.lo, 3).tolist(),
                "hi": np.round(zc.zone.hi, 3).tolist(),
                **zc.info,
            }
            for zc in zcs
        ],
        "contacts": int(sum(z.contacts for z in found)),
        "gap": gap,
        "zones_grown": grown,
        "chips_rejoined": flipped,
        "restored_vertices": restored,
    }
    return Cut(result, info)


def finish(
    mesh: Mesh,
    cut: Cut,
    seed_a: IndexArray,
    seed_b: IndexArray,
    max_error: float,
    voxel: float,
) -> tuple[Mesh, IntArray, dict[str, Any]]:
    """Decimate the new cut surfaces within ``max_error`` (0: keep them as cut), round to
    float32 and drop chips: shells holding neither seed nor vertices of other original
    shells. Returns ``(mesh, old_to_new, info)``."""
    from . import mr

    work = mr.copy(cut.mesh)

    def cut_faces() -> tuple[FloatArray, IntArray, IntArray]:
        v, f = mr.arrays(work)
        kept = coordinate_map(mesh.vertices, v)
        original = np.zeros(len(v), dtype=bool)
        original[kept[kept >= 0]] = True
        return v, f, np.flatnonzero(~original[f].all(axis=1))

    if max_error > 0:
        mr.decimate_faces(work, cut_faces()[2], max_error)
        # marching cubes and the boolean seams leave needles: reshape the cut faces within
        # the same error (the original surface, the seam included, stays put)
        for _ in range(QUALITY_PASSES):
            mr.collapse_needles(work, cut_faces()[2], max_error)
            mr.delaunay_flips(work, cut_faces()[2], max_error)
        # needles along the seam lean on an original edge: flip across it, gently, since the
        # opposite wall of the cut is only a gap away
        for _ in range(QUALITY_PASSES):
            seam = mr.grow_faces(work, cut_faces()[2], 1)
            mr.delaunay_flips(work, seam, max_error, max_angle=SEAM_FLIP_ANGLE)
    # Rounding to float32 can fold a sliver where a slab met the surface: rework only the cut
    # faces around each failure, more coarsely each round, until the cut surface is clean.
    repaired = 0
    for round_ in range(REPAIR_ROUNDS):
        v, f, new = cut_faces()
        bad = validate.bad_faces(Mesh(to_float32_grid(v), f), new)
        if not len(bad):
            break
        repaired += len(bad)
        region = np.intersect1d(mr.grow_faces(work, bad, 2 + 2 * round_), new)
        mr.decimate_faces(work, region, voxel * 2 ** (round_ - 1))
    v, f = mr.arrays(work)
    out = Mesh(to_float32_grid(v), f)
    o2n = coordinate_map(mesh.vertices, out.vertices)

    loose = chips(mesh, out.vertices, out.faces, seed_a, seed_b)
    volumes = [float(out.submesh(faces)[0].volume()) for faces in loose]
    limit = LOOSE_LIMIT * float(cut.info["gap"]) ** 3
    big = [i for i, vol in enumerate(volumes) if vol > limit]
    if big:
        pieces = []
        for i in big:
            p = out.vertices[np.unique(out.faces[loose[i]])]
            pieces.append(
                {
                    "volume": round(volumes[i], 4),
                    "bbox": [
                        np.round(p.min(axis=0), 3).tolist(),
                        np.round(p.max(axis=0), 3).tolist(),
                    ],
                }
            )
        raise EditRejectedError(
            f"separate rejected, no revision written: {len(big)} piece(s) of bone would be cut "
            "loose from both parts (largest "
            f"{max(volumes[i] for i in big):.3g}); a seed reaches past the contact there",
            {
                "reason": "loose_pieces",
                "pieces": pieces,
                "hint": "trim the seed that covers bone of the other part near each piece "
                "(`select --mode subtract --box ...`, or `--facing` to keep one wall of a gap)",
            },
        )
    if loose:
        drop = np.zeros(out.n_faces, dtype=bool)
        drop[np.concatenate(loose)] = True
        out, used = out.submesh(np.flatnonzero(~drop))
        out = Mesh(out.vertices, out.faces.astype(np.int64))
        remap = np.full(len(v), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        o2n = np.where(o2n >= 0, remap[np.maximum(o2n, 0)], -1)
    info = {
        **cut.info,
        "max_error": max_error,
        "repaired_faces": repaired,
        "chips_removed": len(loose),
        "chips_volume": round(float(sum(volumes)), 4),
    }
    return out, o2n, info
