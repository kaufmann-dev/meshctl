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
4. The cut surfaces (marching-cubes fine) are decimated within ``voxel / 6``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import KDTree

from . import analyze as an
from .mesh import FloatArray, IndexArray, IntArray, Mesh, to_float32_grid

MAX_VOXELS = 40_000_000  # per zone; coarser voxels beyond this
MARKER_DEPTHS = (0.5, 1.5, 3.0)  # seed vertices pushed inward by these many voxels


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
    carry. Seeds near the surface thereby claim the thick interior behind them, so the
    watershed boundaries end up at saddles (the narrowest bridges) instead of wherever the
    flooding fronts happened to meet."""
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
    label = np.where(votes[:, 1] > votes[:, 2], 1, np.where(votes[:, 2] > votes[:, 1], 2, 0))
    solid = np.flatnonzero(d.ravel() > 0)
    pos = np.clip(np.searchsorted(tops, root[solid]), 0, max(len(tops) - 1, 0))
    hit = (tops[pos] == root[solid]) if len(tops) else np.zeros(len(solid), dtype=bool)
    claim = np.zeros(len(solid), dtype=np.int8)
    claim[hit] = label[pos[hit]]
    free = out[solid] == 0
    out[solid[free]] = claim[free]
    return out.reshape(shape)


def zone_slab(
    ref: Any,
    mesh: Mesh,
    normals: FloatArray,
    labels: IntArray,
    zone: Zone,
    voxel: float,
    gap: float,
) -> tuple[Any | None, dict[str, Any]]:
    """The cutting slab of one zone (a closed MeshLib mesh) or ``None`` when the zone holds no
    solid of both parts."""
    from skimage.segmentation import watershed

    from . import mr

    voxel = zone_voxel(zone, voxel)
    nx, ny, nz = (int(n) for n in np.ceil((zone.hi - zone.lo) / voxel).astype(int) + 1)
    shape = (nx, ny, nz)
    solid = mr.signed_distance_grid(ref, zone.lo, shape, voxel) < 0
    inside = zone.contains(mesh.vertices)
    markers = _markers(mesh, normals, np.where(inside, labels, 0), solid, zone.lo, voxel)
    info: dict[str, Any] = {"voxel": round(voxel, 4), "voxels": int(np.prod(shape))}
    if not ((markers == 1).any() and (markers == 2).any()):
        return None, {**info, "skipped": "no solid of both parts in the zone"}
    depth = ndi.gaussian_filter(_edt(solid), 1.0)
    depth[~solid] = 0
    markers = _basin_markers(depth, markers)
    part = watershed(-depth, markers.astype(np.int32), mask=solid)
    del depth
    # half the signed-distance difference: unit slope in the solid and in air alike
    phi = ndi.gaussian_filter((_signed(part == 2, voxel) - _signed(part == 1, voxel)) / 2, 1.5)
    # Cut only where the parts are joined: the slab follows the interface between A's and B's
    # solid (the fused or touching bridges) and runs out a little into air past each bridge's
    # rim. Surfaces that are merely close (less than gap apart) are left untouched.
    joined = _interface(part)
    del part
    if not joined.any():
        return None, {**info, "skipped": "the parts do not touch in the zone"}
    reach = max(0.3, gap)
    near = _edt(~joined) * voxel
    air = _edt(~solid) * voxel
    field = np.maximum(np.abs(phi) - gap / 2, np.maximum(near - (gap + reach), air - reach))
    del phi, air, near
    # clip to the zone, two voxels in from its walls
    walls = [np.minimum(np.arange(n), n - 1 - np.arange(n)) for n in shape]
    inset = np.minimum(
        np.minimum(walls[0][:, None, None], walls[1][None, :, None]), walls[2][None, None, :]
    )
    field = np.maximum(field, (2 - inset) * voxel).astype(np.float32)
    slab = mr.iso_surface(field, zone.lo, voxel)
    if slab.topology.numValidFaces() == 0:
        return None, {**info, "skipped": "the parts do not touch in the zone"}
    return slab, info


def coordinate_map(old: FloatArray, new: FloatArray) -> IntArray:
    """``old_to_new`` for vertices whose float32 coordinates survive exactly (else -1)."""
    o = np.ascontiguousarray(old, dtype=np.float32).view("V12").ravel()
    n = np.ascontiguousarray(new, dtype=np.float32).view("V12").ravel()
    order = np.argsort(n)
    pos = np.clip(np.searchsorted(n[order], o), 0, len(n) - 1)
    return np.where(n[order][pos] == o, order[pos], -1).astype(np.int64)


def separate(
    mesh: Mesh,
    side: np.ndarray,
    seed_a: IndexArray,
    seed_b: IndexArray,
    found: list[Zone],
    gap: float,
    voxel: float,
    margin: float,
) -> tuple[Mesh, IntArray, dict[str, Any]]:
    """Cut ``mesh`` apart at every zone. Returns ``(mesh, old_to_new, info)``; shells the cut
    leaves holding neither seed nor any vertex of another original shell (chips) are removed."""
    from . import mr

    labels = np.zeros(mesh.n_vertices, dtype=np.int64)
    # far from the surface cut the partition is reliable; the seeds always win
    cut = cut_vertices(mesh, side)
    far = KDTree(mesh.vertices[cut]).query(mesh.vertices)[0] > margin / 2
    on_a = np.zeros(mesh.n_vertices, dtype=bool)
    on_a[mesh.faces[side].ravel()] = True
    on_b = np.zeros(mesh.n_vertices, dtype=bool)
    on_b[mesh.faces[~side].ravel()] = True
    labels[far & on_a & ~on_b] = 1
    labels[far & on_b & ~on_a] = 2
    labels[seed_a] = 1
    labels[seed_b] = 2

    ref = mr.to_mr(mesh)
    normals = mesh.vertex_normals()
    slabs, zinfo = [], []
    for z in found:
        slab, info = zone_slab(ref, mesh, normals, labels, z, voxel, gap)
        zinfo.append({"lo": np.round(z.lo, 3).tolist(), "hi": np.round(z.hi, 3).tolist(), **info})
        if slab is not None:
            slabs.append(slab)
    cut_mr = mr.subtract(ref, slabs)
    v, f = mr.arrays(cut_mr)
    kept = coordinate_map(mesh.vertices, v)
    original = np.zeros(len(v), dtype=bool)
    original[kept[kept >= 0]] = True
    mr.decimate_faces(cut_mr, np.flatnonzero(~original[f].all(axis=1)), voxel / 6)
    v, f = mr.arrays(cut_mr)
    out = Mesh(to_float32_grid(v), f)
    o2n = coordinate_map(mesh.vertices, out.vertices)

    # drop chips: shells without a seed vertex and without vertices of other original shells
    _, old_shell = mesh.shells()
    seeds_shell = np.unique(old_shell[mesh.faces_touching(np.concatenate([seed_a, seed_b]))])
    other = np.ones(mesh.n_vertices, dtype=bool)
    other[np.unique(mesh.faces[np.isin(old_shell, seeds_shell)])] = False
    anchors = o2n[np.concatenate([seed_a, seed_b, np.flatnonzero(other)])]
    n, shell = out.shells()
    keep_shell = np.zeros(n, dtype=bool)
    keep_shell[np.unique(shell[out.faces_touching(anchors[anchors >= 0])])] = True
    chips = [
        float(out.submesh(np.flatnonzero(shell == s))[0].volume())
        for s in np.flatnonzero(~keep_shell)
    ]
    if chips:
        out, used = out.submesh(np.flatnonzero(keep_shell[shell]))
        out = Mesh(out.vertices, out.faces.astype(np.int64))
        remap = np.full(len(v), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        o2n = np.where(o2n >= 0, remap[np.maximum(o2n, 0)], -1)
    info = {
        "zones": zinfo,
        "contacts": int(sum(z.contacts for z in found)),
        "gap": gap,
        "chips_removed": len(chips),
        "chips_volume": round(float(sum(chips)), 4),
    }
    return out, o2n, info
