"""Vectorized geometric kernels: broad phases, triangle tests, ray casting, distances."""

from __future__ import annotations

import numpy as np
from rtree import index as rtree_index
from scipy.spatial import KDTree

from .mesh import FloatArray, IntArray, cross, dot, unit

# Dimensionless tolerance for barycentric / segment-parameter tests (inclusive: touching counts).
BARY_TOL = 1e-9
# Cosine threshold below which two edge-adjacent faces count as folded onto each other.
FOLD_COS = -1.0 + 1e-10
CHUNK = 200_000


# --------------------------------------------------------------------------- broad phase


def face_aabbs(tris: FloatArray, pad: float) -> tuple[FloatArray, FloatArray]:
    """Padded per-face axis-aligned bounding boxes."""
    return tris.min(axis=1) - pad, tris.max(axis=1) + pad


def _aabb_overlap(mins: FloatArray, maxs: FloatArray, a: IntArray, b: IntArray) -> np.ndarray:
    keep = np.ones(len(a), dtype=bool)
    for ax in range(3):
        keep &= (mins[a, ax] <= maxs[b, ax]) & (mins[b, ax] <= maxs[a, ax])
    return keep


def candidate_pairs_all(mins: FloatArray, maxs: FloatArray) -> IntArray:
    """All face pairs ``(i < j)`` whose AABBs overlap.

    Uses k-d trees over box centres, bucketed by box radius (factor-2 classes) so large and
    small faces do not inflate each other's search radius.
    """
    m = len(mins)
    if m < 2:
        return np.zeros((0, 2), dtype=np.int64)
    centers = 0.5 * (mins + maxs)
    radii = 0.5 * np.sqrt(dot(maxs - mins, maxs - mins))
    rmin = max(float(radii.min()), 1e-300)
    cls = np.floor(np.log2(np.maximum(radii, rmin) / rmin)).astype(np.int64)
    span = int(cls.max())
    if span >= 12:
        cls = (cls * 12) // (span + 1)
    groups = [np.flatnonzero(cls == k) for k in np.unique(cls)]
    trees = [KDTree(centers[g]) for g in groups]
    rmax = [float(radii[g].max()) * (1 + 1e-9) for g in groups]
    found: list[IntArray] = []
    for i, gi in enumerate(groups):
        if len(gi) > 1:
            p = trees[i].query_pairs(2 * rmax[i], output_type="ndarray")
            if len(p):
                found.append(gi[p])
        for j in range(i + 1, len(groups)):
            sdm = trees[i].sparse_distance_matrix(
                trees[j], rmax[i] + rmax[j], output_type="ndarray"
            )
            if len(sdm):
                found.append(np.stack([gi[sdm["i"]], groups[j][sdm["j"]]], axis=1))
    if not found:
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.concatenate(found).astype(np.int64)
    keep = np.zeros(len(pairs), dtype=bool)
    for s in range(0, len(pairs), 4 * CHUNK):
        sl = slice(s, s + 4 * CHUNK)
        keep[sl] = _aabb_overlap(mins, maxs, pairs[sl, 0], pairs[sl, 1])
    pairs = pairs[keep]
    pairs.sort(axis=1)
    return pairs


def candidate_pairs_local(mins: FloatArray, maxs: FloatArray, subset: IntArray) -> IntArray:
    """Face pairs involving at least one face of ``subset`` whose AABBs overlap.

    Faces overlapping the subset's overall bounding box are bulk-loaded into an R-tree, which
    is then queried with each subset box.
    """
    subset = np.unique(np.asarray(subset, dtype=np.int64))
    if len(subset) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    smin, smax = mins[subset], maxs[subset]
    lo, hi = smin.min(axis=0), smax.max(axis=0)
    cand = np.flatnonzero(np.all((mins <= hi) & (maxs >= lo), axis=1)).astype(np.int64)
    props = rtree_index.Property()
    props.dimension = 3
    tree = rtree_index.Index(
        (cand, np.ascontiguousarray(mins[cand]), np.ascontiguousarray(maxs[cand])),
        properties=props,
    )
    ids, counts = tree.intersection_v(np.ascontiguousarray(smin), np.ascontiguousarray(smax))
    q = np.repeat(subset, counts.astype(np.int64))
    pairs = np.stack([q, ids.astype(np.int64)], axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    in_subset = np.isin(pairs[:, 1], subset)
    pairs = pairs[~in_subset | (pairs[:, 0] < pairs[:, 1])]
    pairs.sort(axis=1)
    return np.unique(pairs, axis=0) if len(pairs) else pairs


# --------------------------------------------------------------------------- narrow phase


def segment_triangle_hit(
    p0: FloatArray, p1: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray
) -> np.ndarray:
    """Inclusive Moller-Trumbore segment/triangle test; parallel segments never hit."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    pvec = cross(d, e2)
    det = dot(e1, pvec)
    scale = np.sqrt(dot(d, d) * dot(e1, e1) * dot(e2, e2))
    ok = np.abs(det) > 1e-12 * scale
    inv = np.zeros_like(det)
    inv[ok] = 1.0 / det[ok]
    tvec = p0 - a
    u = dot(tvec, pvec) * inv
    qvec = cross(tvec, e1)
    v = dot(d, qvec) * inv
    t = dot(e2, qvec) * inv
    tol = BARY_TOL
    return ok & (u >= -tol) & (v >= -tol) & (u + v <= 1 + tol) & (t >= -tol) & (t <= 1 + tol)


def _coplanar_overlap(a: FloatArray, b: FloatArray, normal: FloatArray, eps: float) -> np.ndarray:
    """Strict-overlap SAT test for coplanar triangle pairs (touching counts as separate)."""
    drop = np.argmax(np.abs(normal), axis=1)
    keep = np.array([[1, 2], [2, 0], [0, 1]])[drop]  # (k, 2)
    rows = np.arange(len(a))[:, None, None]
    a2 = a[rows, np.arange(3)[None, :, None], keep[:, None, :]]
    b2 = b[rows, np.arange(3)[None, :, None], keep[:, None, :]]
    axes = []
    for tri in (a2, b2):
        e = np.roll(tri, -1, axis=1) - tri
        axes.append(np.stack([-e[..., 1], e[..., 0]], axis=-1))
    ax = np.concatenate(axes, axis=1)  # (k, 6, 2)
    pa = np.einsum("kvd,kad->kav", a2, ax)
    pb = np.einsum("kvd,kad->kav", b2, ax)
    tol = eps * np.sqrt((ax**2).sum(-1))
    sep = (pa.max(-1) <= pb.min(-1) + tol) | (pb.max(-1) <= pa.min(-1) + tol)
    return ~sep.any(axis=1)


def _plane_dist(tri: FloatArray, n: FloatArray, pts: FloatArray, eps: float) -> FloatArray:
    """Signed distances of ``pts`` (k, p, 3) to the planes of ``tri`` (unit normals ``n``),
    snapped to 0 within ``eps``."""
    d = np.einsum("kpd,kd->kp", pts - tri[:, :1], n)
    d[np.abs(d) <= eps] = 0.0
    return d


def _one_side(d: FloatArray) -> np.ndarray:
    return (d > 0).all(axis=1) | (d < 0).all(axis=1)


def tri_tri_disjoint_hit(
    a: FloatArray, b: FloatArray, na: FloatArray, nb: FloatArray, eps: float
) -> np.ndarray:
    """Intersection test for triangle pairs that share no vertex (``na``/``nb`` unit normals)."""
    db = _plane_dist(a, na, b, eps)
    da = _plane_dist(b, nb, a, eps)
    hit = np.zeros(len(a), dtype=bool)
    cand = ~(_one_side(db) | _one_side(da))
    cop = cand & (db == 0).all(axis=1)
    if cop.any():
        hit[cop] = _coplanar_overlap(a[cop], b[cop], na[cop], eps)
    rest = np.flatnonzero(cand & ~cop)
    if len(rest):
        ar, br = a[rest], b[rest]
        h = np.zeros(len(rest), dtype=bool)
        for i in range(3):
            j = (i + 1) % 3
            h |= segment_triangle_hit(ar[:, i], ar[:, j], br[:, 0], br[:, 1], br[:, 2])
            h |= segment_triangle_hit(br[:, i], br[:, j], ar[:, 0], ar[:, 1], ar[:, 2])
        hit[rest] = h
    return hit


def tri_tri_shared_vertex_hit(
    a: FloatArray, b: FloatArray, na: FloatArray, nb: FloatArray, eps: float
) -> np.ndarray:
    """Intersection test (beyond the shared corner) for pairs with ``a[:, 0] == b[:, 0]``."""
    db = _plane_dist(a, na, b[:, 1:], eps)
    da = _plane_dist(b, nb, a[:, 1:], eps)
    hit = np.zeros(len(a), dtype=bool)
    cand = ~(_one_side(db) | _one_side(da))
    cop = cand & (db == 0).all(axis=1)
    if cop.any():
        hit[cop] = _coplanar_overlap(a[cop], b[cop], na[cop], eps)
    rest = np.flatnonzero(cand & ~cop)
    if len(rest):
        ar, br = a[rest], b[rest]
        hit[rest] = segment_triangle_hit(
            ar[:, 1], ar[:, 2], br[:, 0], br[:, 1], br[:, 2]
        ) | segment_triangle_hit(br[:, 1], br[:, 2], ar[:, 0], ar[:, 1], ar[:, 2])
    return hit


def find_intersections(
    vertices: FloatArray,
    faces: np.ndarray,
    pairs: IntArray,
    eps: float,
    normals: FloatArray | None = None,
) -> tuple[IntArray, list[str]]:
    """Run the narrow phase on candidate face pairs.

    Returns the offending pairs and, per pair, its kind: ``crossing`` (no shared vertex),
    ``vertex_fold`` (overlap beyond a shared vertex) or ``edge_fold`` (two faces sharing an
    edge folded flat onto each other). Pairs sharing all three vertices are skipped (they are
    reported by the duplicate-face check). ``normals`` are unit face normals (computed for the
    faces involved when omitted).
    """
    if normals is None:
        normals = np.zeros((len(faces), 3))
        used = np.unique(pairs)
        normals[used] = unit(_tri_cross(vertices[faces[used]]))
    bad: list[IntArray] = []
    kinds: list[str] = []
    for s in range(0, len(pairs), CHUNK):
        fa = pairs[s : s + CHUNK, 0]
        fb = pairs[s : s + CHUNK, 1]
        ta = faces[fa]
        tb = faces[fb]
        eq = ta[:, :, None] == tb[:, None, :]
        shared = np.count_nonzero(eq.reshape(len(eq), 9), axis=1)

        m2 = np.flatnonzero(shared == 2)
        if len(m2):
            h = dot(normals[fa[m2]], normals[fb[m2]]) < FOLD_COS
            bad.append(np.stack([fa[m2[h]], fb[m2[h]]], axis=1))
            kinds += ["edge_fold"] * int(h.sum())

        m1 = np.flatnonzero(shared == 1)
        if len(m1):
            ia = np.argmax(eq[m1].any(axis=2), axis=1)
            ib = np.argmax(eq[m1].any(axis=1), axis=1)
            rot = np.arange(3)[None, :]
            ra = np.take_along_axis(ta[m1], (ia[:, None] + rot) % 3, axis=1)
            rb = np.take_along_axis(tb[m1], (ib[:, None] + rot) % 3, axis=1)
            na, nb = normals[fa[m1]], normals[fb[m1]]
            pa, pb = vertices[ra], vertices[rb]
            # Cheap rejection: the other triangle's free corners strictly on one side.
            db = _plane_dist(pa, na, pb[:, 1:], eps)
            da = _plane_dist(pb, nb, pa[:, 1:], eps)
            live = np.flatnonzero(~(_one_side(db) | _one_side(da)))
            if len(live):
                h = tri_tri_shared_vertex_hit(pa[live], pb[live], na[live], nb[live], eps)
                hit = m1[live[h]]
                bad.append(np.stack([fa[hit], fb[hit]], axis=1))
                kinds += ["vertex_fold"] * int(h.sum())

        m0 = np.flatnonzero(shared == 0)
        if len(m0):
            h = tri_tri_disjoint_hit(
                vertices[ta[m0]], vertices[tb[m0]], normals[fa[m0]], normals[fb[m0]], eps
            )
            bad.append(np.stack([fa[m0[h]], fb[m0[h]]], axis=1))
            kinds += ["crossing"] * int(h.sum())
    out = np.concatenate(bad) if bad else np.zeros((0, 2), dtype=np.int64)
    return out.astype(np.int64).reshape(-1, 2), kinds


def _tri_cross(t: FloatArray) -> FloatArray:
    return cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


# --------------------------------------------------------------------------- rays / distances


class RayCaster:
    """Brute-force vectorized ray/mesh intersection (exact, no acceleration structure)."""

    def __init__(self, vertices: FloatArray, faces: np.ndarray) -> None:
        t = vertices[faces]
        self.a = t[:, 0]
        self.e1 = t[:, 1] - t[:, 0]
        self.e2 = t[:, 2] - t[:, 0]

    def cast(self, origin: FloatArray, direction: FloatArray) -> tuple[float, int] | None:
        """First hit ``(t, face_id)`` along the ray with ``t > 0``, or ``None``."""
        d = np.asarray(direction, dtype=np.float64)
        pvec = cross(d[None, :], self.e2)
        det = dot(self.e1, pvec)
        ok = np.abs(det) > 1e-300
        inv = np.zeros_like(det)
        inv[ok] = 1.0 / det[ok]
        tvec = np.asarray(origin, dtype=np.float64)[None, :] - self.a
        u = dot(tvec, pvec) * inv
        qvec = cross(tvec, self.e1)
        v = dot(d[None, :], qvec) * inv
        t = dot(self.e2, qvec) * inv
        tol = 1e-12
        hit = ok & (u >= -tol) & (v >= -tol) & (u + v <= 1 + tol) & (t > 0)
        if not hit.any():
            return None
        idx = np.flatnonzero(hit)
        best = idx[np.argmin(t[idx])]
        return float(t[best]), int(best)


def closest_points_on_triangles(
    p: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray
) -> FloatArray:
    """Closest point on each triangle ``(a, b, c)`` to each point ``p`` (Ericson, vectorized)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        out = a + ab * v[:, None] + ac * w[:, None]
        # Regions in reverse priority so earlier (Ericson-order) regions win.
        m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
        wbc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out[m] = (b + (c - b) * wbc[:, None])[m]
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        wac = d2 / (d2 - d6)
        out[m] = (a + ac * wac[:, None])[m]
        m = (d6 >= 0) & (d5 <= d6)
        out[m] = c[m]
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        vab = d1 / (d1 - d3)
        out[m] = (a + ab * vab[:, None])[m]
        m = (d3 >= 0) & (d4 <= d3)
        out[m] = b[m]
        m = (d1 <= 0) & (d2 <= 0)
        out[m] = a[m]
    return out


class SurfaceDistance:
    """Point-to-surface distance queries against a fixed mesh.

    Candidate faces are those incident to the ``k`` nearest vertices plus the faces with the
    nearest centroids, which covers the closest face on well-formed meshes. Points that coincide
    with a mesh vertex get distance 0 directly.
    """

    def __init__(self, vertices: FloatArray, faces: np.ndarray, k: int = 12) -> None:
        self.v = vertices
        self.f = faces.astype(np.int64)
        self.k = min(k, len(vertices))
        self.vtree = KDTree(vertices)
        self.ctree = KDTree(vertices[self.f].mean(axis=1))
        flat = self.f.ravel()
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=len(vertices))
        self.ptr = np.zeros(len(vertices) + 1, dtype=np.int64)
        np.cumsum(counts, out=self.ptr[1:])
        self.vf = order // 3
        self.normals = unit(_tri_cross(vertices[self.f]))

    def query(self, points: FloatArray) -> tuple[FloatArray, IntArray, FloatArray]:
        """Return ``(distance, face_id, signed_distance)`` per point (sign from face normal)."""
        points = np.asarray(points, dtype=np.float64)
        n = len(points)
        dist = np.zeros(n)
        face = np.full(n, -1, dtype=np.int64)
        signed = np.zeros(n)
        d0, nv = self.vtree.query(points)
        exact = d0 == 0
        face[exact] = self.vf[self.ptr[nv[exact]]]
        todo = np.flatnonzero(~exact)
        step = 20_000
        for s in range(0, len(todo), step):
            idx = todo[s : s + step]
            _, kv = self.vtree.query(points[idx], k=self.k)
            kv = kv.reshape(len(idx), -1)
            _, kc = self.ctree.query(points[idx], k=min(4, len(self.f)))
            kc = kc.reshape(len(idx), -1)
            starts = self.ptr[kv].ravel()
            lens = (self.ptr[kv + 1] - self.ptr[kv]).ravel()
            owner = np.repeat(np.repeat(np.arange(len(idx)), kv.shape[1]), lens)
            offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
            cf = self.vf[np.repeat(starts, lens) + offs]
            owner = np.concatenate([owner, np.repeat(np.arange(len(idx)), kc.shape[1])])
            cf = np.concatenate([cf, kc.ravel()])
            pair = np.unique(np.stack([owner, cf], axis=1), axis=0)
            owner, cf = pair[:, 0], pair[:, 1]
            tri = self.v[self.f[cf]]
            pts = points[idx][owner]
            q = closest_points_on_triangles(pts, tri[:, 0], tri[:, 1], tri[:, 2])
            dd = np.sqrt(dot(pts - q, pts - q))
            order = np.lexsort((dd, owner))
            first = order[np.r_[True, owner[order][1:] != owner[order][:-1]]]
            o = owner[first]
            dist[idx[o]] = dd[first]
            face[idx[o]] = cf[first]
            sgn = np.sign(dot(pts[first] - q[first], self.normals[cf[first]]))
            signed[idx[o]] = dd[first] * np.where(sgn == 0, 1.0, sgn)
        return dist, face, signed


def winding_number(point: FloatArray, tris: FloatArray) -> float:
    """Generalized winding number of a closed triangle set around ``point``."""
    a = tris[:, 0] - point
    b = tris[:, 1] - point
    c = tris[:, 2] - point
    la = np.sqrt(dot(a, a))
    lb = np.sqrt(dot(b, b))
    lc = np.sqrt(dot(c, c))
    num = dot(a, cross(b, c))
    den = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return float(np.arctan2(num, den).sum() / (2 * np.pi))
