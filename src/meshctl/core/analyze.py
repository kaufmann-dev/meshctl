"""Defect finders and quality metrics: shells, handles, pockets, thin walls, slivers, creases.

A finder ranks *all* its findings cheaply; :func:`detail` then computes the expensive per-item
fields (patch topology, whether a band separates its shell) only for the items listed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from .mesh import FloatArray, IndexArray, IntArray, Mesh

BoolArray = NDArray[np.bool_]

KINDS = ("shells", "handles", "pockets", "thin", "slivers", "creases")
POCKET_GROW = 1  # rings fill-pocket adds to a pocket by default (its --grow)
DEBRIS_FRACTION = 0.01


@dataclass
class Finding:
    """One ranked result. ``vertices`` becomes the item's selection (None: no selection)."""

    kind: str
    rank: tuple[float, ...]
    faces: IndexArray
    vertices: IndexArray | None
    metrics: dict[str, Any] = field(default_factory=dict)
    next: str | None = None  # command template; ``{sel}`` is the item's selection name


# --------------------------------------------------------------------------- helpers


def _groups(ids: IndexArray, labels: IndexArray) -> list[IndexArray]:
    """Split ``ids`` by ``labels`` (stable within each group)."""
    if not len(ids):
        return []
    order = np.argsort(labels, kind="stable")
    ids, labels = ids[order], labels[order]
    return np.split(ids, np.flatnonzero(np.diff(labels)) + 1)


def vertex_clusters(mesh: Mesh, mask: BoolArray) -> list[IndexArray]:
    """Groups of masked vertices joined by mesh edges whose both ends are masked."""
    ids = np.flatnonzero(mask)
    if not len(ids):
        return []
    f = mesh.faces.astype(np.int64)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    keep = mask[a] & mask[b]
    local = np.full(mesh.n_vertices, -1, dtype=np.int64)
    local[ids] = np.arange(len(ids))
    n = len(ids)
    g = sp.coo_matrix(
        (np.ones(int(keep.sum()), dtype=np.int8), (local[a[keep]], local[b[keep]])), shape=(n, n)
    )
    _, lab = connected_components(g, directed=False)
    return _groups(ids, lab)


def face_clusters(faces: IndexArray, face_ids: IndexArray) -> list[IndexArray]:
    """Groups of the given faces joined by shared edges."""
    face_ids = np.asarray(face_ids, dtype=np.int64)
    k = len(face_ids)
    if not k:
        return []
    sub = faces[face_ids].astype(np.int64)
    e = np.stack([sub, np.roll(sub, -1, axis=1)], axis=2).reshape(-1, 2)
    e.sort(axis=1)
    _, edge = np.unique(e[:, 0] * (int(sub.max()) + 1) + e[:, 1], return_inverse=True)
    owner = np.repeat(np.arange(k), 3)
    n = k + int(edge.max()) + 1
    g = sp.coo_matrix((np.ones(3 * k, dtype=np.int8), (owner, k + edge)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return _groups(face_ids, lab[:k])


def boundary_loops(tri: IndexArray) -> list[list[int]]:
    """Boundary loops of an oriented triangle patch, each as a vertex cycle."""
    he = np.stack([tri, np.roll(tri, -1, axis=1)], axis=2).reshape(-1, 2).astype(np.int64)
    if not len(he):
        return []
    n = int(he.max()) + 1
    bnd = he[~np.isin(he[:, 0] * n + he[:, 1], he[:, 1] * n + he[:, 0])]
    nxt: dict[int, list[int]] = {}
    for a, b in bnd.tolist():
        nxt.setdefault(a, []).append(b)
    loops: list[list[int]] = []
    while nxt:
        start = next(iter(nxt))
        loop, cur = [start], start
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            b = outs.pop()
            if not outs:
                del nxt[cur]
            if b == start:
                break
            loop.append(b)
            cur = b
        loops.append(loop)
    return loops


def loop_length(vertices: FloatArray, loop: list[int]) -> float:
    p = vertices[np.asarray(loop + loop[:1])]
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def patch_topology(tri: IndexArray) -> dict[str, Any]:
    """Euler characteristic, boundary loops and components of a triangle patch."""
    loops = boundary_loops(tri)
    n_bnd = sum(len(lp) for lp in loops)
    n_edges = (3 * len(tri) + n_bnd) // 2
    chi = len(np.unique(tri)) - n_edges + len(tri)
    comps = len(face_clusters(tri, np.arange(len(tri))))
    return {"euler": int(chi), "loops": len(loops), "components": comps, "_loops": loops}


def girth_strip(mesh: Mesh, band: IndexArray, share: float) -> IndexArray | None:
    """The surface within ``share`` times the girth of a handle band's shortest boundary loop
    (the girth), on both sides of it and past the band if the band is narrower, or None if
    that is not a single annulus around the handle. Cutting it closes the handle at its
    narrowest, with a plug about ``share`` * girth thick: at 1/pi as thick as it is wide."""
    band = np.asarray(band, dtype=np.int64)
    loops = boundary_loops(mesh.faces[band])
    if len(loops) != 2:
        return None
    girth = min(loops, key=lambda lp: loop_length(mesh.vertices, lp))
    width = share * loop_length(mesh.vertices, girth)
    near = KDTree(mesh.vertices[girth]).query(mesh.vertices, distance_upper_bound=width)[0]
    inside = np.flatnonzero((near[mesh.faces] <= width).all(axis=1))
    on_loop = np.zeros(mesh.n_vertices, dtype=bool)
    on_loop[girth] = True
    strips = [c for c in face_clusters(mesh.faces, inside) if on_loop[mesh.faces[c]].any()]
    if len(strips) != 1:
        return None
    t = patch_topology(mesh.faces[strips[0]])
    if t["euler"] != 0 or t["loops"] != 2:
        return None
    return strips[0]


def fill_islands(mesh: Mesh, face_ids: IndexArray) -> IndexArray:
    """Add every region the patch encloses (holes in it that do not lead away from it)."""
    face_ids = np.asarray(face_ids, dtype=np.int64)
    if len(boundary_loops(mesh.faces[face_ids])) <= 1:
        return face_ids
    pts = mesh.vertices[mesh.faces[face_ids]].reshape(-1, 3)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.1 * float(np.linalg.norm(hi - lo)) + 1e-9
    tri = mesh.triangles()
    local = np.all((tri >= lo - pad) & (tri <= hi + pad), axis=(1, 2))
    outer = np.zeros(mesh.n_vertices, dtype=bool)
    outer[mesh.faces[~local].ravel()] = True
    in_patch = np.zeros(mesh.n_faces, dtype=bool)
    in_patch[face_ids] = True
    rest = np.flatnonzero(local & ~in_patch)
    border = outer[mesh.faces].any(axis=1)
    islands = [c for c in face_clusters(mesh.faces, rest) if not border[c].any()]
    return np.sort(np.concatenate([face_ids, *islands])) if islands else face_ids


def inside_faces(mesh: Mesh, vertex_ids: IndexArray) -> IndexArray:
    """Faces whose three corners are all in ``vertex_ids`` (the operators' region rule)."""
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[vertex_ids] = True
    return np.flatnonzero(mask[mesh.faces].all(axis=1))


def _area(mesh: Mesh, faces: IndexArray) -> float:
    return float(mesh.face_areas(faces).sum()) if len(faces) else 0.0


def _cluster_faces(mesh: Mesh, clusters: list[IndexArray]) -> list[IndexArray]:
    """Faces fully inside each vertex cluster."""
    label = np.full(mesh.n_vertices, -1, dtype=np.int64)
    for i, c in enumerate(clusters):
        label[c] = i
    fl = label[mesh.faces]
    whole = (fl[:, 0] >= 0) & (fl[:, 0] == fl[:, 1]) & (fl[:, 1] == fl[:, 2])
    ids = np.flatnonzero(whole)
    groups = {int(fl[g[0], 0]): g for g in _groups(ids, fl[ids, 0])}
    return [groups.get(i, np.zeros(0, dtype=np.int64)) for i in range(len(clusters))]


def _touches(ids: IndexArray, restrict: BoolArray | None) -> bool:
    return restrict is None or bool(restrict[ids].any())


# --------------------------------------------------------------------------- finders


def shell_gaps(mesh: Mesh, flabel: IntArray, n: int) -> FloatArray:
    """Per shell: the distance from its vertices to the nearest other shell's vertices
    (``inf`` for a single shell). Shells whose boxes are farther than the best so far are
    skipped, so the cost stays near one query per shell."""
    from scipy.spatial import KDTree

    verts = [np.unique(mesh.faces[flabel == s]) for s in range(n)]
    lo = np.array([mesh.vertices[v].min(axis=0) for v in verts]) if n else np.zeros((0, 3))
    hi = np.array([mesh.vertices[v].max(axis=0) for v in verts]) if n else np.zeros((0, 3))
    trees: dict[int, KDTree] = {}
    out = np.full(n, np.inf)
    for s in range(n):
        box = np.linalg.norm(np.maximum(0, np.maximum(lo - hi[s], lo[s] - hi)), axis=1)
        for t in np.argsort(box):
            if t == s:
                continue
            if box[t] >= out[s]:
                break
            if t not in trees:
                trees[t] = KDTree(mesh.vertices[verts[t]])
            out[s] = min(out[s], float(trees[t].query(mesh.vertices[verts[s]])[0].min()))
    return out


def find_shells(mesh: Mesh, restrict: BoolArray | None, min_volume: float | None) -> list[Finding]:
    """Every shell; debris (tiny volume) first, smallest first, then the rest largest first.
    ``gap`` tells loose fragments (floating near another shell) from separate parts."""
    n, flabel = mesh.shells()
    gaps = shell_gaps(mesh, flabel, n)
    vol = np.bincount(flabel, weights=mesh.signed_volumes(), minlength=n)
    biggest = float(np.abs(vol).max()) if n else 0.0
    out = []
    for s, faces in enumerate(_groups(np.arange(mesh.n_faces), flabel)):
        corners = mesh.faces[faces]
        if not _touches(corners.ravel(), restrict):
            continue
        v = abs(float(vol[s]))
        debris = v < DEBRIS_FRACTION * biggest or (min_volume is not None and v < min_volume)
        out.append(
            Finding(
                "shells",
                (0.0, v) if debris else (1.0, -v),
                faces,
                None,
                {
                    "vertex": int(corners[0, 0]),
                    "volume": float(vol[s]),
                    "area": _area(mesh, faces),
                    "gap": float(gaps[s]) if np.isfinite(gaps[s]) else None,
                    "debris": debris,
                },
                f"delete-shell --stdin <<< '[{{\"vertex\": {int(corners[0, 0])}}}]'"
                if debris
                else None,
            )
        )
    return sorted(out, key=lambda f: f.rank)


def find_handles(mesh: Mesh, tunnel_faces: IndexArray, restrict: BoolArray | None) -> list[Finding]:
    """One band per tunnel (MeshLib ``detectTunnelFaces``), narrowest girth first."""
    out = []
    for band in face_clusters(mesh.faces, tunnel_faces):
        verts = np.unique(mesh.faces[band])
        if not _touches(verts, restrict):
            continue
        lengths = sorted(loop_length(mesh.vertices, lp) for lp in boundary_loops(mesh.faces[band]))
        girth = lengths[0] if lengths else 0.0
        out.append(
            Finding(
                "handles",
                (girth,),
                band,
                verts,
                {"girth": girth, "loop_lengths": lengths},
                "close-handle --selection {sel}",
            )
        )
    return sorted(out, key=lambda f: f.rank)


def _clustered(
    mesh: Mesh, mask: BoolArray, restrict: BoolArray | None
) -> list[tuple[IndexArray, IndexArray]]:
    if restrict is not None:
        mask = mask & restrict
    clusters = vertex_clusters(mesh, mask)
    faces = _cluster_faces(mesh, clusters)
    return [(c, f) for c, f in zip(clusters, faces, strict=True) if len(f)]


def find_pockets(
    mesh: Mesh, clearance: FloatArray, width: float, restrict: BoolArray | None
) -> list[Finding]:
    """Surface where a ball of diameter ``width`` resting on it touches other surface: the
    walls and floor of slits and crevices narrower than about ``width``, largest first."""
    radius = 0.5 * width
    out = []
    for verts, faces in _clustered(mesh, clearance < 0.9 * radius, restrict):
        area = _area(mesh, faces)
        out.append(
            Finding(
                "pockets",
                (-area,),
                faces,
                verts,
                {"area": area, "min_width": float(clearance[verts].min()) + radius},
            )
        )
    return sorted(out, key=lambda f: f.rank)


def find_thin(
    mesh: Mesh, thickness: FloatArray, minimum: float, restrict: BoolArray | None
) -> list[Finding]:
    """Surface where the wall is thinner than ``minimum`` (measured along the inward normal)."""
    out = []
    for verts, faces in _clustered(mesh, thickness < minimum, restrict):
        area = _area(mesh, faces)
        out.append(
            Finding(
                "thin",
                (-area,),
                faces,
                verts,
                {"area": area, "min_thickness": float(thickness[verts].min())},
            )
        )
    return sorted(out, key=lambda f: f.rank)


def face_angles(mesh: Mesh) -> FloatArray:
    """Interior angles (degrees) of every face, ``(M, 3)``."""
    t = mesh.triangles()
    out = np.empty((len(t), 3))
    for k in range(3):
        a = t[:, (k + 1) % 3] - t[:, k]
        b = t[:, (k + 2) % 3] - t[:, k]
        cos = (a * b).sum(axis=1) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300
        )
        out[:, k] = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return out


def edge_lengths(mesh: Mesh) -> FloatArray:
    """Edge lengths per face corner, ``(M, 3)`` (edge k runs from corner k to k+1)."""
    t = mesh.triangles()
    return np.linalg.norm(np.roll(t, -1, axis=1) - t, axis=2)


def find_slivers(
    mesh: Mesh, angle: float, edge: float | None, restrict: BoolArray | None
) -> list[Finding]:
    """Faces with a tiny angle or a too-short edge, grouped by shared edges."""
    ang = face_angles(mesh).min(axis=1)
    short = edge_lengths(mesh).min(axis=1)
    bad = ang < angle
    if edge is not None:
        bad |= short < edge
    if restrict is not None:
        bad &= restrict[mesh.faces].all(axis=1)
    out = []
    for faces in face_clusters(mesh.faces, np.flatnonzero(bad)):
        out.append(
            Finding(
                "slivers",
                (-float(len(faces)),),
                faces,
                np.unique(mesh.faces[faces]),
                {
                    "sliver_faces": len(faces),
                    "min_angle": float(ang[faces].min()),
                    "min_edge": float(short[faces].min()),
                },
                "tidy --selection {sel} --max-error 0.01",
            )
        )
    return sorted(out, key=lambda f: f.rank)


def dihedral_edges(mesh: Mesh) -> tuple[IndexArray, FloatArray]:
    """Interior edges ``(E, 2)`` of a closed mesh and the angle (degrees) between their faces."""
    f = mesh.faces.astype(np.int64)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    owner = np.repeat(np.arange(len(f)), 3)
    n = mesh.n_vertices
    fwd = a < b
    key_f = a[fwd] * n + b[fwd]
    key_r = b[~fwd] * n + a[~fwd]
    of, orr = np.argsort(key_f), np.argsort(key_r)
    if len(key_f) != len(key_r) or not np.array_equal(key_f[of], key_r[orr]):
        raise ValueError("dihedral angles need a closed manifold mesh")
    fa, fb = owner[fwd][of], owner[~fwd][orr]
    nrm = mesh.face_normals()
    cos = np.clip((nrm[fa] * nrm[fb]).sum(axis=1), -1.0, 1.0)
    edges = np.stack([a[fwd][of], b[fwd][of]], axis=1)
    return edges, np.degrees(np.arccos(cos))


def find_creases(mesh: Mesh, angle: float, restrict: BoolArray | None) -> list[Finding]:
    """Chains of edges whose faces meet at more than ``angle`` degrees."""
    edges, dih = dihedral_edges(mesh)
    sharp = dih > angle
    if restrict is not None:
        sharp &= restrict[edges].all(axis=1)
    e, d = edges[sharp], dih[sharp]
    if not len(e):
        return []
    ids, inv = np.unique(e, return_inverse=True)
    inv = inv.reshape(-1, 2)
    k = len(ids)
    g = sp.coo_matrix((np.ones(len(e), dtype=np.int8), (inv[:, 0], inv[:, 1])), shape=(k, k))
    _, vlab = connected_components(g, directed=False)
    elab = vlab[inv[:, 0]]
    lengths = np.linalg.norm(mesh.vertices[e[:, 0]] - mesh.vertices[e[:, 1]], axis=1)
    out = []
    for edge_ids in _groups(np.arange(len(e)), elab):
        verts = np.unique(e[edge_ids])
        length = float(lengths[edge_ids].sum())
        out.append(
            Finding(
                "creases",
                (-length,),
                np.zeros(0, dtype=np.int64),  # filled in by detail()
                verts,
                {
                    "edges": len(edge_ids),
                    "length": length,
                    "max_angle": float(d[edge_ids].max()),
                },
                "smooth --selection {sel}",
            )
        )
    return sorted(out, key=lambda f: f.rank)


# --------------------------------------------------------------------------- details


class ShellSplitter:
    """Answers "does removing these faces split their shell?" with one shared edge list."""

    def __init__(self, mesh: Mesh) -> None:
        f = mesh.faces.astype(np.int64)
        self.a, self.b = f.ravel(), np.roll(f, -1, axis=1).ravel()
        self.owner = np.repeat(np.arange(len(f)), 3)
        self.n = mesh.n_vertices
        self.faces = f

    def separates(self, band: IndexArray) -> bool:
        cut = np.zeros(len(self.faces), dtype=bool)
        cut[band] = True
        keep = ~cut[self.owner]
        g = sp.coo_matrix(
            (np.ones(int(keep.sum()), dtype=np.int8), (self.a[keep], self.b[keep])),
            shape=(self.n, self.n),
        )
        _, lab = connected_components(g, directed=False)
        loops = boundary_loops(self.faces[band])
        sides = {int(lab[lp[0]]) for lp in loops}
        return len(sides) > 1


def _depth(mesh: Mesh, verts: IndexArray, rim: list[int]) -> float:
    """How far the patch sinks below its rim, along the rim's mean outward normal."""
    r = np.asarray(rim, dtype=np.int64)
    n = mesh.vertex_normals(r).sum(axis=0)
    n /= max(float(np.linalg.norm(n)), 1e-300)
    c = mesh.vertices[r].mean(axis=0)
    return float(max(((c - mesh.vertices[verts]) @ n).max(), 0.0))


def detail(mesh: Mesh, f: Finding, splitter: ShellSplitter | None = None) -> None:
    """Fill the per-item fields that are too costly to compute for every finding."""
    if f.kind == "handles" and splitter is not None:
        f.metrics["separates"] = splitter.separates(f.faces)
    if f.kind == "creases":
        f.faces = mesh.faces_touching(f.vertices) if f.vertices is not None else f.faces
    if f.kind != "pockets" or f.vertices is None:
        return
    # Describe the region fill-pocket replaces by default: the pocket grown by POCKET_GROW rings
    # (which also joins pieces that touch only along edges).
    grown = inside_faces(mesh, mesh.ring_expand(f.vertices, POCKET_GROW))
    filled = fill_islands(mesh, grown)
    topo = patch_topology(mesh.faces[filled])
    loops = topo.pop("_loops")
    disc = topo["components"] == 1 and topo["euler"] == 1 and topo["loops"] == 1
    f.faces = filled
    rim = max(loops, key=len) if loops else []
    f.metrics.update(
        area=_area(mesh, filled),
        disc=disc,
        topology=topo,
        rim_length=loop_length(mesh.vertices, rim) if rim else 0.0,
        depth=_depth(mesh, np.unique(mesh.faces[filled]), rim) if rim else 0.0,
    )
    f.next = "fill-pocket --selection {sel}" if disc else "find handles --within {sel}"


# --------------------------------------------------------------------------- quality


def _pct(x: FloatArray, qs: tuple[int, ...]) -> dict[str, float]:
    vals = np.percentile(x, qs)
    return {f"p{q}": float(v) for q, v in zip(qs, vals, strict=True)}


def quality(mesh: Mesh) -> dict[str, Any]:
    """Triangle shape, edge length and valence statistics."""
    ang = face_angles(mesh).min(axis=1)
    el = edge_lengths(mesh).ravel()
    val = np.bincount(mesh.faces.ravel(), minlength=mesh.n_vertices)
    return {
        "min_angle": {
            "min": float(ang.min()),
            **_pct(ang, (1, 5, 50)),
            "pct_below": {str(t): float((ang < t).mean() * 100) for t in (10, 20, 30)},
        },
        "edge_length": {"min": float(el.min()), "max": float(el.max()), **_pct(el, (1, 50, 99))},
        "valence": {
            "min": int(val.min()),
            "max": int(val.max()),
            "low_3": int((val <= 3).sum()),
            "high_10": int((val >= 10).sum()),
        },
    }


def vertex_areas(mesh: Mesh) -> FloatArray:
    """One third of the incident face area per vertex."""
    a = np.repeat(mesh.face_areas() / 3.0, 3)
    return np.bincount(mesh.faces.ravel(), weights=a, minlength=mesh.n_vertices)
