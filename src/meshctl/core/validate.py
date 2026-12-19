"""The validity gate shared by ``init``, ``validate``, ``export`` and every mutating edit.

A mesh is valid when it is non-empty and finite, has no degenerate or duplicate faces, is a
closed 2-manifold with consistent winding (every edge shared by exactly two faces with opposite
directions, every vertex a single fan), is oriented outward (positive signed volume per shell;
shells nested inside an odd number of other shells are cavities and must be negative) and has
no self-intersections.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import geometry as geo
from .mesh import FloatArray, IntArray, Mesh, cross, dot, unit

DEFAULT_LIMIT = 20
# Relative tolerances (scaled by the bounding-box diagonal / face size).
LEN_EPS_REL = 1e-9
DEGENERATE_REL = 1e-12


@dataclass(slots=True)
class Issue:
    """One failed check with (capped) offending element IDs."""

    check: str
    message: str
    count: int
    elements: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {"check": self.check, "message": self.message, "count": self.count, **self.elements}


@dataclass(slots=True)
class ValidationReport:
    """Outcome of a validation run."""

    scope: str
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        """True when no check failed."""
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return {
            "valid": self.valid,
            "scope": self.scope,
            "issues": [i.to_dict() for i in self.issues],
            **self.stats,
        }

    def summary(self) -> str:
        """One-line human summary."""
        if self.valid:
            return f"valid ({self.scope} check)"
        return "; ".join(i.message for i in self.issues)

    def faces(self) -> set[int]:
        """All face IDs named by the issues (for mapping failures back to edits)."""
        out: set[int] = set()
        for issue in self.issues:
            out.update(int(f) for f in issue.elements.get("faces", []))
            for pair in issue.elements.get("face_pairs", []):
                out.update(int(f) for f in pair)
        return out


def _cap(values: Any, limit: int) -> list[Any]:
    arr = np.asarray(values)
    return arr[:limit].tolist()


def length_eps(mesh: Mesh) -> float:
    """Absolute length tolerance for this mesh."""
    return max(mesh.diagonal(), 1e-300) * LEN_EPS_REL


# --------------------------------------------------------------------------- individual checks


def _check_basic(mesh: Mesh, limit: int) -> list[Issue]:
    if mesh.n_vertices == 0 or mesh.n_faces == 0:
        return [Issue("empty", "mesh has no faces", 1)]
    issues: list[Issue] = []
    bad_idx = np.flatnonzero(((mesh.faces < 0) | (mesh.faces >= mesh.n_vertices)).any(axis=1))
    if len(bad_idx):
        issues.append(
            Issue(
                "index_range",
                f"{len(bad_idx)} faces reference missing vertices",
                len(bad_idx),
                {"faces": _cap(bad_idx, limit)},
            )
        )
    bad_v = np.flatnonzero(~np.isfinite(mesh.vertices).all(axis=1))
    if len(bad_v):
        issues.append(
            Issue(
                "finite",
                f"{len(bad_v)} vertices have NaN/Inf coordinates",
                len(bad_v),
                {"vertices": _cap(bad_v, limit)},
            )
        )
    return issues


def _check_degenerate(
    mesh: Mesh, face_ids: IntArray | None, limit: int, fcross: FloatArray | None = None
) -> list[Issue]:
    f = mesh.faces if face_ids is None else mesh.faces[face_ids]
    ids = np.arange(mesh.n_faces) if face_ids is None else np.asarray(face_ids)
    repeated = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    v0, v1, v2 = mesh.vertices[f[:, 0]], mesh.vertices[f[:, 1]], mesh.vertices[f[:, 2]]
    longest2 = np.maximum(
        np.maximum(dot(v1 - v0, v1 - v0), dot(v2 - v1, v2 - v1)), dot(v0 - v2, v0 - v2)
    )
    c = cross(v1 - v0, v2 - v0) if fcross is None else fcross
    area2 = np.sqrt(dot(c, c))
    zero = (longest2 == 0) | (area2 <= DEGENERATE_REL * longest2)
    bad = ids[repeated | zero]
    if len(bad) == 0:
        return []
    return [
        Issue(
            "degenerate_faces",
            f"{len(bad)} degenerate (zero-area) faces",
            len(bad),
            {"faces": _cap(bad, limit)},
        )
    ]


def _check_duplicates(mesh: Mesh, limit: int) -> list[Issue]:
    s = np.sort(mesh.faces, axis=1)
    order = np.lexsort((s[:, 2], s[:, 1], s[:, 0]))
    k = s[order]
    dup = np.flatnonzero((k[1:] == k[:-1]).all(axis=1))
    if len(dup) == 0:
        return []
    pairs = np.stack([order[dup], order[dup + 1]], axis=1)
    return [
        Issue(
            "duplicate_faces",
            f"{len(dup)} duplicate faces",
            len(dup),
            {"face_pairs": _cap(pairs, limit)},
        )
    ]


def _check_edges(mesh: Mesh, limit: int) -> tuple[list[Issue], IntArray | None]:
    """Edge manifoldness and winding. Returns the half-edge twin map when everything is OK."""
    f = mesh.faces.astype(np.int64)
    n = mesh.n_vertices
    src = f.ravel()
    dst = np.roll(f, -1, axis=1).ravel()
    lo = np.minimum(src, dst)
    hi = np.maximum(src, dst)
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    k = key[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    counts = np.diff(np.r_[starts, len(k)])
    issues: list[Issue] = []

    def edge_list(sel: IntArray) -> list[list[int]]:
        kk = k[starts[sel]]
        return np.stack([kk // n, kk % n], axis=1)[:limit].tolist()

    boundary = np.flatnonzero(counts == 1)
    if len(boundary):
        issues.append(
            Issue(
                "boundary_edges",
                f"{len(boundary)} boundary edges (mesh not closed)",
                len(boundary),
                {"edges": edge_list(boundary), "faces": _cap(order[starts[boundary]] // 3, limit)},
            )
        )
    nonmanifold = np.flatnonzero(counts > 2)
    if len(nonmanifold):
        issues.append(
            Issue(
                "nonmanifold_edges",
                f"{len(nonmanifold)} edges shared by more than two faces",
                len(nonmanifold),
                {"edges": edge_list(nonmanifold)},
            )
        )
    pair_groups = np.flatnonzero(counts == 2)
    h1 = order[starts[pair_groups]]
    h2 = order[starts[pair_groups] + 1]
    same_dir = src[h1] == src[h2]
    if same_dir.any():
        bad = pair_groups[same_dir]
        issues.append(
            Issue(
                "winding",
                f"{len(bad)} edges with inconsistent face winding",
                len(bad),
                {
                    "edges": edge_list(bad),
                    "faces": _cap(
                        np.unique(np.concatenate([h1[same_dir], h2[same_dir]]) // 3), limit
                    ),
                },
            )
        )
    if issues:
        return issues, None
    twin = np.empty(len(src), dtype=np.int64)
    twin[h1] = h2
    twin[h2] = h1
    return [], twin


def _check_unreferenced(mesh: Mesh, limit: int) -> list[Issue]:
    used = np.zeros(mesh.n_vertices, dtype=bool)
    used[mesh.faces.ravel()] = True
    bad = np.flatnonzero(~used)
    if len(bad) == 0:
        return []
    return [
        Issue(
            "unreferenced_vertices",
            f"{len(bad)} vertices not used by any face",
            len(bad),
            {"vertices": _cap(bad, limit)},
        )
    ]


def _check_vertex_fans(mesh: Mesh, twin: IntArray, limit: int) -> list[Issue]:
    """Each vertex's incident faces must form one closed fan (no pinched vertices).

    ``sigma`` maps each outgoing half-edge to the next one around the same vertex; it is a
    permutation whose cycles are the fans. Cycles are labelled by their smallest member via
    pointer doubling, so a vertex is manifold iff exactly one of its half-edges is a label.
    """
    h = np.arange(len(twin), dtype=np.int64)
    nxt = (h // 3) * 3 + (h % 3 + 1) % 3
    sigma = nxt[twin]
    origin = mesh.faces.ravel()
    valence = int(np.bincount(origin, minlength=mesh.n_vertices).max())
    label, jump = h.copy(), sigma
    steps = 1
    while steps < valence:
        label = np.minimum(label, label[jump])
        jump = jump[jump]
        steps *= 2
    fans = np.bincount(origin[label == h], minlength=mesh.n_vertices)
    bad = np.flatnonzero(fans > 1)
    if len(bad) == 0:
        return []
    return [
        Issue(
            "nonmanifold_vertices",
            f"{len(bad)} vertices whose faces form multiple fans",
            len(bad),
            {"vertices": _cap(bad, limit)},
        )
    ]


def _check_orientation(mesh: Mesh, limit: int) -> tuple[list[Issue], dict[str, Any]]:
    n_shells, label = mesh.shells()
    vols = np.bincount(label, weights=mesh.signed_volumes(), minlength=n_shells)
    depth = np.zeros(n_shells, dtype=np.int64)
    if n_shells > 1:
        tris = mesh.triangles()
        first_face = np.zeros(n_shells, dtype=np.int64)
        first_face[label[::-1]] = np.arange(mesh.n_faces)[::-1]
        bmin = np.full((n_shells, 3), np.inf)
        bmax = np.full((n_shells, 3), -np.inf)
        tmin, tmax = tris.min(axis=1), tris.max(axis=1)
        for d in range(3):
            np.minimum.at(bmin[:, d], label, tmin[:, d])
            np.maximum.at(bmax[:, d], label, tmax[:, d])
        for i in range(n_shells):
            inside = np.flatnonzero(np.all((bmin <= bmin[i]) & (bmax >= bmax[i]), axis=1))
            for j in inside:
                if j == i:
                    continue
                w = geo.winding_number(tris[first_face[i], 0], tris[label == j])
                if abs(w) > 0.5:
                    depth[i] += 1
    expected = np.where(depth % 2 == 0, 1.0, -1.0)
    bad = np.flatnonzero(np.sign(vols) != expected)
    stats = {"shells": n_shells}
    if len(bad) == 0:
        return [], stats
    detail = [
        {"shell": int(s), "volume": float(vols[s]), "nesting_depth": int(depth[s])}
        for s in bad[:limit]
    ]
    faces = [int(np.flatnonzero(label == s)[0]) for s in bad[:limit]]
    return [
        Issue(
            "orientation",
            f"{len(bad)} shells oriented inward (outer shells need positive volume, "
            "cavities negative)",
            len(bad),
            {"shells": detail, "faces": faces},
        )
    ], stats


def _check_self_intersections(
    mesh: Mesh, face_ids: IntArray | None, limit: int, fcross: FloatArray | None = None
) -> list[Issue]:
    eps = length_eps(mesh)
    mins, maxs = geo.face_aabbs(mesh.triangles(), eps)
    if face_ids is None:
        pairs = geo.candidate_pairs_all(mins, maxs)
    else:
        pairs = geo.candidate_pairs_local(mins, maxs, face_ids)
    normals = unit(fcross) if fcross is not None else None
    bad, kinds = geo.find_intersections(mesh.vertices, mesh.faces, pairs, eps, normals)
    if len(bad) == 0:
        return []
    kind_counts = {k: kinds.count(k) for k in sorted(set(kinds))}
    text = ", ".join(f"{v} {k}" for k, v in kind_counts.items())
    return [
        Issue(
            "self_intersections",
            f"{len(bad)} self-intersecting face pairs ({text})",
            len(bad),
            {
                "face_pairs": _cap(bad, limit),
                "kinds": kind_counts,
                "faces": _cap(np.unique(bad), limit),
            },
        )
    ]


# --------------------------------------------------------------------------- entry points


def validate_full(mesh: Mesh, limit: int = DEFAULT_LIMIT) -> ValidationReport:
    """Run every check on the whole mesh."""
    t0 = time.perf_counter()
    report = ValidationReport(scope="full")
    report.issues += _check_basic(mesh, limit)
    if report.issues:
        return report
    fcross = mesh.face_cross()
    report.issues += _check_degenerate(mesh, None, limit, fcross)
    report.issues += _check_duplicates(mesh, limit)
    report.issues += _check_unreferenced(mesh, limit)
    edge_issues, twin = _check_edges(mesh, limit)
    report.issues += edge_issues
    if twin is not None:
        report.issues += _check_vertex_fans(mesh, twin, limit)
    if not report.issues:
        orient, stats = _check_orientation(mesh, limit)
        report.issues += orient
        report.stats.update(stats)
    if not any(i.check == "degenerate_faces" for i in report.issues):
        report.issues += _check_self_intersections(mesh, None, limit, fcross)
    report.stats["seconds"] = round(time.perf_counter() - t0, 3)
    return report


def validate_local(
    mesh: Mesh, affected_faces: IntArray, topology_changed: bool, limit: int = DEFAULT_LIMIT
) -> ValidationReport:
    """Post-edit gate: global cheap checks plus self-intersection tests near ``affected_faces``.

    Topology checks run on the whole mesh only when the edit changed connectivity.
    """
    t0 = time.perf_counter()
    affected = np.unique(np.asarray(affected_faces, dtype=np.int64))
    report = ValidationReport(scope="local")
    report.issues += _check_basic(mesh, limit)
    if report.issues:
        return report
    report.issues += _check_degenerate(mesh, affected, limit)
    if topology_changed:
        report.issues += _check_duplicates(mesh, limit)
        report.issues += _check_unreferenced(mesh, limit)
        edge_issues, twin = _check_edges(mesh, limit)
        report.issues += edge_issues
        if twin is not None:
            report.issues += _check_vertex_fans(mesh, twin, limit)
    if not report.issues:
        orient, stats = _check_orientation(mesh, limit)
        report.issues += orient
        report.stats.update(stats)
    if not any(i.check == "degenerate_faces" for i in report.issues) and len(affected):
        report.issues += _check_self_intersections(mesh, affected, limit)
    report.stats["checked_faces"] = int(len(affected))
    report.stats["seconds"] = round(time.perf_counter() - t0, 3)
    return report
