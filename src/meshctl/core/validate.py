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
from numpy.typing import NDArray

from . import geometry as geo
from .mesh import FloatArray, IndexArray, IntArray, Mesh, cross, dot, unit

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
    shells: ShellState | None = None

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


def _check_duplicates(
    faces: IndexArray, limit: int, face_ids: IntArray | None = None
) -> list[Issue]:
    """Faces with the same vertex set. ``face_ids`` maps rows of ``faces`` to mesh face IDs."""
    s = np.sort(faces, axis=1)
    order = np.lexsort((s[:, 2], s[:, 1], s[:, 0]))
    k = s[order]
    dup = np.flatnonzero((k[1:] == k[:-1]).all(axis=1))
    if len(dup) == 0:
        return []
    pairs = np.stack([order[dup], order[dup + 1]], axis=1)
    if face_ids is not None:
        pairs = face_ids[pairs]
    return [
        Issue(
            "duplicate_faces",
            f"{len(dup)} duplicate faces",
            len(dup),
            {"face_pairs": _cap(pairs, limit)},
        )
    ]


def _check_edges(
    faces: IndexArray,
    n: int,
    limit: int,
    face_ids: IntArray | None = None,
    vertex_mask: NDArray[np.bool_] | None = None,
) -> tuple[list[Issue], IntArray | None]:
    """Edge manifoldness and winding. Returns the half-edge twin map when everything is OK.

    With ``vertex_mask`` only edges touching a masked vertex are checked (the caller passes every
    face incident to those vertices, so their edges are complete); unchecked half-edges get twin
    ``-1``. ``face_ids`` maps rows of ``faces`` to mesh face IDs for reporting.
    """
    f = faces.astype(np.int64)
    ids = np.arange(len(f)) if face_ids is None else face_ids
    src = f.ravel()
    dst = np.roll(f, -1, axis=1).ravel()
    half = np.arange(len(src))
    if vertex_mask is not None:
        half = half[vertex_mask[src] | vertex_mask[dst]]
    lo = np.minimum(src[half], dst[half])
    hi = np.maximum(src[half], dst[half])
    key = lo * n + hi
    order = np.argsort(key, kind="stable")
    k = key[order]
    he = half[order]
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
                {
                    "edges": edge_list(boundary),
                    "faces": _cap(ids[he[starts[boundary]] // 3], limit),
                },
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
    h1 = he[starts[pair_groups]]
    h2 = he[starts[pair_groups] + 1]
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
                        np.unique(ids[np.concatenate([h1[same_dir], h2[same_dir]]) // 3]), limit
                    ),
                },
            )
        )
    if issues:
        return issues, None
    twin = np.full(len(src), -1, dtype=np.int64)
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


def _check_vertex_fans(
    faces: IndexArray,
    twin: IntArray,
    n: int,
    limit: int,
    vertex_mask: NDArray[np.bool_] | None = None,
) -> list[Issue]:
    """Each vertex's incident faces must form one closed fan (no pinched vertices).

    ``sigma`` maps each outgoing half-edge to the next one around the same vertex; it is a
    permutation whose cycles are the fans. Cycles are labelled by their smallest member via
    pointer doubling, so a vertex is manifold iff exactly one of its half-edges is a label.
    With ``vertex_mask`` only masked vertices are judged (half-edges without a twin are fixed).
    """
    h = np.arange(len(twin), dtype=np.int64)
    nxt = (h // 3) * 3 + (h % 3 + 1) % 3
    sigma = np.where(twin >= 0, nxt[np.maximum(twin, 0)], h)
    origin = faces.ravel()
    judged = np.ones(n, dtype=bool) if vertex_mask is None else vertex_mask
    counted = judged[origin]
    valence = int(np.bincount(origin[counted], minlength=n).max()) if counted.any() else 1
    label, jump = h.copy(), sigma
    steps = 1
    while steps < valence:
        label = np.minimum(label, label[jump])
        jump = jump[jump]
        steps *= 2
    fans = np.bincount(origin[(label == h) & counted], minlength=n)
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


def _check_local_topology(mesh: Mesh, vertices: IndexArray, limit: int) -> list[Issue]:
    """Duplicate-face, edge and fan checks restricted to the stars of ``vertices``."""
    mask = np.zeros(mesh.n_vertices, dtype=bool)
    mask[vertices] = True
    star = np.flatnonzero(mask[mesh.faces].any(axis=1))
    faces = mesh.faces[star].astype(np.int64)
    issues = _check_duplicates(faces, limit, star)
    edge_issues, twin = _check_edges(faces, mesh.n_vertices, limit, star, mask)
    issues += edge_issues
    if twin is not None:
        issues += _check_vertex_fans(faces, twin, mesh.n_vertices, limit, mask)
    return issues


# --------------------------------------------------------------------------- orientation


@dataclass(slots=True)
class ShellState:
    """What the orientation check knows about each shell, cached per revision.

    ``vlabel`` is the shell of every vertex (``-1`` if unreferenced); ``ref`` is the lowest vertex
    ID of each shell, the point whose winding numbers give its nesting ``depth``.
    """

    vlabel: IntArray
    volume: FloatArray
    depth: IntArray
    bmin: FloatArray
    bmax: FloatArray
    ref: IntArray

    @property
    def n(self) -> int:
        """Number of shells."""
        return len(self.volume)


def _signed_volumes(tris: FloatArray) -> FloatArray:
    return dot(tris[:, 0], cross(tris[:, 1], tris[:, 2])) / 6.0


def _shell_geometry(mesh: Mesh) -> ShellState:
    """Labels, volumes, boxes and reference vertices; nesting depth left at zero."""
    n_shells, flabel = mesh.shells()
    vlabel = np.full(mesh.n_vertices, -1, dtype=np.int64)
    vlabel[mesh.faces.ravel()] = np.repeat(flabel, 3)
    volume = np.bincount(flabel, weights=mesh.signed_volumes(), minlength=n_shells)
    used = np.flatnonzero(vlabel >= 0)
    lab = vlabel[used]
    pts = mesh.vertices[used]
    bmin = np.full((n_shells, 3), np.inf)
    bmax = np.full((n_shells, 3), -np.inf)
    for d in range(3):
        np.minimum.at(bmin[:, d], lab, pts[:, d])
        np.maximum.at(bmax[:, d], lab, pts[:, d])
    ref = np.full(n_shells, mesh.n_vertices, dtype=np.int64)
    np.minimum.at(ref, lab, used)
    return ShellState(vlabel, volume, np.zeros(n_shells, dtype=np.int64), bmin, bmax, ref)


def _nesting_depth(mesh: Mesh, st: ShellState, shells: IntArray) -> None:
    """Set ``st.depth`` of ``shells``: how many other shells enclose each one's reference point."""
    flabel: IntArray | None = None
    for i in shells:
        inside = np.flatnonzero(np.all((st.bmin <= st.bmin[i]) & (st.bmax >= st.bmax[i]), axis=1))
        inside = inside[inside != i]
        depth = 0
        if len(inside):
            if flabel is None:
                flabel = st.vlabel[mesh.faces[:, 0]]
            point = mesh.vertices[st.ref[i]]
            for j in inside:
                w = geo.winding_number(point, mesh.triangles(np.flatnonzero(flabel == j)))
                if abs(w) > 0.5:
                    depth += 1
        st.depth[i] = depth


def shell_state(mesh: Mesh) -> ShellState:
    """Complete shell state of ``mesh``."""
    st = _shell_geometry(mesh)
    if st.n > 1:
        _nesting_depth(mesh, st, np.arange(st.n))
    return st


def update_shell_state(
    prior: ShellState,
    parent: Mesh,
    mesh: Mesh,
    *,
    topology_changed: bool,
    affected_faces: IntArray,
    touched: IntArray,
    old_to_new: IntArray | None,
) -> ShellState:
    """Shell state of ``mesh`` derived from its parent's without global winding numbers.

    Nesting depth is a winding number of a point on the shell, which only changes for points
    inside the region swept by the edit; that region lies in the box around the old and new
    positions of every touched vertex, so only shells with a reference point in that box (or a
    shell that was split, merged or created) are recomputed.
    """
    n_new = mesh.n_vertices
    new_to_old = np.full(n_new, -1, dtype=np.int64)
    if old_to_new is None:
        k = min(n_new, parent.n_vertices)
        new_to_old[:k] = np.arange(k)
        removed = np.zeros(0, dtype=np.int64)
    else:
        kept = np.flatnonzero(old_to_new >= 0)
        new_to_old[old_to_new[kept]] = kept
        removed = np.flatnonzero(old_to_new < 0)
    touched = np.unique(np.concatenate([touched, mesh.faces[affected_faces].ravel()])).astype(
        np.int64
    )
    old_touched = new_to_old[touched]
    swept = np.concatenate(
        [
            mesh.vertices[touched],
            parent.vertices[old_touched[old_touched >= 0]],
            parent.vertices[removed],
        ]
    )
    eps = length_eps(mesh)
    lo, hi = swept.min(axis=0) - eps, swept.max(axis=0) + eps

    def in_box(p: FloatArray) -> NDArray[np.bool_]:
        return np.all((p >= lo) & (p <= hi), axis=-1)

    touched_mask = np.zeros(n_new, dtype=bool)
    touched_mask[touched] = True
    if not topology_changed:
        st = ShellState(
            prior.vlabel,
            prior.volume.copy(),
            prior.depth.copy(),
            prior.bmin.copy(),
            prior.bmax.copy(),
            prior.ref,
        )
        lab = st.vlabel[mesh.faces[affected_faces, 0]]
        dv = _signed_volumes(mesh.triangles(affected_faces)) - _signed_volumes(
            parent.triangles(affected_faces)
        )
        st.volume += np.bincount(lab, weights=dv, minlength=st.n)
        for sh in np.unique(st.vlabel[touched]):
            pts = mesh.vertices[st.vlabel == sh]
            st.bmin[sh], st.bmax[sh] = pts.min(axis=0), pts.max(axis=0)
        redo = np.flatnonzero(touched_mask[st.ref] | in_box(mesh.vertices[st.ref]))
    else:
        st = _shell_geometry(mesh)
        has_old = new_to_old >= 0
        pairs = np.unique(
            np.stack([st.vlabel[has_old], prior.vlabel[new_to_old[has_old]]], axis=1), axis=0
        )
        pairs = pairs[pairs[:, 0] >= 0]
        olds_per_new = np.bincount(pairs[:, 0], minlength=st.n)
        news_per_old = np.bincount(pairs[:, 1], minlength=prior.n)
        source = np.full(st.n, -1, dtype=np.int64)
        source[pairs[:, 0]] = pairs[:, 1]
        # An inherited depth needs one unchanged point of the shell outside the swept box.
        stable = has_old & ~touched_mask & ~in_box(mesh.vertices) & (st.vlabel >= 0)
        anchored = np.zeros(st.n, dtype=bool)
        anchored[st.vlabel[stable]] = True
        ok = (olds_per_new == 1) & anchored & (source >= 0)
        ok[ok] &= news_per_old[source[ok]] == 1
        st.depth[ok] = prior.depth[source[ok]]
        redo = np.flatnonzero(~ok)
    if st.n > 1 and len(redo):
        _nesting_depth(mesh, st, redo)
    return st


def _orientation_issues(mesh: Mesh, st: ShellState, limit: int) -> list[Issue]:
    expected = np.where(st.depth % 2 == 0, 1.0, -1.0)
    bad = np.flatnonzero(np.sign(st.volume) != expected)
    if len(bad) == 0:
        return []
    detail = [
        {"shell": int(s), "volume": float(st.volume[s]), "nesting_depth": int(st.depth[s])}
        for s in bad[:limit]
    ]
    faces = [int(np.flatnonzero((mesh.faces == st.ref[s]).any(axis=1))[0]) for s in bad[:limit]]
    return [
        Issue(
            "orientation",
            f"{len(bad)} shells oriented inward (outer shells need positive volume, "
            "cavities negative)",
            len(bad),
            {"shells": detail, "faces": faces},
        )
    ]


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
    report.issues += _check_duplicates(mesh.faces, limit)
    report.issues += _check_unreferenced(mesh, limit)
    edge_issues, twin = _check_edges(mesh.faces, mesh.n_vertices, limit)
    report.issues += edge_issues
    if twin is not None:
        report.issues += _check_vertex_fans(mesh.faces, twin, mesh.n_vertices, limit)
    if not report.issues:
        report.shells = shell_state(mesh)
        report.stats["shells"] = report.shells.n
        report.issues += _orientation_issues(mesh, report.shells, limit)
    if not any(i.check == "degenerate_faces" for i in report.issues):
        report.issues += _check_self_intersections(mesh, None, limit, fcross)
    report.stats["seconds"] = round(time.perf_counter() - t0, 3)
    return report


def bad_faces(mesh: Mesh, face_ids: IntArray, limit: int = 100_000) -> IntArray:
    """Faces among (or paired with) ``face_ids`` that are degenerate or self-intersecting:
    what an operator must rework before its result can pass the gate."""
    report = ValidationReport(scope="local")
    report.issues += _check_degenerate(mesh, face_ids, limit)
    report.issues += _check_self_intersections(mesh, face_ids, limit)
    return np.array(sorted(report.faces()), dtype=np.int64)


def validate_local(
    mesh: Mesh,
    affected_faces: IntArray,
    topology_changed: bool,
    *,
    parent: Mesh,
    prior: ShellState,
    touched: IntArray,
    old_to_new: IntArray | None = None,
    limit: int = DEFAULT_LIMIT,
) -> ValidationReport:
    """Post-edit gate: the full verdict, computed only around what the edit changed.

    ``parent`` is the mesh before the edit and ``prior`` its shell state; ``touched`` holds every
    (new) vertex ID whose position or incident faces changed and ``old_to_new`` the renumbering,
    if any. Topology checks cover the stars of the touched vertices, orientation is updated from
    ``prior`` and self-intersections are tested against the affected faces only.
    """
    t0 = time.perf_counter()
    affected = np.unique(np.asarray(affected_faces, dtype=np.int64))
    touched = np.unique(np.asarray(touched, dtype=np.int64))
    report = ValidationReport(scope="local")
    report.issues += _check_basic(mesh, limit)
    if report.issues:
        return report
    report.issues += _check_degenerate(mesh, affected, limit)
    if topology_changed:
        report.issues += _check_unreferenced(mesh, limit)
        star = np.union1d(touched, mesh.faces[affected].ravel())
        report.issues += _check_local_topology(mesh, star, limit)
    if not report.issues:
        report.shells = update_shell_state(
            prior,
            parent,
            mesh,
            topology_changed=topology_changed,
            affected_faces=affected,
            touched=touched,
            old_to_new=old_to_new,
        )
        report.stats["shells"] = report.shells.n
        report.issues += _orientation_issues(mesh, report.shells, limit)
    if not any(i.check == "degenerate_faces" for i in report.issues) and len(affected):
        report.issues += _check_self_intersections(mesh, affected, limit)
    report.stats["checked_faces"] = int(len(affected))
    report.stats["seconds"] = round(time.perf_counter() - t0, 3)
    return report
