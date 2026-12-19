"""The entire editing surface: batched vertex moves, three manifold-preserving edge ops and one
topology op (``cap-band``) that removes a handle.

Every batch is applied to a copy of the head mesh, run through the validity gate and committed
as one new revision only if the result is valid. New coordinates are rounded to float32
(what binary STL stores) before validation, so the exported file is exactly what was validated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from . import selection as sel_mod
from .errors import EditRejectedError, UsageError
from .lock import check_lock
from .mesh import FloatArray, IntArray, Mesh, cross, dot, to_float32_grid, unit
from .validate import (
    DEGENERATE_REL,
    ShellState,
    ValidationReport,
    validate_full,
    validate_local,
)
from .workspace import Workspace

Vec3 = tuple[float, float, float]


class _Item(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MoveItem(_Item):
    """``{"id", "dx", "dy", "dz"}`` (relative) or ``{"id", "x", "y", "z"}`` (absolute).

    Missing relative components are 0; missing absolute components keep their current value.
    """

    id: int
    dx: float | None = None
    dy: float | None = None
    dz: float | None = None
    x: float | None = None
    y: float | None = None
    z: float | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> MoveItem:
        rel = any(v is not None for v in (self.dx, self.dy, self.dz))
        absolute = any(v is not None for v in (self.x, self.y, self.z))
        if rel and absolute:
            raise ValueError("mixes relative (dx/dy/dz) and absolute (x/y/z) keys")
        if not (rel or absolute):
            raise ValueError("needs dx/dy/dz or x/y/z")
        return self


class _EdgeItem(_Item):
    v1: int
    v2: int

    @model_validator(mode="after")
    def _distinct(self) -> _EdgeItem:
        if self.v1 == self.v2:
            raise ValueError("v1 and v2 must differ")
        return self


class SplitItem(_EdgeItem):
    """``{"v1", "v2", "t"}`` with ``0 < t < 1`` (default 0.5) or an explicit ``"pos"``."""

    t: float | None = None
    pos: Vec3 | None = None

    @field_validator("t")
    @classmethod
    def _t_range(cls, t: float | None) -> float | None:
        if t is not None and not 0.0 < t < 1.0:
            raise ValueError("t must be in (0, 1)")
        return t

    @model_validator(mode="after")
    def _t_or_pos(self) -> SplitItem:
        if self.t is not None and self.pos is not None:
            raise ValueError("give either t or pos, not both")
        return self


class CollapseItem(_EdgeItem):
    """``{"v1", "v2", "keep": "v1" | "v2" | "midpoint"}`` or an explicit ``"pos"``.

    ``keep: "v2"`` keeps vertex v2 (at its position) and removes v1; every other form keeps v1
    (moved to the chosen position) and removes v2.
    """

    keep: Literal["v1", "v2", "midpoint"] | None = None
    pos: Vec3 | None = None

    @model_validator(mode="after")
    def _keep_or_pos(self) -> CollapseItem:
        if self.keep is not None and self.pos is not None:
            raise ValueError("give either keep or pos, not both")
        return self


class FlipItem(_EdgeItem):
    """``{"v1", "v2"}``: replace diagonal (v1, v2) by the one joining the opposite vertices."""


class CapBandItem(_Item):
    """``{"vertices": [ids]}``: the faces whose three corners are all listed form the band.

    The band must be a ring (connected, Euler characteristic 0, two vertex-disjoint simple
    boundary loops). It is deleted with its interior vertices and each loop is closed by an
    ear-clipped triangulation in the loop's best-fit plane (no new vertices).
    """

    vertices: list[int]

    @field_validator("vertices")
    @classmethod
    def _enough(cls, v: list[int]) -> list[int]:
        if len(set(v)) < 6:
            raise ValueError("a band needs at least 6 distinct vertices")
        return v


class DeleteShellItem(_Item):
    """``{"vertex": id}``: delete the whole shell (connected component) containing the vertex."""

    vertex: int


ITEM_MODELS: dict[str, type[_Item]] = {
    "move": MoveItem,
    "split-edge": SplitItem,
    "collapse-edge": CollapseItem,
    "flip-edge": FlipItem,
    "cap-band": CapBandItem,
    "delete-shell": DeleteShellItem,
}


def parse_items(kind: str, raw: Any) -> list[Any]:
    """Validate a patch: a JSON list of items or an object with an ``items`` list."""
    if isinstance(raw, dict) and set(raw) == {"items"}:
        raw = raw["items"]
    if not isinstance(raw, list) or not raw:
        raise UsageError(f'{kind} expects a non-empty JSON list of items (or {{"items": [...]}})')
    model = ITEM_MODELS[kind]
    items = []
    for i, entry in enumerate(raw):
        try:
            items.append(model.model_validate(entry))
        except ValidationError as exc:
            msgs = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'item'}: {e['msg']}" for e in exc.errors()
            )
            raise UsageError(f"item {i}: {msgs}", {"item": i}) from exc
    return items


class _ItemError(Exception):
    """Precondition failure of one batch item (``details`` carries a ``reason`` code)."""

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = details


@dataclass
class EditOutcome:
    """A candidate mesh plus everything needed to validate and describe it."""

    mesh: Mesh
    affected_faces: IntArray
    topology_changed: bool
    ids_remapped: bool
    info: dict[str, Any]
    item_vertices: list[set[int]] = field(default_factory=list)
    # New IDs of every vertex whose position or incident faces changed.
    touched: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # Old -> new vertex IDs (-1 = removed) when the edit renumbered vertices.
    old_to_new: IntArray | None = None


# --------------------------------------------------------------------------- move


def apply_move(mesh: Mesh, items: list[MoveItem]) -> EditOutcome:
    """Set new coordinates for a batch of vertices (topology untouched)."""
    ids = np.array([it.id for it in items], dtype=np.int64)
    bad = ids[(ids < 0) | (ids >= mesh.n_vertices)]
    if len(bad):
        i = int(np.flatnonzero(ids == bad[0])[0])
        raise EditRejectedError(
            f"item {i}: vertex {int(bad[0])} does not exist",
            {"item": i, "reason": "unknown_vertex"},
        )
    uniq, counts = np.unique(ids, return_counts=True)
    if (counts > 1).any():
        dup = int(uniq[counts > 1][0])
        raise EditRejectedError(
            f"vertex {dup} appears more than once in the batch",
            {"reason": "duplicate_vertex", "vertex": dup},
        )
    old = mesh.vertices[ids]
    new = old.copy()
    for k, it in enumerate(items):
        if it.x is not None or it.y is not None or it.z is not None:
            for d, val in enumerate((it.x, it.y, it.z)):
                if val is not None:
                    new[k, d] = val
        else:
            new[k] += [it.dx or 0.0, it.dy or 0.0, it.dz or 0.0]
    new = to_float32_grid(new)
    out = mesh.copy()
    out.vertices[ids] = new
    disp = np.sqrt(((new - old) ** 2).sum(axis=1))
    return EditOutcome(
        mesh=out,
        affected_faces=mesh.faces_touching(ids),
        topology_changed=False,
        ids_remapped=False,
        info={
            "moved": len(ids),
            "max_displacement": float(disp.max()),
            "mean_displacement": float(disp.mean()),
        },
        item_vertices=[{int(i)} for i in ids],
        touched=ids,
    )


# --------------------------------------------------------------------------- topology editor


class TopoEditor:
    """Incremental face/vertex editing with lazily materialized vertex-face incidence."""

    def __init__(self, mesh: Mesh, extra_vertices: int, extra_faces: int) -> None:
        n, m = mesh.n_vertices, mesh.n_faces
        self.n0 = n
        self.V = np.empty((n + extra_vertices, 3))
        self.V[:n] = mesh.vertices
        self.F = np.empty((m + extra_faces, 3), dtype=np.int64)
        self.F[:m] = mesh.faces
        self.nv, self.nf = n, m
        self.vert_alive = np.ones(n + extra_vertices, dtype=bool)
        self.face_alive = np.ones(m + extra_faces, dtype=bool)
        self.ptr, self.idx = mesh.vertex_face_csr()
        self.inc: dict[int, set[int]] = {}
        self.changed: set[int] = set()
        self.touched: set[int] = set()
        self.removed_by: dict[int, int] = {}

    def vf(self, v: int) -> set[int]:
        """Alive faces incident to vertex ``v``."""
        if v not in self.inc:
            base = self.idx[self.ptr[v] : self.ptr[v + 1]].tolist() if v < self.n0 else []
            self.inc[v] = set(base)
        return self.inc[v]

    def check_vertex(self, v: int) -> None:
        """Raise unless ``v`` is an existing, not yet removed vertex."""
        if not 0 <= v < self.nv:
            raise _ItemError(f"vertex {v} does not exist", reason="unknown_vertex", vertex=v)
        if not self.vert_alive[v]:
            raise _ItemError(
                f"vertex {v} was removed by item {self.removed_by[v]} of this batch",
                reason="removed_vertex",
                vertex=v,
            )

    def neighbors(self, v: int) -> set[int]:
        """One-ring vertex neighbours."""
        out: set[int] = set()
        for f in self.vf(v):
            out.update(int(x) for x in self.F[f])
        out.discard(v)
        return out

    def edge_faces(self, a: int, b: int) -> tuple[int, int, int, int]:
        """``(f_ab, c, f_ba, d)``: the face holding directed edge a->b with opposite vertex c and
        the face holding b->a with opposite vertex d."""
        self.check_vertex(a)
        self.check_vertex(b)
        common = self.vf(a) & self.vf(b)
        fab = fba = None
        for f in common:
            t = [int(x) for x in self.F[f]]
            for k in range(3):
                if t[k] == a and t[(k + 1) % 3] == b:
                    fab = (f, t[(k + 2) % 3])
                if t[k] == b and t[(k + 1) % 3] == a:
                    fba = (f, t[(k + 2) % 3])
        if not common:
            raise _ItemError(f"({a}, {b}) is not an edge", reason="not_an_edge", edge=[a, b])
        if len(common) != 2 or fab is None or fba is None:
            raise _ItemError(
                f"edge ({a}, {b}) is not shared by exactly two opposite faces",
                reason="nonmanifold_edge",
                edge=[a, b],
            )
        return fab[0], fab[1], fba[0], fba[1]

    def face_with(self, a: int, b: int, c: int) -> bool:
        """Whether a face with vertex set {a, b, c} exists."""
        return bool(self.vf(a) & self.vf(b) & self.vf(c))

    def set_face(self, f: int, tri: tuple[int, int, int]) -> None:
        """Replace face ``f``."""
        for v in self.F[f]:
            self.vf(int(v)).discard(f)
            self.touched.add(int(v))
        self.F[f] = tri
        for v in tri:
            self.vf(v).add(f)
            self.touched.add(v)
        self.changed.add(f)

    def add_face(self, tri: tuple[int, int, int]) -> int:
        """Append a face and return its (pre-compaction) ID."""
        f = self.nf
        self.nf += 1
        self.F[f] = tri
        for v in tri:
            self.vf(v).add(f)
            self.touched.add(v)
        self.changed.add(f)
        return f

    def kill_face(self, f: int) -> None:
        """Delete face ``f``."""
        for v in self.F[f]:
            self.vf(int(v)).discard(f)
            self.touched.add(int(v))
        self.face_alive[f] = False
        self.changed.discard(f)

    def add_vertex(self, p: FloatArray) -> int:
        """Append a vertex and return its ID."""
        v = self.nv
        self.nv += 1
        self.V[v] = p
        self.vf(v)
        return v

    def move_vertex(self, v: int, p: FloatArray) -> None:
        """Reposition ``v``; all its faces need re-validation."""
        self.V[v] = p
        self.changed.update(self.vf(v))
        self.touched.add(v)

    def finish(self) -> tuple[Mesh, IntArray, IntArray | None, IntArray]:
        """Compact into a mesh.

        Returns ``(mesh, changed_face_ids, old_to_new or None, touched_vertex_ids)``; the map
        covers the pre-edit vertices only (vertices added by the edit keep their order after them).
        """
        alive_f = self.face_alive[: self.nf]
        face_new = np.cumsum(alive_f) - 1
        faces = self.F[: self.nf][alive_f]
        changed = np.array(sorted(f for f in self.changed if alive_f[f]), dtype=np.int64)
        changed = face_new[changed] if len(changed) else changed
        touched = np.array(sorted(self.touched), dtype=np.int64)
        alive_v = self.vert_alive[: self.nv]
        if alive_v.all():
            return Mesh(self.V[: self.nv], faces), changed, None, touched
        new_id = np.full(self.nv, -1, dtype=np.int64)
        keep = np.flatnonzero(alive_v)
        new_id[keep] = np.arange(len(keep))
        touched = new_id[touched]
        return Mesh(self.V[keep], new_id[faces]), changed, new_id[: self.n0], touched[touched >= 0]


def _is_degenerate(p: FloatArray) -> bool:
    e = np.array([p[1] - p[0], p[2] - p[1], p[0] - p[2]])
    longest2 = float(dot(e, e).max())
    c = cross(p[1] - p[0], p[2] - p[0])
    return longest2 == 0 or float(np.sqrt(dot(c, c))) <= DEGENERATE_REL * longest2


def _run_items(ed: TopoEditor, items: list[Any], fn: Any) -> list[Any]:
    results = []
    for i, it in enumerate(items):
        try:
            results.append(fn(ed, i, it))
        except _ItemError as exc:
            raise EditRejectedError(f"item {i}: {exc.message}", {"item": i, **exc.details}) from exc
    return results


# --------------------------------------------------------------------------- split


def _split(ed: TopoEditor, _i: int, it: SplitItem) -> dict[str, Any]:
    f_ab, a, f_ba, b = ed.edge_faces(it.v1, it.v2)
    if it.pos is not None:
        p = np.array(it.pos, dtype=np.float64)
    else:
        t = 0.5 if it.t is None else it.t
        p = ed.V[it.v1] + t * (ed.V[it.v2] - ed.V[it.v1])
    n = ed.add_vertex(to_float32_grid(p[None])[0])
    v1, v2 = it.v1, it.v2
    ed.set_face(f_ab, (v1, n, a))
    ed.add_face((n, v2, a))
    ed.set_face(f_ba, (v2, n, b))
    ed.add_face((n, v1, b))
    return {"v1": v1, "v2": v2, "new_id": n, "touched": {v1, v2, a, b, n}}


def apply_split(mesh: Mesh, items: list[SplitItem]) -> EditOutcome:
    """Split each edge and its two faces into four (IDs preserved, new IDs appended)."""
    ed = TopoEditor(mesh, extra_vertices=len(items), extra_faces=2 * len(items))
    res = _run_items(ed, items, _split)
    out, changed, _, touched = ed.finish()
    return EditOutcome(
        mesh=out,
        affected_faces=changed,
        topology_changed=True,
        ids_remapped=False,
        info={"new_vertex_ids": [r["new_id"] for r in res]},
        item_vertices=[r["touched"] for r in res],
        touched=touched,
    )


# --------------------------------------------------------------------------- collapse


def _collapse(ed: TopoEditor, i: int, it: CollapseItem) -> dict[str, Any]:
    v1, v2 = it.v1, it.v2
    f_ab, a, f_ba, b = ed.edge_faces(v1, v2)
    common = ed.neighbors(v1) & ed.neighbors(v2)
    if common != {a, b}:
        raise _ItemError(
            f"link condition violated: v1 and v2 share neighbours {sorted(common)}, "
            f"expected only the opposite vertices {sorted({a, b})}",
            reason="link_condition",
            common_neighbors=sorted(common),
            opposite=[a, b],
        )
    if ed.face_with(v1, a, b) and ed.face_with(v2, a, b):
        raise _ItemError(
            f"link condition violated: faces ({v1},{a},{b}) and ({v2},{a},{b}) both exist "
            "(collapsing would fold the shell onto itself, e.g. a tetrahedron)",
            reason="link_condition",
            opposite=[a, b],
        )
    if it.keep == "v2":
        survivor, removed = v2, v1
        p = ed.V[v2].copy()
    else:
        survivor, removed = v1, v2
        if it.pos is not None:
            p = np.array(it.pos, dtype=np.float64)
        elif it.keep == "v1":
            p = ed.V[v1].copy()
        else:
            p = 0.5 * (ed.V[v1] + ed.V[v2])
    ed.kill_face(f_ab)
    ed.kill_face(f_ba)
    for f in list(ed.vf(removed)):
        tri = tuple(survivor if int(x) == removed else int(x) for x in ed.F[f])
        ed.set_face(f, tri)  # type: ignore[arg-type]
    ed.vert_alive[removed] = False
    ed.removed_by[removed] = i
    ed.move_vertex(survivor, to_float32_grid(p[None])[0])
    return {
        "v1": v1,
        "v2": v2,
        "survivor": survivor,
        "removed": removed,
        "touched": {survivor, a, b},
    }


def _remap_runs(old_to_new: IntArray) -> list[dict[str, int]]:
    """Compress an old->new ID map into runs of constant shift (only non-zero shifts)."""
    keep = np.flatnonzero(old_to_new >= 0)
    shift = old_to_new[keep] - keep
    runs = []
    starts = np.flatnonzero(np.r_[True, (np.diff(shift) != 0) | (np.diff(keep) != 1)])
    ends = np.r_[starts[1:], len(keep)]
    for s, e in zip(starts, ends, strict=True):
        if shift[s] != 0:
            runs.append(
                {"old_from": int(keep[s]), "old_to": int(keep[e - 1]), "shift": int(shift[s])}
            )
    return runs


def apply_collapse(mesh: Mesh, items: list[CollapseItem]) -> EditOutcome:
    """Collapse edges (IDs in the batch refer to the pre-batch numbering), then compact."""
    ed = TopoEditor(mesh, extra_vertices=0, extra_faces=0)
    res = _run_items(ed, items, _collapse)
    out, changed, old_to_new, touched = ed.finish()
    assert old_to_new is not None
    removed = sorted(r["removed"] for r in res)
    info = {
        "collapsed": [
            {
                "v1": r["v1"],
                "v2": r["v2"],
                "removed": r["removed"],
                "survivor_old": r["survivor"],
                "survivor_new": int(old_to_new[r["survivor"]]),
            }
            for r in res
        ],
        "removed_ids": removed,
        "remap": _remap_runs(old_to_new),
        "remap_rule": "new_id = old_id + shift for old IDs in [old_from, old_to]; "
        "IDs not listed are unchanged; removed IDs no longer exist",
    }
    item_vertices = [{int(old_to_new[v]) for v in r["touched"] if old_to_new[v] >= 0} for r in res]
    return EditOutcome(
        mesh=out,
        affected_faces=changed,
        topology_changed=True,
        ids_remapped=True,
        info=info,
        item_vertices=item_vertices,
        touched=touched,
        old_to_new=old_to_new,
    )


# --------------------------------------------------------------------------- flip


def _flip(ed: TopoEditor, _i: int, it: FlipItem) -> dict[str, Any]:
    v1, v2 = it.v1, it.v2
    f_ab, a, f_ba, b = ed.edge_faces(v1, v2)
    if a == b or b in ed.neighbors(a):
        raise _ItemError(
            f"edge ({a}, {b}) already exists; flipping would make it non-manifold",
            reason="edge_exists",
            new_edge=[a, b],
        )
    old_n = unit(cross(ed.V[v2] - ed.V[v1], ed.V[a] - ed.V[v1])) + unit(
        cross(ed.V[v1] - ed.V[v2], ed.V[b] - ed.V[v2])
    )
    for tri in ((a, v1, b), (b, v2, a)):
        p = ed.V[list(tri)]
        if _is_degenerate(p):
            raise _ItemError(
                f"new face {list(tri)} would be degenerate", reason="degenerate", face=list(tri)
            )
        if float(dot(cross(p[1] - p[0], p[2] - p[0]), old_n)) <= 0:
            raise _ItemError(
                f"new face {list(tri)} would be inverted (quad is not convex "
                "from the surface side)",
                reason="inverted",
                face=list(tri),
            )
    ed.set_face(f_ab, (a, v1, b))
    ed.set_face(f_ba, (b, v2, a))
    return {"old": [v1, v2], "new": [a, b], "touched": {v1, v2, a, b}}


def apply_flip(mesh: Mesh, items: list[FlipItem]) -> EditOutcome:
    """Flip shared edges (vertex IDs unchanged)."""
    ed = TopoEditor(mesh, extra_vertices=0, extra_faces=0)
    res = _run_items(ed, items, _flip)
    out, changed, _, touched = ed.finish()
    return EditOutcome(
        mesh=out,
        affected_faces=changed,
        topology_changed=True,
        ids_remapped=False,
        info={"flipped": [{"old": r["old"], "new": r["new"]} for r in res]},
        item_vertices=[r["touched"] for r in res],
        touched=touched,
    )


# --------------------------------------------------------------------------- cap-band


def _band_loops(ed: TopoEditor, band: list[int]) -> list[list[tuple[int, int]]]:
    """Boundary loops of a face set as ordered directed edges (as they run in band faces)."""
    half = set()
    for f in band:
        t = [int(x) for x in ed.F[f]]
        half.update((t[k], t[(k + 1) % 3]) for k in range(3))
    boundary = [(a, b) for a, b in half if (b, a) not in half]
    out_of: dict[int, list[tuple[int, int]]] = {}
    for e in boundary:
        out_of.setdefault(e[0], []).append(e)
    if any(len(v) > 1 for v in out_of.values()):
        raise _ItemError(
            "band boundary touches itself at a vertex (pinched), so it is not a ring",
            reason="not_an_annulus",
        )
    loops, seen = [], set()
    for start in boundary:
        if start in seen:
            continue
        loop, e = [], start
        while e not in seen:
            seen.add(e)
            loop.append(e)
            e = out_of[e[1]][0]
        loops.append(loop)
    return loops


def _segments_cross(p: FloatArray) -> bool:
    """Whether any two non-adjacent edges of closed 2D polygon ``p`` intersect."""
    n = len(p)
    a, b = p, np.roll(p, -1, axis=0)
    d = b - a
    for k in range(n):
        j = np.arange(k + 2, n if k else n - 1)
        if not len(j):
            continue
        c1 = d[k, 0] * (a[j, 1] - a[k, 1]) - d[k, 1] * (a[j, 0] - a[k, 0])
        c2 = d[k, 0] * (b[j, 1] - a[k, 1]) - d[k, 1] * (b[j, 0] - a[k, 0])
        c3 = d[j, 0] * (a[k, 1] - a[j, 1]) - d[j, 1] * (a[k, 0] - a[j, 0])
        c4 = d[j, 0] * (b[k, 1] - a[j, 1]) - d[j, 1] * (b[k, 0] - a[j, 0])
        if np.any((c1 * c2 <= 0) & (c3 * c4 <= 0)):
            return True
    return False


def _ear_clip(ed: TopoEditor, loop: list[int]) -> list[tuple[int, int, int]]:
    """Triangulate a closed vertex loop in its best-fit plane, keeping the loop's direction.

    Ears are clipped best-first (largest smallest angle) to avoid slivers.
    """
    pts = ed.V[loop]
    centred = pts - pts.mean(axis=0)
    axes = np.linalg.svd(centred, full_matrices=False)[2]
    p2 = centred @ axes[:2].T
    area2 = float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]))
    if area2 == 0 or _segments_cross(p2):
        raise _ItemError(
            "a boundary loop overlaps itself in its best-fit plane, so it cannot be capped flat; "
            "choose a band that cuts the tunnel or pillar more squarely",
            reason="cap_not_simple",
            loop_length=len(loop),
        )
    sign = 1.0 if area2 > 0 else -1.0
    idx = list(range(len(loop)))
    tris: list[tuple[int, int, int]] = []

    def corner(i: int) -> tuple[FloatArray, FloatArray, FloatArray]:
        k = idx.index(i)
        return p2[idx[k - 1]], p2[i], p2[idx[(k + 1) % len(idx)]]

    def is_ear(i: int) -> bool:
        a, b, c = corner(i)
        if sign * ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) <= 0:
            return False
        k = idx.index(i)
        others = [j for j in idx if j not in (idx[k - 1], i, idx[(k + 1) % len(idx)])]
        if not others:
            return True
        q = p2[others]
        d1 = (b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0])
        d2 = (c[0] - b[0]) * (q[:, 1] - b[1]) - (c[1] - b[1]) * (q[:, 0] - b[0])
        d3 = (a[0] - c[0]) * (q[:, 1] - c[1]) - (a[1] - c[1]) * (q[:, 0] - c[0])
        inside = (sign * d1 >= 0) & (sign * d2 >= 0) & (sign * d3 >= 0)
        return not inside.any()

    def quality(i: int) -> float:
        a, b, c = corner(i)
        angles = []
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            e1, e2 = v - u, w - u
            cosang = float(e1 @ e2) / (float(np.hypot(*e1) * np.hypot(*e2)) or 1.0)
            angles.append(np.arccos(np.clip(cosang, -1.0, 1.0)))
        return min(angles)

    while len(idx) > 3:
        ears = [i for i in idx if is_ear(i)]
        if not ears:
            raise _ItemError(
                "could not triangulate a boundary loop",
                reason="cap_not_simple",
                loop_length=len(loop),
            )
        best = max(ears, key=quality)
        k = idx.index(best)
        tris.append((loop[idx[k - 1]], loop[best], loop[idx[(k + 1) % len(idx)]]))
        idx.pop(k)
    tris.append((loop[idx[0]], loop[idx[1]], loop[idx[2]]))
    return tris


def _cap_band(ed: TopoEditor, i: int, it: CapBandItem) -> dict[str, Any]:
    vset = set(it.vertices)
    for v in sorted(vset):
        ed.check_vertex(v)
    band = sorted({f for v in vset for f in ed.vf(v) if all(int(x) in vset for x in ed.F[f])})
    if not band:
        raise _ItemError("no face has all three corners in the list", reason="not_an_annulus")
    # connectivity over shared edges
    by_edge: dict[tuple[int, int], list[int]] = {}
    for f in band:
        t = [int(x) for x in ed.F[f]]
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            by_edge.setdefault((min(a, b), max(a, b)), []).append(f)
    adj: dict[int, list[int]] = {f: [] for f in band}
    for fs in by_edge.values():
        if len(fs) == 2:
            adj[fs[0]].append(fs[1])
            adj[fs[1]].append(fs[0])
    stack, reached = [band[0]], {band[0]}
    while stack:
        for g in adj[stack.pop()]:
            if g not in reached:
                reached.add(g)
                stack.append(g)
    band_v = {int(x) for f in band for x in ed.F[f]}
    chi = len(band_v) - len(by_edge) + len(band)
    loops = _band_loops(ed, band)
    if len(reached) != len(band) or chi != 0 or len(loops) != 2:
        raise _ItemError(
            f"band of {len(band)} faces is not a ring: {len(loops)} boundary loop(s), Euler "
            f"characteristic {chi}, {'connected' if len(reached) == len(band) else 'disconnected'}"
            " (need 2 loops, 0, connected)",
            reason="not_an_annulus",
            faces=len(band),
            loops=len(loops),
            euler=chi,
        )
    loop_v = [{a for a, _ in lp} for lp in loops]
    if loop_v[0] & loop_v[1]:
        raise _ItemError(
            "the two boundary loops share a vertex; widen the band",
            reason="band_too_thin",
            shared=sorted(loop_v[0] & loop_v[1]),
        )
    caps = [_ear_clip(ed, [a for a, _ in lp]) for lp in loops]
    for tri in (t for cap in caps for t in cap):
        if _is_degenerate(ed.V[list(tri)]):
            raise _ItemError(
                f"cap face {list(tri)} would be degenerate", reason="degenerate", face=list(tri)
            )
    for f in band:
        ed.kill_face(f)
    interior = sorted(band_v - loop_v[0] - loop_v[1])
    for v in interior:
        ed.vert_alive[v] = False
        ed.removed_by[v] = i
    for tri in (t for cap in caps for t in cap):
        ed.add_face(tri)
    return {
        "faces": len(band),
        "loops": [len(lp) for lp in loops],
        "cap_faces": sum(len(c) for c in caps),
        "removed": interior,
        "touched": loop_v[0] | loop_v[1],
    }


def apply_cap_band(mesh: Mesh, items: list[CapBandItem]) -> EditOutcome:
    """Cut each ring-shaped band out and cap both openings (IDs refer to pre-batch numbering)."""
    capacity = sum(len(set(it.vertices)) for it in items)
    ed = TopoEditor(mesh, extra_vertices=0, extra_faces=2 * capacity)
    res = _run_items(ed, items, _cap_band)
    out, changed, remap, touched = ed.finish()
    old_to_new = np.arange(out.n_vertices, dtype=np.int64) if remap is None else remap
    info: dict[str, Any] = {
        "capped": [
            {"band_faces": r["faces"], "loop_lengths": r["loops"], "cap_faces": r["cap_faces"]}
            for r in res
        ],
        "removed_ids": sorted(v for r in res for v in r["removed"]),
        "remap": _remap_runs(old_to_new),
        "remap_rule": "new_id = old_id + shift for old IDs in [old_from, old_to]; "
        "IDs not listed are unchanged; removed IDs no longer exist",
        "note": "each band raises the Euler characteristic by 2: one handle fewer, or one more "
        "shell if the band separated the surface",
    }
    return EditOutcome(
        mesh=out,
        affected_faces=changed,
        topology_changed=True,
        ids_remapped=remap is not None,
        info=info,
        item_vertices=[{int(old_to_new[v]) for v in r["touched"]} for r in res],
        touched=touched,
        old_to_new=remap,
    )


# --------------------------------------------------------------------------- delete-shell


def apply_delete_shell(mesh: Mesh, items: list[DeleteShellItem]) -> EditOutcome:
    """Delete whole shells (IDs refer to the pre-batch numbering), then compact."""
    n_shells, flabel = mesh.shells()
    vlabel = np.full(mesh.n_vertices, -1, dtype=np.int64)
    vlabel[mesh.faces.ravel()] = np.repeat(flabel, 3)
    doomed: dict[int, int] = {}
    for i, it in enumerate(items):
        if not 0 <= it.vertex < mesh.n_vertices:
            raise EditRejectedError(
                f"item {i}: vertex {it.vertex} does not exist",
                {"item": i, "reason": "unknown_vertex", "vertex": it.vertex},
            )
        doomed.setdefault(int(vlabel[it.vertex]), i)
    if len(doomed) >= n_shells:
        raise EditRejectedError(
            "delete-shell rejected: it would delete every shell",
            {"reason": "last_shell", "shells": n_shells},
        )
    kill = np.isin(flabel, list(doomed))
    face_areas = mesh.face_areas()
    signed = mesh.signed_volumes()
    removed = []
    for shell, item in doomed.items():
        sel = flabel == shell
        removed.append(
            {
                "item": item,
                "faces": int(sel.sum()),
                "vertices": int((vlabel == shell).sum()),
                "volume": float(signed[sel].sum()),
                "area": float(face_areas[sel].sum()),
            }
        )
    keep_v = ~np.isin(vlabel, list(doomed))
    old_to_new = np.full(mesh.n_vertices, -1, dtype=np.int64)
    old_to_new[keep_v] = np.arange(int(keep_v.sum()))
    out = Mesh(mesh.vertices[keep_v], old_to_new[mesh.faces[~kill]])
    info: dict[str, Any] = {
        "deleted_shells": removed,
        "removed_vertex_count": int((~keep_v).sum()),
        "remap": _remap_runs(old_to_new),
        "remap_rule": "new_id = old_id + shift for old IDs in [old_from, old_to]; "
        "IDs not listed are unchanged; removed IDs no longer exist",
    }
    return EditOutcome(
        mesh=out,
        affected_faces=np.zeros(0, dtype=np.int64),
        topology_changed=True,
        ids_remapped=True,
        info=info,
        item_vertices=[set() for _ in items],
        old_to_new=old_to_new,
    )


APPLY = {
    "move": apply_move,
    "split-edge": apply_split,
    "collapse-edge": apply_collapse,
    "flip-edge": apply_flip,
    "cap-band": apply_cap_band,
    "delete-shell": apply_delete_shell,
}


def gate(
    outcome: EditOutcome, full_check: bool, parent: Mesh, prior: ShellState
) -> ValidationReport:
    """Run the validity gate for an edit outcome; ``prior`` is the parent's shell state."""
    if full_check:
        return validate_full(outcome.mesh)
    return validate_local(
        outcome.mesh,
        outcome.affected_faces,
        outcome.topology_changed,
        parent=parent,
        prior=prior,
        touched=outcome.touched,
        old_to_new=outcome.old_to_new,
    )


def inferred_validation(ws: Workspace, rev: int, report: ValidationReport) -> dict[str, Any]:
    """Validity record for a child of ``rev`` that passed ``report``.

    The local gate checks everything an edit can change, so a child of a fully valid revision that
    passes it is valid too; ``export`` relies on this record instead of re-validating.
    """
    parent = ws.stats(rev).get("validation", {})
    if report.scope == "full" or parent.get("valid"):
        return {"valid": True, "scope": report.scope if report.scope == "full" else "inferred"}
    return {"valid": None, "scope": report.scope}


def transform_matrix(
    *,
    translate: Vec3 | None = None,
    rotate: tuple[str, float] | None = None,
    matrix: list[float] | None = None,
    scale: float | None = None,
) -> FloatArray:
    """4x4 matrix of ``scale`` (uniform, about the origin) followed by one rigid motion."""
    given = [translate is not None, rotate is not None, matrix is not None]
    if sum(given) > 1:
        raise UsageError("give only one of --translate, --rotate, --matrix (plus --scale)")
    if not any(given) and scale is None:
        raise UsageError("give one of --translate, --rotate, --matrix or --scale")
    m = np.eye(4)
    if translate is not None:
        m[:3, 3] = translate
    elif rotate is not None:
        axis, deg = rotate
        if axis.lower() not in ("x", "y", "z"):
            raise UsageError("--rotate needs an axis x, y or z and an angle in degrees")
        k = "xyz".index(axis.lower())
        i, j = [d for d in range(3) if d != k]
        c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        m[i, i], m[i, j], m[j, i], m[j, j] = c, -s_, s_, c
    elif matrix is not None:
        if len(matrix) != 16:
            raise UsageError("--matrix needs 16 numbers (a row-major 4x4 matrix)")
        m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    if scale is not None:
        if not scale > 0:
            raise UsageError("--scale must be positive")
        m = m @ np.diag([scale, scale, scale, 1.0])
    return m


def _similarity_scale(m: FloatArray) -> float:
    """Uniform scale factor of a rotation/translation/uniform-scale matrix, else reject."""
    a = m[:3, :3]
    det = float(np.linalg.det(a))
    if not np.allclose(m[3], [0, 0, 0, 1]) or det <= 0:
        raise EditRejectedError(
            "transform rejected: only rotations, translations and uniform scaling are allowed "
            "(no reflections or projective parts)",
            {"reason": "not_rigid", "determinant": det},
        )
    s = det ** (1.0 / 3.0)
    if not np.allclose(a.T @ a, s * s * np.eye(3), rtol=0.0, atol=1e-9 * max(s * s, 1.0)):
        raise EditRejectedError(
            "transform rejected: the matrix shears or scales unevenly",
            {"reason": "not_rigid", "determinant": det},
        )
    return s


def run_transform(ws: Workspace, matrix: FloatArray) -> dict[str, Any]:
    """Apply a similarity transform to the whole mesh as one revision (full validation)."""
    s = _similarity_scale(matrix)
    if ws.config().lock is not None:
        raise UsageError(
            "transform moves every vertex away from the lock's reference: run `meshctl lock "
            "--off`, transform, then lock again"
        )
    head = ws.head
    mesh = ws.load(head)
    v = to_float32_grid(mesh.vertices @ matrix[:3, :3].T + matrix[:3, 3])
    out = Mesh(v, mesh.faces)
    report = validate_full(out)
    if not report.valid:
        raise EditRejectedError(
            f"transform rejected, no revision written: {report.summary()}",
            {"validation": report.to_dict()},
        )
    info = {"matrix": matrix.tolist(), "scale": s, "volume": out.volume()}
    meta = ws.commit(
        out,
        "transform",
        {"full_check": True},
        topology_changed=False,
        result=info,
        patch={"matrix": matrix.tolist()},
        parent_mesh=mesh,
        shells=report.shells,
        validation=inferred_validation(ws, head, report),
    )
    return {
        "revision": meta.rev,
        "parent": meta.parent,
        **info,
        "validation": {"scope": report.scope, "seconds": report.stats.get("seconds")},
    }


def run_edit(
    ws: Workspace, kind: str, raw: Any, full_check: bool = False, allow: str | None = None
) -> dict[str, Any]:
    """Parse, apply, validate and commit one edit batch; raise on rejection (nothing written).

    With the lock on, only vertices of the ``allow`` selection may leave the reference surface.
    """
    items = parse_items(kind, raw)
    head = ws.head
    mesh = ws.load(head)
    outcome = APPLY[kind](mesh, items)
    report = gate(outcome, full_check, mesh, ws.shell_state(head, mesh))
    if not report.valid:
        bad_faces = sorted(report.faces())
        bad_vertices = set(outcome.mesh.faces[bad_faces].ravel().tolist()) if bad_faces else set()
        involved = [i for i, vs in enumerate(outcome.item_vertices) if vs & bad_vertices]
        raise EditRejectedError(
            f"{kind} rejected, no revision written: {report.summary()}",
            {"items": involved, "validation": report.to_dict()},
        )
    target = sel_mod.resolve(ws, allow, mesh=mesh).ids if allow else np.zeros(0, dtype=np.int64)
    locked = check_lock(ws, mesh, outcome.mesh, outcome.touched, outcome.old_to_new, target)
    meta = ws.commit(
        outcome.mesh,
        kind,
        {"items": len(items), "full_check": full_check},
        topology_changed=outcome.topology_changed,
        ids_remapped=outcome.ids_remapped,
        result=outcome.info,
        patch=[it.model_dump(exclude_none=True) for it in items],
        parent_mesh=mesh,
        old_to_new=outcome.old_to_new,
        shells=report.shells,
        validation=inferred_validation(ws, head, report),
    )
    return {
        "revision": meta.rev,
        "parent": meta.parent,
        "n_vertices": meta.n_vertices,
        "n_faces": meta.n_faces,
        "topology_changed": meta.topology_changed,
        **outcome.info,
        **locked,
        "validation": {"scope": report.scope, "seconds": report.stats.get("seconds")},
    }
