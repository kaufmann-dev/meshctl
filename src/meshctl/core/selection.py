"""Named vertex selections stored in ``.meshwork/selections/<name>.json``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .errors import NotFoundError, StaleSelectionError, UsageError
from .mesh import IndexArray, IntArray, Mesh
from .workspace import Workspace, now_iso

Mode = Literal["replace", "add", "subtract", "intersect"]
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class SelectOp(BaseModel):
    """One recorded selection step (replayable with ``--rerun``)."""

    mode: Mode = "replace"
    kind: Literal["sphere", "box", "shell", "ids", "all", "expand", "found"]
    params: list[float] = Field(default_factory=list)
    expand_rings: int = 0
    facing: list[float] | None = None  # X Y Z DEG: keep vertices whose normal is this close


class Selection(BaseModel):
    """A named vertex selection."""

    name: str
    revision: int
    count: int
    vertex_ids: list[int]
    bbox: list[list[float]] | None
    ops: list[SelectOp]
    updated: str


def check_name(name: str) -> str:
    """Selection names double as file names."""
    if not NAME_RE.match(name):
        raise UsageError(f"invalid selection name {name!r} (use letters, digits, . _ -)")
    return name


def _path(ws: Workspace, name: str):
    return ws.selections_dir / f"{check_name(name)}.json"


def evaluate_op(mesh: Mesh, op: SelectOp, current: IntArray) -> IntArray:
    """Apply one selection step to ``current`` and return the new sorted ID set."""
    v = mesh.vertices
    if op.kind == "found":
        raise UsageError("this selection was made by `meshctl find`: run that find again instead")
    if op.kind == "sphere":
        x, y, z, r = op.params
        d2 = ((v - np.array([x, y, z])) ** 2).sum(axis=1)
        region = np.flatnonzero(d2 <= r * r)
    elif op.kind == "box":
        lo, hi = np.array(op.params[:3]), np.array(op.params[3:])
        if np.any(hi < lo):
            raise UsageError("box needs xmin ymin zmin xmax ymax zmax with min <= max")
        region = np.flatnonzero(np.all((v >= lo) & (v <= hi), axis=1))
    elif op.kind == "shell":  # the whole shell nearest the point
        nearest = int(np.argmin(((v - np.array(op.params)) ** 2).sum(axis=1)))
        _, flabel = mesh.shells()
        shell = flabel[mesh.faces_touching(np.array([nearest]))[0]]
        region = np.unique(mesh.faces[flabel == shell]).astype(np.int64)
    elif op.kind == "ids":
        region = np.unique(np.asarray(op.params, dtype=np.int64))
        bad = region[(region < 0) | (region >= mesh.n_vertices)]
        if len(bad):
            raise UsageError(
                f"vertex IDs out of range 0..{mesh.n_vertices - 1}: {bad[:10].tolist()}"
            )
    elif op.kind == "all":
        region = np.arange(mesh.n_vertices)
    else:  # expand: grow the current selection in place
        return mesh.ring_expand(current, op.expand_rings)
    if op.facing is not None and len(region):
        d = np.array(op.facing[:3], dtype=np.float64)
        d /= np.linalg.norm(d)
        cos = mesh.vertex_normals()[region] @ d
        region = region[cos >= np.cos(np.radians(op.facing[3]))]
    if op.expand_rings and len(region):
        region = mesh.ring_expand(region, op.expand_rings)
    if op.mode == "replace":
        return region
    if op.mode == "add":
        return np.union1d(current, region)
    if op.mode == "subtract":
        return np.setdiff1d(current, region)
    return np.intersect1d(current, region)


def save(ws: Workspace, name: str, mesh: Mesh, ids: IndexArray, ops: list[SelectOp]) -> Selection:
    """Write a selection snapshot for the head revision."""
    ids = np.asarray(ids, dtype=np.int64)
    bbox = None
    if len(ids):
        pts = mesh.vertices[ids]
        bbox = [pts.min(axis=0).tolist(), pts.max(axis=0).tolist()]
    sel = Selection(
        name=name,
        revision=ws.head,
        count=len(ids),
        vertex_ids=ids.tolist(),
        bbox=bbox,
        ops=ops,
        updated=now_iso(),
    )
    _path(ws, name).write_text(sel.model_dump_json())
    return sel


def load(ws: Workspace, name: str) -> Selection:
    """Read a stored selection."""
    path = _path(ws, name)
    if not path.is_file():
        raise NotFoundError(f"selection {name!r} does not exist")
    return Selection.model_validate_json(path.read_text())


GEOMETRIC_OPS = frozenset({"sphere", "box", "shell", "all", "expand"})


@dataclass(slots=True)
class Resolved:
    """A selection's vertex IDs at some revision and how they were obtained."""

    selection: Selection
    ids: IntArray
    # "current" (stored IDs valid), "remapped" (followed renumbering edits) or "rerun"
    # (geometric steps re-evaluated on the revision's mesh).
    how: str = "current"
    dropped: int = 0


def _carry(ws: Workspace, sel: Selection, target: int) -> tuple[IntArray, int] | str:
    """Stored IDs carried to ``target`` through recorded renumberings, or why that is impossible."""
    ids = np.asarray(sel.vertex_ids, dtype=np.int64)
    chain = ws.ancestors(target)
    if sel.revision in chain:
        dropped = 0
        for r in reversed(chain[: chain.index(sel.revision)]):
            if not ws.meta(r).ids_remapped:
                continue
            old_to_new = ws.remap(r)
            if old_to_new is None:
                return f"revision {r} renumbered vertex IDs without a recorded map"
            new = old_to_new[ids]
            dropped += int((new < 0).sum())
            ids = np.unique(new[new >= 0])
        return ids, dropped
    lca, below = ws.path(sel.revision, target)
    remaps = sorted(r for r in below if ws.meta(r).ids_remapped)
    if remaps:
        return (
            f"vertex IDs were renumbered in revision(s) {remaps} on another branch "
            f"between selection revision {sel.revision} and revision {target}"
        )
    if len(ids) and ids.max() >= ws.meta(lca).n_vertices:
        return (
            f"selection contains vertices created after revision {lca} that do not exist "
            f"on the path to revision {target}"
        )
    return ids, 0


def resolve(ws: Workspace, name: str, rev: int | None = None, mesh: Mesh | None = None) -> Resolved:
    """A selection's IDs at ``rev`` (default head).

    IDs follow every renumbering edit since the selection was made (removed vertices are
    dropped). When that is impossible (another branch) a purely geometric selection is
    re-evaluated on the revision's mesh; otherwise :class:`StaleSelectionError` is raised.
    """
    sel = load(ws, name)
    target = ws.resolve(rev)
    carried = _carry(ws, sel, target)
    if not isinstance(carried, str):
        ids, dropped = carried
        how = (
            "current"
            if target == sel.revision or np.array_equal(ids, sel.vertex_ids)
            else "remapped"
        )
        return Resolved(sel, ids, how, dropped)
    if all(op.kind in GEOMETRIC_OPS for op in sel.ops):
        m = mesh if mesh is not None else ws.load(target)
        ids = np.zeros(0, dtype=np.int64)
        for op in sel.ops:
            ids = evaluate_op(m, op, ids)
        return Resolved(sel, ids, "rerun")
    raise StaleSelectionError(
        f"selection {name!r} is stale: {carried}. Re-run its query with "
        f"`meshctl select {name} --rerun`.",
        {"selection": name, "selection_revision": sel.revision},
    )


def resolve_ids(ws: Workspace, name: str, rev: int | None = None) -> tuple[Selection, IntArray]:
    """Load a selection and return its IDs at ``rev`` (see :func:`resolve`)."""
    r = resolve(ws, name, rev)
    return r.selection, r.ids


def staleness(ws: Workspace, sel: Selection, rev: int | None = None) -> str | None:
    """Why ``sel`` cannot be used at ``rev`` (default head), else ``None``."""
    carried = _carry(ws, sel, ws.resolve(rev))
    if isinstance(carried, str) and not all(op.kind in GEOMETRIC_OPS for op in sel.ops):
        return carried
    return None


def summary(ws: Workspace, sel: Selection) -> dict[str, Any]:
    """Short JSON-ready description of a selection."""
    return {
        "name": sel.name,
        "count": sel.count,
        "revision": sel.revision,
        "bbox": sel.bbox,
        "stale": staleness(ws, sel),
        "ops": [op.model_dump() for op in sel.ops],
    }
