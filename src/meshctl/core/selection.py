"""Named vertex selections stored in ``.meshwork/selections/<name>.json``."""

from __future__ import annotations

import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from .errors import NotFoundError, StaleSelectionError, UsageError
from .mesh import IntArray, Mesh
from .workspace import Workspace, now_iso

Mode = Literal["replace", "add", "subtract", "intersect"]
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class SelectOp(BaseModel):
    """One recorded selection step (replayable with ``--rerun``)."""

    mode: Mode = "replace"
    kind: Literal["sphere", "box", "ids", "all", "expand"]
    params: list[float] = Field(default_factory=list)
    expand_rings: int = 0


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
    if op.kind == "sphere":
        x, y, z, r = op.params
        d2 = ((v - np.array([x, y, z])) ** 2).sum(axis=1)
        region = np.flatnonzero(d2 <= r * r)
    elif op.kind == "box":
        lo, hi = np.array(op.params[:3]), np.array(op.params[3:])
        if np.any(hi < lo):
            raise UsageError("box needs xmin ymin zmin xmax ymax zmax with min <= max")
        region = np.flatnonzero(np.all((v >= lo) & (v <= hi), axis=1))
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
    if op.expand_rings and len(region):
        region = mesh.ring_expand(region, op.expand_rings)
    if op.mode == "replace":
        return region
    if op.mode == "add":
        return np.union1d(current, region)
    if op.mode == "subtract":
        return np.setdiff1d(current, region)
    return np.intersect1d(current, region)


def save(ws: Workspace, name: str, mesh: Mesh, ids: IntArray, ops: list[SelectOp]) -> Selection:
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


def staleness(ws: Workspace, sel: Selection, rev: int | None = None) -> str | None:
    """Explain why ``sel``'s vertex IDs are not valid at ``rev`` (default head), else ``None``."""
    target = ws.resolve(rev)
    lca, below = ws.path(sel.revision, target)
    remaps = sorted(r for r in below if ws.meta(r).ids_remapped)
    if remaps:
        return (
            f"vertex IDs were renumbered by collapse-edge in revision(s) {remaps} "
            f"between selection revision {sel.revision} and revision {target}"
        )
    limit = ws.meta(lca).n_vertices
    if sel.vertex_ids and max(sel.vertex_ids) >= limit and lca != sel.revision:
        return (
            f"selection contains vertices created after revision {lca} that do not exist "
            f"on the path to revision {target}"
        )
    return None


def resolve_ids(ws: Workspace, name: str, rev: int | None = None) -> tuple[Selection, IntArray]:
    """Load a selection and return its IDs, raising if they are stale at ``rev``."""
    sel = load(ws, name)
    why = staleness(ws, sel, rev)
    if why:
        raise StaleSelectionError(
            f"selection {name!r} is stale: {why}. Re-run its query with "
            f"`meshctl select {name} --rerun`.",
            {"selection": name, "selection_revision": sel.revision},
        )
    return sel, np.asarray(sel.vertex_ids, dtype=np.int64)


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
