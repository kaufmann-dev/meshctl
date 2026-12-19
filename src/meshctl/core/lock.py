"""Anatomy lock: every edit keeps the surface near a reference revision and protected vertices
fixed, except inside the region the edit was asked to change."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import selection as sel_mod
from .errors import EditRejectedError, UsageError
from .mesh import IndexArray, IntArray, Mesh
from .workspace import Lock, Workspace


def set_lock(
    ws: Workspace, max_deviation: float, reference: int | None, protect: list[str]
) -> Lock:
    """Turn the lock on (replacing any previous one)."""
    if not max_deviation > 0:
        raise UsageError("--max-deviation must be positive")
    for name in protect:
        sel_mod.load(ws, name)
    lock = Lock(max_deviation=max_deviation, reference=ws.resolve(reference), protect=protect)
    cfg = ws.config()
    ws.save_config(cfg.model_copy(update={"lock": lock}))
    return lock


def clear_lock(ws: Workspace) -> None:
    cfg = ws.config()
    ws.save_config(cfg.model_copy(update={"lock": None}))


def _new_to_old(old_to_new: IntArray, n_new: int) -> IntArray:
    out = np.full(n_new, -1, dtype=np.int64)
    alive = old_to_new >= 0
    out[old_to_new[alive]] = np.flatnonzero(alive)
    return out


def max_surface_deviation(ref: Mesh, mesh: Mesh, ids: IndexArray) -> tuple[float, int]:
    """Largest distance of ``mesh.vertices[ids]`` from the surface of ``ref`` and its vertex."""
    from . import mr

    if not len(ids):
        return 0.0, -1
    d = np.abs(mr.signed_distances(ref, mesh.vertices[ids]))
    i = int(np.argmax(d))
    return float(d[i]), int(ids[i])


def check_lock(
    ws: Workspace,
    parent: Mesh,
    child: Mesh,
    touched: IndexArray,
    old_to_new: IntArray | None,
    target: IndexArray,
) -> dict[str, Any]:
    """Reject the edit if it moves protected vertices, or moves vertices outside ``target``
    (parent IDs) farther than the lock allows from the reference surface."""
    lock = ws.config().lock
    if lock is None:
        return {}
    o2n = np.arange(parent.n_vertices) if old_to_new is None else old_to_new
    for name in lock.protect:
        ids = sel_mod.resolve(ws, name, mesh=parent).ids
        new = o2n[ids]
        alive = new >= 0
        moved = np.zeros(len(ids), dtype=bool)
        moved[alive] = np.any(parent.vertices[ids[alive]] != child.vertices[new[alive]], axis=1)
        bad = ids[~alive | moved]
        if len(bad):
            raise EditRejectedError(
                f"rejected by the lock: {len(bad)} protected vertices of {name!r} would move "
                "or be removed; no revision written",
                {"reason": "protected_vertex", "selection": name, "vertices": bad[:20].tolist()},
            )
    exempt = _new_to_old(o2n, child.n_vertices) < 0  # created by this edit
    t = o2n[np.asarray(target, dtype=np.int64)]
    exempt[t[t >= 0]] = True
    check = np.asarray(touched, dtype=np.int64)
    check = check[~exempt[check]]
    ref = parent if lock.reference == ws.head else ws.load(lock.reference)
    worst, vertex = max_surface_deviation(ref, child, check)
    if worst > lock.max_deviation:
        raise EditRejectedError(
            f"rejected by the lock: vertex {vertex} would end {worst:.4g} from the reference "
            f"surface (revision {lock.reference}), more than the allowed "
            f"{lock.max_deviation:g}; no revision written",
            {
                "reason": "deviation_exceeded",
                "max": worst,
                "limit": lock.max_deviation,
                "vertex": vertex,
                "point": child.vertices[vertex].tolist(),
            },
        )
    return {"lock": {"checked": len(check), "max_deviation": worst}}
