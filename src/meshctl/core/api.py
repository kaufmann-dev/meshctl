"""Command-level operations: the stable surface shared by the CLI and any future MCP wrapper.

Every function takes plain arguments (plus a :class:`Workspace` where needed) and returns a
JSON-ready ``dict``; failures raise :class:`~meshctl.core.errors.MeshctlError` subclasses.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw

from . import analyze as an
from . import diff as diff_mod
from . import formats, qa
from . import landmarks as lm
from . import render as rnd
from . import selection as sel_mod
from .camera import (
    Camera,
    angles_from_direction,
    direction_from_angles,
    fit_camera,
    half_height_for,
    half_height_from_distance,
    safe_up,
)
from .edits import run_edit, run_transform, transform_matrix
from .errors import InvalidMeshError, MeshctlError, NotFoundError, UsageError
from .geometry import RayCaster
from .lock import clear_lock, set_lock
from .mesh import FloatArray, IndexArray, IntArray, Mesh, cross, unit
from .ops import close_handle as close_handle
from .ops import coarsen as coarsen
from .ops import fill_pocket as fill_pocket
from .ops import remesh as remesh
from .ops import separate as separate
from .ops import smooth as smooth
from .ops import tidy as tidy
from .stlio import load_stl_soup, weld
from .validate import DEFAULT_LIMIT, ValidationReport, validate_full
from .workspace import Workspace

RenderMode = Literal["clay", "wire", "flat", "selection", "diff"]
RenderView = Literal["overview", "orbit", "view"]


def f32(x: float) -> float:
    """Shortest decimal that round-trips to the same float32 (compact, exact coordinates)."""
    return float(str(np.float32(x)))


def vec32(v: FloatArray) -> list[float]:
    """Coordinates as compact float32-exact numbers."""
    return [f32(x) for x in np.asarray(v).ravel()]


# --------------------------------------------------------------------------- workspace setup


def init(
    root: Path, source: Path, units: str = "mm", force: bool = False, limit: int = DEFAULT_LIMIT
) -> dict[str, Any]:
    """Load, weld and validate an STL, then create the workspace with it as revision 0."""
    soup = load_stl_soup(source)
    mesh = weld(soup)
    report = validate_full(mesh, limit)
    if not report.valid:
        raise InvalidMeshError(
            f"{source} is not a clean mesh: {report.summary()}", {"validation": report.to_dict()}
        )
    ws = Workspace.create(root, mesh, source, units, force)
    if report.shells is not None:
        ws.save_shells(0, report.shells)
    ws.update_stats(0, validation=_validation_record(report))
    return {
        "workspace": str(root.resolve()),
        "revision": 0,
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
        "welded_corners": int(soup.shape[0] * 3),
        "validation": {
            "valid": True,
            "seconds": report.stats.get("seconds"),
            "shells": report.stats.get("shells"),
        },
    }


def _validation_record(report: ValidationReport) -> dict[str, Any]:
    """What the stats cache keeps about a validation run."""
    return {
        "valid": report.valid,
        "scope": report.scope,
        "summary": report.summary(),
        "seconds": report.stats.get("seconds"),
    }


def info(ws: Workspace, rev: int | None = None) -> dict[str, Any]:
    """Size, extent, area, volume and topology summary (cached per revision)."""
    r = ws.resolve(rev)
    cached = ws.stats(r).get("info")
    if cached is None:
        cached = _info(ws.load(r))
        ws.update_stats(r, info=cached)
    return {"revision": r, "head": ws.head, "units": ws.config().units, **cached}


def _info(mesh: Mesh) -> dict[str, Any]:
    lo, hi = mesh.bounds()
    # Every workspace revision is a closed 2-manifold, so each edge is the half-edge a -> b with
    # a < b of exactly one face corner.
    f = mesh.faces.astype(np.int64)
    a, b = f.ravel(), np.roll(f, -1, axis=1).ravel()
    fwd = a < b
    elen = np.linalg.norm(mesh.vertices[a[fwd]] - mesh.vertices[b[fwd]], axis=1)
    n_edges = int(fwd.sum())
    shells, _ = mesh.shells()
    chi = mesh.n_vertices - n_edges + mesh.n_faces
    return {
        "n_vertices": mesh.n_vertices,
        "n_faces": mesh.n_faces,
        "n_edges": n_edges,
        "bbox": {"min": vec32(lo), "max": vec32(hi)},
        "dimensions": (hi - lo).tolist(),
        "center": (0.5 * (lo + hi)).tolist(),
        "surface_area": mesh.area(),
        "volume": mesh.volume(),
        "components": shells,
        "euler_characteristic": int(chi),
        "genus": int((2 * shells - chi) // 2),
        "edge_length": {
            "min": float(elen.min()),
            "mean": float(elen.mean()),
            "max": float(elen.max()),
        },
    }


def validate(ws: Workspace, rev: int | None = None, limit: int = DEFAULT_LIMIT) -> dict[str, Any]:
    """Full validity gate; raises :class:`InvalidMeshError` with the report when invalid."""
    r = ws.resolve(rev)
    report = validate_full(ws.load(r), limit)
    ws.update_stats(r, validation=_validation_record(report))
    if report.shells is not None:
        ws.save_shells(r, report.shells)
    if not report.valid:
        raise InvalidMeshError(
            f"revision {r} is invalid: {report.summary()}",
            {"revision": r, "validation": report.to_dict()},
        )
    return {"revision": r, **report.to_dict()}


def export(
    ws: Workspace,
    output: Path,
    ascii: bool = False,
    rev: int | None = None,
    limit: int = DEFAULT_LIMIT,
    lod: float | None = None,
) -> dict[str, Any]:
    """Write a valid revision as STL, PLY, OBJ or 3MF (by suffix), validated in full first
    unless already known valid. With ``lod`` a decimated copy within that error is written
    instead (validated in full; no revision is created).

    Workspace vertices are float32, exactly what these formats store, so the file is what was
    validated.
    """
    r = ws.resolve(rev)
    mesh = ws.load(r)
    known = ws.stats(r).get("validation", {})
    if not known.get("valid"):
        report = validate_full(mesh, limit)
        ws.update_stats(r, validation=_validation_record(report))
        if not report.valid:
            raise InvalidMeshError(
                f"revision {r} failed export validation: {report.summary()}",
                {"revision": r, "validation": report.to_dict()},
            )
        known = _validation_record(report)
    units = ws.config().units
    extra: dict[str, Any] = {}
    out_mesh = mesh
    if lod is not None:
        out_mesh, extra = _lod(mesh, lod, limit)
    fmt = formats.write(out_mesh, output, label=f"rev {r}", units=units, ascii=ascii)
    return {
        "output": str(output.resolve()),
        "revision": r,
        "format": fmt,
        "units": units,
        "n_vertices": out_mesh.n_vertices,
        "n_faces": out_mesh.n_faces,
        "bytes": output.stat().st_size,
        "validation": known["scope"] if lod is None else "full",
        **extra,
    }


def _lod(mesh: Mesh, max_error: float, limit: int) -> tuple[Mesh, dict[str, Any]]:
    """Decimate a copy within ``max_error``; halve the error until the result is valid."""
    from . import mr

    if not max_error > 0:
        raise UsageError("--lod must be positive")
    tried = []
    for k in range(4):
        err = max_error / 2**k
        out, _ = mr.decimate(mesh, np.arange(mesh.n_faces), err)
        report = validate_full(out, limit)
        if report.valid:
            break
        tried.append({"max_error": err, "invalid": report.summary()})
    else:
        raise InvalidMeshError(
            "no valid level of detail found; nothing written", {"attempts": tried}
        )
    dev = {
        "lod_to_revision": float(np.abs(mr.signed_distances(mesh, out.vertices)).max()),
        "revision_to_lod": float(np.abs(mr.signed_distances(out, mesh.vertices)).max()),
    }
    return out, {"lod": {"max_error": err, "attempts": k + 1, "faces_before": mesh.n_faces, **dev}}


# --------------------------------------------------------------------------- history


def _summary(meta: Any) -> str:
    res = meta.result
    if meta.command == "move":
        return f"moved {res.get('moved')} vertices (max {res.get('max_displacement', 0):.4g})"
    if meta.command == "split-edge":
        return f"split {len(res.get('new_vertex_ids', []))} edges"
    if meta.command == "collapse-edge":
        return f"collapsed {len(res.get('collapsed', []))} edges (IDs remapped)"
    if meta.command == "flip-edge":
        return f"flipped {len(res.get('flipped', []))} edges"
    if meta.command == "cap-band":
        return f"capped {len(res.get('capped', []))} bands (topology changed)"
    if meta.command == "delete-shell":
        return f"deleted {len(res.get('deleted_shells', []))} shells (IDs remapped)"
    if meta.command == "transform":
        return "transformed the whole mesh"
    if meta.command in (
        "fill-pocket",
        "close-handle",
        "separate",
        "coarsen",
        "tidy",
        "remesh",
        "smooth",
    ):
        where = meta.args.get("selection") or f"{meta.args.get('seed_a')}|{meta.args.get('seed_b')}"
        return (
            f"{meta.command} {where}: genus {res.get('genus_delta', 0):+d}, "
            f"shells {res.get('shells_delta', 0):+d}"
        )
    return meta.command


def log(ws: Workspace, all_revisions: bool = False) -> dict[str, Any]:
    """History of head (oldest first), or every revision with ``all_revisions``."""
    state = ws.state()
    if all_revisions:
        metas = ws.revisions()
    else:
        metas = [ws.meta(r) for r in reversed(ws.ancestors(state.head))]
    return {
        "head": state.head,
        "redo": state.redo,
        "revisions": [
            {
                "rev": m.rev,
                "parent": m.parent,
                "command": m.command,
                "timestamp": m.timestamp,
                "n_vertices": m.n_vertices,
                "n_faces": m.n_faces,
                "vertex_delta": m.vertex_delta,
                "face_delta": m.face_delta,
                "topology_changed": m.topology_changed,
                "ids_remapped": m.ids_remapped,
                "summary": _summary(m),
            }
            for m in metas
        ],
    }


def _moved(ws: Workspace, old: int, new: int) -> dict[str, Any]:
    meta = ws.meta(new)
    return {"from": old, "head": new, "n_vertices": meta.n_vertices, "n_faces": meta.n_faces}


def undo(ws: Workspace) -> dict[str, Any]:
    """Move head to its parent."""
    return _moved(ws, *ws.undo())


def redo(ws: Workspace) -> dict[str, Any]:
    """Re-apply the last undone revision."""
    return _moved(ws, *ws.redo())


def checkout(ws: Workspace, rev: int) -> dict[str, Any]:
    """Point head at any revision."""
    return _moved(ws, *ws.checkout(rev))


def diff(ws: Workspace, rev_a: int, rev_b: int) -> dict[str, Any]:
    """Compare two revisions."""
    return diff_mod.diff(ws.load(rev_a), ws.load(rev_b), rev_a, rev_b)


# --------------------------------------------------------------------------- selections


def select(
    ws: Workspace,
    name: str,
    *,
    sphere: tuple[float, float, float, float] | None = None,
    box: tuple[float, float, float, float, float, float] | None = None,
    shell: tuple[float, float, float] | None = None,
    ids: list[int] | None = None,
    all_vertices: bool = False,
    rerun: bool = False,
    mode: sel_mod.Mode = "replace",
    expand_rings: int = 0,
    facing: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """Create or update a named selection on the head revision.

    ``facing`` (X Y Z DEG) keeps only the vertices of this step whose normal lies within DEG
    degrees of the direction, e.g. the floor of a slit (normals up) without its roof."""
    sel_mod.check_name(name)
    sources = [
        sphere is not None,
        box is not None,
        shell is not None,
        ids is not None,
        all_vertices,
        rerun,
    ]
    if sum(sources) > 1:
        raise UsageError("give only one of --sphere, --box, --shell, --ids, --all, --rerun")
    if expand_rings < 0:
        raise UsageError("--expand-rings must be >= 0")
    if facing is not None:
        if not np.any(facing[:3]) or not 0 < facing[3] <= 180:
            raise UsageError("--facing needs a nonzero direction and 0 < DEG <= 180")
        if rerun or not (sphere or box or shell or ids is not None or all_vertices):
            raise UsageError("--facing filters a --sphere, --box, --shell, --ids or --all step")
    mesh = ws.load()
    warnings: list[str] = []
    if rerun:
        old = sel_mod.load(ws, name)
        cur = np.zeros(0, dtype=np.int64)
        for op in old.ops:
            if op.kind == "ids":
                warnings.append("an --ids step was replayed verbatim (IDs are not spatial)")
            cur = sel_mod.evaluate_op(mesh, op, cur)
        ops = old.ops
    else:
        if sphere is not None:
            if sphere[3] <= 0:
                raise UsageError("sphere radius must be positive")
            op = sel_mod.SelectOp(
                mode=mode,
                kind="sphere",
                params=list(sphere),
                expand_rings=expand_rings,
                facing=list(facing) if facing else None,
            )
        elif box is not None:
            op = sel_mod.SelectOp(
                mode=mode,
                kind="box",
                params=list(box),
                expand_rings=expand_rings,
                facing=list(facing) if facing else None,
            )
        elif shell is not None:
            op = sel_mod.SelectOp(
                mode=mode,
                kind="shell",
                params=list(shell),
                expand_rings=expand_rings,
                facing=list(facing) if facing else None,
            )
        elif ids is not None:
            op = sel_mod.SelectOp(
                mode=mode,
                kind="ids",
                params=[float(i) for i in ids],
                expand_rings=expand_rings,
                facing=list(facing) if facing else None,
            )
        elif all_vertices:
            op = sel_mod.SelectOp(
                mode=mode,
                kind="all",
                expand_rings=expand_rings,
                facing=list(facing) if facing else None,
            )
        elif expand_rings > 0:
            op = sel_mod.SelectOp(mode="replace", kind="expand", expand_rings=expand_rings)
        else:
            raise UsageError(
                "give one of --sphere, --box, --shell, --ids, --all, --rerun or --expand-rings"
            )
        needs_existing = op.kind == "expand" or op.mode != "replace"
        exists = (ws.selections_dir / f"{name}.json").is_file()
        if needs_existing and exists:
            old, cur = sel_mod.resolve_ids(ws, name)
            prior_ops = old.ops
        elif op.kind == "expand":
            raise NotFoundError(f"selection {name!r} does not exist (nothing to expand)")
        else:
            cur, prior_ops = np.zeros(0, dtype=np.int64), []
        cur = sel_mod.evaluate_op(mesh, op, cur)
        ops = [*prior_ops, op] if needs_existing else [op]
    saved = sel_mod.save(ws, name, mesh, cur, ops)
    out: dict[str, Any] = {
        "selection": name,
        "count": saved.count,
        "revision": saved.revision,
        "bbox": saved.bbox,
    }
    if saved.count:
        out["centroid"] = vec32(mesh.vertices[cur].mean(axis=0))
        out["preview_ids"] = saved.vertex_ids[:20]
    if warnings:
        out["warnings"] = warnings
    return out


def _region_ids(ws: Workspace, mesh: Mesh) -> dict[str, IntArray]:
    """Vertex IDs of every usable ``region.*`` selection on ``mesh`` (the head)."""
    out = {}
    for path in sorted(ws.selections_dir.glob("region.*.json")):
        try:
            out[path.stem] = sel_mod.resolve(ws, path.stem, mesh=mesh).ids
        except MeshctlError:
            continue
    return out


def _regions_of(vertices: IndexArray, regions: dict[str, IntArray]) -> list[str]:
    """Regions holding most of ``vertices``."""
    return [
        name[len("region.") :]
        for name, ids in regions.items()
        if len(vertices) and np.isin(vertices, ids).mean() > 0.5
    ]


def regions(ws: Workspace) -> dict[str, Any]:
    """Named anatomical regions: selections called ``region.<name>``."""
    rows = []
    for path in sorted(ws.selections_dir.glob("region.*.json")):
        s = sel_mod.summary(ws, sel_mod.load(ws, path.stem))
        rows.append(
            {
                "region": path.stem[len("region.") :],
                "selection": path.stem,
                "count": s["count"],
                "bbox": s["bbox"],
                "stale": s["stale"],
            }
        )
    return {"regions": rows}


def selections(ws: Workspace) -> dict[str, Any]:
    """List stored selections with staleness."""
    out = []
    for path in sorted(ws.selections_dir.glob("*.json")):
        out.append(sel_mod.summary(ws, sel_mod.load(ws, path.stem)))
    return {"head": ws.head, "selections": out}


def query(ws: Workspace, name: str, limit: int = 300, with_edges: bool = False) -> dict[str, Any]:
    """Vertex table ``(id, x, y, z, nx, ny, nz[, neighbors])`` of a selection (capped)."""
    if limit < 1:
        raise UsageError("--limit must be >= 1")
    mesh = ws.load()
    res = sel_mod.resolve(ws, name, mesh=mesh)
    ids = res.ids
    shown = ids[:limit]
    normals = mesh.vertex_normals(shown) if len(shown) else np.zeros((0, 3))
    nbrs = mesh.neighbors(shown) if with_edges and len(shown) else {}
    columns = ["id", "x", "y", "z", "nx", "ny", "nz"] + (["neighbors"] if with_edges else [])
    rows = []
    for vid, p, n in zip(shown.tolist(), mesh.vertices[shown], normals, strict=True):
        row: list[Any] = [vid, *vec32(p), *[round(float(c), 4) for c in n]]
        if with_edges:
            row.append(nbrs[vid])
        rows.append(row)
    out: dict[str, Any] = {
        "selection": name,
        "revision": ws.head,
        "count": len(ids),
        "returned": len(rows),
        "truncated": len(ids) > limit,
    }
    if res.how != "current":
        out["ids"] = res.how
        out["dropped"] = res.dropped
    return {**out, "columns": columns, "rows": rows}


# --------------------------------------------------------------------------- editing


def transform(
    ws: Workspace,
    *,
    translate: tuple[float, float, float] | None = None,
    rotate: tuple[str, float] | None = None,
    matrix: list[float] | None = None,
    scale: float | None = None,
    frankfort: bool = False,
) -> dict[str, Any]:
    """Rotate, translate and/or uniformly scale the whole mesh (one revision), or move it into
    the Frankfort frame defined by its landmarks. Landmarks move with it."""
    if not frankfort:
        m = transform_matrix(translate=translate, rotate=rotate, matrix=matrix, scale=scale)
        return run_transform(ws, m)
    if any(x is not None for x in (translate, rotate, matrix, scale)):
        raise UsageError("--frankfort takes no other transform options")
    mesh = ws.load()
    m, vault_up = lm.frankfort_matrix(_landmark_points(ws, ws.head, mesh), mesh)
    out = run_transform(ws, m)
    out["frankfort"] = {"vault_up": vault_up}
    if not vault_up:
        out["warning"] = (
            "most of the mesh lies below the Frankfort plane: check that porion_l/porion_r "
            "are on the subject's left/right"
        )
    return out


def edit(
    ws: Workspace, kind: str, raw: Any, full_check: bool = False, allow: str | None = None
) -> dict[str, Any]:
    """Apply one batch of ``move``/``split-edge``/``collapse-edge``/``flip-edge``/``cap-band``/
    ``delete-shell``."""
    return run_edit(ws, kind, raw, full_check, allow)


# --------------------------------------------------------------------------- rendering


def _output_path(ws: Workspace, output: Path | None, stem: str) -> Path:
    if output is not None:
        if output.suffix.lower() != ".png":
            raise UsageError("output image must end in .png")
        return output
    n = 1
    while (path := ws.renders_dir / f"{stem}-{n:03d}.png").exists():
        n += 1
    return path


def _focus(
    ws: Workspace,
    mesh: Mesh,
    rev: int,
    selection: str | None,
    target: tuple[float, float, float] | None,
) -> tuple[FloatArray, FloatArray | None, float, IntArray | None]:
    """Target point, outward direction (or None), natural radius and selection IDs."""
    diag = mesh.diagonal()
    if selection is not None:
        _, ids = sel_mod.resolve_ids(ws, selection, rev)
        if len(ids) == 0:
            raise UsageError(f"selection {selection!r} is empty")
        pts = mesh.vertices[ids]
        center = pts.mean(axis=0) if target is None else np.array(target, dtype=np.float64)
        normal = unit(mesh.vertex_normals(ids).sum(axis=0))
        radius = float(np.sqrt(((pts - center) ** 2).sum(axis=1)).max()) * 1.25
        return center, (normal if normal.any() else None), max(radius, 0.02 * diag), ids
    if target is not None:
        p = np.array(target, dtype=np.float64)
        nearest = int(np.argmin(((mesh.vertices - p) ** 2).sum(axis=1)))
        normal = mesh.vertex_normals(np.array([nearest]))[0]
        return p, normal, 0.08 * diag, None
    lo, hi = mesh.bounds()
    return 0.5 * (lo + hi), None, 0.5 * diag, None


def _fibonacci(n: int) -> FloatArray:
    """``n`` unit directions spread evenly over the sphere."""
    k = np.arange(n) + 0.5
    z = 1 - 2 * k / n
    r = np.sqrt(1 - z * z)
    phi = k * math.pi * (3 - math.sqrt(5))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _auto_view(
    mesh: Mesh,
    center: FloatArray,
    normal: FloatArray | None,
    natural: float,
    ids: IntArray | None,
) -> dict[str, Any]:
    """Pick the direction from which most of 9 sample points near the focus are visible.

    Candidates are 64 directions; ties go to the one closest to the region's normal. If even
    the best one sees under 60 % of the samples, the direction that clipping can clear best is
    used, with ``clip`` just inside the nearest occluder.
    """
    from . import mr

    pool = ids
    if pool is None or not len(pool):
        d2 = ((mesh.vertices - center) ** 2).sum(axis=1)
        pool = np.flatnonzero(d2 <= (0.5 * natural) ** 2)
        if not len(pool):
            pool = np.argsort(d2)[:9]
    pts = mesh.vertices[pool]
    picked = [int(np.argmin(((pts - center) ** 2).sum(axis=1)))]
    dist = ((pts - pts[picked[0]]) ** 2).sum(axis=1)
    while len(picked) < min(9, len(pool)):
        picked.append(int(np.argmax(dist)))
        dist = np.minimum(dist, ((pts - pts[picked[-1]]) ** 2).sum(axis=1))
    samples = pool[picked]
    p, n = mesh.vertices[samples], mesh.vertex_normals(samples)
    dirs = _fibonacci(64)
    eps = 1e-3 * natural
    origins = (p[None, :, :] + eps * dirs[:, None, :]).reshape(-1, 3)
    rays = np.repeat(dirs, len(p), axis=0)
    t = mr.first_hits(mesh, origins, rays).reshape(len(dirs), len(p))
    facing = (dirs @ n.T) > 0.05
    open_ = facing & np.isinf(t)
    tie = 0.01 * (dirs @ normal) if normal is not None else np.zeros(len(dirs))
    best = int(np.argmax(open_.mean(axis=1) + tie))
    out: dict[str, Any] = {"visible": float(open_[best].mean())}
    if out["visible"] < 0.6:
        # Occluders farther from the focus than the samples can be clipped away.
        reach = 1.1 * float(np.sqrt(((p - center) ** 2).sum(axis=1)).max()) + eps
        hit = origins.reshape(len(dirs), len(p), 3) + t[..., None] * dirs[:, None, :]
        far = np.where(np.isinf(t), np.inf, np.sqrt(((hit - center) ** 2).sum(axis=-1)))
        clearable = facing & (far > reach)
        best = int(np.argmax(clearable.mean(axis=1) + tie))
        blockers = far[best][np.isfinite(far[best])]
        if len(blockers):
            out["clip"] = max(0.98 * float(blockers.min()), reach)
        out["visible"] = float(clearable[best].mean())
    az, el = angles_from_direction(dirs[best])
    return {"azimuth": az, "elevation": el, **out}


def _clip_faces(mesh: Mesh, center: FloatArray, radius: float) -> IntArray:
    """Faces whose centroid lies within ``radius`` of ``center`` (the ``--clip`` rule)."""
    c = mesh.vertices[mesh.faces].mean(axis=1)
    return np.flatnonzero(((c - center) ** 2).sum(axis=1) <= radius * radius)


def _clipped(
    mesh: Mesh, center: FloatArray, clip: float | None
) -> tuple[Mesh, IntArray | None, IntArray | None]:
    """``(view mesh, kept face IDs, original vertex IDs)``; the whole mesh when not clipping."""
    if clip is None:
        return mesh, None, None
    if not clip > 0:
        raise UsageError("--clip must be positive")
    keep = _clip_faces(mesh, center, clip)
    if len(keep) == 0:
        raise UsageError(f"no faces within --clip {clip:g} of the focus point")
    sub, vids = mesh.submesh(keep)
    return sub, keep, vids


def render(
    ws: Workspace,
    *,
    mode: RenderMode = "clay",
    view: RenderView = "overview",
    selection: str | None = None,
    target: tuple[float, float, float] | None = None,
    azimuth: float | None = None,
    elevation: float | None = None,
    distance: float | None = None,
    radius: float | None = None,
    against: int | None = None,
    size: int | None = None,
    ticks: bool = False,
    perspective: bool = False,
    clip: float | None = None,
    rev: int | None = None,
    output: Path | None = None,
    compare: int | None = None,
    auto: bool = False,
) -> dict[str, Any]:
    """Render a contact sheet or single view to PNG plus a pickable sidecar JSON.

    ``clip`` keeps only faces within that distance of the focus point (target, selection
    centroid or mesh centre), cutting away whatever would hide the region. ``compare`` puts
    revision ``compare`` (left) beside this one (right) under the same cameras. ``auto`` picks a
    single view of the target from which it is visible, clipping occluders if it must.
    """
    r = ws.resolve(rev)
    mesh = ws.load(r)
    units = ws.config().units
    if mode == "selection" and selection is None:
        raise UsageError("--mode selection needs --selection NAME")
    if perspective and view == "overview":
        raise UsageError("overview sheets are orthographic; use --view view or orbit")
    center, normal, natural, ids = _focus(ws, mesh, r, selection, target)
    chosen: dict[str, Any] = {}
    if auto:
        if selection is None and target is None:
            raise UsageError("--auto needs --target or --selection")
        if azimuth is not None or elevation is not None:
            raise UsageError("--auto chooses the angles; drop --azimuth/--elevation")
        chosen = _auto_view(mesh, center, normal, natural, ids)
        azimuth, elevation, view = chosen["azimuth"], chosen["elevation"], "view"
        size = size or 512
        if clip is None:
            clip = chosen.get("clip")
    view_mesh, keep, vids = _clipped(mesh, center, clip)

    style = rnd.Style(flat=mode == "flat", wire=mode == "wire")
    legend = None
    extra: dict[str, Any] = {}
    if mode == "selection":
        assert ids is not None
        mask = np.zeros(mesh.n_vertices, dtype=bool)
        mask[ids] = True
        face_rgb = np.tile(np.round(np.array(rnd.CLAY) * 255).astype(np.uint8), (mesh.n_faces, 1))
        face_rgb[mask[mesh.faces].any(axis=1)] = rnd.HIGHLIGHT
        style.face_rgb = face_rgb
        style.points = mesh.vertices[ids] if len(ids) <= 5000 else None
    elif mode == "diff":
        if against is None:
            against = ws.meta(r).parent
            if against is None:
                raise UsageError("revision 0 has no parent; pass --against REV")
        values, method = diff_mod.deviation(mesh, ws.load(against))
        vmax = float(np.abs(values).max())
        style.vertex_rgb = rnd.diverging_rgb(values / vmax if vmax > 0 else values)
        caption = (
            f"signed deviation vs rev {against} ({method.replace('_', ' ')}): "
            "red = outward, blue = inward"
        )
        legend = rnd.Legend(vmax=vmax, caption=caption, units=units)
        extra = {"against": against, "method": method, "max_abs_deviation": vmax}
    if clip is not None and keep is not None and vids is not None:
        if style.face_rgb is not None:
            style.face_rgb = style.face_rgb[keep]
        if style.vertex_rgb is not None:
            style.vertex_rgb = style.vertex_rgb[vids]
        if style.points is not None:
            inside = ((style.points - center) ** 2).sum(axis=1) <= clip * clip
            style.points = style.points[inside]
        extra["clip"] = {"center": center.tolist(), "radius": clip}

    if azimuth is not None or elevation is not None:
        az, el = azimuth or 0.0, elevation or 0.0
    elif normal is not None and view != "overview":
        az, el = angles_from_direction(normal)
    else:
        az, el = 0.0, 0.0
    if distance is not None:
        half = half_height_from_distance(distance)
    else:
        half = radius if radius is not None else natural

    if view == "overview":
        tile = size or 512
        cams = rnd.overview_cameras(view_mesh, tile)
        cols = 3
    elif view == "orbit":
        tile = size or 384
        cams = rnd.orbit_cameras(
            view_mesh, center, az, el, half_height_for(half, tile, tile), tile, not perspective
        )
        cols = 3
    else:
        tile = size or 800
        cams = rnd.single_camera(
            view_mesh,
            center,
            az,
            el,
            half_height_for(half, tile, tile),
            tile,
            tile,
            not perspective,
        )
        cols = 1
    tiles = rnd.render_tiles(view_mesh, cams, style)
    header = (
        f"meshctl rev {r} | {mode} | {view}"
        + (f" | selection {selection}" if selection else "")
        + (f" | clip {clip:g} {units}" if clip is not None else "")
    )
    shown = tiles
    if compare is not None:
        c = ws.resolve(compare)
        ref_mesh, _, _ = _clipped(ws.load(c), center, clip)
        plain = rnd.Style(flat=style.flat, wire=style.wire)
        ref_tiles = rnd.render_tiles(ref_mesh, cams, plain)
        shown = []
        for old, new in zip(ref_tiles, tiles, strict=True):
            shown.append(rnd.Tile(old.name, f"rev {c} | {old.label}", old.camera, old.image))
            shown.append(rnd.Tile(new.name, f"rev {r} | {new.label}", new.camera, new.image))
        cols = 2
        header += f" | left rev {c}, right rev {r}"
        extra["compare"] = c
    image, all_viewports = rnd.compose(shown, cols, header, units, ticks, legend)
    viewports = all_viewports if compare is None else all_viewports[1::2]
    if chosen:
        extra["auto"] = chosen
    path = _output_path(ws, output, f"{view}-{mode}-r{r}")
    meta_path = rnd.save_with_sidecar(
        image,
        path,
        {
            "kind": "render",
            "revision": r,
            "mode": mode,
            "view": view,
            "units": units,
            "selection": selection,
            **extra,
            "tiles": rnd.tiles_sidecar(tiles, viewports),
        },
    )
    return {
        "image": str(path.resolve()),
        "meta": str(meta_path.resolve()),
        "revision": r,
        "mode": mode,
        "view": view,
        "width": image.width,
        "height": image.height,
        "tiles": [
            {"name": t.name, "viewport": vp, "pixel_size": t.camera.pixel_size()}
            for t, vp in zip(tiles, viewports, strict=True)
        ],
        **extra,
    }


def render_ids(
    ws: Workspace,
    name: str,
    *,
    max_vertices: int = 200,
    azimuth: float | None = None,
    elevation: float | None = None,
    size: int = 1024,
    clip: float | None = None,
    rev: int | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    """Zoomed wireframe of a small selection with each visible vertex labelled by ID.

    ``clip`` keeps only faces within that distance of the selection centroid.
    """
    r = ws.resolve(rev)
    mesh = ws.load(r)
    _, ids = sel_mod.resolve_ids(ws, name, r)
    if len(ids) == 0:
        raise UsageError(f"selection {name!r} is empty")
    if len(ids) > max_vertices:
        raise UsageError(
            f"selection {name!r} has {len(ids)} vertices; render-ids is capped at "
            f"{max_vertices} (shrink the selection or pass --max)"
        )
    pts = mesh.vertices[ids]
    if azimuth is not None or elevation is not None:
        to_cam, up = direction_from_angles(azimuth or 0.0, elevation or 0.0)
    else:
        to_cam = unit(mesh.vertex_normals(ids).sum(axis=0))
        if not to_cam.any():
            to_cam = np.array([0.0, -1.0, 0.0])
        up = safe_up(to_cam, np.array([0.0, 0.0, 1.0]))
    fids = mesh.faces_touching(ids)
    ring = mesh.faces[fids]
    elen = np.linalg.norm(mesh.vertices[ring] - mesh.vertices[np.roll(ring, 1, axis=1)], axis=2)
    center = pts.mean(axis=0)
    view_mesh, _, _ = _clipped(mesh, center, clip)
    clr = rnd.clearance(view_mesh, center)
    cam = fit_camera(pts, to_cam, up, size, size, clr, margin=0.35)
    cam.parallel_scale = max(cam.parallel_scale, 2.5 * float(elen.mean()))
    tiles = rnd.render_tiles(
        view_mesh,
        [("ids", f"selection {name}: {len(ids)} vertices", cam)],
        rnd.Style(wire=True),
        want_depth=True,
    )
    tile = tiles[0]
    u, v, z = cam.project(pts)
    depth = tile.depth
    assert depth is not None
    tol = max(6.0 * cam.pixel_size(), 1e-9 * mesh.diagonal())
    visible = np.zeros(len(ids), dtype=bool)
    for k in range(len(ids)):
        iu, iv = int(math.floor(u[k])), int(math.floor(v[k]))
        if 0 <= iu < size and 0 <= iv < size:
            win = depth[max(iv - 1, 0) : iv + 2, max(iu - 1, 0) : iu + 2]
            visible[k] = z[k] <= float(win.min()) + tol
    header = f"meshctl rev {r} | render-ids | selection {name}"
    image, viewports = rnd.compose(tiles, 1, header, ws.config().units, False)
    x0, y0 = viewports[0][:2]
    vis = np.flatnonzero(visible)
    rnd.draw_id_labels(
        image, [(x0 + float(u[k]), y0 + float(v[k])) for k in vis], [int(ids[k]) for k in vis]
    )
    path = _output_path(ws, output, f"ids-{name}-r{r}")
    labels = [
        {
            "id": int(i),
            "u": round(x0 + float(uu), 1),
            "v": round(y0 + float(vv), 1),
            "visible": bool(vis_),
        }
        for i, uu, vv, vis_ in zip(ids, u, v, visible, strict=True)
    ]
    meta_path = rnd.save_with_sidecar(
        image,
        path,
        {
            "kind": "render",
            "revision": r,
            "mode": "wire",
            "view": "render-ids",
            "units": ws.config().units,
            "selection": name,
            **({"clip": {"center": center.tolist(), "radius": clip}} if clip is not None else {}),
            "tiles": rnd.tiles_sidecar(tiles, viewports),
            "labels": labels,
        },
    )
    return {
        "image": str(path.resolve()),
        "meta": str(meta_path.resolve()),
        "revision": r,
        "count": int(len(ids)),
        "visible": [int(i) for i in ids[visible]],
        "hidden": [int(i) for i in ids[~visible]],
        "pixel_size": cam.pixel_size(),
    }


def _slice_frame(
    axis: str | None, normal: tuple[float, float, float] | None
) -> tuple[FloatArray, FloatArray, FloatArray, str]:
    """Plane normal plus in-image axes ``(n, u, v, description)``."""
    if (axis is None) == (normal is None):
        raise UsageError("give exactly one of --axis or --normal")
    presets = {
        "x": ((1, 0, 0), (1, 0, 0), (0, 0, 1)),
        "y": ((0, 1, 0), (0, -1, 0), (0, 0, 1)),
        "z": ((0, 0, 1), (0, 0, 1), (0, 1, 0)),
    }
    if axis is not None:
        n, to_cam, up = (np.array(a, dtype=np.float64) for a in presets[axis])
    else:
        n = unit(np.array(normal, dtype=np.float64))
        if not n.any():
            raise UsageError("--normal must be non-zero")
        to_cam, up = n, safe_up(n, np.array([0.0, 0.0, 1.0]))
    fwd = -to_cam
    u_axis = unit(cross(fwd, up))
    v_axis = cross(u_axis, fwd)
    names = {0: "X", 1: "Y", 2: "Z"}

    def describe(a: FloatArray) -> str:
        i = int(np.argmax(np.abs(a)))
        if abs(abs(a[i]) - 1) < 1e-12:
            return ("+" if a[i] > 0 else "-") + names[i]
        return "(" + ", ".join(f"{c:.3f}" for c in a) + ")"

    frame = f"normal {describe(n)}, u = {describe(u_axis)}, v = {describe(v_axis)}"
    return n, u_axis, v_axis, frame


def slice_(
    ws: Workspace,
    *,
    axis: str | None = None,
    normal: tuple[float, float, float] | None = None,
    through: tuple[float, float, float] | None = None,
    selection: str | None = None,
    extent: float | None = None,
    size: int = 1024,
    rev: int | None = None,
    output: Path | None = None,
) -> dict[str, Any]:
    """Render the planar cross-section through a point as a filled 2D profile."""
    r = ws.resolve(rev)
    mesh = ws.load(r)
    units = ws.config().units
    n, ua, va, frame = _slice_frame(axis, normal)
    origin, _, _, _ = _focus(ws, mesh, r, selection, through)
    segs, _, keys = rnd.plane_section(mesh, origin, n)
    if len(segs) == 0:
        raise UsageError("the plane does not intersect the mesh")
    pu, pv = segs @ ua, segs @ va  # (k, 2) each
    ou, ov = float(origin @ ua), float(origin @ va)
    if extent is not None:
        if extent <= 0:
            raise UsageError("--extent must be positive")
        umin, umax, vmin, vmax = ou - extent / 2, ou + extent / 2, ov - extent / 2, ov + extent / 2
    else:
        umin, umax, vmin, vmax = pu.min(), pu.max(), pv.min(), pv.max()
        pad = 0.06 * max(umax - umin, vmax - vmin, 1e-9)
        umin, umax, vmin, vmax = umin - pad, umax + pad, vmin - pad, vmax + pad
    left, top, right, bottom = 64, rnd.HEADER_H + 8, 16, 40
    draw_w, draw_h = size - left - right, size - top - bottom
    scale = min(draw_w / (umax - umin), draw_h / (vmax - vmin))
    cu, cv = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
    umin, vmax = cu - draw_w / 2 / scale, cv + draw_h / 2 / scale

    def to_px(uu: Any, vv: Any) -> tuple[Any, Any]:
        return left + (uu - umin) * scale, top + (vmax - vv) * scale

    img = Image.new("RGB", (size, size), rnd.BG)
    px, py = to_px(pu, pv)
    fill = Image.fromarray(rnd.even_odd_mask(px, py, size, size))
    material = tuple(int(c * 255 * 0.8) for c in rnd.CLAY)
    img.paste(Image.new("RGB", (size, size), material), mask=fill)
    draw = ImageDraw.Draw(img)
    step = rnd.nice_length((umax - umin) / 6)
    f = rnd.font(11)
    for g in np.arange(math.ceil(umin / step) * step, umin + draw_w / scale, step):
        x, _ = to_px(g, 0)
        draw.line((x, top, x, top + draw_h), fill=(70, 76, 88), width=1)
        draw.text((x - 12, top + draw_h + 4), rnd.fmt_len(round(g, 9)), font=f, fill=rnd.TEXT)
    for g in np.arange(math.ceil((vmax - draw_h / scale) / step) * step, vmax, step):
        _, y = to_px(0, g)
        draw.line((left, y, left + draw_w, y), fill=(70, 76, 88), width=1)
        draw.text((4, y - 7), rnd.fmt_len(round(g, 9)), font=f, fill=rnd.TEXT)
    x0, y0 = to_px(pu[:, 0], pv[:, 0])
    x1, y1 = to_px(pu[:, 1], pv[:, 1])
    for a, b, c, d in zip(x0, y0, x1, y1, strict=True):
        draw.line((a, b, c, d), fill=(255, 196, 90), width=2)
    tx, ty = to_px(ou, ov)
    draw.line((tx - 9, ty, tx + 9, ty), fill=(90, 220, 255), width=2)
    draw.line((tx, ty - 9, tx, ty + 9), fill=(90, 220, 255), width=2)
    draw.rectangle((left, top, left + draw_w, top + draw_h), outline=(120, 126, 138))
    offset = float(origin @ n)
    draw.text(
        (6, 4),
        f"meshctl rev {r} | slice | {frame} | plane offset {offset:.6g} {units}",
        font=rnd.font(13),
        fill=rnd.TEXT,
    )
    draw.text(
        (left + draw_w - 140, top + draw_h + 20),
        f"grid {rnd.fmt_len(step)} {units}",
        font=f,
        fill=rnd.TEXT,
    )
    # legend: the fill colour is the solid, the background is outside
    lx, ly = left, top + draw_h + 22
    draw.rectangle((lx, ly, lx + 10, ly + 10), fill=material, outline=rnd.TEXT)
    draw.text((lx + 14, ly - 1), "solid", font=f, fill=rnd.TEXT)
    draw.rectangle((lx + 56, ly, lx + 66, ly + 10), fill=rnd.BG, outline=rnd.TEXT)
    draw.text((lx + 70, ly - 1), "outside", font=f, fill=rnd.TEXT)
    path = _output_path(ws, output, f"slice-r{r}")
    seg_len = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
    meta_path = rnd.save_with_sidecar(
        img,
        path,
        {
            "kind": "slice",
            "revision": r,
            "units": units,
            "plane": {
                "origin": origin.tolist(),
                "normal": n.tolist(),
                "u_axis": ua.tolist(),
                "v_axis": va.tolist(),
            },
            "mapping": {
                "left": left,
                "top": top,
                "u_min": umin,
                "v_max": vmax,
                "px_per_unit": scale,
            },
        },
    )
    return {
        "image": str(path.resolve()),
        "meta": str(meta_path.resolve()),
        "revision": r,
        "plane": {"origin": vec32(origin), "normal": n.tolist(), "frame": frame},
        "segments": int(len(segs)),
        "loops": len(rnd.chain_loops(keys)),
        "contour_length": float(seg_len.sum()),
        "bounds_uv": {
            "u": [float(pu.min()), float(pu.max())],
            "v": [float(pv.min()), float(pv.max())],
        },
        "px_per_unit": scale,
    }


# --------------------------------------------------------------------------- picking


def _face_hit_info(mesh: Mesh, face: int, point: FloatArray) -> dict[str, Any]:
    tri = mesh.faces[face]
    corners = mesh.vertices[tri]
    k = int(np.argmin(((corners - point) ** 2).sum(axis=1)))
    c = cross(corners[1] - corners[0], corners[2] - corners[0])
    return {
        "point": [float(x) for x in point],
        "face": int(face),
        "vertex": int(tri[k]),
        "vertex_point": vec32(corners[k]),
        "vertex_distance": float(np.linalg.norm(corners[k] - point)),
        "normal": [round(float(x), 5) for x in unit(c)],
    }


def pick(ws: Workspace, meta_path: Path, coords: list[float]) -> dict[str, Any]:
    """Map image pixels (from a render or slice sidecar) back to mesh surface points."""
    if len(coords) == 0 or len(coords) % 2:
        raise UsageError("pass pixel coordinates as pairs: U V [U V ...]")
    if not meta_path.is_file():
        raise NotFoundError(f"render metadata not found: {meta_path}")
    meta = json.loads(meta_path.read_text())
    rev = int(meta["revision"])
    mesh = ws.load(rev)
    pixels = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    out: dict[str, Any] = {"revision": rev, "picks": []}
    if rev != ws.head:
        out["warning"] = f"image shows revision {rev}; head is {ws.head}"
    if meta.get("kind") == "slice":
        plane, mp = meta["plane"], meta["mapping"]
        origin, n = np.array(plane["origin"]), np.array(plane["normal"])
        ua, va = np.array(plane["u_axis"]), np.array(plane["v_axis"])
        segs, fids, _ = rnd.plane_section(mesh, origin, n)
        su, sv = segs @ ua, segs @ va
        for u, v in pixels:
            pu = mp["u_min"] + (u + 0.5 - mp["left"]) / mp["px_per_unit"]
            pv = mp["v_max"] - (v + 0.5 - mp["top"]) / mp["px_per_unit"]
            p3 = origin + (pu - origin @ ua) * ua + (pv - origin @ va) * va
            du, dv = su[:, 1] - su[:, 0], sv[:, 1] - sv[:, 0]
            ll = du * du + dv * dv
            t = np.clip(
                ((pu - su[:, 0]) * du + (pv - sv[:, 0]) * dv) / np.where(ll > 0, ll, 1), 0, 1
            )
            d2 = (su[:, 0] + t * du - pu) ** 2 + (sv[:, 0] + t * dv - pv) ** 2
            k = int(np.argmin(d2))
            q = segs[k, 0] + t[k] * (segs[k, 1] - segs[k, 0])
            out["picks"].append(
                {
                    "pixel": [u, v],
                    "plane_point": p3.tolist(),
                    "contour_distance": float(math.sqrt(d2[k])),
                    **_face_hit_info(mesh, int(fids[k]), q),
                }
            )
        return out
    clip = meta.get("clip")
    faces = (
        np.arange(mesh.n_faces)
        if clip is None
        else _clip_faces(mesh, np.array(clip["center"]), float(clip["radius"]))
    )
    caster = RayCaster(mesh.vertices, mesh.faces[faces])
    for u, v in pixels:
        tile = next(
            (
                t
                for t in meta["tiles"]
                if t["viewport"][0] <= u < t["viewport"][0] + t["viewport"][2]
                and t["viewport"][1] <= v < t["viewport"][1] + t["viewport"][3]
            ),
            None,
        )
        if tile is None:
            out["picks"].append({"pixel": [u, v], "hit": False, "reason": "outside every tile"})
            continue
        cam = Camera.from_dict(tile["camera"])
        x0, y0 = tile["viewport"][:2]
        origin, direction = cam.ray(u - x0 + 0.5, v - y0 + 0.5)
        hit = caster.cast(origin, direction)
        entry: dict[str, Any] = {"pixel": [u, v], "tile": tile["name"]}
        if hit is None:
            out["picks"].append({**entry, "hit": False, "reason": "background"})
            continue
        t, face = hit
        face = int(faces[face])
        point = origin + t * direction
        out["picks"].append(
            {
                **entry,
                "hit": True,
                **_face_hit_info(mesh, face, point),
                "pixel_size": cam.pixel_size(),
            }
        )
    return out


# --------------------------------------------------------------------------- find / report

FIND_DEFAULTS: dict[str, dict[str, float | None]] = {
    "shells": {"min_volume": None},
    "handles": {"max_length": 20.0, "max_girth": None},
    "pockets": {"width": 1.0},
    "thin": {"minimum": 0.8},
    "slivers": {"angle": 10.0, "edge": None},
    "creases": {"angle": 60.0},
}


def _r(obj: Any) -> Any:
    """Round floats to 4 decimals (find/report output is for reading, not for coordinates)."""
    if isinstance(obj, dict):
        return {k: _r(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_r(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 4)
    return obj


def _restriction(
    ws: Workspace,
    mesh: Mesh,
    within: str | None,
    sphere: tuple[float, float, float, float] | None,
) -> np.ndarray | None:
    mask = None
    if within is not None:
        mask = np.zeros(mesh.n_vertices, dtype=bool)
        mask[sel_mod.resolve(ws, within, mesh=mesh).ids] = True
    if sphere is not None:
        if sphere[3] <= 0:
            raise UsageError("sphere radius must be positive")
        near = ((mesh.vertices - np.array(sphere[:3])) ** 2).sum(axis=1) <= sphere[3] ** 2
        mask = near if mask is None else mask & near
    return mask


def _tunnels(ws: Workspace, rev: int, mesh: Mesh, max_length: float) -> IntArray:
    """Tunnel band faces of ``rev`` (cached: detection takes seconds on large meshes)."""
    path = ws.rev_file(rev, f"tunnels_{max_length:g}.npy")
    if path.is_file():
        return np.load(path).astype(np.int64)
    from . import mr

    faces = mr.tunnel_faces(mesh, max_length)
    np.save(path, faces.astype(np.int32))
    return faces


def _thickness(mesh: Mesh) -> FloatArray:
    from . import mr

    return mr.ray_thickness(mesh)


def _clearance(mesh: Mesh, width: float) -> FloatArray:
    from . import mr

    return mr.clearance(mesh, 0.5 * width)


def find(
    ws: Workspace,
    kind: str,
    *,
    limit: int = 10,
    all_items: bool = False,
    within: str | None = None,
    sphere: tuple[float, float, float, float] | None = None,
    **options: float | None,
) -> dict[str, Any]:
    """Rank one kind of defect on the head and save each listed item as ``find.<kind>.<n>``."""
    if kind not in an.KINDS:
        raise UsageError(f"unknown kind {kind!r}; use one of {', '.join(an.KINDS)}")
    given = {k for k, v in options.items() if v is not None}
    foreign = given - set(FIND_DEFAULTS[kind])
    if foreign:
        flags = ", ".join("--" + k.replace("_", "-").replace("minimum", "min") for k in foreign)
        raise UsageError(f"find {kind} does not take {flags}")
    if limit < 1:
        raise UsageError("--limit must be >= 1")
    p = {**FIND_DEFAULTS[kind], **{k: options[k] for k in given}}
    t0 = time.perf_counter()
    rev = ws.head
    mesh = ws.load(rev)
    restrict = _restriction(ws, mesh, within, sphere)
    if kind == "shells":
        items = an.find_shells(mesh, restrict, p["min_volume"])
    elif kind == "handles":
        assert p["max_length"] is not None
        items = an.find_handles(mesh, _tunnels(ws, rev, mesh, p["max_length"]), restrict)
        if p["max_girth"] is not None:
            items = [f for f in items if f.metrics["girth"] <= p["max_girth"]]
    elif kind == "pockets":
        assert p["width"] is not None
        items = an.find_pockets(mesh, _clearance(mesh, p["width"]), p["width"], restrict)
    elif kind == "thin":
        assert p["minimum"] is not None
        items = an.find_thin(mesh, _thickness(mesh), p["minimum"], restrict)
    elif kind == "slivers":
        assert p["angle"] is not None
        items = an.find_slivers(mesh, p["angle"], p["edge"], restrict)
    else:
        assert p["angle"] is not None
        items = an.find_creases(mesh, p["angle"], restrict)
    listed = items if all_items else items[:limit]
    splitter = an.ShellSplitter(mesh) if kind == "handles" and listed else None
    named = _region_ids(ws, mesh)
    for old in ws.selections_dir.glob(f"find.{kind}.*.json"):
        old.unlink()
    rows = []
    for n, f in enumerate(listed, 1):
        an.detail(mesh, f, splitter)
        pts = mesh.vertices[mesh.faces[f.faces]].reshape(-1, 3)
        row: dict[str, Any] = {"n": n}
        name = f"find.{kind}.{n}"
        if f.vertices is not None:
            sel_mod.save(ws, name, mesh, f.vertices, [sel_mod.SelectOp(kind="found")])
            row["selection"] = name
            row["vertices"] = len(f.vertices)
        row.update(
            centroid=pts.mean(axis=0).tolist(),
            bbox=[pts.min(axis=0).tolist(), pts.max(axis=0).tolist()],
            faces=len(f.faces),
            **f.metrics,
        )
        if named:
            inside = f.vertices if f.vertices is not None else np.unique(mesh.faces[f.faces])
            row["region"] = _regions_of(inside, named)
        if f.next:
            row["next"] = "meshctl " + f.next.replace("{sel}", name)
        rows.append(_r(row))
    return {
        "kind": kind,
        "revision": rev,
        "params": {k: v for k, v in p.items() if v is not None},
        "count": len(items),
        "returned": len(rows),
        "items": rows,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def _report_core(ws: Workspace, rev: int, mesh: Mesh) -> dict[str, Any]:
    shells = an.find_shells(mesh, None, None)
    handles = an.find_handles(mesh, _tunnels(ws, rev, mesh, 20.0), None)
    pockets = an.find_pockets(mesh, _clearance(mesh, 1.0), 1.0, None)
    thick = _thickness(mesh)
    va = an.vertex_areas(mesh)
    creases = an.find_creases(mesh, 60.0, None)
    return {
        "shells": {"count": len(shells), "debris": sum(f.metrics["debris"] for f in shells)},
        "handles": {"count": len(handles), "max_length": 20.0},
        "pockets": {
            "count": len(pockets),
            "area": sum(f.metrics["area"] for f in pockets),
            "width": 1.0,
        },
        "thin": {"pct_area": float(va[thick < 0.8].sum() / va.sum() * 100), "minimum": 0.8},
        "creases": {
            "count": len(creases),
            "length": sum(f.metrics["length"] for f in creases),
            "angle": 60.0,
        },
        "quality": an.quality(mesh),
    }


def _deviation(ws: Workspace, rev: int, mesh: Mesh, reference: int) -> dict[str, Any]:
    key = f"deviation_{reference}"
    cached = ws.stats(rev).get(key)
    if cached is not None:
        return cached
    from . import mr

    ref = ws.load(reference)

    def summary(d: FloatArray) -> dict[str, float]:
        a = np.abs(d)
        return {
            "max": float(a.max()),
            "mean": float(a.mean()),
            "p95": float(np.percentile(a, 95)),
            "max_out": float(max(d.max(), 0.0)),
            "max_in": float(max(-d.min(), 0.0)),
        }

    out = {
        "reference": reference,
        "head_to_reference": summary(mr.signed_distances(ref, mesh.vertices)),
        "reference_to_head": summary(mr.signed_distances(mesh, ref.vertices)),
    }
    ws.update_stats(rev, **{key: out})
    return out


def report(
    ws: Workspace, reference: int | None = None, out_dir: Path | None = None
) -> dict[str, Any]:
    """One-call overview of the head: validity, size, defects, triangle quality, deviation.

    ``out_dir`` also writes a QA package there: ``report.json``, ``report.md`` (checks, deviation
    histogram, repairs, landmarks, measurements, history) and ``deviation.png``.
    """
    if out_dir is not None and reference is None:
        reference = 0
    t0 = time.perf_counter()
    rev = ws.head
    stats = ws.stats(rev)
    mesh = ws.load(rev)
    core = stats.get("report")
    if core is None:
        core = _r(_report_core(ws, rev, mesh))
        ws.update_stats(rev, report=core)
    known = stats.get("validation") or {}
    out: dict[str, Any] = {
        "revision": rev,
        "validation": {"valid": known.get("valid"), "scope": known.get("scope", "unknown")},
        "info": _r({k: v for k, v in info(ws, rev).items() if k not in ("revision", "head")}),
        **core,
    }
    named = _region_ids(ws, mesh)
    if named:
        per: dict[str, int] = {}
        for band in an.face_clusters(mesh.faces, _tunnels(ws, rev, mesh, 20.0)):
            for name in _regions_of(np.unique(mesh.faces[band]), named):
                per[name] = per.get(name, 0) + 1
        out["handles"] = {**out["handles"], "by_region": per}
    if known.get("valid") is None:
        out["validation"]["hint"] = "run `meshctl validate` once to record full validity"
    if reference is not None:
        out["deviation"] = _r(_deviation(ws, rev, mesh, ws.resolve(reference)))
    if out_dir is not None:
        assert reference is not None
        out["package"] = _qa_package(ws, rev, mesh, ws.resolve(reference), out, out_dir)
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def _repairs(ws: Workspace, rev: int) -> list[dict[str, Any]]:
    """Every revision on the path to ``rev`` with how far it moved the surface."""
    from . import mr

    chain = list(reversed(ws.ancestors(rev)))
    rows = []
    prev = ws.load(chain[0])
    for r in chain[1:]:
        meta = ws.meta(r)
        cur = ws.load(r)
        disp = None
        if meta.command != "transform":
            disp = float(np.abs(mr.signed_distances(prev, cur.vertices)).max())
        seeds = [meta.args[k] for k in ("seed_a", "seed_b") if k in meta.args]
        rows.append(
            {
                "rev": r,
                "command": meta.command,
                "region": meta.args.get("selection") or " | ".join(seeds) or None,
                "summary": _summary(meta),
                "max_displacement": disp,
            }
        )
        prev = cur
    return rows


def _qa_package(
    ws: Workspace, rev: int, mesh: Mesh, ref: int, rep: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    from . import mr

    out_dir.mkdir(parents=True, exist_ok=True)
    hist = None
    image = None
    if ref != rev:
        hist = qa.histogram(mr.signed_distances(ws.load(ref), mesh.vertices))
        render(ws, mode="diff", against=ref, rev=rev, output=out_dir / "deviation.png")
        image = "deviation.png"
    points = _landmark_points(ws, rev, mesh)
    marks = {n: {"point": p.tolist()} for n, p in points.items()}
    measures = lm.measurements(points)
    repairs = _repairs(ws, rev)
    history = log(ws)["revisions"]
    data = {
        **rep,
        "repairs": repairs,
        "landmarks": marks,
        "measurements": measures,
        "deviation_histogram": hist,
    }
    (out_dir / "report.json").write_text(json.dumps(_r(data), indent=1))
    text = qa.markdown(
        rep,
        units=ws.config().units,
        histogram=hist,
        repairs=repairs,
        landmarks=marks,
        measures=measures,
        history=history,
        image=image,
    )
    (out_dir / "report.md").write_text(text)
    files = ["report.json", "report.md"] + ([image] if image else [])
    return {"dir": str(out_dir.resolve()), "files": files}


# --------------------------------------------------------------------------- landmarks


def _landmark_points(ws: Workspace, rev: int, mesh: Mesh) -> dict[str, FloatArray]:
    return {n: np.array(m["point"]) for n, m in lm.resolve(ws, rev, mesh).items()}


def landmark_set(ws: Workspace, name: str, at: tuple[float, float, float]) -> dict[str, Any]:
    """Snap a point to the head surface and store it as landmark ``name``."""
    return lm.set_landmark(ws, name, at)


def landmark_list(ws: Workspace) -> dict[str, Any]:
    """Landmarks on the head (carried through transforms, snapped to the surface)."""
    rev = ws.head
    marks = lm.resolve(ws, rev, ws.load(rev))
    return {
        "revision": rev,
        "landmarks": marks,
        "missing_standard": [n for n in lm.STANDARD if n not in marks],
    }


def landmark_rm(ws: Workspace, name: str) -> dict[str, Any]:
    lm.remove_landmark(ws, name)
    return {"removed": name}


def landmark_export(ws: Workspace, output: Path, coordinate_system: str = "LPS") -> dict[str, Any]:
    """Write the head's landmarks as a 3D Slicer point list (``.mrk.json``).

    ``coordinate_system`` names the system the mesh coordinates are in (Slicer reads it).
    """
    rev = ws.head
    points = _landmark_points(ws, rev, ws.load(rev))
    if not points:
        raise NotFoundError("no landmarks to export; set some with `meshctl landmark set`")
    data = lm.slicer_markups(points, coordinate_system, ws.config().units)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=1))
    return {"output": str(output.resolve()), "revision": rev, "landmarks": len(points)}


def measure(ws: Workspace, between: tuple[str, str] | None = None) -> dict[str, Any]:
    """Standard craniometric distances from the landmarks present, or one ``between`` pair."""
    rev = ws.head
    points = _landmark_points(ws, rev, ws.load(rev))
    if between is not None:
        missing = [n for n in between if n not in points]
        if missing:
            raise NotFoundError(f"landmark(s) not set: {', '.join(missing)}")
        a, b = between
        return {
            "revision": rev,
            "between": [a, b],
            "distance": float(np.linalg.norm(points[a] - points[b])),
        }
    return {
        "revision": rev,
        "units": ws.config().units,
        "measurements": lm.measurements(points),
        "unavailable": {
            k: [n for n in pair if n not in points]
            for k, pair in lm.MEASUREMENTS.items()
            if any(n not in points for n in pair)
        },
    }


def lock(
    ws: Workspace,
    max_deviation: float | None = None,
    reference: int | None = None,
    protect: list[str] | None = None,
    off: bool = False,
) -> dict[str, Any]:
    """Show, set (``max_deviation``) or clear (``off``) the anatomy lock."""
    if off:
        if max_deviation is not None or reference is not None or protect:
            raise UsageError("--off takes no other options")
        clear_lock(ws)
        return {"lock": None}
    if max_deviation is None:
        if reference is not None or protect:
            raise UsageError("--reference and --protect need --max-deviation")
        current = ws.config().lock
        return {"lock": current.model_dump() if current else None}
    return {"lock": set_lock(ws, max_deviation, reference, protect or []).model_dump()}
