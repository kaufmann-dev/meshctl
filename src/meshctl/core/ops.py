"""Operators: multi-step MeshLib algorithms that each commit one revision.

An operator plans its work on the head mesh: it resolves its region, checks preconditions and
lists *recipes*, ways to build the candidate from the gentlest to the most forceful. Each recipe
is tried in turn until one passes the validity gate. The winner must then change genus and
shell count as expected, respect ``--max-deviation`` and the lock, and is committed.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import analyze as an
from . import selection as sel_mod
from . import validate
from .edits import EditOutcome, gate, inferred_validation
from .errors import EditRejectedError, UsageError
from .lock import check_lock, max_surface_deviation
from .mesh import IndexArray, IntArray, Mesh
from .workspace import Workspace


@dataclass
class Candidate:
    """One recipe's result: the new mesh and the parent vertices it set out to change."""

    mesh: Mesh
    old_to_new: IntArray | None  # None: same vertex IDs (positions may differ)
    target: IndexArray
    info: dict[str, Any] = field(default_factory=dict)


Recipe = Callable[[Mesh], Candidate]
Allowed = Callable[[int, int], bool]  # (genus delta, shell delta) -> acceptable?


@dataclass
class Plan:
    recipes: list[Recipe]
    allowed: Allowed
    expected: str
    reason: str = "unexpected_topology"
    hint: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


def _face_keys(faces: IndexArray, n: int) -> np.ndarray:
    """Orientation-preserving face keys (rotated to start at the smallest ID), as complex
    numbers so that ``isin`` compares all three IDs exactly."""
    f = np.asarray(faces, dtype=np.int64)
    r = np.argmin(f, axis=1)
    g = np.take_along_axis(f, (r[:, None] + np.arange(3)) % 3, axis=1)
    return (g[:, 0] * n + g[:, 1]).astype(np.float64) + 1j * g[:, 2].astype(np.float64)


def outcome_of(parent: Mesh, cand: Candidate) -> EditOutcome:
    """Describe a candidate as an edit: which vertices moved, appeared or changed faces."""
    child = cand.mesh
    n0, n1 = parent.n_vertices, child.n_vertices
    o2n = np.arange(n0) if cand.old_to_new is None else cand.old_to_new
    alive = o2n >= 0
    born = np.ones(n1, dtype=bool)
    born[o2n[alive]] = False
    surv = np.flatnonzero(alive)
    moved = surv[np.any(parent.vertices[surv] != child.vertices[o2n[surv]], axis=1)]
    pf = o2n[parent.faces]
    whole = (pf >= 0).all(axis=1)
    kp, kc = _face_keys(pf[whole], n1), _face_keys(child.faces, n1)
    gone, added = ~np.isin(kp, kc), ~np.isin(kc, kp)
    dead = pf[~whole]
    touched = np.unique(
        np.concatenate(
            [
                o2n[moved],
                np.flatnonzero(born),
                pf[whole][gone].ravel(),
                dead[dead >= 0],
                child.faces[added].ravel(),
            ]
        )
    ).astype(np.int64)
    remapped = not (n0 == n1 and np.array_equal(o2n, np.arange(n0)))
    return EditOutcome(
        mesh=child,
        affected_faces=child.faces_touching(touched),
        topology_changed=bool((~whole).any() or gone.any() or added.any()),
        ids_remapped=remapped,
        info=cand.info,
        touched=touched,
        old_to_new=o2n if remapped else None,
    )


def _genus(mesh: Mesh, shells: int) -> int:
    chi = mesh.n_vertices - mesh.n_faces // 2  # closed: E = 3F/2
    return (2 * shells - chi) // 2


def run_operator(
    ws: Workspace,
    name: str,
    args: dict[str, Any],
    build: Callable[[Mesh], Plan],
    *,
    full_check: bool = False,
    max_deviation: float | None = None,
) -> dict[str, Any]:
    """Plan, try recipes until one is valid, check expectations and the lock, commit."""
    t0 = time.perf_counter()
    head = ws.head
    parent = ws.load(head)
    plan = build(parent)
    prior = ws.shell_state(head, parent)
    tried: list[dict[str, Any]] = []
    for attempt, recipe in enumerate(plan.recipes, 1):
        try:
            cand = recipe(parent)
        except (RuntimeError, ValueError) as exc:
            tried.append({"attempt": attempt, "error": str(exc)})
            continue
        out = outcome_of(parent, cand)
        if not len(out.touched):
            tried.append({"attempt": attempt, "unchanged": True})
            continue
        report = gate(out, full_check, parent, prior)
        if report.valid:
            break
        tried.append({"attempt": attempt, "invalid": report.summary()})
    else:
        if all(t.get("unchanged") for t in tried):
            raise EditRejectedError(
                f"{name} changed nothing, no revision written",
                {"reason": "no_change", "attempts": tried},
            )
        last = tried[-1].get("invalid") or tried[-1].get("error") or "no change"
        raise EditRejectedError(
            f"{name} found no valid result in {len(plan.recipes)} attempts, no revision "
            f"written (last: {last})",
            {"reason": "invalid_result", "attempts": tried},
        )
    assert report.shells is not None
    genus = _genus(out.mesh, report.shells.n) - _genus(parent, prior.n)
    shells = report.shells.n - prior.n
    if not plan.allowed(genus, shells):
        details: dict[str, Any] = {
            "reason": plan.reason,
            "genus_delta": genus,
            "shells_delta": shells,
            "expected": plan.expected,
        }
        if plan.hint:
            details["hint"] = plan.hint
        raise EditRejectedError(
            f"{name} rejected, no revision written: genus changed by {genus:+d} and shells by "
            f"{shells:+d}, expected {plan.expected}",
            details,
        )
    result: dict[str, Any] = {
        **plan.info,
        **cand.info,
        "attempts": attempt,
        "genus_delta": genus,
        "shells_delta": shells,
        # filling adds material, cutting removes it: a handle can be a tunnel or a bridge
        "volume_delta": float(out.mesh.volume() - parent.volume()),
    }
    if max_deviation is not None:
        worst, vertex = max_surface_deviation(parent, out.mesh, out.touched)
        if worst > max_deviation:
            raise EditRejectedError(
                f"{name} rejected: vertex {vertex} ends {worst:.4g} from the previous surface, "
                f"more than --max-deviation {max_deviation:g}; no revision written",
                {"reason": "deviation_exceeded", "max": worst, "vertex": vertex},
            )
        result["max_deviation"] = worst
    result.update(check_lock(ws, parent, out.mesh, out.touched, out.old_to_new, cand.target))
    meta = ws.commit(
        out.mesh,
        name,
        {**args, "full_check": full_check},
        topology_changed=out.topology_changed,
        ids_remapped=out.ids_remapped,
        result=result,
        patch=args,
        parent_mesh=parent,
        old_to_new=out.old_to_new,
        shells=report.shells,
        validation=inferred_validation(ws, head, report),
    )
    return {
        "revision": meta.rev,
        "parent": meta.parent,
        "n_vertices": meta.n_vertices,
        "n_faces": meta.n_faces,
        "topology_changed": out.topology_changed,
        "ids_remapped": out.ids_remapped,
        **result,
        "validation": {"scope": report.scope, "seconds": report.stats.get("seconds")},
        "seconds": round(time.perf_counter() - t0, 2),
    }


# --------------------------------------------------------------------------- helpers


def _ids(ws: Workspace, name: str, mesh: Mesh) -> IntArray:
    ids = sel_mod.resolve(ws, name, mesh=mesh).ids
    if not len(ids):
        raise UsageError(f"selection {name!r} is empty")
    return ids


def _region(mesh: Mesh, ids: IndexArray, name: str) -> IndexArray:
    faces = an.inside_faces(mesh, ids)
    if not len(faces):
        raise UsageError(
            f"selection {name!r} contains no whole face (all three corners selected); "
            "grow it with `meshctl select NAME --expand-rings 1`"
        )
    return faces


def _grown(mesh: Mesh, faces: IndexArray, rings: int) -> IndexArray:
    return an.inside_faces(mesh, mesh.ring_expand(np.unique(mesh.faces[faces]), rings))


def _fill(
    faces: IndexArray,
    *,
    curvature: bool = True,
    triangulate_only: bool = False,
    smooth_rings: int = 0,
) -> Recipe:
    """Recipe: delete ``faces`` and patch every opening."""

    def run(p: Mesh) -> Candidate:
        from . import mr

        mesh, o2n, holes = mr.cut_fill(
            p,
            faces,
            curvature=curvature,
            triangulate_only=triangulate_only,
            smooth_rings=smooth_rings,
        )
        target = p.ring_expand(np.unique(p.faces[faces]), smooth_rings)
        return Candidate(mesh, o2n, target, {"cut_faces": len(faces), "holes_filled": holes})

    return run


def _plugged(recipe: Recipe, minimum: float) -> Recipe:
    """``recipe``, refused when it fills and its patches leave a plug thinner than
    ``minimum``: two caps of a narrow cut lie almost on each other and make a membrane, not
    a closure. (A closure that cuts material away caps the bone that was there.)"""

    def run(p: Mesh) -> Candidate:
        from . import mr

        cand = recipe(p)
        out = cand.mesh
        if out.volume() <= p.volume():
            return cand
        born = np.ones(out.n_vertices, dtype=bool)
        if cand.old_to_new is not None:
            o2n = cand.old_to_new
            born[o2n[o2n >= 0]] = False
        new = np.flatnonzero(born)
        if len(new):
            n = out.vertex_normals()[new]
            depth = mr.first_hits(out, out.vertices[new] - 1e-4 * n, -n)
            if float(depth.min()) < minimum:
                raise ValueError(f"plug {float(depth.min()):.3g} thick, under {minimum:.3g}")
        return cand

    return run


def _girth_ladder(mesh: Mesh, band: IndexArray) -> list[Recipe]:
    """Recipes cutting each band only in a strip at its girth (narrowest loop), so the
    patches add or remove the least material; none if a band has no such strip."""
    out = []
    for share in GIRTH_SHARES:
        strips = [an.girth_strip(mesh, b, share) for b in an.face_clusters(mesh.faces, band)]
        if all(s is not None for s in strips):
            out.append(_fill(np.concatenate([s for s in strips if s is not None])))
    return out


def _fill_ladder(band: IndexArray, mesh: Mesh) -> list[Recipe]:
    """Patches over exactly the band first (least material changed), then flatter patches,
    then wider cuts whose surroundings are smoothed into the patch (these reshape the
    surface around, so they come last)."""
    return [
        _fill(band),
        _fill(band, curvature=False),
        _fill(_grown(mesh, band, 1), smooth_rings=2),
        _fill(_grown(mesh, band, 2), smooth_rings=2),
        _fill(band, triangulate_only=True),
    ]


def _same(genus: int, shells: int) -> bool:
    return genus == 0 and shells == 0


# --------------------------------------------------------------------------- operators


def fill_pocket(
    ws: Workspace, selection: str, grow: int = an.POCKET_GROW, full_check: bool = False
) -> dict[str, Any]:
    """Replace a pocket (a disc of surface, e.g. ``find.pockets.N``) by a smooth patch across
    its rim: closes slits and crevices without changing topology."""
    if grow < 0:
        raise UsageError("--grow must be >= 0")

    def build(mesh: Mesh) -> Plan:
        ids = mesh.ring_expand(_ids(ws, selection, mesh), grow)

        def disc(rings: int) -> IndexArray | None:
            faces = an.fill_islands(mesh, _region(mesh, mesh.ring_expand(ids, rings), selection))
            t = an.patch_topology(mesh.faces[faces])
            return faces if (t["components"], t["euler"], t["loops"]) == (1, 1, 1) else None

        faces = disc(0)
        if faces is None:
            t = an.patch_topology(mesh.faces[an.fill_islands(mesh, _region(mesh, ids, selection))])
            raise EditRejectedError(
                f"fill-pocket rejected: {selection!r} is not a disc (it has {t['loops']} rims "
                f"and Euler characteristic {t['euler']}); a pocket that is not a disc usually "
                "hides a tunnel",
                {
                    "reason": "not_a_disc",
                    "topology": {k: v for k, v in t.items() if k != "_loops"},
                    "hint": f"meshctl find handles --within {selection}",
                },
            )
        wider = disc(1)
        # Leave the surroundings alone if possible; else relax 1-2 rings where patch meets rim.
        recipes = [_fill(faces), _fill(faces, smooth_rings=1), _fill(faces, smooth_rings=2)]
        if wider is not None:
            recipes.append(_fill(wider, smooth_rings=2))
        return Plan(recipes, _same, "no change")

    return run_operator(
        ws, "fill-pocket", {"selection": selection, "grow": grow}, build, full_check=full_check
    )


def close_handle(
    ws: Workspace, selection: str, allow_split: bool = False, full_check: bool = False
) -> dict[str, Any]:
    """Cut through each handle band in the selection (e.g. ``find.handles.N``) and patch both
    openings: genus drops by one per band."""

    def build(mesh: Mesh) -> Plan:
        band = _region(mesh, _ids(ws, selection, mesh), selection)
        k = len(an.face_clusters(mesh.faces, band))
        if allow_split:

            def allowed(g: int, s: int) -> bool:
                return 0 <= s <= k and g == -k + s

            expected = f"genus -{k} (each band that splits its shell: genus +1, shells +1)"
        else:

            def allowed(g: int, s: int) -> bool:
                return g == -k and s == 0

            expected = f"genus -{k}, shells unchanged"
        girth = min(
            min(an.loop_length(mesh.vertices, lp) for lp in an.boundary_loops(mesh.faces[b]))
            for b in an.face_clusters(mesh.faces, band)
        )
        from . import mr

        # a plug need not be thicker than the wall the handle runs through (a hole in a thin
        # plate closes to the plate's thickness), but not much thinner either
        verts = np.unique(mesh.faces[band])
        n = mesh.vertex_normals()[verts]
        wall = float(np.median(mr.first_hits(mesh, mesh.vertices[verts] - 1e-4 * n, -n)))
        minimum = min(PLUG_SHARE * girth, 0.5 * wall)
        ladder = _girth_ladder(mesh, band) + _fill_ladder(band, mesh)
        return Plan(
            [_plugged(r, minimum) for r in ladder],
            allowed,
            expected,
            hint="a band that cuts its shell in two needs --allow-split (or use `separate`)",
            info={"bands": k},
        )

    return run_operator(
        ws,
        "close-handle",
        {"selection": selection, "allow_split": allow_split},
        build,
        full_check=full_check,
    )


def separate(
    ws: Workspace,
    seed_a: str,
    seed_b: str,
    gap: float = 0.2,
    voxel: float | None = None,
    margin: float = 4.0,
    full_check: bool = False,
) -> dict[str, Any]:
    """Split one shell in two through the solid (see :mod:`.contacts`): the shortest surface
    cut between the seeds marks each contact, and each contact is cut along the narrowest
    bridges between the parts, leaving ``gap`` between them. Works for parts fused over an
    area (teeth in occlusion, a joint without joint space)."""
    if not gap > 0:
        raise UsageError("--gap must be positive")
    if voxel is not None and not voxel > 0:
        raise UsageError("--voxel must be positive")
    if not margin > 0:
        raise UsageError("--margin must be positive")
    step = voxel if voxel is not None else gap / 3

    def build(mesh: Mesh) -> Plan:
        from . import contacts, mr

        a = _ids(ws, seed_a, mesh)
        b = _ids(ws, seed_b, mesh)
        src = _region(mesh, a, seed_a)
        snk = _region(mesh, b, seed_b)
        if np.intersect1d(a, b).size:
            raise UsageError("--seed-a and --seed-b overlap")
        _, flabel = mesh.shells()
        if not np.intersect1d(flabel[src], flabel[snk]).size:
            raise UsageError("the seeds are on different shells already")
        side, islands = contacts.fold_islands(mesh, mr.graph_cut(mesh, src, snk), src, snk)
        found = contacts.zones(mesh, side, margin)
        in_zone = np.zeros(mesh.n_vertices, dtype=bool)
        for z in found:
            in_zone |= z.contains(mesh.vertices)
        target = np.flatnonzero(in_zone)

        cache: list[contacts.Cut] = []

        def recipe(max_error: float) -> Recipe:
            def run(p: Mesh) -> Candidate:
                if not cache:  # voxelizing and cutting is the slow part: once per call
                    cache.append(contacts.cut_apart(p, side, a, b, found, gap, step, margin))
                out, o2n, info = contacts.finish(p, cache[0], a, b, max_error, step)
                return Candidate(out, o2n, target, {"seed_islands": islands, **info})

            return run

        return Plan(
            # coarsen the marching-cubes cut faces; if that folds a face, keep them as cut
            [recipe(step / 6), recipe(0.0), recipe(step / 3)],
            lambda g, s: s == 1,
            "one more shell",
            reason="still_connected",
            hint="a contact lies outside every zone or the seeds miss a part: grow the seeds "
            "toward the contacts (e.g. `select --box` up to the joint space) or raise --margin",
        )

    result = run_operator(
        ws,
        "separate",
        {"seed_a": seed_a, "seed_b": seed_b, "gap": gap, "voxel": step, "margin": margin},
        build,
        full_check=full_check,
    )
    # the new cut surface and the ring it meets the old surface in: scope for the clean-up
    # (`find handles --within separate.cut`, `find thin --within separate.cut`)
    from . import contacts

    child, parent = ws.load(result["revision"]), ws.load(result["parent"])
    new = contacts.coordinate_map(child.vertices, parent.vertices) < 0
    cut = child.ring_expand(np.flatnonzero(new), 1)
    sel_mod.save(ws, CUT_SELECTION, child, cut, [sel_mod.SelectOp(kind="found")])
    # the edges where the cut meets the old surface (to round them: `smooth -s separate.rim`)
    k = new[child.faces].sum(axis=1)
    rim = np.unique(child.faces[(k > 0) & (k < 3)])
    sel_mod.save(ws, RIM_SELECTION, child, rim, [sel_mod.SelectOp(kind="found")])
    result["selections"] = [CUT_SELECTION, RIM_SELECTION]
    return result


def coarsen(
    ws: Workspace, selection: str, max_error: float, full_check: bool = False
) -> dict[str, Any]:
    """Decimate the selection's faces while staying within ``max_error`` of the surface; the
    selection's border stays put."""
    if not max_error > 0:
        raise UsageError("--max-error must be positive")

    def build(mesh: Mesh) -> Plan:
        from . import mr

        faces = _region(mesh, _ids(ws, selection, mesh), selection)

        def recipe(error: float) -> Recipe:
            def run(p: Mesh) -> Candidate:
                out, o2n = mr.decimate(p, faces, error)
                return Candidate(out, o2n, np.unique(p.faces[faces]), {"max_error": error})

            return run

        return Plan([recipe(max_error / 2**k) for k in range(3)], _same, "no change")

    return run_operator(
        ws,
        "coarsen",
        {"selection": selection, "max_error": max_error},
        build,
        full_check=full_check,
        max_deviation=max_error,
    )


CUT_SELECTION = "separate.cut"
RIM_SELECTION = "separate.rim"
PLUG_SHARE = 0.125 / np.pi  # thinnest plug a closure may leave, x girth (1/8 diameter)
GIRTH_SHARES = (1 / np.pi, 0.5 / np.pi)  # strip widths (x girth) close-handle cuts first
TIDY_PASSES = 3
SMOOTH_ROUNDS = 4  # relax passes, each keeping the vertices around new folds put
SMOOTH_FREEZE_RINGS = 2
TIDY_RINGS = 2  # a needle is reshaped with its neighbours: the region's border stays put


def tidy(
    ws: Workspace, selection: str, max_error: float, full_check: bool = False
) -> dict[str, Any]:
    """Rid the selection's faces and ``TIDY_RINGS`` rings around them of needles (collapse
    needles and tiny edges, flip edges toward Delaunay) while staying within ``max_error`` of
    the surface; that region's border stays put. Gentler flips if the free ones fold against
    a nearby wall."""
    if not max_error > 0:
        raise UsageError("--max-error must be positive")

    def build(mesh: Mesh) -> Plan:
        from . import mr

        faces = _grown(mesh, _region(mesh, _ids(ws, selection, mesh), selection), TIDY_RINGS)

        verts = np.unique(mesh.faces[faces])
        before = float(an.face_angles(mesh)[faces].min())

        def recipe(max_angle: float | None) -> Recipe:
            def run(p: Mesh) -> Candidate:
                out, o2n = mr.tidy(p, faces, max_error, max_angle, TIDY_PASSES)
                mine = np.zeros(out.n_vertices, dtype=bool)
                mine[o2n[verts][o2n[verts] >= 0]] = True
                after = float(an.face_angles(out)[mine[out.faces].all(axis=1)].min())
                if after <= before:  # the worst needle is out of reach: commit nothing
                    return Candidate(p, None, verts)
                info = {"min_angle": [round(before, 4), round(after, 4)], "max_angle": max_angle}
                return Candidate(out, o2n, verts, info)

            return run

        return Plan([recipe(None), recipe(10.0)], _same, "no change")

    return run_operator(
        ws,
        "tidy",
        {"selection": selection, "max_error": max_error},
        build,
        full_check=full_check,
        max_deviation=max_error,
    )


def remesh(
    ws: Workspace,
    selection: str,
    edge: float,
    max_deviation: float | None = None,
    full_check: bool = False,
) -> dict[str, Any]:
    """Rebuild the selection's triangles at edge length ``edge`` on the same surface."""
    if not edge > 0:
        raise UsageError("--edge must be positive")

    def build(mesh: Mesh) -> Plan:
        from . import mr

        faces = _region(mesh, _ids(ws, selection, mesh), selection)

        def run(p: Mesh) -> Candidate:
            out, o2n = mr.remesh(p, faces, edge)
            return Candidate(out, o2n, np.unique(p.faces[faces]))

        return Plan([run], _same, "no change")

    return run_operator(
        ws,
        "remesh",
        {"selection": selection, "edge": edge},
        build,
        full_check=full_check,
        max_deviation=max_deviation,
    )


def smooth(
    ws: Workspace,
    selection: str,
    iterations: int = 5,
    force: float = 0.3,
    max_deviation: float | None = None,
    full_check: bool = False,
) -> dict[str, Any]:
    """Volume-preserving relaxation of the selection's interior (its border stays put)."""
    if iterations < 1 or not 0 < force <= 1:
        raise UsageError("--iterations must be >= 1 and --force in (0, 1]")

    def build(mesh: Mesh) -> Plan:
        from . import mr

        ids = _ids(ws, selection, mesh)
        faces = _region(mesh, ids, selection)
        outside = np.ones(mesh.n_faces, dtype=bool)
        outside[faces] = False
        border = np.unique(mesh.faces[outside])
        interior = np.setdiff1d(ids, border)
        if not len(interior):
            raise UsageError(f"selection {selection!r} has no interior vertices to smooth")

        def run(p: Mesh) -> Candidate:
            # where relaxing folds a face (against a nearby wall), keep the vertices around it
            # put and relax the rest again
            free = interior
            out = mr.relax(p, free, iterations, force)
            for _ in range(SMOOTH_ROUNDS):
                bad = validate.bad_faces(out, out.faces_touching(free))
                if not len(bad):
                    break
                stuck = p.ring_expand(np.unique(p.faces[bad]), SMOOTH_FREEZE_RINGS)
                free = np.setdiff1d(free, stuck)
                if not len(free):
                    break
                out = mr.relax(p, free, iterations, force)
            info = {"smoothed": len(free), "frozen": len(interior) - len(free)}
            return Candidate(out, None, interior, info)

        return Plan([run], _same, "no change")

    return run_operator(
        ws,
        "smooth",
        {"selection": selection, "iterations": iterations, "force": force},
        build,
        full_check=full_check,
        max_deviation=max_deviation,
    )
