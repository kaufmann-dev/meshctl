"""Typer command-line front end. All logic lives in :mod:`meshctl.core`; this module only
parses arguments, calls :mod:`meshctl.core.api` and prints text or compact JSON.

Exit codes: 0 ok, 1 error (missing workspace/revision/selection, stale selection, internal),
2 usage/input error, 3 invalid mesh or rejected edit.
"""

from __future__ import annotations

import functools
import json
import math
import sys
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from .core import api
from .core.errors import EXIT_ERROR, MeshctlError, UsageError
from .core.workspace import DEFAULT_DIRNAME, Workspace

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
    help="Inspect and directly edit clean, watertight STL meshes (headless, LLM-friendly).",
)

JsonOpt = Annotated[bool, typer.Option("--json", help="Compact JSON on stdout.")]
RevOpt = Annotated[int | None, typer.Option("--rev", help="Revision to use (default: head).")]
OutOpt = Annotated[Path | None, typer.Option("--output", "-o", help="Output PNG path.")]
FileOpt = Annotated[Path | None, typer.Option("--file", "-f", help="JSON patch file.")]
StdinOpt = Annotated[bool, typer.Option("--stdin", help="Read the JSON patch from stdin.")]
FullOpt = Annotated[bool, typer.Option("--full-check", help="Validate the whole mesh.")]
AllowOpt = Annotated[
    str | None,
    typer.Option(help="With the lock on: vertices of this selection may leave the reference."),
]
SelOpt = Annotated[str, typer.Option("--selection", "-s", help="Region: a selection name.")]
MaxDevOpt = Annotated[
    float | None, typer.Option(help="Reject if any changed vertex ends farther from the surface.")
]
ClipOpt = Annotated[
    float | None,
    typer.Option(help="Show only faces within this distance of the focus point (cutaway)."),
]


class Mode(StrEnum):
    CLAY = "clay"
    WIRE = "wire"
    FLAT = "flat"
    SELECTION = "selection"
    DIFF = "diff"


class View(StrEnum):
    OVERVIEW = "overview"
    ORBIT = "orbit"
    VIEW = "view"


class Axis(StrEnum):
    X = "x"
    Y = "y"
    Z = "z"


class SelMode(StrEnum):
    REPLACE = "replace"
    ADD = "add"
    SUBTRACT = "subtract"
    INTERSECT = "intersect"


# --------------------------------------------------------------------------- output helpers


def _clean(obj: Any) -> Any:
    """Make values JSON-safe: numpy scalars, 9 significant digits, NaN/Inf -> null."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return float(f"{x:.9g}") if math.isfinite(x) else None
    return obj


def _scalar(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
        return "[" + ", ".join(_scalar(x) for x in v) + "]"
    return str(v)


def _text(obj: Any, indent: int = 0) -> list[str]:
    pad = " " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                lines.append(f"{pad}{k}:")
                lines += _text(v, indent + 2)
            elif isinstance(v, list) and v and any(isinstance(x, (dict, list)) for x in v):
                lines.append(f"{pad}{k}:")
                for item in v:
                    if isinstance(item, dict):
                        lines.append(
                            pad
                            + "  - "
                            + ", ".join(f"{ik}={_scalar(iv)}" for ik, iv in item.items())
                        )
                    else:
                        lines.append(pad + "  - " + _scalar(item))
            else:
                lines.append(f"{pad}{k}: {_scalar(v)}")
    else:
        lines.append(pad + _scalar(obj))
    return lines


_FIELDS: list[list[str]] | None = None  # set by the global --fields option


def _pick(obj: Any, paths: list[list[str]]) -> Any:
    """Keep only the dotted ``paths`` of ``obj``; lists apply the paths to every element."""
    if any(not p for p in paths):
        return obj
    if isinstance(obj, list):
        return [_pick(x, paths) for x in obj]
    if not isinstance(obj, dict):
        return obj
    return {
        k: _pick(obj[k], [p[1:] for p in paths if p[0] == k])
        for k in dict.fromkeys(p[0] for p in paths)
        if k in obj
    }


def emit(
    data: dict[str, Any], json_out: bool, text: Callable[[dict[str, Any]], str] | None = None
) -> None:
    """Print a successful result (only the ``--fields`` paths, when given)."""
    data = _clean(data)
    if _FIELDS is not None:
        data, text = _pick(data, _FIELDS), None
    if json_out:
        sys.stdout.write(json.dumps({"ok": True, **data}, separators=(",", ":")) + "\n")
    else:
        sys.stdout.write((text(data) if text else "\n".join(_text(data))) + "\n")


def _fail(err: dict[str, Any], json_out: bool, exit_code: int) -> None:
    err = _clean(err)
    if json_out:
        sys.stdout.write(json.dumps({"ok": False, "error": err}, separators=(",", ":")) + "\n")
    else:
        sys.stderr.write(f"error: {err.get('message')}\n")
        rest = {k: v for k, v in err.items() if k not in ("message", "code")}
        if rest:
            sys.stderr.write("\n".join(_text(rest, 2)) + "\n")
    raise typer.Exit(exit_code)


def handled[F: Callable[..., Any]](fn: F) -> F:
    """Convert exceptions into the error envelope and exit code."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        json_out = bool(kwargs.get("json_out", False))
        try:
            return fn(*args, **kwargs)
        except MeshctlError as exc:
            _fail(exc.to_dict(), json_out, exc.exit_code)
        except (typer.Exit, typer.Abort):
            raise
        except Exception as exc:  # noqa: BLE001 - last-resort envelope for agents
            _fail(
                {"code": "internal", "message": f"{type(exc).__name__}: {exc}"},
                json_out,
                EXIT_ERROR,
            )

    return wrapper  # type: ignore[return-value]


def _ws(ctx: typer.Context) -> Workspace:
    return Workspace.open(ctx.obj)


def _read_patch(file: Path | None, stdin: bool) -> Any:
    if (file is None) == (not stdin):
        raise UsageError("give exactly one of --file PATH or --stdin")
    text = sys.stdin.read() if stdin else Path(file).read_text()  # type: ignore[arg-type]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise UsageError(f"invalid JSON patch: {exc}") from exc


@app.callback()
def main(
    ctx: typer.Context,
    workspace: Annotated[
        Path,
        typer.Option("--workspace", "-w", envvar="MESHCTL_WORKSPACE", help="Workspace directory."),
    ] = Path(DEFAULT_DIRNAME),
    fields: Annotated[
        str | None,
        typer.Option(
            help="Print only these comma-separated (dotted) result keys, e.g. "
            "items.selection,items.next; lists apply them to every element."
        ),
    ] = None,
) -> None:
    """meshctl: headless mesh inspection and validated direct editing."""
    global _FIELDS
    _FIELDS = [f.strip().split(".") for f in fields.split(",") if f.strip()] if fields else None
    ctx.obj = workspace


# --------------------------------------------------------------------------- workspace / history


@app.command()
@handled
def init(
    ctx: typer.Context,
    input: Annotated[Path, typer.Argument(help="Clean (closed, manifold) STL file.")],
    units: Annotated[str, typer.Option(help="Unit label for scale bars and reports.")] = "mm",
    force: Annotated[bool, typer.Option(help="Replace an existing workspace.")] = False,
    json_out: JsonOpt = False,
) -> None:
    """Weld and validate an STL and store it as revision 0 (rejects invalid meshes)."""
    emit(api.init(ctx.obj, input, units, force), json_out)


@app.command()
@handled
def info(ctx: typer.Context, rev: RevOpt = None, json_out: JsonOpt = False) -> None:
    """Counts, bounding box, area, volume, components and edge lengths."""
    emit(api.info(_ws(ctx), rev), json_out)


@app.command()
@handled
def validate(
    ctx: typer.Context,
    rev: RevOpt = None,
    limit: Annotated[int, typer.Option(help="Max element IDs listed per issue.")] = 20,
    json_out: JsonOpt = False,
) -> None:
    """Run the full validity gate (exit 3 with failing element IDs when invalid)."""
    emit(api.validate(_ws(ctx), rev, limit), json_out)


@app.command()
@handled
def export(
    ctx: typer.Context,
    output: Annotated[Path, typer.Argument(help="Output path: .stl, .ply, .obj or .3mf.")],
    ascii: Annotated[bool, typer.Option("--ascii", help="Write ASCII STL.")] = False,
    rev: RevOpt = None,
    lod: Annotated[
        float | None,
        typer.Option(help="Write a decimated copy within this surface error (no revision)."),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Write a valid revision as STL (binary or --ascii), PLY, OBJ or 3MF, labelled with the
    revision and units; validates in full unless the revision is already known valid."""
    emit(api.export(_ws(ctx), output, ascii, rev, lod=lod), json_out)


def _log_text(d: dict[str, Any]) -> str:
    lines = [f"head: {d['head']}" + (f"  redo: {d['redo']}" if d["redo"] else "")]
    for r in d["revisions"]:
        mark = "*" if r["rev"] == d["head"] else " "
        lines.append(
            f"{mark} {r['rev']:>4}  parent={r['parent']}  {r['timestamp']}  "
            f"V={r['n_vertices']} ({r['vertex_delta']:+d}) F={r['n_faces']} "
            f"({r['face_delta']:+d})  {r['summary']}"
        )
    return "\n".join(lines)


@app.command()
@handled
def log(
    ctx: typer.Context,
    all: Annotated[
        bool, typer.Option("--all", help="Every revision, not just head's ancestry.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Revision history."""
    emit(api.log(_ws(ctx), all), json_out, _log_text)


@app.command()
@handled
def undo(ctx: typer.Context, json_out: JsonOpt = False) -> None:
    """Move head to its parent revision."""
    emit(api.undo(_ws(ctx)), json_out)


@app.command()
@handled
def redo(ctx: typer.Context, json_out: JsonOpt = False) -> None:
    """Re-apply the most recently undone revision."""
    emit(api.redo(_ws(ctx)), json_out)


@app.command()
@handled
def checkout(
    ctx: typer.Context, rev: Annotated[int, typer.Argument()], json_out: JsonOpt = False
) -> None:
    """Point head at any revision (later edits branch from it)."""
    emit(api.checkout(_ws(ctx), rev), json_out)


@app.command()
@handled
def diff(
    ctx: typer.Context,
    rev_a: Annotated[int, typer.Argument()],
    rev_b: Annotated[int, typer.Argument()],
    json_out: JsonOpt = False,
) -> None:
    """Count deltas plus vertex displacement (same topology) or surface distance."""
    emit(api.diff(_ws(ctx), rev_a, rev_b), json_out)


# --------------------------------------------------------------------------- rendering


Vec3Opt = tuple[float, float, float] | None


@app.command()
@handled
def render(
    ctx: typer.Context,
    mode: Annotated[Mode, typer.Option(help="clay | wire | flat | selection | diff")] = Mode.CLAY,
    view: Annotated[
        View, typer.Option(help="overview (6 views) | orbit (3x3) | view (single)")
    ] = View.OVERVIEW,
    selection: Annotated[
        str | None, typer.Option(help="Named selection to frame/highlight.")
    ] = None,
    target: Annotated[Vec3Opt, typer.Option(help="Target point X Y Z.")] = None,
    azimuth: Annotated[
        float | None, typer.Option(help="Degrees; 0 = from -Y, 90 = from +X.")
    ] = None,
    elevation: Annotated[float | None, typer.Option(help="Degrees; 90 = from +Z.")] = None,
    distance: Annotated[float | None, typer.Option(help="Camera distance (sets zoom).")] = None,
    radius: Annotated[
        float | None, typer.Option(help="Half-extent to frame around target.")
    ] = None,
    against: Annotated[int | None, typer.Option(help="Reference revision for --mode diff.")] = None,
    size: Annotated[int | None, typer.Option(help="Tile size in pixels.")] = None,
    ticks: Annotated[bool, typer.Option("--ticks", help="Pixel-coordinate ticks.")] = False,
    perspective: Annotated[bool, typer.Option("--perspective", help="Perspective camera.")] = False,
    clip: ClipOpt = None,
    rev: RevOpt = None,
    output: OutOpt = None,
    compare: Annotated[
        int | None, typer.Option(help="Show this revision (left) beside the rendered one.")
    ] = None,
    auto: Annotated[
        bool,
        typer.Option("--auto", help="Choose a single view that sees the target/selection."),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Render shaded views to PNG plus a sidecar JSON usable by `pick`."""
    emit(
        api.render(
            _ws(ctx),
            mode=mode.value,
            view=view.value,
            selection=selection,
            target=target,
            azimuth=azimuth,
            elevation=elevation,
            distance=distance,
            radius=radius,
            against=against,
            size=size,
            ticks=ticks,
            perspective=perspective,
            clip=clip,
            rev=rev,
            output=output,
            compare=compare,
            auto=auto,
        ),
        json_out,
    )


def _pick_text(d: dict[str, Any]) -> str:
    lines = [f"revision {d['revision']}" + (f"  ({d['warning']})" if "warning" in d else "")]
    for p in d["picks"]:
        px = f"({p['pixel'][0]:g}, {p['pixel'][1]:g})"
        if p.get("hit") is False:
            lines.append(f"{px}: no hit ({p['reason']})")
            continue
        where = f" tile={p['tile']}" if "tile" in p else ""
        lines.append(
            f"{px}{where}: point={_scalar(p['point'])} face={p['face']} "
            f"vertex={p['vertex']} (d={p['vertex_distance']:.4g}) "
            f"normal={_scalar(p['normal'])}"
        )
    return "\n".join(lines)


@app.command()
@handled
def pick(
    ctx: typer.Context,
    meta: Annotated[Path, typer.Argument(help="Sidecar JSON written next to a render/slice.")],
    coords: Annotated[list[float], typer.Argument(help="Pixel pairs: U V [U V ...].")],
    json_out: JsonOpt = False,
) -> None:
    """Ray-cast image pixels back onto the mesh (contact-sheet tiles handled automatically)."""
    emit(api.pick(_ws(ctx), meta, coords), json_out, _pick_text)


@app.command("render-ids")
@handled
def render_ids(
    ctx: typer.Context,
    selection: Annotated[str, typer.Argument(help="Named selection (small).")],
    max_vertices: Annotated[int, typer.Option("--max", help="Vertex cap.")] = 200,
    azimuth: Annotated[float | None, typer.Option()] = None,
    elevation: Annotated[float | None, typer.Option()] = None,
    size: Annotated[int, typer.Option(help="Image size in pixels.")] = 1024,
    clip: ClipOpt = None,
    rev: RevOpt = None,
    output: OutOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Zoomed wireframe with each visible selected vertex labelled by its ID."""
    emit(
        api.render_ids(
            _ws(ctx),
            selection,
            max_vertices=max_vertices,
            azimuth=azimuth,
            elevation=elevation,
            size=size,
            clip=clip,
            rev=rev,
            output=output,
        ),
        json_out,
    )


@app.command("slice")
@handled
def slice_cmd(
    ctx: typer.Context,
    axis: Annotated[Axis | None, typer.Option(help="Plane normal axis.")] = None,
    normal: Annotated[Vec3Opt, typer.Option(help="Custom plane normal NX NY NZ.")] = None,
    through: Annotated[Vec3Opt, typer.Option(help="Point X Y Z on the plane.")] = None,
    selection: Annotated[str | None, typer.Option(help="Use the selection centroid.")] = None,
    extent: Annotated[float | None, typer.Option(help="Square window size (world units).")] = None,
    size: Annotated[int, typer.Option(help="Image size in pixels.")] = 1024,
    rev: RevOpt = None,
    output: OutOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Render a 2D cross-section profile through a point (default: mesh centre)."""
    emit(
        api.slice_(
            _ws(ctx),
            axis=axis.value if axis else None,
            normal=normal,
            through=through,
            selection=selection,
            extent=extent,
            size=size,
            rev=rev,
            output=output,
        ),
        json_out,
    )


# --------------------------------------------------------------------------- selection / query


def _parse_ids(text: str) -> list[int]:
    try:
        return [int(t) for t in text.replace(",", " ").split()]
    except ValueError as exc:
        raise UsageError(f"--ids expects comma-separated integers, got {text!r}") from exc


@app.command()
@handled
def select(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Selection name.")],
    sphere: Annotated[
        tuple[float, float, float, float] | None, typer.Option(help="X Y Z R")
    ] = None,
    box: Annotated[
        tuple[float, float, float, float, float, float] | None,
        typer.Option(help="XMIN YMIN ZMIN XMAX YMAX ZMAX"),
    ] = None,
    shell: Annotated[
        tuple[float, float, float] | None,
        typer.Option(help="X Y Z: the whole shell nearest this point."),
    ] = None,
    ids: Annotated[str | None, typer.Option(help="Comma-separated vertex IDs.")] = None,
    all: Annotated[bool, typer.Option("--all", help="Every vertex.")] = False,
    rerun: Annotated[
        bool, typer.Option("--rerun", help="Replay the stored query on head.")
    ] = False,
    mode: Annotated[
        SelMode, typer.Option(help="replace | add | subtract | intersect")
    ] = SelMode.REPLACE,
    expand_rings: Annotated[int, typer.Option(help="Grow by K edge rings.")] = 0,
    facing: Annotated[
        tuple[float, float, float, float] | None,
        typer.Option(help="X Y Z DEG: keep only vertices whose normal is within DEG of X Y Z."),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Create or update a named vertex selection (alone, --expand-rings grows it in place)."""
    emit(
        api.select(
            _ws(ctx),
            name,
            sphere=sphere,
            box=box,
            shell=shell,
            ids=_parse_ids(ids) if ids is not None else None,
            all_vertices=all,
            rerun=rerun,
            mode=mode.value,
            expand_rings=expand_rings,
            facing=facing,
        ),
        json_out,
    )


@app.command()
@handled
def selections(ctx: typer.Context, json_out: JsonOpt = False) -> None:
    """List named selections (with staleness)."""
    emit(api.selections(_ws(ctx)), json_out)


def _query_text(d: dict[str, Any]) -> str:
    cols = d["columns"]
    lines = [
        f"selection {d['selection']} @ rev {d['revision']}: {d['returned']} of {d['count']}"
        + (" (truncated, raise --limit)" if d["truncated"] else ""),
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "---|" * len(cols),
    ]
    for row in d["rows"]:
        cells = [",".join(map(str, c)) if isinstance(c, list) else _scalar(c) for c in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


@app.command()
@handled
def query(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Selection name.")],
    limit: Annotated[int, typer.Option(help="Max rows.")] = 300,
    with_edges: Annotated[
        bool, typer.Option("--with-edges", help="Add 1-ring neighbour IDs.")
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Vertex table (id, x, y, z, nx, ny, nz) as Markdown, or JSON with --json."""
    emit(api.query(_ws(ctx), name, limit, with_edges), json_out, _query_text)


# --------------------------------------------------------------------------- edits


def _edit(
    kind: str,
    ctx: typer.Context,
    file: Path | None,
    stdin: bool,
    full_check: bool,
    json_out: bool,
    allow: str | None,
) -> None:
    emit(api.edit(_ws(ctx), kind, _read_patch(file, stdin), full_check, allow), json_out)


@app.command()
@handled
def move(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Batch vertex moves: [{"id": 12, "dx": 0.1, "dy": 0, "dz": 0} | {"id": 12, "x", "y", "z"}]."""
    _edit("move", ctx, file, stdin, full_check, json_out, allow)


@app.command("split-edge")
@handled
def split_edge(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Batch edge splits: [{"v1": 12, "v2": 15, "t": 0.5} | {"v1", "v2", "pos": [x, y, z]}]."""
    _edit("split-edge", ctx, file, stdin, full_check, json_out, allow)


@app.command("collapse-edge")
@handled
def collapse_edge(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Batch edge collapses: [{"v1": 12, "v2": 15, "keep": "midpoint" | "v1" | "v2"} | {"pos"}]."""
    _edit("collapse-edge", ctx, file, stdin, full_check, json_out, allow)


@app.command("flip-edge")
@handled
def flip_edge(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Batch edge flips: [{"v1": 12, "v2": 15}]."""
    _edit("flip-edge", ctx, file, stdin, full_check, json_out, allow)


@app.command("cap-band")
@handled
def cap_band(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Remove a handle: [{"vertices": [ids]}]; the ring of faces on those vertices is cut out
    and both openings are capped (plugs a tunnel or cuts a pillar)."""
    _edit("cap-band", ctx, file, stdin, full_check, json_out, allow)


@app.command("delete-shell")
@handled
def delete_shell(
    ctx: typer.Context,
    file: FileOpt = None,
    stdin: StdinOpt = False,
    full_check: FullOpt = False,
    allow: AllowOpt = None,
    json_out: JsonOpt = False,
) -> None:
    """Delete whole shells: [{"vertex": id}] removes the shell containing each vertex
    (debris, or a piece cut off by cap-band). IDs compact like a collapse."""
    _edit("delete-shell", ctx, file, stdin, full_check, json_out, allow)


def _numbers(text: str | None) -> list[float] | None:
    if text is None:
        return None
    try:
        return [float(x) for x in text.replace(",", " ").split()]
    except ValueError as exc:
        raise UsageError(f"not a list of numbers: {text!r}") from exc


@app.command()
@handled
def transform(
    ctx: typer.Context,
    translate: Annotated[Vec3Opt, typer.Option(help="Translate by X Y Z.")] = None,
    rotate: Annotated[
        tuple[str, float] | None, typer.Option(help="Rotate about an axis: AXIS DEGREES (x|y|z).")
    ] = None,
    matrix: Annotated[
        str | None, typer.Option(help="Row-major 4x4 matrix: 16 numbers, comma or space separated.")
    ] = None,
    scale: Annotated[float | None, typer.Option(help="Uniform scale about the origin.")] = None,
    frankfort: Annotated[
        bool,
        typer.Option(
            "--frankfort",
            help="Move into the Frankfort frame (needs landmarks porion_l, porion_r, "
            "orbitale_l): FH plane = XY, origin mid-porion, +Y forward, +Z up.",
        ),
    ] = False,
    json_out: JsonOpt = False,
) -> None:
    """Move the whole mesh rigidly (one of --translate/--rotate/--matrix, optionally --scale
    applied first). Reflections and uneven scaling are rejected; the result is fully validated."""
    emit(
        api.transform(
            _ws(ctx),
            translate=translate,
            rotate=rotate,
            matrix=_numbers(matrix),
            scale=scale,
            frankfort=frankfort,
        ),
        json_out,
    )


class FindKind(StrEnum):
    SHELLS = "shells"
    HANDLES = "handles"
    POCKETS = "pockets"
    THIN = "thin"
    SLIVERS = "slivers"
    CREASES = "creases"


_FIND_SKIP = {"n", "selection", "centroid", "bbox", "next", "topology", "loop_lengths"}


def _find_text(d: dict[str, Any]) -> str:
    head = f"{d['count']} {d['kind']} at revision {d['revision']} ({d['seconds']} s)"
    lines = [head + (f", showing {d['returned']}" if d["returned"] < d["count"] else "")]
    for it in d["items"]:
        c = ", ".join(f"{x:.1f}" for x in it["centroid"])
        rest = " ".join(f"{k}={_scalar(v)}" for k, v in it.items() if k not in _FIND_SKIP)
        lines.append(f"#{it['n']} {it.get('selection', '')} at ({c}) {rest}".replace("  ", " "))
        if "next" in it:
            lines.append(f"   -> {it['next']}")
    return "\n".join(lines)


@app.command()
@handled
def find(
    ctx: typer.Context,
    kind: Annotated[FindKind, typer.Argument(help="What to look for.")],
    limit: Annotated[int, typer.Option(help="Items listed (ranked).")] = 10,
    all_items: Annotated[bool, typer.Option("--all", help="List every item.")] = False,
    within: Annotated[str | None, typer.Option(help="Only inside this selection.")] = None,
    sphere: Annotated[
        tuple[float, float, float, float] | None,
        typer.Option(help="Only inside the sphere X Y Z R."),
    ] = None,
    max_length: Annotated[
        float | None, typer.Option(help="handles: longest tunnel loop (default 20).")
    ] = None,
    max_girth: Annotated[
        float | None, typer.Option(help="handles: only tunnels this narrow (girth).")
    ] = None,
    width: Annotated[float | None, typer.Option(help="pockets: widest gap (default 1).")] = None,
    minimum: Annotated[
        float | None, typer.Option("--min", help="thin: thinnest wall kept (default 0.8).")
    ] = None,
    angle: Annotated[
        float | None,
        typer.Option(help="slivers: smallest face angle (default 10); creases: dihedral (60)."),
    ] = None,
    edge: Annotated[float | None, typer.Option(help="slivers: shortest edge.")] = None,
    min_volume: Annotated[
        float | None, typer.Option(help="shells: debris below this volume.")
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Find and rank defects; each listed item becomes selection find.KIND.N with a `next`
    command. Kinds: shells (debris), handles (tunnels), pockets (narrow slits), thin (walls),
    slivers (bad triangles), creases (sharp edges)."""
    data = api.find(
        _ws(ctx),
        kind.value,
        limit=limit,
        all_items=all_items,
        within=within,
        sphere=sphere,
        max_length=max_length,
        max_girth=max_girth,
        width=width,
        minimum=minimum,
        angle=angle,
        edge=edge,
        min_volume=min_volume,
    )
    emit(data, json_out, _find_text)


@app.command()
@handled
def report(
    ctx: typer.Context,
    reference: Annotated[
        int | None, typer.Option(help="Also measure surface deviation against this revision.")
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help="Write a QA package here: report.json, report.md, deviation.png "
            "(reference defaults to revision 0).",
        ),
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Overview of the head in one call: validity, size, shells, handles, pockets, thin area,
    creases, triangle quality and (with --reference) deviation. Cached per revision."""
    emit(api.report(_ws(ctx), reference, out), json_out)


@app.command("fill-pocket")
@handled
def fill_pocket(
    ctx: typer.Context,
    selection: SelOpt,
    grow: Annotated[int, typer.Option(help="Grow the region by K rings first (to its mouth).")] = 1,
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Close a pocket (find.pockets.N): replace that disc of surface by a smooth patch across
    its rim. Topology is unchanged; rejected with not_a_disc if the region hides a tunnel."""
    emit(api.fill_pocket(_ws(ctx), selection, grow, full_check), json_out)


@app.command("close-handle")
@handled
def close_handle(
    ctx: typer.Context,
    selection: SelOpt,
    allow_split: Annotated[
        bool, typer.Option(help="Accept bands that cut their shell in two.")
    ] = False,
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Close each handle band in the selection (find.handles.N): cut it out and patch both
    openings smoothly. Genus drops by one per band."""
    emit(api.close_handle(_ws(ctx), selection, allow_split, full_check), json_out)


@app.command()
@handled
def separate(
    ctx: typer.Context,
    seed_a: Annotated[str, typer.Option(help="Selection covering the first part.")],
    seed_b: Annotated[str, typer.Option(help="Selection covering the second part.")],
    gap: Annotated[float, typer.Option(help="Clearance left between the parts.")] = 0.2,
    voxel: Annotated[
        float | None, typer.Option(help="Voxel size in the contact zones (default gap / 3).")
    ] = None,
    margin: Annotated[float, typer.Option(help="Zone size around each contact.")] = 4.0,
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Split one shell in two (e.g. mandible from cranium), also where the parts are fused:
    the shortest cut between the seeds marks the contacts, each is cut through the solid along
    the narrowest bridges, leaving --gap between the parts."""
    emit(api.separate(_ws(ctx), seed_a, seed_b, gap, voxel, margin, full_check), json_out)


@app.command()
@handled
def coarsen(
    ctx: typer.Context,
    selection: SelOpt,
    max_error: Annotated[float, typer.Option(help="Largest allowed surface deviation.")],
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Decimate the selection within --max-error of the surface (its border stays put)."""
    emit(api.coarsen(_ws(ctx), selection, max_error, full_check), json_out)


@app.command()
@handled
def tidy(
    ctx: typer.Context,
    selection: SelOpt,
    max_error: Annotated[float, typer.Option(help="Largest allowed surface deviation.")],
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Rid the selection (and 2 rings around it) of needle triangles: collapse needles, flip
    edges toward Delaunay, within --max-error of the surface; the region's border stays put."""
    emit(api.tidy(_ws(ctx), selection, max_error, full_check), json_out)


@app.command()
@handled
def remesh(
    ctx: typer.Context,
    selection: SelOpt,
    edge: Annotated[float, typer.Option(help="Target edge length.")],
    max_deviation: MaxDevOpt = None,
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Rebuild the selection's triangles at a uniform edge length on the same surface."""
    emit(api.remesh(_ws(ctx), selection, edge, max_deviation, full_check), json_out)


@app.command()
@handled
def smooth(
    ctx: typer.Context,
    selection: SelOpt,
    iterations: Annotated[int, typer.Option(help="Relaxation passes.")] = 5,
    force: Annotated[float, typer.Option(help="Step per pass, 0..1.")] = 0.3,
    max_deviation: MaxDevOpt = None,
    full_check: FullOpt = False,
    json_out: JsonOpt = False,
) -> None:
    """Volume-preserving smoothing of the selection's interior (its border stays put)."""
    emit(api.smooth(_ws(ctx), selection, iterations, force, max_deviation, full_check), json_out)


@app.command()
@handled
def lock(
    ctx: typer.Context,
    max_deviation: Annotated[
        float | None,
        typer.Option(
            help="Turn the lock on: no vertex outside an edit's region may end "
            "farther than this from the reference surface."
        ),
    ] = None,
    reference: Annotated[
        int | None, typer.Option(help="Reference revision (default: head).")
    ] = None,
    protect: Annotated[
        list[str] | None, typer.Option(help="Selection whose vertices may not move (repeat).")
    ] = None,
    off: Annotated[bool, typer.Option("--off", help="Turn the lock off.")] = False,
    json_out: JsonOpt = False,
) -> None:
    """Show, set or clear the anatomy lock that every edit and operator must respect."""
    emit(api.lock(_ws(ctx), max_deviation, reference, protect, off), json_out)


@app.command()
@handled
def regions(ctx: typer.Context, json_out: JsonOpt = False) -> None:
    """List named regions: selections called region.NAME (e.g. region.mandible). find items
    and report name the regions they lie in."""
    emit(api.regions(_ws(ctx)), json_out)


landmark_app = typer.Typer(no_args_is_help=True, help="Named anatomical surface points.")
app.add_typer(landmark_app, name="landmark")


@landmark_app.command("set")
@handled
def landmark_set(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="e.g. nasion, porion_l (see `landmark list`).")],
    at: Annotated[
        tuple[float, float, float], typer.Option(help="Point X Y Z; snapped to the surface.")
    ],
    json_out: JsonOpt = False,
) -> None:
    """Set (or move) a landmark: the closest surface point to --at."""
    emit(api.landmark_set(_ws(ctx), name, at), json_out)


@landmark_app.command("list")
@handled
def landmark_list(ctx: typer.Context, json_out: JsonOpt = False) -> None:
    """Landmarks on the head and the standard ones still missing."""
    emit(api.landmark_list(_ws(ctx)), json_out)


@landmark_app.command("rm")
@handled
def landmark_rm(
    ctx: typer.Context, name: Annotated[str, typer.Argument()], json_out: JsonOpt = False
) -> None:
    """Delete a landmark."""
    emit(api.landmark_rm(_ws(ctx), name), json_out)


@landmark_app.command("export")
@handled
def landmark_export(
    ctx: typer.Context,
    output: Annotated[Path, typer.Argument(help="Output .mrk.json path (3D Slicer).")],
    coordinate_system: Annotated[
        str, typer.Option(help="System the mesh coordinates are in: LPS or RAS.")
    ] = "LPS",
    json_out: JsonOpt = False,
) -> None:
    """Write the landmarks as a 3D Slicer point list."""
    emit(api.landmark_export(_ws(ctx), output, coordinate_system), json_out)


@app.command()
@handled
def measure(
    ctx: typer.Context,
    between: Annotated[
        tuple[str, str] | None, typer.Option(help="Distance between two landmarks.")
    ] = None,
    json_out: JsonOpt = False,
) -> None:
    """Standard craniometric distances from the landmarks set (or --between A B)."""
    emit(api.measure(_ws(ctx), between), json_out)
