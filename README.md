# meshctl

[Install](#install) · [Quick start](#quick-start) · [Commands](#commands) ·
[Headless rendering](#headless-rendering) · [Agent guide][agent]

[agent]: AGENT.md

`meshctl` is a headless CLI that lets a multimodal LLM (or a person) inspect and directly edit
clean, watertight STL meshes such as skulls with 50k to 1M+ triangles. Every edit is validated
(closed 2-manifold, outward, no self-intersections) and rolled back if it would break the mesh.

## Install

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run meshctl --help
```

From another folder, run it with `uv run --project /path/to/meshctl meshctl ...`. The workspace
`.meshwork/` is created in the current directory (override with `-w PATH` or
`MESHCTL_WORKSPACE`).

Geometry operations use [MeshLib](https://meshlib.io), which is free for non-commercial,
evaluation and educational use only; commercial use requires a MeshLib commercial license.

## Quick start

Commands below assume `meshctl` is on `PATH` (`source .venv/bin/activate`, or prefix `uv run`).

```sh
meshctl init skull.stl                  # weld, validate, store revision 0
meshctl render                          # 6-view contact sheet + sidecar JSON
meshctl pick .meshwork/renders/overview-clay-r0-001.json 256 278
```

Example `pick` output (radius-10 icosphere):

```text
revision 0
(256, 278) tile=front: point=[0.0210938, -9.99875, -0.0210938] face=3093 vertex=1544 (d=0.02986) normal=[0.03458, -0.99909, -0.02477]
```

```sh
meshctl select spot --sphere 0.02 -9.99 -0.02 1.5
meshctl render-ids spot                 # zoomed wireframe with vertex ID labels
echo '[{"id": 1544, "dy": -0.3}]' | meshctl move --stdin
meshctl render --mode diff --view orbit --selection spot
meshctl export edited.stl
```

Add `--json` to any command for compact JSON on stdout (`{"ok": true, ...}` or
`{"ok": false, "error": {...}}`).

| Exit code | Meaning                                                            |
| --------- | ------------------------------------------------------------------ |
| `0`       | Success                                                            |
| `1`       | Error: missing workspace, revision or selection; stale selection   |
| `2`       | Usage or input error (bad arguments, malformed JSON patch)         |
| `3`       | Invalid mesh (`init`, `validate`, `export`) or rejected edit batch |

## Commands

| Command                                                 | Purpose                                                                                                                       |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `init <in.stl>`                                         | Weld, validate (reject invalid input) and create revision 0                                                                   |
| `info`, `validate`                                      | Mesh summary; full validity gate with failing element IDs                                                                     |
| `report`                                                | One-call overview: validity, shells, handles, pockets, thin area, creases, triangle quality; `--out DIR` writes a QA package  |
| `find shells\|handles\|pockets\|thin\|slivers\|creases` | Ranked defects, each saved as selection `find.KIND.N` with the command to run next                                            |
| `log`, `undo`, `redo`, `checkout <rev>`, `diff <a> <b>` | History and revision comparison                                                                                               |
| `render`                                                | `--mode clay\|wire\|flat\|selection\|diff`, `--view overview\|orbit\|view`, `--clip R` (cutaway), `--compare REV`, `--auto`   |
| `pick <meta.json> U V [U V ...]`                        | Pixels of a render or slice back to 3D point, face, vertex and normal                                                         |
| `render-ids <selection>`                                | Labelled vertex IDs for a small selection (default cap 200; `--clip R` too)                                                   |
| `slice --axis x\|y\|z` or `--normal NX NY NZ`           | 2D cross-section through `--through X Y Z` or `--selection`                                                                   |
| `select <name>`, `selections`                           | `--sphere`, `--box`, `--shell`, `--ids`, `--all`, `--rerun`; `--mode`, `--expand-rings`, `--facing`                           |
| `regions`                                               | Named regions: selections called `region.NAME`                                                                                |
| `query <name>`                                          | `(id, x, y, z, nx, ny, nz)` table, `--with-edges`, default cap 300 (`--limit`)                                                |
| `move`, `split-edge`, `collapse-edge`, `flip-edge`      | JSON batches via `--file` or `--stdin`; `--full-check` validates the whole mesh                                               |
| `cap-band`                                              | Remove a handle: cut out a ring of faces and cap both openings (plugs a tunnel, cuts a pillar)                                |
| `delete-shell`                                          | Delete whole shells (debris) via a JSON batch `[{"vertex": id}]`                                                              |
| `transform`                                             | Whole-mesh `--translate`, `--rotate AXIS DEG`, `--matrix` and/or `--scale` (no reflections), or `--frankfort`                 |
| `fill-pocket`, `close-handle`, `separate`               | Repair operators: close a slit, close a tunnel, cut two fused parts apart (e.g. the mandible)                                 |
| `coarsen`, `tidy`, `remesh`, `smooth`                   | Region operators on a selection: decimate, remove needles, rebuild triangles, relax                                           |
| `lock`                                                  | Keep every later edit within a deviation of a reference revision; protect selections                                          |
| `export <out.stl\|.ply\|.obj\|.3mf>`                    | Write the file labelled with revision and units (`--ascii` STL, `--lod E` decimated copy); validates fully unless known valid |
| `landmark set\|list\|rm\|export`, `measure`             | Anatomical landmarks (snapped, follow edits), craniometric distances, 3D Slicer `.mrk.json` export                            |

Run `meshctl <command> --help` for every option; `meshctl --fields a,b.c <command> --json` prints only those keys. Edit formats and the recommended loop are in
the [agent guide][agent].

## Headless rendering

Rendering is always off-screen (`pyvista.OFF_SCREEN = True`). Without a display, the VTK wheel
falls back to EGL (needs `libEGL`, e.g. Mesa). If no GPU/EGL context is available, use either:

| Option | Command                                                                           |
| ------ | --------------------------------------------------------------------------------- |
| OSMesa | `VTK_DEFAULT_OPENGL_WINDOW=vtkOSOpenGLRenderWindow meshctl render` (needs OSMesa) |
| Xvfb   | `xvfb-run -a meshctl render`                                                      |

## Development

```sh
uv run pytest
```

The pure core lives in `src/meshctl/core/` (no CLI imports); `meshctl.core.api` exposes every
command as a function returning a JSON-ready dict.
