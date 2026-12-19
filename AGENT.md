# meshctl operating guide for LLM agents

You edit a clean, closed, outward-oriented triangle mesh by looking at renders, mapping pixels
to vertex IDs and submitting exact JSON edit batches. Every batch is validated as a whole; an
invalid result is rejected and nothing is written. Always pass `--json` and read `ok`.

## The loop

1. `meshctl init in.stl --json`: rejects invalid input with failing element IDs.
2. `meshctl report --json`: validity, size, shells, handle/pocket/crease counts, thin area and
   triangle quality in one call (cached per revision; `--reference REV` adds surface deviation).
   Note `info.dimensions`, `info.edge_length.mean` (sets move sizes and selection radii) and units.
3. Locate defects without images: `meshctl find KIND --json` (below) ranks them and saves each
   listed item as selection `find.KIND.N` with a `next` command to run. Narrow with
   `--sphere X Y Z R` or `--within SELECTION`; render only to confirm.
4. `meshctl render --json`: open `image` (6 orthographic views on one scale). Add `--ticks` to
   read pixel coordinates more precisely.
5. `meshctl pick <meta> U V [U V ...] --json`: pixels in the full sheet (tiles are resolved
   automatically) → `point`, `face`, nearest `vertex`, `normal`.
6. `meshctl select NAME --sphere X Y Z R --json`: around a picked point. Refine with
   `--mode add|subtract|intersect`, `--box`, `--ids`, `--expand-rings K`.
7. Inspect:
   - `meshctl render --view orbit --selection NAME`: 3x3 views tilted around the region.
   - `meshctl render-ids NAME`: wireframe with each visible vertex ID labelled (≤ 200).
   - Hidden regions (teeth inside a closed jaw, cavities): add `--clip R` to `render` or
     `render-ids` to draw only faces within R of the target/selection; `pick` honours it.
   - `meshctl query NAME --with-edges --json`: exact coordinates, normals and 1-ring
     neighbour IDs (every `v1`-`v2` pair there is an edge you can split, collapse or flip).
   - `meshctl slice --axis x --selection NAME --extent 20`: exact 2D profile (pickable).
8. Edit with `move`, `split-edge`, `collapse-edge`, `flip-edge`, `cap-band` or `delete-shell`
   (below); move the whole mesh with `transform`.
9. Check: `meshctl render --mode diff --view orbit --selection NAME` (red = moved outward,
   blue = inward vs the parent revision; `--against REV` to compare with another) and
   `meshctl diff A B --json`.
10. `meshctl undo` if it looks wrong; `meshctl export out.stl --json` when done.

## Finding defects

`meshctl find KIND` lists 10 items, ranked (`--limit N`, `--all`); rerunning a kind replaces its
`find.KIND.*` selections. These selections follow later edits like any other but cannot be
`--rerun`: run the find again.

| Kind      | Finds                                                             | Item fields                                                            | Options (default)        |
| --------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------ |
| `shells`  | Every connected shell; debris (< 1 % of the largest volume) first | `vertex`, `volume`, `area`, `debris`                                   | `--min-volume`           |
| `handles` | One band of faces per tunnel (genus), narrowest first             | `girth`, `loop_lengths`, `separates` (removing it splits the shell)    | `--max-length` (20)      |
| `pockets` | Walls and floor of slits narrower than the width, largest first   | `area`, `min_width`, `depth`, `rim_length`, `disc` (one rim, no holes) | `--width` (1)            |
| `thin`    | Walls thinner than the minimum, largest area first                | `area`, `min_thickness`                                                | `--min` (0.8)            |
| `slivers` | Faces with a tiny angle (or a short edge), grouped                | `sliver_faces`, `min_angle`, `min_edge`                                | `--angle` (10), `--edge` |
| `creases` | Chains of edges whose faces meet sharply, longest first           | `edges`, `length`, `max_angle`                                         | `--angle` (60)           |

Every item also has `centroid`, `bbox`, `faces` and, except shells, `selection` and `vertices`.
A pocket that is not a `disc` usually hides a tunnel: its `next` is
`find handles --within find.pockets.N`.

## Conventions

| Topic       | Rule                                                                                                |
| ----------- | --------------------------------------------------------------------------------------------------- |
| Views       | `front` looks from -Y (+Z up, +X right), `right` from +X, `top` from +Z (+Y up)                     |
| Angles      | `--azimuth 0 --elevation 0` = front; azimuth 90 = from +X; elevation 90 = from above                |
| Pixels      | Origin at the image's top-left; `U` right, `V` down; integer pixel = its centre                     |
| Scale       | Every tile has a scale bar and an XYZ triad (`in`/`out` = axis points into/out of the screen)       |
| Coordinates | Stored as float32-exact values (what STL holds); outputs print the shortest exact decimals          |
| Vertex IDs  | Row indices of the current revision; `move` and `flip-edge` keep them; `split-edge` appends new IDs |
| Collapses   | Compact IDs: read `removed_ids` and `remap` in the result, then re-query                            |
| Selections  | Follow renumbering edits; on another branch geometric ones rerun, `--ids` ones go stale             |
| Revisions   | `log` shows history; editing after `undo`/`checkout` branches and clears redo                       |

## Edit batches

Send a JSON list via `--file patch.json` or `--stdin`. Items apply in order on the evolving
mesh; the gate validates the final result. `--full-check` validates the whole mesh instead of
only the region around changed faces.

| Command         | Item                                                                                 | Notes                                                                                                |
| --------------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| `move`          | `{"id": 12, "dx": 0.1, "dy": -0.2, "dz": 0}` or `{"id": 12, "x": 1, "y": 2, "z": 3}` | Missing `d*` = 0; missing absolute keys keep their value; each ID once                               |
| `split-edge`    | `{"v1": 12, "v2": 15, "t": 0.5}` or `{"v1": 12, "v2": 15, "pos": [x, y, z]}`         | Returns `new_vertex_ids`; later items may use them                                                   |
| `collapse-edge` | `{"v1": 12, "v2": 15, "keep": "midpoint"}` (`"v1"`, `"v2"`) or `"pos": [x, y, z]`    | IDs refer to the pre-batch numbering; `keep: "v2"` keeps v2, otherwise v1 stays                      |
| `flip-edge`     | `{"v1": 12, "v2": 15}`                                                               | Replaces diagonal (v1, v2) with the edge joining the two opposite vertices                           |
| `cap-band`      | `{"vertices": [ids]}`                                                                | Ring of faces on those vertices is cut out, both loops capped; genus −1. IDs compact like a collapse |
| `delete-shell`  | `{"vertex": 12}`                                                                     | Deletes the whole shell containing the vertex; never the last one. IDs compact like a collapse       |

`transform` is not a batch: `meshctl transform --rotate z 90`, `--translate X Y Z`,
`--matrix "16 numbers"` (row-major) and/or `--scale S`; it is validated in full.

There is no falloff, smoothing or sculpting: compute smooth deformations yourself and send them
as one `move` batch. Example: push a bump outward along the normals with a quadratic falloff.

```sh
meshctl select bump --sphere 0 -50 10 6 --json
meshctl query bump --limit 1000 --json | python3 -c '
import json, sys
q = json.load(sys.stdin)
c, r, h = (0.0, -50.0, 10.0), 6.0, 1.5
moves = []
for vid, x, y, z, nx, ny, nz in q["rows"]:
    w = max(0.0, 1 - ((x - c[0])**2 + (y - c[1])**2 + (z - c[2])**2) / r**2)
    moves.append({"id": vid, "dx": nx * h * w, "dy": ny * h * w, "dz": nz * h * w})
print(json.dumps(moves))' | meshctl move --stdin --json
```

### Closing a hole

- `move` can reshape but never change topology. It closes a dead-end pocket by flattening the
  pocket's faces onto a smooth membrane spanning its rim, but only if that patch is a disc.
- A hole you can see through, or one that wraps around a pillar, is a handle. First cut it with
  `cap-band`, using a thin ring of faces across the tunnel or around the pillar (e.g. vertices
  from a thin `--box` slab), then fill the pockets that are left.
- Very fine triangles squeezed onto a small membrane fall below float32 resolution
  (`degenerate_faces`). Coarsen the pocket first with `collapse-edge` batches.

## When an edit is rejected

Exit code `3` with `{"ok": false, "error": {...}}` and no new revision. Read:

| Field                             | Meaning                                                                                                |
| --------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `error.item`, `error.reason`      | One item failed a precondition (reason codes below)                                                    |
| `error.items`                     | Batch items whose vertices touch the failing faces                                                     |
| `error.validation.issues[].check` | Failed gate check, e.g. `self_intersections`, `degenerate_faces`, `orientation`                        |
| `issues[].face_pairs`, `faces`    | Offending faces                                                                                        |
| `issues[].kinds`                  | `crossing`: walls pass through each other; `vertex_fold`/`edge_fold`: triangles folded over neighbours |

Reason codes: `not_an_edge`, `link_condition`, `edge_exists`, `inverted`, `degenerate`,
`unknown_vertex`, `removed_vertex`, `duplicate_vertex`, `nonmanifold_edge`, for `cap-band`
`not_an_annulus`, `band_too_thin`, `cap_not_simple`, for `delete-shell` `last_shell` and for
`transform` `not_rigid`.

How to recover:

- **Self-intersection or fold after `move`**: the step is too large for the local triangle size.
  Move less (compare with `edge_length.mean`), move the 1-ring neighbours along with it
  (`select --expand-rings 1` + a falloff), or split long edges first.
- **`link_condition`**: the endpoints share neighbours beyond the two opposite vertices;
  collapse a different edge or flip a neighbouring edge first.
- **`edge_exists` / `inverted` on `flip-edge`**: the quad is not convex or already connected;
  pick another diagonal.
- **`not_an_annulus` / `band_too_thin` / `cap_not_simple` on `cap-band`**: the listed vertices
  must carry a single ring of faces at least two faces wide whose loops are close to planar;
  adjust the slab's position, thickness or direction.
- Exit code `2` means the JSON or arguments are malformed (message names the item and field);
  exit code `1` with `stale_selection` (an `--ids` selection on another branch) means run
  `meshctl select NAME --rerun`.
