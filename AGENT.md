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
   `--mode add|subtract|intersect`, `--box`, `--shell X Y Z` (whole shell), `--ids`,
   `--expand-rings K`. `--facing X Y Z DEG` keeps only the step's vertices whose normal is
   within DEG of the direction (the floor of a slit without its roof).
7. Inspect:
   - `meshctl render --view orbit --selection NAME`: 3x3 views tilted around the region.
   - `meshctl render-ids NAME`: wireframe with each visible vertex ID labelled (≤ 200).
   - Hidden regions (teeth inside a closed jaw, cavities): add `--clip R` to `render` or
     `render-ids` to draw only faces within R of the target/selection; `pick` honours it.
     `render --auto --target X Y Z` (or `--selection`) picks one view that sees the spot and
     the clip it needs (`auto` in the result).
   - `meshctl query NAME --with-edges --json`: exact coordinates, normals and 1-ring
     neighbour IDs (every `v1`-`v2` pair there is an edge you can split, collapse or flip).
   - `meshctl slice --axis x --selection NAME --extent 20`: exact 2D profile (pickable).
8. Repair with an operator (`fill-pocket`, `close-handle`, `separate`, `coarsen`, `tidy`,
   `remesh`, `smooth`; below) or edit with `move`, `split-edge`, `collapse-edge`, `flip-edge`, `cap-band`
   or `delete-shell`; move the whole mesh with `transform`.
9. Check: `meshctl render --auto --target X Y Z --compare REV` shows REV (left) and the result
   (right) from the same camera in one image (`pick` maps to the right one), or
   `meshctl render --mode diff --view orbit --selection NAME` (red = moved outward,
   blue = inward vs the parent revision; `--against REV` to compare with another) and
   `meshctl diff A B --json`.
10. `meshctl undo` if it looks wrong; when done `meshctl report --out qa/` (QA package) and
    `meshctl export out.stl --json` (also `.ply`, `.obj`, `.3mf`; `--lod E` for a lighter copy).

## Finding defects

`meshctl find KIND` lists 10 items, ranked (`--limit N`, `--all`); rerunning a kind replaces its
`find.KIND.*` selections. These selections follow later edits like any other but cannot be
`--rerun`: run the find again.

| Kind      | Finds                                                             | Item fields                                                            | Options (default)                  |
| --------- | ----------------------------------------------------------------- | ---------------------------------------------------------------------- | ---------------------------------- |
| `shells`  | Every connected shell; debris (< 1 % of the largest volume) first | `vertex`, `volume`, `area`, `gap` (to the nearest shell), `debris`     | `--min-volume`                     |
| `handles` | One band of faces per tunnel (genus), narrowest first             | `girth`, `loop_lengths`, `separates` (removing it splits the shell)    | `--max-length` (20), `--max-girth` |
| `pockets` | Walls and floor of slits narrower than the width, largest first   | `area`, `min_width`, `depth`, `rim_length`, `disc` (one rim, no holes) | `--width` (1)                      |
| `thin`    | Walls thinner than the minimum, largest area first                | `area`, `min_thickness`                                                | `--min` (0.8)                      |
| `slivers` | Faces with a tiny angle (or a short edge), grouped                | `sliver_faces`, `min_angle`, `min_edge`                                | `--angle` (10), `--edge`           |
| `creases` | Chains of edges whose faces meet sharply, longest first           | `edges`, `length`, `max_angle`                                         | `--angle` (60)                     |

Every item also has `centroid`, `bbox`, `faces` and, except shells, `selection` and `vertices`.
A pocket's `area`, `depth`, `rim_length` and `disc` describe the region `fill-pocket` replaces
(the pocket grown by one ring). One that is not a `disc` usually hides a tunnel: its `next` is
`find handles --within find.pockets.N`.

## Conventions

| Topic        | Rule                                                                                                                                |
| ------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Views        | `front` looks from -Y (+Z up, +X right), `right` from +X, `top` from +Z (+Y up)                                                     |
| Angles       | `--azimuth 0 --elevation 0` = front; azimuth 90 = from +X; elevation 90 = from above                                                |
| Pixels       | Origin at the image's top-left; `U` right, `V` down; integer pixel = its centre                                                     |
| Scale        | Every tile has a scale bar and an XYZ triad (`in`/`out` = axis points into/out of the screen)                                       |
| Coordinates  | Stored as float32-exact values (what STL holds); outputs print the shortest exact decimals                                          |
| Vertex IDs   | Row indices of the current revision; `move` and `flip-edge` keep them; `split-edge` appends new IDs                                 |
| Collapses    | Compact IDs: read `removed_ids` and `remap` in the result, then re-query                                                            |
| Selections   | Follow renumbering edits; on another branch geometric ones rerun, `--ids` ones go stale                                             |
| Revisions    | `log` shows history; editing after `undo`/`checkout` branches and clears redo                                                       |
| Regions      | Selections named `region.NAME` (e.g. `region.mandible`); `regions` lists them, `find` items and `report` name the ones they lie in  |
| Fewer tokens | `meshctl --fields a,b.c CMD --json` prints only those keys; on lists they apply per element (`--fields items.selection,items.next`) |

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

## Operators

Operators run a whole repair as one revision: `--selection NAME` names the region (usually a
`find.KIND.N` item). Each tries gentle recipes first and wider ones if the gate rejects them
(`attempts` in the result), then checks the expected topology change and the lock.

| Command                                      | Does                                                                                                                                                                                                           | Expects            |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------ |
| `fill-pocket -s S [--grow 1]`                | Replaces a disc of surface by a smooth patch across its rim (closes slits, crevices)                                                                                                                           | no topology change |
| `close-handle -s S [--allow-split]`          | Cuts each handle at its narrowest and patches both openings, changing as little material as it can; a fill never leaves a plug thinner than an eighth of the tunnel's width (or half the wall it runs through) | genus −1 per band  |
| `separate --seed-a A --seed-b B [--gap 0.2]` | Cuts every contact between two parts through the solid, also fused ones, leaving gap                                                                                                                           | one more shell     |
| `coarsen -s S --max-error E`                 | Decimates within E of the surface; border fixed                                                                                                                                                                | no topology change |
| `tidy -s S --max-error E`                    | Rids S and 2 rings around it of needles (collapse, Delaunay flips) within E; commits only if the worst angle there improves                                                                                    | no topology change |
| `remesh -s S --edge L [--max-deviation D]`   | Rebuilds triangles at edge length L on the same surface                                                                                                                                                        | no topology change |
| `smooth -s S [--iterations 5] [--force 0.3]` | Volume-preserving relaxation of the interior; border fixed; IDs kept; vertices around faces it would fold stay put (`frozen`)                                                                                  | no topology change |

Patches may relax one or two rings of the surrounding surface where they meet it. Check every
result with `meshctl render --mode diff --against REV --target X Y Z --clip R`.

### Recipes

- **Hole in a tooth or bone (dead end)**: `find pockets --sphere X Y Z R` → `fill-pocket -s
  find.pockets.1`. A pocket that is not a `disc` hides a tunnel: `find handles --within
  find.pockets.N`, `close-handle` each band, then `find pockets` again.
- **Micro-tunnels (scan noise)**: `find handles --sphere <the region> --max-girth 1`, then
  `close-handle -s find.handles.1` and find again (IDs change) until none is left. Keep the
  sphere on the region: a sub-millimetre canal elsewhere may be a foramen. Every operator
  reports `volume_delta`: a negative one from `close-handle` means the handle was a bridge
  of material across air that was cut away, not a tunnel filled (`undo` if that material is
  real). After `separate`, scope this to the cut: `--within separate.cut`.
- **Remove a thin wall with a hole in it** (a lip between two openings): `find thin --sphere
  <it>` → `close-handle -s find.thin.N` deletes the wall and patches where it met the
  surface (genus −1, `volume_delta` < 0); then clean the edge with the burr recipe.
- **Needle triangles**: `find slivers --angle 1` → `tidy -s find.slivers.1 --max-error 0.01`,
  find again (IDs change); on `no_change` (a cap on a sharp crease) go on with the next item,
  then sweep the rest once more with a looser `--max-error` (still below the scan's resolution).
  `remesh` rebuilds at a fixed edge length and leaves new needles along its border.
- **Burrs after a cut** (knife edges where a slot met the surface at a grazing angle):
  `find thin --min 0.1 --within separate.cut` → `select find.thin.1 --expand-rings 2` →
  `smooth -s find.thin.1 --max-deviation 0.05`, find again. Smoothing keeps volume, so it
  cannot thicken a membrane: when an item's `min_thickness` stops rising, go on with the
  next. Keep it to the cut; thin bone elsewhere is anatomy.
- **Hole through a thin plate (see-through)**: it is a handle: `find handles --sphere ...` →
  `close-handle -s find.handles.N` (one patch on each side of the plate).
- **Separate two parts (e.g. the mandible)**: seeds must be large and reach close to every
  contact, because the shortest surface cut between them decides where the contacts are; small
  seeds are just cut around. Build them from boxes: `select jaw --box <below the teeth>`, then
  `--mode add --box` over each condyle head up to just under the joint space (find it with
  `slice`). Where the joint is fused there is little surface around the head, and the
  shortest surface cut runs through the neck or over the fossa: seed both walls of what is
  left of the joint space, `select jaw --mode add --box <around it> --facing 0 0 1 60` (its
  floor) and `select skull --mode add --box <around it> --facing 0 0 -1 60` (its roof), plus
  `select skull --box <the vault>`. Keep every box off bone of the other part: seed vertices
  the surface cut can only keep as small islands inside the other part are ignored and
  counted in `seed_islands`.
  `separate --seed-a jaw --seed-b skull` voxelizes a `--margin` (4) box around each contact,
  splits the bone at its narrowest bridges and cuts them with `--gap` (0.2) clearance
  (`--voxel`, default gap / 3); surfaces that are only close are not touched. A box whose
  contact runs out of it grows (`zones_grown`); bone cut loose from both parts is given back
  to the part it is joined to (`chips_rejoined`). `zones` lists each box. `still_connected`: a
  seed misses a part or a contact lies outside every zone (grow the seeds, raise `--margin`).
  `loose_pieces`: a seed covers bone of the other part at each listed `bbox` (trim it). It is
  slow (about 12 min on a 1.7M-face skull): run it once,
  then check the cut with `slice` through each contact. The new cut surface is saved as the
  selection `separate.cut` for the clean-up below (micro-tunnels, burrs), and the edges where
  it meets the old surface as `separate.rim`. To round those edges slightly: `select
  separate.rim --expand-rings 1` → `smooth -s separate.rim --iterations 3 --max-deviation 0.1`.
- **Debris**: `find shells` → the `next` command (`delete-shell`). `gap` is the distance to
  the nearest other shell: a fragment floating a few mm away is debris, a part touching
  another (gap ≈ 0) is not. `select NAME --shell X Y Z` selects a whole shell.
- Atomic edits remain for fine control: `move` reshapes without changing topology;
  `cap-band` removes a handle through a ring of faces you choose.

## The lock

`meshctl lock --max-deviation D [--reference REV] [--protect SEL ...]` makes every later edit
and operator keep vertices outside its region within D of the reference surface (default: the
head when locking) and never move protected vertices. An operator's region is its selection
(plus relaxed rings); an atomic edit has none unless given `--allow SEL`. `meshctl lock` shows
it, `--off` clears it, and `transform` refuses while it is on. Lock before repairing anatomy.

## Landmarks and measurements

`meshctl landmark set NAME --at X Y Z` snaps the point to the surface (`snapped` = how far). A
landmark keeps the revision it was set on; on any other revision it is carried through the
`transform`s in between and snapped again, so it survives repairs, undo and branches.
`landmark list` also names the standard ones still missing; `landmark export out.mrk.json
[--coordinate-system LPS|RAS]` writes a 3D Slicer point list (name the system the mesh is in).

Standard names: `nasion`, `glabella`, `opisthocranion`, `euryon_l`/`_r`, `zygion_l`/`_r`,
`porion_l`/`_r`, `orbitale_l`/`_r`, `prosthion`, `menton`, `gonion_l`/`_r`, `bregma`, `lambda`,
`basion`, `opisthion` (`_l`/`_r` = the subject's left/right). Any other name is allowed.

| `measure` key           | Between                   |
| ----------------------- | ------------------------- |
| `cranial_length`        | glabella – opisthocranion |
| `cranial_breadth`       | euryon_l – euryon_r       |
| `bizygomatic_breadth`   | zygion_l – zygion_r       |
| `basion_bregma_height`  | basion – bregma           |
| `upper_facial_height`   | nasion – prosthion        |
| `total_facial_height`   | nasion – menton           |
| `bigonial_breadth`      | gonion_l – gonion_r       |
| `biporionic_breadth`    | porion_l – porion_r       |
| `cranial_base_length`   | basion – nasion           |
| `foramen_magnum_length` | basion – opisthion        |

`measure --between A B` measures any pair. `transform --frankfort` (needs `porion_l`, `porion_r`,
`orbitale_l`) moves the skull into the Frankfort frame: the plane through those three points
becomes XY, the origin is mid-porion, +X points to the subject's right, +Y forward and +Z up.
A `warning` means most of the mesh ended below the plane: check the left/right labels.

`meshctl report --out DIR` writes `report.json`, `report.md` (checks, deviation histogram
against `--reference`, default revision 0, every repair with its region and largest
displacement, landmarks, measurements, history) and `deviation.png`.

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
`not_an_annulus`, `band_too_thin`, `cap_not_simple`, for `delete-shell` `last_shell`, for
`transform` `not_rigid`, for operators `invalid_result` (every recipe failed the gate; see
`attempts`), `no_change` (nothing to improve), `unexpected_topology`, `not_a_disc`, `still_connected`, `loose_pieces`, and from the lock or
`--max-deviation` `deviation_exceeded` and `protected_vertex`; `transform --frankfort` without
its landmarks exits `2` with `missing_landmark`.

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
- **`deviation_exceeded`**: the edit moves vertices outside its region too far; edit less, or
  name the region with `--allow SEL` (atomic edits). **`protected_vertex`**: leave that
  selection alone or change the lock.
- **`invalid_result` on an operator**: the patch meets nearby surface; grow or shrink the
  selection (`select NAME --expand-rings 1`) or split the region.
- Exit code `2` means the JSON or arguments are malformed (message names the item and field);
  exit code `1` with `stale_selection` (an `--ids` selection on another branch) means run
  `meshctl select NAME --rerun`.
