"""Headless rendering (VTK through PyVista) plus Pillow composition and annotations.

Tiles are rendered off-screen with explicit cameras (see :mod:`meshctl.core.camera`), then
composed with Pillow into contact sheets carrying a header, per-tile labels, an XYZ axis triad,
a scale bar and optional pixel-coordinate ticks. All overlays are drawn with the same camera
model that ``pick`` inverts, so pixel positions in the PNG map exactly back to the mesh.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .camera import (
    STANDARD_VIEWS,
    VIEW_AXIS_LABEL,
    Camera,
    angles_from_direction,
    direction_from_angles,
    fit_camera,
    look_at,
)
from .mesh import FloatArray, Mesh, unit

BG = (34, 38, 46)
GAP = (14, 16, 20)
CLAY = (0.84, 0.81, 0.76)
EDGE = (0.12, 0.12, 0.14)
HIGHLIGHT = (255, 130, 30)
TEXT = (240, 240, 240)
AXIS_RGB = {"X": (235, 75, 75), "Y": (95, 205, 95), "Z": (85, 145, 255)}
NEG_RGB = np.array([59, 76, 192], dtype=np.float64)
MID_RGB = np.array([221, 221, 221], dtype=np.float64)
POS_RGB = np.array([180, 4, 38], dtype=np.float64)
HEADER_H = 22
TICK_TOP = 18
TICK_LEFT = 38
LEGEND_H = 46
GAP_PX = 4


def configure_pyvista() -> Any:
    """Import PyVista configured for off-screen rendering with quiet VTK logging."""
    import pyvista as pv
    from vtkmodules.vtkCommonCore import vtkLogger, vtkObject

    pv.OFF_SCREEN = True
    vtkLogger.SetStderrVerbosity(vtkLogger.VERBOSITY_ERROR)
    vtkObject.GlobalWarningDisplayOff()
    return pv


def font(size: int = 13) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pillow's bundled scalable font."""
    return ImageFont.load_default(size=size)


def diverging_rgb(t: FloatArray) -> np.ndarray:
    """Blue (-1) -> grey (0) -> red (+1) colours as uint8 RGB."""
    t = np.clip(np.asarray(t, dtype=np.float64), -1.0, 1.0)
    a = np.abs(t)[:, None]
    end = np.where(t[:, None] < 0, NEG_RGB, POS_RGB)
    return np.round(MID_RGB * (1 - a) + end * a).astype(np.uint8)


def nice_length(x: float) -> float:
    """Largest 1/2/5 x 10^k not exceeding ``x``."""
    if x <= 0:
        return 0.0
    base = 10.0 ** math.floor(math.log10(x))
    for m in (5.0, 2.0, 1.0):
        if m * base <= x:
            return m * base
    return base


def fmt_len(x: float) -> str:
    """Compact number formatting for labels."""
    return f"{x:.6g}"


# --------------------------------------------------------------------------- tile rendering


@dataclass(slots=True)
class Style:
    """How the mesh is drawn."""

    flat: bool = False
    wire: bool = False
    vertex_rgb: np.ndarray | None = None
    face_rgb: np.ndarray | None = None
    points: FloatArray | None = None
    point_size: float = 9.0


@dataclass(slots=True)
class Tile:
    """One rendered view."""

    name: str
    label: str
    camera: Camera
    image: np.ndarray
    depth: np.ndarray | None = None


class SceneRenderer:
    """A single off-screen VTK scene reused for every tile of a sheet."""

    def __init__(self, mesh: Mesh, width: int, height: int, style: Style) -> None:
        pv = configure_pyvista()
        poly = pv.PolyData.from_regular_faces(mesh.vertices, mesh.faces.astype(np.int64))
        if not style.flat:
            poly.point_data.active_normals = mesh.vertex_normals()
        kwargs: dict[str, Any] = {
            "show_edges": style.wire,
            "edge_color": EDGE,
            "line_width": 1.0,
            "ambient": 0.12,
            "diffuse": 0.85,
            "specular": 0.12,
            "specular_power": 25.0,
            "show_scalar_bar": False,
            "smooth_shading": False,
        }
        if style.vertex_rgb is not None:
            poly.point_data["rgb"] = style.vertex_rgb
            kwargs.update(scalars="rgb", rgb=True, preference="point")
        elif style.face_rgb is not None:
            poly.cell_data["rgb"] = style.face_rgb
            kwargs.update(scalars="rgb", rgb=True, preference="cell")
        else:
            kwargs["color"] = CLAY
        self.pl = pv.Plotter(window_size=(width, height), off_screen=True)
        self.pl.set_background(tuple(c / 255 for c in BG))
        actor = self.pl.add_mesh(poly, **kwargs)
        actor.prop.interpolation = "flat" if style.flat else "phong"
        if style.points is not None and len(style.points):
            self.pl.add_points(
                np.asarray(style.points, dtype=np.float64),
                color=tuple(c / 255 for c in HIGHLIGHT),
                point_size=style.point_size,
                render_points_as_spheres=True,
            )

    def render(self, cam: Camera, want_depth: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Render one view; optionally also return per-pixel view depth (inf = background)."""
        c = self.pl.camera
        c.position = tuple(cam.position)
        c.focal_point = tuple(cam.focal_point)
        c.up = tuple(cam.view_up)
        c.parallel_projection = cam.parallel
        c.parallel_scale = cam.parallel_scale
        c.view_angle = cam.view_angle
        self.pl.renderer.camera_set = True
        self.pl.renderer.reset_camera_clipping_range()
        # screenshot() only renders on the very first call; later tiles need an explicit
        # render (a no-op before the first screenshot) or they would repeat the first view.
        self.pl.render()
        img = np.asarray(self.pl.screenshot(None, return_img=True))[..., :3].copy()
        depth = None
        if want_depth:
            z = np.asarray(
                self.pl.get_image_depth(fill_value=np.nan, reset_camera_clipping_range=False)
            )
            depth = np.where(np.isnan(z), np.inf, -z)
        return img, depth

    def close(self) -> None:
        """Release the render window."""
        self.pl.close()


def render_tiles(
    mesh: Mesh, cams: Sequence[tuple[str, str, Camera]], style: Style, want_depth: bool = False
) -> list[Tile]:
    """Render each ``(name, label, camera)``."""
    w, h = cams[0][2].width, cams[0][2].height
    scene = SceneRenderer(mesh, w, h, style)
    try:
        tiles = []
        for name, label, cam in cams:
            img, depth = scene.render(cam, want_depth)
            tiles.append(Tile(name, label, cam, img, depth))
        return tiles
    finally:
        scene.close()


# --------------------------------------------------------------------------- cameras per view


def clearance(mesh: Mesh, target: FloatArray) -> float:
    """A camera distance from ``target`` that keeps every vertex in front of the camera."""
    return float(np.sqrt(((mesh.vertices - target) ** 2).sum(axis=1).max())) * 1.5 + 1e-6


def overview_cameras(mesh: Mesh, size: int) -> list[tuple[str, str, Camera]]:
    """Six orthographic views sharing one scale."""
    center = 0.5 * np.add(*mesh.bounds())
    clr = clearance(mesh, center)
    need = []
    for az, el in STANDARD_VIEWS.values():
        to_cam, up = direction_from_angles(az, el)
        need.append(fit_camera(mesh.vertices, to_cam, up, size, size, clr).parallel_scale)
    half = max(need)
    cams = []
    for name, (az, el) in STANDARD_VIEWS.items():
        to_cam, up = direction_from_angles(az, el)
        cam = fit_camera(mesh.vertices, to_cam, up, size, size, clr, half_height=half)
        cams.append((name, f"{name} (from {VIEW_AXIS_LABEL[name]})", cam))
    return cams


def _rotate(v: FloatArray, axis: FloatArray, degrees: float) -> FloatArray:
    """Rodrigues rotation of ``v`` about unit ``axis``."""
    t = math.radians(degrees)
    return (
        v * math.cos(t)
        + np.cross(axis, v) * math.sin(t)
        + axis * float(axis @ v) * (1 - math.cos(t))
    )


def orbit_cameras(
    mesh: Mesh,
    target: FloatArray,
    azimuth: float,
    elevation: float,
    half_height: float,
    size: int,
    parallel: bool = True,
) -> list[tuple[str, str, Camera]]:
    """3x3 grid around the base view: rows tilt the camera up 35 / 0 / down 35 degrees, columns
    swing it left 40 / 0 / right 40 degrees, both relative to the base view's own axes."""
    clr = clearance(mesh, target)
    d0, u0 = direction_from_angles(azimuth, elevation)
    r0 = unit(np.cross(-d0, u0))
    cams = []
    for pitch in (35.0, 0.0, -35.0):
        for yaw in (-40.0, 0.0, 40.0):
            d = _rotate(d0, u0, yaw)
            r = _rotate(r0, u0, yaw)
            d = _rotate(d, r, -pitch)
            up = _rotate(u0, r, -pitch)
            az, el = angles_from_direction(d)
            cam = look_at(target, d, up, half_height, size, size, clr, parallel)
            cams.append(
                (
                    f"yaw{yaw:+.0f}_pitch{pitch:+.0f}",
                    f"yaw {yaw:+.0f} pitch {pitch:+.0f} (az {az:.0f} el {el:.0f})",
                    cam,
                )
            )
    return cams


def single_camera(
    mesh: Mesh,
    target: FloatArray,
    azimuth: float,
    elevation: float,
    half_height: float,
    width: int,
    height: int,
    parallel: bool = True,
) -> list[tuple[str, str, Camera]]:
    """One camera looking at ``target``."""
    to_cam, up = direction_from_angles(azimuth, elevation)
    cam = look_at(target, to_cam, up, half_height, width, height, clearance(mesh, target), parallel)
    return [("view", f"az {azimuth:.0f} el {elevation:.0f}", cam)]


# --------------------------------------------------------------------------- composition


def _text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int = 13,
    fill: tuple[int, ...] = TEXT,
    bg: tuple[int, ...] | None = (0, 0, 0, 150),
) -> None:
    f = font(size)
    if bg is not None:
        x0, y0, x1, y1 = draw.textbbox(xy, text, font=f)
        draw.rectangle((x0 - 3, y0 - 2, x1 + 3, y1 + 2), fill=bg)
    draw.text(xy, text, font=f, fill=fill)


def _scale_bar(
    draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, cam: Camera, units: str
) -> None:
    px = cam.pixel_size()
    length = nice_length(0.22 * w * px)
    if length <= 0:
        return
    bar = length / px
    bx, by = x0 + 12, y0 + h - 14
    draw.rectangle((bx - 4, by - 22, bx + bar + 4, by + 6), fill=(0, 0, 0, 140))
    draw.line((bx, by, bx + bar, by), fill=TEXT, width=3)
    draw.line((bx, by - 5, bx, by + 3), fill=TEXT, width=2)
    draw.line((bx + bar, by - 5, bx + bar, by + 3), fill=TEXT, width=2)
    note = "" if cam.parallel else " @focus"
    draw.text((bx, by - 20), f"{fmt_len(length)} {units}{note}", font=font(12), fill=TEXT)


def _triad(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int, cam: Camera) -> None:
    right, up, fwd = cam.basis
    cx, cy, size = x0 + w - 42, y0 + h - 42, 26
    draw.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=(0, 0, 0, 110))
    axes = []
    for name, vec in zip("XYZ", np.eye(3), strict=True):
        axes.append((float(vec @ fwd), name, float(vec @ right), -float(vec @ up)))
    for depth, name, sx, sy in sorted(axes, reverse=True):
        ex, ey = cx + sx * size, cy + sy * size
        color = AXIS_RGB[name] if depth <= 0.2 else tuple(int(c * 0.55) for c in AXIS_RGB[name])
        draw.line((cx, cy, ex, ey), fill=color, width=3)
        if math.hypot(sx, sy) > 0.15:
            tx, ty = cx + sx * (size + 8), cy + sy * (size + 8)
            draw.text((tx - 4, ty - 7), name, font=font(12), fill=color)
        else:
            draw.text(
                (cx + 5, cy - 15),
                f"{name} {'in' if depth > 0 else 'out'}",
                font=font(11),
                fill=color,
            )


def _ticks(draw: ImageDraw.ImageDraw, width: int, height: int, top: int, left: int) -> None:
    f = font(10)
    for x in range(0, width, 50):
        if x < left:
            continue
        major = x % 100 == 0
        draw.line((x, top - (8 if major else 4), x, top), fill=TEXT, width=1)
        if major:
            draw.text((x + 2, top - TICK_TOP + 1), str(x), font=f, fill=TEXT)
    for y in range(0, height, 50):
        if y < top:
            continue
        major = y % 100 == 0
        draw.line((left - (8 if major else 4), y, left, y), fill=TEXT, width=1)
        if major:
            draw.text((2, y + 1), str(y), font=f, fill=TEXT)


@dataclass(slots=True)
class Legend:
    """Colour legend for deviation renders."""

    vmax: float
    caption: str
    units: str


def _legend(draw: ImageDraw.ImageDraw, x: int, y: int, legend: Legend) -> None:
    bar_w, bar_h = 256, 12
    cols = diverging_rgb(np.linspace(-1, 1, bar_w))
    for i, c in enumerate(cols):
        draw.line((x + i, y, x + i, y + bar_h), fill=tuple(int(v) for v in c))
    f = font(11)
    v = legend.vmax
    draw.text((x, y + bar_h + 3), f"-{fmt_len(v)}", font=f, fill=TEXT)
    draw.text((x + bar_w // 2 - 3, y + bar_h + 3), "0", font=f, fill=TEXT)
    draw.text((x + bar_w - 40, y + bar_h + 3), f"+{fmt_len(v)} {legend.units}", font=f, fill=TEXT)
    draw.text((x + bar_w + 14, y), legend.caption, font=font(12), fill=TEXT)


def compose(
    tiles: Sequence[Tile],
    cols: int,
    header: str,
    units: str,
    ticks: bool,
    legend: Legend | None = None,
) -> tuple[Image.Image, list[list[int]]]:
    """Arrange tiles in a grid with all annotations. Returns the image and tile viewports
    ``[x0, y0, w, h]`` in final-image pixels."""
    th, tw = tiles[0].image.shape[:2]
    rows = math.ceil(len(tiles) / cols)
    left = TICK_LEFT if ticks else 0
    top = HEADER_H + (TICK_TOP if ticks else 0)
    grid_w = cols * tw + (cols - 1) * GAP_PX
    grid_h = rows * th + (rows - 1) * GAP_PX
    width = left + grid_w
    height = top + grid_h + (LEGEND_H if legend else 0)
    canvas = Image.new("RGBA", (width, height), GAP + (255,))
    viewports = []
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        x0, y0 = left + c * (tw + GAP_PX), top + r * (th + GAP_PX)
        canvas.paste(Image.fromarray(tile.image), (x0, y0))
        viewports.append([x0, y0, tw, th])
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.text((6, 4), header, font=font(13), fill=TEXT)
    for tile, (x0, y0, w, h) in zip(tiles, viewports, strict=True):
        _text(draw, (x0 + 8, y0 + 6), tile.label, size=13)
        _scale_bar(draw, x0, y0, w, h, tile.camera, units)
        _triad(draw, x0, y0, w, h, tile.camera)
    if ticks:
        _ticks(draw, width, top + grid_h, top, left)
    if legend:
        _legend(draw, left + 10, top + grid_h + 10, legend)
    return Image.alpha_composite(canvas, overlay).convert("RGB"), viewports


def save_with_sidecar(image: Image.Image, path: Path, sidecar: dict[str, Any]) -> Path:
    """Write ``path`` (PNG) and ``path.with_suffix('.json')``; returns the sidecar path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    meta_path = path.with_suffix(".json")
    sidecar = {
        **sidecar,
        "image": str(path.resolve()),
        "width": image.width,
        "height": image.height,
    }
    meta_path.write_text(json.dumps(sidecar, indent=1))
    return meta_path


def tiles_sidecar(tiles: Sequence[Tile], viewports: list[list[int]]) -> list[dict[str, Any]]:
    """Per-tile sidecar entries."""
    return [
        {"name": t.name, "label": t.label, "viewport": vp, "camera": t.camera.to_dict()}
        for t, vp in zip(tiles, viewports, strict=True)
    ]


# --------------------------------------------------------------------------- vertex ID labels


def place_labels(
    points: list[tuple[float, float]], texts: list[str], width: int, height: int, size: int = 13
) -> list[tuple[float, float, float, float]]:
    """Greedy non-overlapping label boxes next to each point; returns ``(x0, y0, x1, y1)``."""
    f = font(size)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    placed: list[tuple[float, float, float, float]] = []
    dots = [(u - 4, v - 4, u + 4, v + 4) for u, v in points]

    def overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        dx = min(a[2], b[2]) - max(a[0], b[0])
        dy = min(a[3], b[3]) - max(a[1], b[1])
        return dx * dy if dx > 0 and dy > 0 else 0.0

    for (u, v), text in zip(points, texts, strict=True):
        x0, y0, x1, y1 = probe.textbbox((0, 0), text, font=f)
        bw, bh = x1 - x0 + 6, y1 - y0 + 4
        best, best_cost = None, math.inf
        for dist in (6.0, 16.0, 30.0):
            for ang in range(0, 360, 45):
                dx, dy = math.cos(math.radians(ang)), -math.sin(math.radians(ang))
                cx, cy = u + dx * (dist + bw / 2), v + dy * (dist + bh / 2)
                box = (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
                cost = sum(overlap(box, p) for p in placed) * 4
                cost += sum(overlap(box, d) for d in dots)
                if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                    cost += 1e4
                cost += dist * 0.5
                if cost < best_cost:
                    best, best_cost = box, cost
            if best_cost < dist:
                break
        assert best is not None
        placed.append(best)
    return placed


def draw_id_labels(
    image: Image.Image, points: list[tuple[float, float]], ids: list[int]
) -> list[tuple[float, float, float, float]]:
    """Draw dots, leader lines and ID labels; returns the label boxes."""
    texts = [str(i) for i in ids]
    boxes = place_labels(points, texts, image.width, image.height)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    f = font(13)
    for (u, v), text, box in zip(points, texts, boxes, strict=True):
        bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        if math.hypot(bx - u, by - v) > 22:
            draw.line((u, v, bx, by), fill=(255, 220, 120, 220), width=1)
        draw.rectangle(box, fill=(0, 0, 0, 175))
        draw.text((box[0] + 3, box[1] + 1), text, font=f, fill=(255, 230, 140, 255))
    for u, v in points:
        draw.ellipse(
            (u - 3.5, v - 3.5, u + 3.5, v + 3.5), fill=HIGHLIGHT + (255,), outline=(0, 0, 0, 255)
        )
    image.paste(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"))
    return boxes


# --------------------------------------------------------------------------- slices


def plane_section(
    mesh: Mesh, origin: FloatArray, normal: FloatArray
) -> tuple[FloatArray, np.ndarray, np.ndarray]:
    """Intersect the mesh with a plane.

    Returns segments ``(k, 2, 3)``, the face ID of each segment and the crossed edge keys
    ``(k, 2)`` (``lo * n + hi``) identifying each endpoint, for chaining into loops. Vertices on
    the plane are treated as lying on its positive side.
    """
    s = (mesh.vertices - origin) @ normal
    pos = s >= 0
    f = mesh.faces.astype(np.int64)
    pf = pos[f]
    cnt = pf.sum(axis=1)
    fids = np.flatnonzero((cnt == 1) | (cnt == 2))
    if len(fids) == 0:
        return np.zeros((0, 2, 3)), np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.int64)
    tri = f[fids]
    pts = np.zeros((len(fids), 2, 3))
    keys = np.zeros((len(fids), 2), dtype=np.int64)
    slot = np.zeros(len(fids), dtype=np.int64)
    n = mesh.n_vertices
    for k in range(3):
        a, b = tri[:, k], tri[:, (k + 1) % 3]
        cross_edge = pos[a] != pos[b]
        rows = np.flatnonzero(cross_edge)
        sa, sb = s[a[rows]], s[b[rows]]
        va, vb = mesh.vertices[a[rows]], mesh.vertices[b[rows]]
        p = va + (vb - va) * (sa / (sa - sb))[:, None]
        pts[rows, slot[rows]] = p
        keys[rows, slot[rows]] = np.minimum(a, b)[rows] * n + np.maximum(a, b)[rows]
        slot[rows] += 1
    return pts, fids, keys


def chain_loops(keys: np.ndarray) -> list[list[tuple[int, int]]]:
    """Order section segments into closed loops.

    Returns, per loop, the polygon corners as ``(segment, endpoint_slot)`` pairs in order.
    """
    by_key: dict[int, list[int]] = {}
    for i, (k0, k1) in enumerate(keys.tolist()):
        by_key.setdefault(k0, []).append(i)
        by_key.setdefault(k1, []).append(i)
    used = np.zeros(len(keys), dtype=bool)
    loops = []
    for start in range(len(keys)):
        if used[start]:
            continue
        used[start] = True
        corners = [(start, 0), (start, 1)]
        first_key, cur_key = int(keys[start, 0]), int(keys[start, 1])
        while True:
            nxt = [j for j in by_key.get(cur_key, []) if not used[j]]
            if not nxt:
                break
            j = nxt[0]
            used[j] = True
            far = 1 if int(keys[j, 0]) == cur_key else 0
            cur_key = int(keys[j, far])
            if cur_key == first_key:
                break
            corners.append((j, far))
        loops.append(corners)
    return loops


def even_odd_mask(x: FloatArray, y: FloatArray, width: int, height: int) -> np.ndarray:
    """Pixels inside a closed cross-section, given its segments in pixel coordinates
    (``x``, ``y`` of shape ``(k, 2)``): a pixel centre is inside when a ray to its left crosses
    the segments an odd number of times. Exact for any section of a closed mesh, however far
    its loops run outside the image."""
    x0, x1, y0, y1 = x[:, 0], x[:, 1], y[:, 0], y[:, 1]
    lo = np.clip(np.ceil(np.minimum(y0, y1) - 0.5), 0, height).astype(np.int64)
    hi = np.clip(np.ceil(np.maximum(y0, y1) - 0.5), 0, height).astype(np.int64)
    span = hi - lo  # pixel rows r with centre r + 0.5 in [min y, max y)
    seg = np.repeat(np.arange(len(x0)), span)
    row = lo[seg] + (np.arange(len(seg)) - np.repeat(np.cumsum(span) - span, span))
    t = (row + 0.5 - y0[seg]) / (y1[seg] - y0[seg])
    col = np.clip(np.ceil(x0[seg] + t * (x1[seg] - x0[seg]) - 0.5), 0, width).astype(np.int64)
    toggles = np.zeros((height, width + 1), dtype=np.int64)
    np.add.at(toggles, (row, col), 1)
    return (np.cumsum(toggles, axis=1)[:, :width] % 2).astype(bool)
