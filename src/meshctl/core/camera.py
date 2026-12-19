"""Camera model shared by rendering, label placement and picking.

Pixel convention: ``u`` grows right, ``v`` grows down, origin at the image's top-left corner;
integer pixel ``(i, j)`` covers ``[i, i+1) x [j, j+1)`` and picking casts through its centre.

View angles: azimuth 0 / elevation 0 looks from -Y towards +Y with +Z up ("front");
azimuth 90 looks from +X ("right"); elevation 90 looks down from +Z ("top", +Y up in the image).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .mesh import FloatArray, cross, dot, unit

DEFAULT_VIEW_ANGLE = 30.0

# name -> (azimuth, elevation)
STANDARD_VIEWS: dict[str, tuple[float, float]] = {
    "front": (0.0, 0.0),
    "back": (180.0, 0.0),
    "left": (-90.0, 0.0),
    "right": (90.0, 0.0),
    "top": (0.0, 90.0),
    "bottom": (0.0, -90.0),
}
VIEW_AXIS_LABEL = {
    "front": "-Y",
    "back": "+Y",
    "left": "-X",
    "right": "+X",
    "top": "+Z",
    "bottom": "-Z",
}


def direction_from_angles(azimuth: float, elevation: float) -> tuple[FloatArray, FloatArray]:
    """Unit vector from target to camera and the matching image-up vector."""
    az, el = math.radians(azimuth), math.radians(elevation)
    to_cam = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    up = np.array([-math.sin(az) * math.sin(el), math.cos(az) * math.sin(el), math.cos(el)])
    return to_cam, up


def angles_from_direction(to_cam: FloatArray) -> tuple[float, float]:
    """Inverse of :func:`direction_from_angles` (azimuth, elevation in degrees)."""
    d = unit(np.asarray(to_cam, dtype=np.float64))
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(d[2])))))
    az = math.degrees(math.atan2(float(d[0]), float(-d[1]))) if abs(d[2]) < 1 - 1e-12 else 0.0
    return az, el


@dataclass(slots=True)
class Camera:
    """A VTK-compatible pinhole/orthographic camera bound to an image size."""

    position: FloatArray
    focal_point: FloatArray
    view_up: FloatArray
    width: int
    height: int
    parallel: bool = True
    parallel_scale: float = 1.0
    view_angle: float = DEFAULT_VIEW_ANGLE

    @property
    def direction(self) -> FloatArray:
        """Unit direction of projection (camera -> focal point)."""
        return unit(self.focal_point - self.position)

    @property
    def basis(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(right, up, forward)`` orthonormal camera axes."""
        fwd = self.direction
        right = unit(cross(fwd, self.view_up))
        up = cross(right, fwd)
        return right, up, fwd

    @property
    def distance(self) -> float:
        """Camera to focal point distance."""
        return float(np.linalg.norm(self.focal_point - self.position))

    def half_height(self, depth: float | FloatArray | None = None) -> Any:
        """Half the visible height in world units (at ``depth`` for perspective)."""
        if self.parallel:
            return self.parallel_scale
        d = self.distance if depth is None else depth
        return np.tan(np.radians(self.view_angle) / 2) * d

    def pixel_size(self) -> float:
        """World units per pixel (at the focal plane for perspective)."""
        return 2.0 * float(self.half_height()) / self.height

    def project(self, points: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """World points -> continuous pixel coordinates ``(u, v)`` and view depth."""
        right, up, fwd = self.basis
        rel = np.atleast_2d(points) - self.position
        x, y, z = rel @ right, rel @ up, rel @ fwd
        hh = self.half_height(z)
        hw = hh * self.width / self.height
        u = (x / hw + 1.0) * 0.5 * self.width
        v = (1.0 - y / hh) * 0.5 * self.height
        return u, v, z

    def ray(self, u: float, v: float) -> tuple[FloatArray, FloatArray]:
        """Ray ``(origin, unit direction)`` through continuous pixel position ``(u, v)``."""
        right, up, fwd = self.basis
        xn = 2.0 * u / self.width - 1.0
        yn = 1.0 - 2.0 * v / self.height
        hh = float(self.half_height())
        hw = hh * self.width / self.height
        if self.parallel:
            origin = self.position + xn * hw * right + yn * hh * up
            return origin, fwd
        target = self.focal_point + xn * hw * right + yn * hh * up
        return self.position.copy(), unit(target - self.position)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready camera parameters."""
        return {
            "position": self.position.tolist(),
            "focal_point": self.focal_point.tolist(),
            "view_up": self.view_up.tolist(),
            "projection": "orthographic" if self.parallel else "perspective",
            "parallel_scale": self.parallel_scale,
            "view_angle": self.view_angle,
            "width": self.width,
            "height": self.height,
            "pixel_size": self.pixel_size(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Camera:
        """Inverse of :meth:`to_dict`."""
        return cls(
            position=np.array(d["position"], dtype=np.float64),
            focal_point=np.array(d["focal_point"], dtype=np.float64),
            view_up=np.array(d["view_up"], dtype=np.float64),
            width=int(d["width"]),
            height=int(d["height"]),
            parallel=d["projection"] == "orthographic",
            parallel_scale=float(d["parallel_scale"]),
            view_angle=float(d["view_angle"]),
        )


def safe_up(to_cam: FloatArray, up: FloatArray) -> FloatArray:
    """Return ``up`` unless it is (nearly) parallel to the view direction."""
    if abs(float(dot(unit(np.asarray(up, dtype=np.float64)), unit(to_cam)))) > 0.999:
        return np.array([0.0, 1.0, 0.0]) if abs(to_cam[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
    return np.asarray(up, dtype=np.float64)


def half_height_for(radius: float, width: int, height: int) -> float:
    """Half image height (world units) so that ``radius`` fits the shorter image side."""
    return radius if width >= height else radius * height / width


def half_height_from_distance(distance: float) -> float:
    """Orthographic zoom equivalent to a perspective camera at ``distance``."""
    return distance * math.tan(math.radians(DEFAULT_VIEW_ANGLE) / 2)


def look_at(
    target: FloatArray,
    to_cam: FloatArray,
    up: FloatArray,
    half_height: float,
    width: int,
    height: int,
    clearance: float,
    parallel: bool = True,
) -> Camera:
    """Camera looking at ``target`` from direction ``to_cam``.

    Orthographic cameras sit ``clearance`` away (callers pass more than the distance from the
    target to the farthest mesh point, so nothing is clipped); perspective cameras sit at the
    distance whose frustum shows ``half_height`` at the target.
    """
    to_cam = unit(np.asarray(to_cam, dtype=np.float64))
    up = safe_up(to_cam, up)
    target = np.asarray(target, dtype=np.float64)
    if parallel:
        return Camera(
            target + to_cam * clearance, target, up, width, height, True, float(half_height)
        )
    dist = half_height / math.tan(math.radians(DEFAULT_VIEW_ANGLE) / 2)
    return Camera(target + to_cam * dist, target, up, width, height, False, float(half_height))


def fit_camera(
    points: FloatArray,
    to_cam: FloatArray,
    up: FloatArray,
    width: int,
    height: int,
    clearance: float,
    margin: float = 0.08,
    half_height: float | None = None,
) -> Camera:
    """Orthographic camera along ``to_cam`` centred on ``points`` and framing them tightly
    (or at a fixed ``half_height``)."""
    to_cam = unit(np.asarray(to_cam, dtype=np.float64))
    fwd = -to_cam
    right = unit(cross(fwd, safe_up(to_cam, up)))
    cup = cross(right, fwd)
    x, y, z = points @ right, points @ cup, points @ fwd
    center = (
        0.5 * (x.min() + x.max()) * right + 0.5 * (y.min() + y.max()) * cup + float(z.mean()) * fwd
    )
    if half_height is None:
        need_h = 0.5 * float(y.max() - y.min())
        need_w = 0.5 * float(x.max() - x.min()) * height / width
        half_height = max(need_h, need_w, 1e-9) * (1.0 + margin)
    return look_at(center, to_cam, cup, half_height, width, height, clearance)
