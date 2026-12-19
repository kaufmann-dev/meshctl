"""Anatomical landmarks: named surface points that follow the mesh through edits and transforms.

A landmark is stored with the revision it was set on. To read it on another revision its point
is carried through every ``transform`` on the tree path between the two revisions and then
snapped to the closest point of that revision's surface, so repairs that reshape or renumber
the surface around it never leave it floating.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from pydantic import BaseModel

from .errors import NotFoundError, UsageError
from .mesh import FloatArray, Mesh
from .workspace import Workspace

STANDARD = (
    "nasion",
    "glabella",
    "opisthocranion",
    "euryon_l",
    "euryon_r",
    "zygion_l",
    "zygion_r",
    "porion_l",
    "porion_r",
    "orbitale_l",
    "orbitale_r",
    "prosthion",
    "menton",
    "gonion_l",
    "gonion_r",
    "bregma",
    "lambda",
    "basion",
    "opisthion",
)

MEASUREMENTS: dict[str, tuple[str, str]] = {
    "cranial_length": ("glabella", "opisthocranion"),
    "cranial_breadth": ("euryon_l", "euryon_r"),
    "bizygomatic_breadth": ("zygion_l", "zygion_r"),
    "basion_bregma_height": ("basion", "bregma"),
    "upper_facial_height": ("nasion", "prosthion"),
    "total_facial_height": ("nasion", "menton"),
    "bigonial_breadth": ("gonion_l", "gonion_r"),
    "biporionic_breadth": ("porion_l", "porion_r"),
    "cranial_base_length": ("basion", "nasion"),
    "foramen_magnum_length": ("basion", "opisthion"),
}


class Landmark(BaseModel):
    point: list[float]
    revision: int


def _file(ws: Workspace):
    return ws.root / "landmarks.json"


def stored(ws: Workspace) -> dict[str, Landmark]:
    path = _file(ws)
    if not path.is_file():
        return {}
    return {k: Landmark.model_validate(v) for k, v in json.loads(path.read_text()).items()}


def _save(ws: Workspace, marks: dict[str, Landmark]) -> None:
    data = {k: v.model_dump() for k, v in sorted(marks.items())}
    _file(ws).write_text(json.dumps(data, indent=1))


def _matrix(ws: Workspace, rev: int) -> FloatArray | None:
    meta = ws.meta(rev)
    if meta.command != "transform":
        return None
    return np.asarray(meta.result["matrix"], dtype=np.float64)


def carry(ws: Workspace, point: FloatArray, src: int, dst: int) -> FloatArray:
    """Map ``point`` from revision ``src`` to ``dst`` through the transforms between them."""
    up, down = ws.ancestors(src), ws.ancestors(dst)
    common = set(down)
    lca = next(r for r in up if r in common)
    p = np.append(np.asarray(point, dtype=np.float64), 1.0)
    for rev in up[: up.index(lca)]:  # undo transforms from src up to the common ancestor
        m = _matrix(ws, rev)
        if m is not None:
            p = np.linalg.solve(m, p)
    for rev in reversed(down[: down.index(lca)]):  # then redo those down to dst
        m = _matrix(ws, rev)
        if m is not None:
            p = m @ p
    return p[:3]


def resolve(ws: Workspace, rev: int, mesh: Mesh) -> dict[str, dict[str, Any]]:
    """Every landmark on revision ``rev``: point, face and how far snapping moved it."""
    from . import mr

    marks = stored(ws)
    if not marks:
        return {}
    names = sorted(marks)
    carried = np.array([carry(ws, np.array(marks[n].point), marks[n].revision, rev) for n in names])
    points, faces = mr.project(mesh, carried)
    moved = np.linalg.norm(points - carried, axis=1)
    return {
        n: {"point": points[i].tolist(), "face": int(faces[i]), "snapped": float(moved[i])}
        for i, n in enumerate(names)
    }


def set_landmark(ws: Workspace, name: str, at: tuple[float, float, float]) -> dict[str, Any]:
    """Snap ``at`` to the head surface and store it as ``name`` (replacing any old one)."""
    from . import mr

    if not name or not all(c.isalnum() or c in "_-." for c in name):
        raise UsageError(f"invalid landmark name {name!r} (use letters, digits, _ - .)")
    mesh = ws.load()
    points, faces = mr.project(mesh, np.array([at], dtype=np.float64))
    marks = stored(ws)
    marks[name] = Landmark(point=points[0].tolist(), revision=ws.head)
    _save(ws, marks)
    return {
        "landmark": name,
        "point": points[0].tolist(),
        "face": int(faces[0]),
        "snapped": float(np.linalg.norm(points[0] - np.array(at))),
        "standard": name in STANDARD,
    }


def remove_landmark(ws: Workspace, name: str) -> None:
    marks = stored(ws)
    if name not in marks:
        raise NotFoundError(f"landmark {name!r} does not exist")
    del marks[name]
    _save(ws, marks)


def measurements(points: dict[str, FloatArray]) -> dict[str, dict[str, Any]]:
    """Every standard distance whose two landmarks are present."""
    return {
        key: {"between": [a, b], "distance": float(np.linalg.norm(points[a] - points[b]))}
        for key, (a, b) in MEASUREMENTS.items()
        if a in points and b in points
    }


def frankfort_matrix(points: dict[str, FloatArray], mesh: Mesh) -> tuple[FloatArray, bool]:
    """Rigid matrix into the Frankfort frame and whether the vault ends up on +Z.

    The plane through porion L/R and orbitale L becomes XY; the origin is mid-porion; +X points
    to the subject's right (towards porion R), +Y forward (towards orbitale) and +Z = X x Y up.
    """
    missing = [n for n in ("porion_l", "porion_r", "orbitale_l") if n not in points]
    if missing:
        raise UsageError(
            f"the Frankfort frame needs landmarks {', '.join(missing)}",
            {"reason": "missing_landmark", "missing": missing},
        )
    pl, pr, ol = points["porion_l"], points["porion_r"], points["orbitale_l"]
    origin = 0.5 * (pl + pr)
    x = pr - pl
    x /= np.linalg.norm(x)
    y = ol - origin
    y -= (y @ x) * x
    if np.linalg.norm(y) < 1e-9:
        raise UsageError("orbitale lies on the porion line; the Frankfort plane is undefined")
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    rot = np.vstack([x, y, z])
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = -rot @ origin
    heights = (mesh.vertices - origin) @ z
    vault_up = bool(heights.max() >= -heights.min())
    return m, vault_up


def slicer_markups(
    points: dict[str, FloatArray], coordinate_system: str, units: str
) -> dict[str, Any]:
    """3D Slicer point list (``.mrk.json``)."""
    if coordinate_system not in ("LPS", "RAS"):
        raise UsageError("--coordinate-system must be LPS or RAS")
    return {
        "@schema": "https://raw.githubusercontent.com/Slicer/Slicer/main/Modules/Loadable/"
        "Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [
            {
                "type": "Fiducial",
                "coordinateSystem": coordinate_system,
                "coordinateUnits": units,
                "controlPoints": [
                    {"id": str(i + 1), "label": name, "position": list(map(float, p))}
                    for i, (name, p) in enumerate(points.items())
                ],
            }
        ],
    }
