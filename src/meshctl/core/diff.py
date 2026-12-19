"""Revision comparison: vertex displacement or symmetric surface distance."""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import SurfaceDistance
from .mesh import FloatArray, Mesh, dot


def same_topology(a: Mesh, b: Mesh) -> bool:
    """True when both meshes share vertex count and face array (vertex IDs correspond)."""
    return a.n_vertices == b.n_vertices and np.array_equal(a.faces, b.faces)


def _stats(d: FloatArray) -> dict[str, float]:
    if len(d) == 0:
        return {"min": 0.0, "mean": 0.0, "max": 0.0, "rms": 0.0}
    return {
        "min": float(d.min()),
        "mean": float(d.mean()),
        "max": float(d.max()),
        "rms": float(np.sqrt((d * d).mean())),
    }


def deviation(cur: Mesh, ref: Mesh) -> tuple[FloatArray, str]:
    """Per-vertex signed deviation of ``cur`` from ``ref`` (positive = outward).

    Same topology: displacement magnitude signed by its component along the vertex normal.
    Otherwise: signed distance from each vertex of ``cur`` to the surface of ``ref``.
    """
    if same_topology(cur, ref):
        d = cur.vertices - ref.vertices
        mag = np.sqrt(dot(d, d))
        sign = np.sign(dot(d, ref.vertex_normals()))
        return mag * np.where(sign == 0, 1.0, sign), "vertex_displacement"
    _, _, signed = SurfaceDistance(ref.vertices, ref.faces).query(cur.vertices)
    return signed, "surface_distance"


def diff(a: Mesh, b: Mesh, rev_a: int, rev_b: int, top: int = 10) -> dict[str, Any]:
    """Compare revision ``a`` to ``b`` (``b`` relative to ``a``)."""
    out: dict[str, Any] = {
        "rev_a": rev_a,
        "rev_b": rev_b,
        "vertex_delta": b.n_vertices - a.n_vertices,
        "face_delta": b.n_faces - a.n_faces,
        "volume_delta": b.volume() - a.volume(),
        "area_delta": b.area() - a.area(),
    }
    if same_topology(a, b):
        d = np.sqrt(((b.vertices - a.vertices) ** 2).sum(axis=1))
        moved = np.flatnonzero(d > 0)
        order = moved[np.argsort(-d[moved])][:top]
        out.update(
            {
                "method": "vertex_displacement",
                "topology_changed": False,
                "moved_vertices": int(len(moved)),
                "displacement": _stats(d),
                "top_moved": [{"id": int(i), "displacement": float(d[i])} for i in order],
            }
        )
        return out
    ab = SurfaceDistance(b.vertices, b.faces).query(a.vertices)[0]
    ba = SurfaceDistance(a.vertices, a.faces).query(b.vertices)[0]
    both = np.concatenate([ab, ba])
    out.update(
        {
            "method": "surface_distance",
            "topology_changed": True,
            "a_to_b": _stats(ab),
            "b_to_a": _stats(ba),
            "symmetric": {**_stats(both), "hausdorff": float(both.max()) if len(both) else 0.0},
            "note": "distances sampled at vertices of each mesh to the other surface",
        }
    )
    return out
