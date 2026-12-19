"""STL input/output and exact vertex welding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from trimesh.exchange import stl as trimesh_stl

from .errors import NotFoundError, UsageError
from .mesh import Mesh


def load_stl_soup(path: Path) -> np.ndarray:
    """Read an STL (binary or ASCII) as raw triangle soup ``(M, 3, 3)`` float32 coordinates."""
    if not path.is_file():
        raise NotFoundError(f"file not found: {path}")
    try:
        loaded = trimesh.load_mesh(str(path), file_type="stl", process=False)
    except Exception as exc:  # trimesh raises a variety of parse errors
        raise UsageError(f"could not parse STL {path}: {exc}") from exc
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            raise UsageError(f"STL {path} contains no triangles")
        loaded = trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        raise UsageError(f"STL {path} did not load as a triangle mesh")
    soup = np.asarray(loaded.vertices)[np.asarray(loaded.faces)]
    return soup.astype(np.float32)


def weld(soup: np.ndarray) -> Mesh:
    """Merge bit-identical corner coordinates into an indexed mesh.

    Vertices are numbered in order of first appearance. No tolerance is applied: a repaired STL
    stores shared corners with identical float32 values.
    """
    pts = np.ascontiguousarray(soup.reshape(-1, 3).astype(np.float32) + np.float32(0.0))
    bits = pts.view(np.int32)
    order = np.lexsort((bits[:, 2], bits[:, 1], bits[:, 0]))
    sb = bits[order]
    new_group = np.r_[True, (sb[1:] != sb[:-1]).any(axis=1)]
    group = np.cumsum(new_group) - 1
    inverse = np.empty(len(pts), dtype=np.int64)
    inverse[order] = group
    first = np.full(int(group[-1]) + 1 if len(group) else 0, len(pts), dtype=np.int64)
    np.minimum.at(first, inverse, np.arange(len(pts)))
    rank = np.empty_like(first)
    rank[np.argsort(first, kind="stable")] = np.arange(len(first))
    vertices = pts[np.sort(first)].astype(np.float64)
    faces = rank[inverse].reshape(-1, 3)
    return Mesh(vertices, faces)


def write_stl(mesh: Mesh, path: Path, ascii: bool = False) -> None:
    """Write the mesh as binary (default) or ASCII STL."""
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False, validate=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = trimesh_stl.export_stl_ascii(tm) if ascii else trimesh_stl.export_stl(tm)
    mode = "w" if isinstance(data, str) else "wb"
    with open(path, mode) as fh:
        fh.write(data)
