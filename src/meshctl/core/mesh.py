"""Indexed triangle mesh container and cheap derived quantities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
IndexArray = NDArray[np.integer[Any]]


def cross(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise cross product of ``(..., 3)`` arrays (faster than ``np.cross``)."""
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.float64)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


def dot(a: FloatArray, b: FloatArray) -> FloatArray:
    """Row-wise dot product of ``(..., 3)`` arrays."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def unit(v: FloatArray) -> FloatArray:
    """Normalize rows; zero-length rows stay zero."""
    n = np.sqrt(dot(v, v))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = v / n[..., None]
    out[n == 0] = 0.0
    return out


def to_float32_grid(v: FloatArray) -> FloatArray:
    """Round coordinates to float32-representable values (what binary STL stores)."""
    return np.asarray(v, dtype=np.float64).astype(np.float32).astype(np.float64)


@dataclass(slots=True)
class Mesh:
    """Closed indexed triangle mesh: ``vertices (N, 3) float64`` and ``faces (M, 3) int32``.

    Vertex IDs are row indices into ``vertices``; face IDs are row indices into ``faces``.
    """

    vertices: FloatArray
    faces: IndexArray

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)

    @property
    def n_vertices(self) -> int:
        """Number of vertices."""
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        """Number of faces."""
        return int(self.faces.shape[0])

    def copy(self) -> Mesh:
        """Deep copy."""
        return Mesh(self.vertices.copy(), self.faces.copy())

    def submesh(self, face_ids: IndexArray) -> tuple[Mesh, IntArray]:
        """Compact mesh of ``face_ids`` plus the original ID of each of its vertices."""
        f = self.faces[face_ids]
        used, inverse = np.unique(f, return_inverse=True)
        return Mesh(self.vertices[used], inverse.reshape(f.shape).astype(np.int32)), used.astype(
            np.int64
        )

    def triangles(self, face_ids: IndexArray | None = None) -> FloatArray:
        """Corner coordinates ``(k, 3, 3)`` of all or selected faces."""
        f = self.faces if face_ids is None else self.faces[face_ids]
        return self.vertices[f]

    def face_cross(self, face_ids: IndexArray | None = None) -> FloatArray:
        """Un-normalized face normals (length = 2 * area)."""
        t = self.triangles(face_ids)
        return cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])

    def face_normals(self, face_ids: IndexArray | None = None) -> FloatArray:
        """Unit face normals (zero for degenerate faces)."""
        return unit(self.face_cross(face_ids))

    def face_areas(self, face_ids: IndexArray | None = None) -> FloatArray:
        """Face areas."""
        c = self.face_cross(face_ids)
        return 0.5 * np.sqrt(dot(c, c))

    def area(self) -> float:
        """Total surface area."""
        return float(self.face_areas().sum())

    def signed_volumes(self) -> FloatArray:
        """Per-face signed volume contributions (sum = enclosed volume for closed shells)."""
        t = self.triangles()
        return dot(t[:, 0], cross(t[:, 1], t[:, 2])) / 6.0

    def volume(self) -> float:
        """Signed enclosed volume (positive for outward-oriented closed surfaces)."""
        return float(self.signed_volumes().sum())

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        """Axis-aligned bounding box ``(min, max)``."""
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def diagonal(self) -> float:
        """Bounding-box diagonal length (the mesh scale used for tolerances)."""
        lo, hi = self.bounds()
        return float(np.linalg.norm(hi - lo))

    def edges(self) -> IntArray:
        """Unique undirected edges ``(E, 2)`` with ``e[:, 0] < e[:, 1]``."""
        f = self.faces.astype(np.int64)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e.sort(axis=1)
        key = np.unique(e[:, 0] * self.n_vertices + e[:, 1])
        return np.stack([key // self.n_vertices, key % self.n_vertices], axis=1)

    def vertex_face_csr(self) -> tuple[IntArray, IntArray]:
        """Vertex-to-face incidence in CSR form: faces of ``v`` are ``idx[ptr[v]:ptr[v+1]]``."""
        flat = self.faces.ravel().astype(np.int64)
        order = np.argsort(flat, kind="stable")
        counts = np.bincount(flat, minlength=self.n_vertices)
        ptr = np.zeros(self.n_vertices + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        return ptr, order // 3

    def faces_touching(self, vertex_ids: IndexArray) -> IntArray:
        """IDs of faces incident to any of ``vertex_ids``."""
        mask = np.zeros(self.n_vertices, dtype=bool)
        mask[np.asarray(vertex_ids, dtype=np.int64)] = True
        return np.flatnonzero(mask[self.faces].any(axis=1))

    def vertex_normals(self, vertex_ids: IndexArray | None = None) -> FloatArray:
        """Area-weighted unit vertex normals for all or selected vertices."""
        if vertex_ids is None:
            fids = None
            faces = self.faces
        else:
            fids = self.faces_touching(vertex_ids)
            faces = self.faces[fids]
        c = self.face_cross(fids)
        acc = np.zeros((self.n_vertices, 3))
        for k in range(3):
            for d in range(3):
                acc[:, d] += np.bincount(faces[:, k], weights=c[:, d], minlength=self.n_vertices)
        n = unit(acc)
        return n if vertex_ids is None else n[np.asarray(vertex_ids, dtype=np.int64)]

    def ring_expand(self, vertex_ids: IndexArray, rings: int) -> IntArray:
        """Grow a vertex set by ``rings`` edge rings; returns sorted unique IDs."""
        mask = np.zeros(self.n_vertices, dtype=bool)
        mask[np.asarray(vertex_ids, dtype=np.int64)] = True
        for _ in range(max(rings, 0)):
            touched = mask[self.faces].any(axis=1)
            mask[self.faces[touched].ravel()] = True
        return np.flatnonzero(mask)

    def neighbors(self, vertex_ids: IndexArray) -> dict[int, list[int]]:
        """One-ring vertex neighbours (sorted) of each requested vertex."""
        ids = np.asarray(vertex_ids, dtype=np.int64)
        fids = self.faces_touching(ids)
        sub = self.faces[fids].astype(np.int64)
        pairs = np.concatenate([sub[:, [0, 1]], sub[:, [1, 2]], sub[:, [2, 0]]])
        pairs = np.concatenate([pairs, pairs[:, ::-1]])
        wanted = np.zeros(self.n_vertices, dtype=bool)
        wanted[ids] = True
        pairs = np.unique(pairs[wanted[pairs[:, 0]]], axis=0)
        out: dict[int, list[int]] = {int(v): [] for v in ids}
        if len(pairs):
            starts = np.flatnonzero(np.r_[True, pairs[1:, 0] != pairs[:-1, 0]])
            ends = np.r_[starts[1:], len(pairs)]
            for s, e in zip(starts, ends, strict=True):
                out[int(pairs[s, 0])] = pairs[s:e, 1].tolist()
        return out

    def shells(self) -> tuple[int, IntArray]:
        """Connected components over shared vertices: ``(count, face_label (M,))``."""
        if self.n_faces == 0:
            return 0, np.zeros(0, dtype=np.int64)
        f = self.faces.astype(np.int64)
        rows = np.concatenate([f[:, 0], f[:, 1]])
        cols = np.concatenate([f[:, 1], f[:, 2]])
        n = self.n_vertices
        graph = sp.coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
        _, vlabel = connected_components(graph, directed=False)
        _, face_label = np.unique(vlabel[f[:, 0]], return_inverse=True)
        return int(face_label.max()) + 1, face_label.astype(np.int64)
