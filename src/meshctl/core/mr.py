"""Bridge to MeshLib (``meshlib.mrmeshpy``): conversions between :class:`Mesh` and MeshLib meshes.

This is the only module that imports MeshLib. Other modules import it inside the functions that
need it, so commands that never touch MeshLib do not pay for loading it.

Vertex ``i`` of a meshctl mesh is ``VertId(i)`` of its MeshLib copy and face ``j`` is
``FaceId(j)``. MeshLib keeps deleted elements as holes in its ID space and appends new ones, so
:func:`from_mr` compacts by order: surviving vertices keep their relative order and new vertices
come last, the same rule edits use when they renumber.
"""

from __future__ import annotations

from typing import Any

import meshlib.mrmeshnumpy as mn
import meshlib.mrmeshpy as mm
import numpy as np
from numpy.typing import NDArray

from .mesh import FloatArray, IntArray, Mesh, to_float32_grid


class _FloatView:
    """Exposes the memory of a ``std::vector<float>`` to NumPy without copying."""

    def __init__(self, vec: Any, n: int) -> None:
        self.__array_interface__ = {
            "data": (vec.data_pointer(), False),
            "typestr": "<f4",
            "shape": (n,),
            "version": 3,
        }
        self.vec = vec


def to_mr(mesh: Mesh) -> mm.Mesh:
    """MeshLib copy of ``mesh`` with identical vertex and face IDs."""
    out = mn.meshFromFacesVerts(
        np.ascontiguousarray(mesh.faces, dtype=np.int32),
        np.ascontiguousarray(mesh.vertices, dtype=np.float32),
        duplicateNonManifoldVertices=False,
    )
    if out.topology.numValidVerts() != mesh.n_vertices:
        raise ValueError("MeshLib dropped or duplicated vertices while building the mesh")
    return out


def from_mr(m: mm.Mesh, n_old: int) -> tuple[Mesh, IntArray]:
    """Compact MeshLib mesh ``m`` into a :class:`Mesh`.

    ``n_old`` is the vertex count of the mesh ``m`` was built from. Returns ``(mesh, old_to_new)``
    where ``old_to_new[i]`` is the new ID of old vertex ``i`` or ``-1`` if it was deleted.
    """
    valid_v = bools(m.topology.getValidVerts())
    valid_f = bools(m.topology.getValidFaces())
    points = mn.getNumpyVerts(m)[: len(valid_v)]
    faces = mn.getNumpyFaces(m.topology)[: len(valid_f)][valid_f].astype(np.int64)
    new_id = np.full(len(valid_v), -1, dtype=np.int64)
    keep = np.flatnonzero(valid_v)
    new_id[keep] = np.arange(len(keep))
    vertices = to_float32_grid(points[keep].astype(np.float64))
    old_to_new = np.full(n_old, -1, dtype=np.int64)
    upto = min(n_old, len(new_id))
    old_to_new[:upto] = new_id[:upto]
    return Mesh(vertices, new_id[faces]), old_to_new


def vert_bits(ids: IntArray, n: int) -> mm.VertBitSet:
    """VertBitSet of size ``n`` with ``ids`` set."""
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(ids, dtype=np.int64)] = True
    return mn.vertBitSetFromBools(mask)


def face_bits(ids: IntArray, n: int) -> mm.FaceBitSet:
    """FaceBitSet of size ``n`` with ``ids`` set."""
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(ids, dtype=np.int64)] = True
    return mn.faceBitSetFromBools(mask)


def bools(bits: Any) -> NDArray[np.bool_]:
    """Bits of any MeshLib bitset (const or not) as a bool array."""
    return np.asarray(mn.getNumpyBitSet(bits), dtype=bool)


def mask(bits: Any, n: int) -> NDArray[np.bool_]:
    """Bits of a MeshLib bitset as a bool array of exactly ``n`` entries (bitsets may be short)."""
    b = bools(bits)[:n]
    out = np.zeros(n, dtype=bool)
    out[: len(b)] = b
    return out


def ray_thickness(mesh: Mesh) -> FloatArray:
    """Per-vertex distance along the inward normal to the opposite wall (``inf`` if none)."""
    d = scalars(mm.computeRayThicknessAtVertices(to_mr(mesh)), mesh.n_vertices)
    d[d >= 3.0e38] = np.inf
    return d


def clearance(mesh: Mesh, radius: float) -> FloatArray:
    """Per vertex: distance from the centre of a ball of ``radius`` resting on the outside of
    the surface there to the nearest surface. ``radius`` when nothing else is near; less in
    slits, crevices and tight concave corners."""
    centres = mesh.vertices + radius * mesh.vertex_normals()
    return np.abs(signed_distances(mesh, centres))


def tunnel_faces(mesh: Mesh, max_length: float) -> IntArray:
    """Faces of one band per independent handle shorter than ``max_length`` (MeshLib)."""
    s = mm.DetectTunnelSettings()
    s.maxTunnelLength = float(max_length)
    s.filterEquivalentCoLoops = True
    return np.flatnonzero(mask(mm.detectTunnelFaces(mm.MeshPart(to_mr(mesh)), s), mesh.n_faces))


def ids(bits: Any) -> IntArray:
    """Sorted IDs of the set bits of any MeshLib bitset."""
    return np.flatnonzero(bools(bits)).astype(np.int64)


def scalars(values: Any, n: int) -> FloatArray:
    """First ``n`` entries of a MeshLib scalar vector (``VertScalars`` and the like) as float64."""
    vec = values if hasattr(values, "data_pointer") else values.vec
    n = min(n, int(vec.size()))
    return np.asarray(_FloatView(vec, n), dtype=np.float64).copy()


def signed_distances(ref: Mesh | mm.Mesh, points: FloatArray) -> FloatArray:
    """Signed distance from each point to the surface of ``ref`` (positive outside)."""
    ref_mr = ref if isinstance(ref, mm.Mesh) else to_mr(ref)
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    coords = mn.fromNumpyArray(pts)
    return scalars(mm.findSignedDistances(ref_mr, coords), len(pts))
