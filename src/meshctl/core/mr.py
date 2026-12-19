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

from .mesh import FloatArray, IndexArray, IntArray, Mesh, to_float32_grid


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
    points = mn.getNumpyVerts(m)
    all_faces = mn.getNumpyFaces(m.topology)
    valid_v = mask(m.topology.getValidVerts(), len(points))
    faces = all_faces[mask(m.topology.getValidFaces(), len(all_faces))].astype(np.int64)
    used = np.zeros(len(valid_v), dtype=bool)
    used[faces.ravel()] = True
    new_id = np.full(len(valid_v), -1, dtype=np.int64)
    keep = np.flatnonzero(valid_v & used)
    new_id[keep] = np.arange(len(keep))
    vertices = to_float32_grid(points[keep].astype(np.float64))
    old_to_new = np.full(n_old, -1, dtype=np.int64)
    upto = min(n_old, len(new_id))
    old_to_new[:upto] = new_id[:upto]
    return Mesh(vertices, new_id[faces]), old_to_new


# --------------------------------------------------------------------------- operators


def mean_edge(mesh: Mesh, faces: IndexArray) -> float:
    """Mean edge length of the given faces."""
    t = mesh.triangles(faces)
    return float(np.linalg.norm(np.roll(t, -1, axis=1) - t, axis=2).mean())


def cut_fill(
    mesh: Mesh,
    faces: IndexArray,
    *,
    curvature: bool = True,
    triangulate_only: bool = False,
    smooth_rings: int = 0,
) -> tuple[Mesh, IntArray, int]:
    """Delete ``faces`` and close every opening with a smooth patch (``fillHoleNicely``).

    Patches are subdivided to the mean edge length of the deleted faces. With ``smooth_rings``
    the patches plus that many rings around them are then relaxed to a smooth (cotangent
    Laplacian) surface. Returns ``(mesh, old_to_new, holes_filled)``.
    """
    m = to_mr(mesh)
    s = mm.FillHoleNicelySettings()
    s.triangulateOnly = triangulate_only
    s.smoothCurvature = curvature
    s.subdivideSettings.maxEdgeLen = mean_edge(mesh, faces)
    s.subdivideSettings.maxEdgeSplits = 10_000_000  # default 1000 leaves big holes coarse
    m.topology.deleteFaces(face_bits(faces, mesh.n_faces))
    holes = list(m.topology.findHoleRepresentiveEdges())
    patches = mm.FaceBitSet()
    for e in holes:
        patches |= mm.fillHoleNicely(m, e, s)
    if smooth_rings > 0:
        verts = mm.getIncidentVerts(m.topology, patches)
        mm.expand(m.topology, verts, smooth_rings)
        mm.positionVertsSmoothly(m, verts, mm.LaplacianEdgeWeightsParam.Cotan)
    out, old_to_new = from_mr(m, mesh.n_vertices)
    return out, old_to_new, len(holes)


def decimate(mesh: Mesh, faces: IndexArray, max_error: float) -> tuple[Mesh, IntArray]:
    """Collapse edges inside ``faces`` while the surface stays within ``max_error``; the
    region's border vertices stay put."""
    m = to_mr(mesh)
    s = mm.DecimateSettings()
    s.strategy = mm.DecimateStrategy.MinimizeError
    s.maxError = float(max_error)
    s.region = face_bits(faces, mesh.n_faces)
    s.touchBdVerts = False
    s.packMesh = False
    mm.decimateMesh(m, s)
    return from_mr(m, mesh.n_vertices)


def tidy(
    mesh: Mesh, faces: IndexArray, max_error: float, max_angle: float | None, passes: int
) -> tuple[Mesh, IntArray]:
    """Rid ``faces`` of needles: collapse needle triangles and tiny edges, then flip edges
    toward Delaunay, ``passes`` times, the surface moving at most ``max_error``; the
    region's border stays put."""
    m = to_mr(mesh)
    faces = np.asarray(faces, dtype=np.int64)
    for _ in range(passes):
        collapse_needles(m, faces, max_error, pack=False)
        faces = faces[mask(m.topology.getValidFaces(), mesh.n_faces)[faces]]
        delaunay_flips(m, faces, max_error, max_angle)
    return from_mr(m, mesh.n_vertices)


def remesh(mesh: Mesh, faces: IndexArray, edge: float) -> tuple[Mesh, IntArray]:
    """Rebuild the triangles inside ``faces`` at edge length ``edge``, projected back onto
    the original surface."""
    m = to_mr(mesh)
    s = mm.RemeshSettings()
    s.targetEdgeLen = float(edge)
    s.region = face_bits(faces, mesh.n_faces)
    s.projectOnOriginalMesh = True
    s.packMesh = False
    mm.remesh(m, s)
    return from_mr(m, mesh.n_vertices)


def relax(mesh: Mesh, vertices: IndexArray, iterations: int, force: float) -> Mesh:
    """Volume-preserving Laplacian relaxation of ``vertices`` (others stay put)."""
    m = to_mr(mesh)
    p = mm.MeshRelaxParams()
    p.iterations = int(iterations)
    p.force = float(force)
    p.region = vert_bits(vertices, mesh.n_vertices)
    mm.relaxKeepVolume(m, p)
    out, _ = from_mr(m, mesh.n_vertices)
    return out


def graph_cut(mesh: Mesh, source: IndexArray, sink: IndexArray) -> NDArray[np.bool_]:
    """Split the faces into the source side and the sink side along the shortest closed cut
    (minimum total edge length). True = source side."""
    m = to_mr(mesh)
    side = mm.segmentByGraphCut(
        m.topology,
        face_bits(source, mesh.n_faces),
        face_bits(sink, mesh.n_faces),
        mm.edgeLengthMetric(m),
    )
    return mask(side, mesh.n_faces)


# --------------------------------------------------------------------------- volumes


def signed_distance_grid(
    ref: mm.Mesh, lo: FloatArray, shape: tuple[int, int, int], voxel: float
) -> NDArray[np.float32]:
    """Signed distance to ``ref`` (negative inside) at grid points ``lo + voxel * (i, j, k)``,
    computed one x-slab at a time to bound memory."""
    out = np.empty(shape, dtype=np.float32)
    ys = lo[1] + voxel * np.arange(shape[1])
    zs = lo[2] + voxel * np.arange(shape[2])
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    step = max(1, 4_000_000 // (shape[1] * shape[2]))
    for i0 in range(0, shape[0], step):
        xs = lo[0] + voxel * np.arange(i0, min(shape[0], i0 + step))
        pts = np.empty((len(xs), shape[1], shape[2], 3))
        pts[..., 0] = xs[:, None, None]
        pts[..., 1] = yy
        pts[..., 2] = zz
        out[i0 : i0 + len(xs)] = signed_distances(ref, pts.reshape(-1, 3)).reshape(pts.shape[:3])
    return out


def iso_surface(field: NDArray[np.float32], lo: FloatArray, voxel: float) -> mm.Mesh:
    """Closed surface of ``field < 0`` sampled at ``lo + voxel * (i, j, k)`` (marching cubes)."""
    data = np.ascontiguousarray(field, dtype=np.float32)
    # the stub names the parameter `3DvoxelsArray` (not an identifier), so pyright sees none
    vol = mn.simpleVolumeFrom3Darray(data)  # pyright: ignore[reportCallIssue]
    vol.voxelSize = mm.Vector3f(voxel, voxel, voxel)
    p = mm.MarchingCubesParams()
    p.iso = 0.0
    p.lessInside = True
    o = np.asarray(lo, dtype=np.float64) - 0.5 * voxel  # marching cubes puts voxel i at i + 0.5
    p.origin = mm.Vector3f(float(o[0]), float(o[1]), float(o[2]))
    return mm.marchingCubes(vol, p)


def subtract(m: mm.Mesh, tools: list[mm.Mesh]) -> mm.Mesh:
    """``m`` minus each closed tool mesh in turn (exact mesh booleans)."""
    for tool in tools:
        r = mm.boolean(m, tool, mm.BooleanOperation.DifferenceAB)
        if not r.valid():
            raise RuntimeError(f"boolean failed: {r.errorString}")
        m = r.mesh
    return m


def decimate_faces(m: mm.Mesh, faces: IndexArray, max_error: float) -> None:
    """Collapse edges inside ``faces`` of ``m`` in place within ``max_error`` of the surface;
    the region's border stays put."""
    s = mm.DecimateSettings()
    s.strategy = mm.DecimateStrategy.MinimizeError
    s.maxError = float(max_error)
    s.region = face_bits(faces, int(m.topology.faceSize()))
    s.touchBdVerts = False
    s.packMesh = True
    mm.decimateMesh(m, s)


def collapse_needles(m: mm.Mesh, faces: IndexArray, max_error: float, pack: bool = True) -> None:
    """Collapse needle triangles and tiny edges inside ``faces`` of ``m`` in place, within
    ``max_error`` of the surface; the region's border stays put. Without ``pack`` the
    surviving faces keep their IDs."""
    s = mm.DecimateSettings()
    s.strategy = mm.DecimateStrategy.MinimizeError
    s.maxError = float(max_error)
    s.region = face_bits(faces, int(m.topology.faceSize()))
    s.touchBdVerts = False
    s.maxTriangleAspectRatio = 10.0
    s.tinyEdgeLength = float(max_error) / 4
    s.optimizeVertexPos = True
    s.packMesh = pack
    mm.decimateMesh(m, s)


def delaunay_flips(
    m: mm.Mesh, faces: IndexArray, max_error: float, max_angle: float | None = None
) -> int:
    """Flip edges inside ``faces`` of ``m`` toward Delaunay, each flip moving the surface at
    most ``max_error`` (and turning a face by at most ``max_angle`` degrees, if given);
    returns the number of flips."""
    d = mm.DeloneSettings()
    d.maxDeviationAfterFlip = float(max_error)
    if max_angle is not None:
        d.maxAngleChange = float(np.radians(max_angle))
    d.region = face_bits(faces, int(m.topology.faceSize()))
    return int(mm.makeDeloneEdgeFlips(m, d, 1))


def grow_faces(m: mm.Mesh, faces: IndexArray, rings: int) -> IntArray:
    """``faces`` of ``m`` plus ``rings`` rings of neighbouring faces."""
    n = int(m.topology.faceSize())
    bits = face_bits(faces, n)
    mm.expand(m.topology, bits, int(rings))
    return np.flatnonzero(mask(bits, n))


def copy(m: mm.Mesh) -> mm.Mesh:
    """Independent copy of a MeshLib mesh."""
    return mm.Mesh(m)


def arrays(m: mm.Mesh) -> tuple[FloatArray, IntArray]:
    """Vertices (float64) and faces of a packed MeshLib mesh."""
    verts = np.asarray(mn.getNumpyVerts(m), dtype=np.float64)
    return verts, np.asarray(mn.getNumpyFaces(m.topology), dtype=np.int64)


def vert_bits(ids: IndexArray, n: int) -> mm.VertBitSet:
    """VertBitSet of size ``n`` with ``ids`` set."""
    mask = np.zeros(n, dtype=bool)
    mask[np.asarray(ids, dtype=np.int64)] = True
    return mn.vertBitSetFromBools(mask)


def face_bits(ids: IndexArray, n: int) -> mm.FaceBitSet:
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


def project(mesh: Mesh, points: FloatArray) -> tuple[FloatArray, IntArray]:
    """Closest surface point and its face for each of ``points``."""
    part = mm.MeshPart(to_mr(mesh))
    out = np.empty((len(points), 3))
    faces = np.empty(len(points), dtype=np.int64)
    for i, p in enumerate(np.asarray(points, dtype=np.float64).tolist()):
        r = mm.findProjection(mm.Vector3f(*p), part)
        q = r.proj.point
        out[i] = (q.x, q.y, q.z)
        faces[i] = r.proj.face.get()
    return out, faces


def first_hits(mesh: Mesh, origins: FloatArray, directions: FloatArray) -> FloatArray:
    """Distance along each ray (unit ``directions``) to the first surface hit; ``inf`` if none."""
    part = mm.MeshPart(to_mr(mesh))
    out = np.full(len(origins), np.inf)
    for i, (o, d) in enumerate(zip(origins.tolist(), directions.tolist(), strict=True)):
        hit = mm.rayMeshIntersect(part, mm.Line3f(mm.Vector3f(*o), mm.Vector3f(*d)))
        if hit:
            out[i] = hit.distanceAlongLine
    return out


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
