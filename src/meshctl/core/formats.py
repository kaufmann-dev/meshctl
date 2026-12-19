"""Mesh file writers: STL, PLY, OBJ and 3MF, each labelled with revision and units.

Every file is written to a temporary name, read back to check its vertex and face counts, and
only then moved into place, so a failed or partial write never replaces a good file.
"""

from __future__ import annotations

import os
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .errors import UsageError
from .mesh import Mesh

FORMATS = (".stl", ".ply", ".obj", ".3mf")
UNITS_3MF = {
    "mm": "millimeter",
    "cm": "centimeter",
    "m": "meter",
    "um": "micron",
    "in": "inch",
    "ft": "foot",
}


def _stl(mesh: Mesh, path: Path, label: str, units: str, ascii: bool) -> None:
    tri = mesh.triangles().astype(np.float32)
    nrm = mesh.face_normals().astype(np.float32)
    title = f"meshctl {label} units {units}"
    if ascii:
        with open(path, "w") as fh:
            fh.write(f"solid {title}\n")
            rows = np.hstack([nrm, tri.reshape(-1, 9)]).tolist()
            fmt = (
                "facet normal %.9g %.9g %.9g\n outer loop\n"
                + "  vertex %.9g %.9g %.9g\n" * 3
                + " endloop\nendfacet\n"
            )
            fh.writelines(fmt % tuple(r) for r in rows)
            fh.write(f"endsolid {title}\n")
        return
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = nrm, tri
    with open(path, "wb") as fh:
        fh.write(title.encode()[:80].ljust(80, b" "))
        fh.write(np.uint32(len(tri)).tobytes())
        fh.write(rec.tobytes())


def _stl_counts(path: Path) -> tuple[int | None, int]:
    data = path.read_bytes()
    if data.startswith(b"solid "):
        return None, data.count(b"facet normal")
    n = int(np.frombuffer(data[80:84], dtype="<u4")[0])
    if len(data) != 84 + 50 * n:
        raise ValueError(f"binary STL is {len(data)} bytes, expected {84 + 50 * n}")
    return None, n


def _ply(mesh: Mesh, path: Path, label: str, units: str, ascii: bool) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"comment meshctl {label}\ncomment units {units}\n"
        f"element vertex {mesh.n_vertices}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {mesh.n_faces}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    faces = np.zeros(mesh.n_faces, dtype=[("n", "u1"), ("i", "<i4", 3)])
    faces["n"], faces["i"] = 3, mesh.faces
    with open(path, "wb") as fh:
        fh.write(header.encode())
        fh.write(mesh.vertices.astype("<f4").tobytes())
        fh.write(faces.tobytes())


def _ply_counts(path: Path) -> tuple[int | None, int]:
    data = path.read_bytes()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    counts = {}
    for line in data[:end].decode().splitlines():
        parts = line.split()
        if parts[:1] == ["element"]:
            counts[parts[1]] = int(parts[2])
    nv, nf = counts["vertex"], counts["face"]
    if len(data) != end + 12 * nv + 13 * nf:
        raise ValueError("PLY body size does not match its header")
    return nv, nf


def _obj(mesh: Mesh, path: Path, label: str, units: str, ascii: bool) -> None:
    with open(path, "w") as fh:
        fh.write(f"# meshctl {label}\n# units {units}\n")
        np.savetxt(fh, mesh.vertices.astype(np.float32), fmt="v %.9g %.9g %.9g")
        np.savetxt(fh, mesh.faces + 1, fmt="f %d %d %d")


def _obj_counts(path: Path) -> tuple[int | None, int]:
    data = path.read_bytes()
    return data.count(b"\nv "), data.count(b"\nf ")


def _3mf(mesh: Mesh, path: Path, label: str, units: str, ascii: bool) -> None:
    unit = UNITS_3MF.get(units)
    if unit is None:
        raise UsageError(f"3MF has no unit for {units!r}; use one of {', '.join(UNITS_3MF)}")
    verts = "".join(
        f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>'
        for x, y, z in mesh.vertices.astype(np.float32).tolist()
    )
    tris = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.faces.tolist())
    model = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<model unit="{unit}" xml:lang="en-US" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<metadata name="Title">meshctl {label}</metadata>'
        '<resources><object id="1" type="model"><mesh>'
        f"<vertices>{verts}</vertices><triangles>{tris}</triangles>"
        '</mesh></object></resources><build><item objectid="1"/></build></model>'
    )
    types = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" '
        'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" '
        'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)


def _3mf_counts(path: Path) -> tuple[int | None, int]:
    with zipfile.ZipFile(path) as z:
        model = z.read("3D/3dmodel.model")
    return model.count(b"<vertex "), model.count(b"<triangle ")


Writer = Callable[[Mesh, Path, str, str, bool], None]
_IO: dict[str, tuple[Writer, Callable[[Path], tuple[int | None, int]]]] = {
    ".stl": (_stl, _stl_counts),
    ".ply": (_ply, _ply_counts),
    ".obj": (_obj, _obj_counts),
    ".3mf": (_3mf, _3mf_counts),
}


def write(mesh: Mesh, path: Path, *, label: str, units: str, ascii: bool = False) -> str:
    """Write ``mesh`` in the format given by ``path``'s suffix; returns that format's name."""
    suffix = path.suffix.lower()
    if suffix not in _IO:
        raise UsageError(f"unknown export format {suffix!r}; use {', '.join(FORMATS)}")
    if ascii and suffix != ".stl":
        raise UsageError("--ascii applies to STL only")
    writer, counter = _IO[suffix]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.meshctl-tmp")
    try:
        writer(mesh, tmp, label, units, ascii)
        nv, nf = counter(tmp)
        if nf != mesh.n_faces or (nv is not None and nv != mesh.n_vertices):
            raise RuntimeError(
                f"read-back of {path.name} found {nv} vertices / {nf} faces, expected "
                f"{mesh.n_vertices} / {mesh.n_faces}; nothing written"
            )
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return suffix[1:] + (" ascii" if ascii else "")
