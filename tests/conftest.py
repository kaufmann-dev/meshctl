"""Shared fixtures: procedural watertight meshes, broken variants and a CLI runner."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

from meshctl.cli import app


def cube(size: float = 10.0, subdivisions: int = 2) -> trimesh.Trimesh:
    """Axis-aligned cube centred at the origin with coplanar subdivided faces."""
    m = trimesh.creation.box(extents=(size, size, size))
    for _ in range(subdivisions):
        m = m.subdivide()
    return m


def icosphere(radius: float = 10.0, subdivisions: int = 3) -> trimesh.Trimesh:
    """Subdivided icosphere."""
    return trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)


def dull_cone() -> trimesh.Trimesh:
    """Wide, low cone (blunt apex angle)."""
    return trimesh.creation.cone(radius=10.0, height=5.0, sections=24)


def tetrahedron() -> trimesh.Trimesh:
    """Smallest closed manifold surface."""
    v = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [0, 0, 10]], dtype=float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    return trimesh.Trimesh(v, f, process=False)


def torus(major: float = 10.0, minor: float = 3.0, nu: int = 24, nv: int = 12) -> trimesh.Trimesh:
    """Genus-1 torus around +Z; vertex ``i * nv + j`` sits at major angle ``i``, minor ``j``."""
    u = np.repeat(np.arange(nu) * 2 * np.pi / nu, nv)
    w = np.tile(np.arange(nv) * 2 * np.pi / nv, nu)
    r = major + minor * np.cos(w)
    v = np.column_stack([r * np.cos(u), r * np.sin(u), minor * np.sin(w)])
    i, j = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    a = i * nv + j
    b = ((i + 1) % nu) * nv + j
    c = ((i + 1) % nu) * nv + (j + 1) % nv
    d = i * nv + (j + 1) % nv
    f = np.vstack(
        [
            np.column_stack([a.ravel(), b.ravel(), c.ravel()]),
            np.column_stack([a.ravel(), c.ravel(), d.ravel()]),
        ]
    )
    return trimesh.Trimesh(v, f, process=False)


def boolean(
    a: trimesh.Trimesh, b: trimesh.Trimesh, op: str, *more: trimesh.Trimesh
) -> trimesh.Trimesh:
    """MeshLib boolean (``union`` or ``difference``) of a with b (and more), cleaned of the
    float32-degenerate slivers booleans leave, so the result passes ``meshctl init``."""
    import meshlib.mrmeshpy as mm

    from meshctl.core import mr
    from meshctl.core.mesh import Mesh, to_float32_grid

    def conv(t: trimesh.Trimesh) -> mm.Mesh:
        return mr.to_mr(Mesh(to_float32_grid(t.vertices), np.asarray(t.faces)))

    kind = {"union": mm.BooleanOperation.Union, "difference": mm.BooleanOperation.DifferenceAB}
    m = conv(a)
    for other in (b, *more):
        res = mm.boolean(m, conv(other), kind[op])
        assert res.valid(), res.errorString
        m = res.mesh
    p = mm.FixMeshDegeneraciesParams()
    p.maxDeviation = 1e-3
    p.tinyEdgeLength = 1e-3
    mm.fixMeshDegeneracies(m, p)
    out, _ = mr.from_mr(m, 0)
    return trimesh.Trimesh(out.vertices, out.faces, process=False)


def slit_sphere() -> trimesh.Trimesh:
    """Sphere (r 10) with a 0.6 mm wide slit cut 4 mm deep into its top along Y."""
    blade = trimesh.creation.box(extents=[0.6, 12, 8])
    blade.apply_translation([0, 0, 10])
    for _ in range(5):
        blade = blade.subdivide()
    return boolean(icosphere(10.0, 4), blade, "difference")


def drilled_plate() -> trimesh.Trimesh:
    """20 x 20 x 0.8 plate with a 3 mm hole through its centre (genus 1)."""
    plate = trimesh.creation.box(extents=[20, 20, 0.8])
    for _ in range(4):
        plate = plate.subdivide()
    drill = trimesh.creation.cylinder(radius=1.5, height=4.0, sections=32)
    for _ in range(2):
        drill = drill.subdivide()
    return boolean(plate, drill, "difference")


def dumbbell() -> trimesh.Trimesh:
    """Two r-5 spheres 12 apart joined by three thin necks (one shell, genus 2)."""
    b = icosphere(5.0, 4)
    b.apply_translation([12, 0, 0])
    necks = []
    for y, z in [(0, 0), (2.5, 2), (-2.5, -1.5)]:
        n = trimesh.creation.cylinder(radius=0.6, height=6.0, sections=24)
        n.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        n.apply_translation([6.0, y, z])
        necks.append(n)
    return boolean(icosphere(5.0, 4), b, "union", *necks)


def write_stl(mesh: trimesh.Trimesh, path: Path) -> Path:
    """Export as binary STL (triangle soup, like real inputs)."""
    mesh.export(path)
    return path


@pytest.fixture
def cli(tmp_path: Path) -> Callable[..., tuple[int, dict[str, Any]]]:
    """Run ``meshctl -w <tmp>/.meshwork <args> --json`` and return (exit code, payload)."""
    runner = CliRunner()
    ws = tmp_path / ".meshwork"

    def run(*args: str, stdin: str | None = None) -> tuple[int, dict[str, Any]]:
        result = runner.invoke(app, ["-w", str(ws), *args, "--json"], input=stdin)
        out = result.stdout.strip().splitlines()
        assert out, f"no output (exit {result.exit_code}): {result.output} {result.exception!r}"
        return result.exit_code, json.loads(out[-1])

    return run


@pytest.fixture
def stl(tmp_path: Path) -> Callable[[trimesh.Trimesh, str], str]:
    """Write a mesh to ``tmp_path/<name>.stl`` and return the path string."""

    def make(mesh: trimesh.Trimesh, name: str = "mesh") -> str:
        return str(write_stl(mesh, tmp_path / f"{name}.stl"))

    return make


@pytest.fixture
def patch(tmp_path: Path) -> Callable[[Any], str]:
    """Write a JSON patch file and return its path string."""
    counter = iter(range(10_000))

    def make(items: Any) -> str:
        path = tmp_path / f"patch{next(counter)}.json"
        path.write_text(json.dumps(items))
        return str(path)

    return make
