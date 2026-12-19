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
