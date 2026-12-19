"""Landmarks, measurements, the Frankfort frame, export formats, LODs and the QA package."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from conftest import icosphere, torus


def _marks(cli) -> dict[str, np.ndarray]:
    return {k: np.array(v["point"]) for k, v in cli("landmark", "list")[1]["landmarks"].items()}


def test_landmark_snaps_and_survives_collapse_and_cut_fill(cli, stl, patch) -> None:
    cli("init", stl(torus(nu=48, nv=24)))
    code, out = cli("landmark", "set", "tip", "--at", "13.5", "0", "0")
    assert code == 0 and 0.4 < out["snapped"] < 0.6 and not out["standard"]
    cli("collapse-edge", "--file", patch([{"v1": 600, "v2": 601, "keep": "v1"}]))
    assert np.linalg.norm(_marks(cli)["tip"] - [13, 0, 0]) < 0.05
    cli("find", "handles")
    assert cli("close-handle", "--selection", "find.handles.1")[0] == 0
    tip = _marks(cli)["tip"]
    assert np.linalg.norm(tip - [13, 0, 0]) < 3.0  # still on the (patched) surface nearby
    assert cli("landmark", "rm", "tip")[0] == 0
    assert cli("landmark", "list")[1]["landmarks"] == {}


def test_measure_and_frankfort_frame(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(10.0, 4)))
    for name, at in {
        "porion_l": (-11, 0, 0),
        "porion_r": (11, 0, 0),
        "orbitale_l": (-3, 0, 11),
        "euryon_l": (-11, 1, 1),
        "euryon_r": (11, 1, 1),
    }.items():
        cli("landmark", "set", name, "--at", *map(str, at))
    code, out = cli("measure")
    assert code == 0
    assert out["measurements"]["biporionic_breadth"]["distance"] == pytest.approx(20, abs=0.1)
    assert "cranial_length" in out["unavailable"]
    assert cli("measure", "--between", "porion_l", "orbitale_l")[1]["distance"] > 10

    code, out = cli("transform", "--frankfort")
    assert code == 0, out
    m = _marks(cli)
    assert m["porion_l"] == pytest.approx([-10, 0, 0], abs=0.05)
    assert m["porion_r"] == pytest.approx([10, 0, 0], abs=0.05)
    assert m["orbitale_l"][1] > 5 and abs(m["orbitale_l"][2]) < 0.05
    cli("undo")
    assert _marks(cli)["orbitale_l"][2] > 5  # back in the original frame
    cli("landmark", "rm", "porion_r")
    code, out = cli("transform", "--frankfort")
    assert code == 2 and out["error"]["reason"] == "missing_landmark"

    code, out = cli("landmark", "export", str(tmp_path / "marks.mrk.json"))
    doc = json.loads((tmp_path / "marks.mrk.json").read_text())
    points = doc["markups"][0]["controlPoints"]
    assert doc["markups"][0]["coordinateSystem"] == "LPS"
    assert {p["label"] for p in points} == {"porion_l", "orbitale_l", "euryon_l", "euryon_r"}


def test_export_formats_round_trip(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(10.0, 2)))
    n_v, n_f = 162, 320
    for suffix in ("stl", "ply", "obj", "3mf"):
        path = tmp_path / f"out.{suffix}"
        code, out = cli("export", str(path))
        assert code == 0 and out["format"] == suffix and out["n_faces"] == n_f, out
    stl_data = (tmp_path / "out.stl").read_bytes()
    assert stl_data.startswith(b"meshctl rev 0 units mm")
    for suffix in ("ply", "obj"):
        back = trimesh.load_mesh(tmp_path / f"out.{suffix}", process=False)
        assert (len(back.vertices), len(back.faces)) == (n_v, n_f)
        assert back.is_watertight
    assert b"comment units mm" in (tmp_path / "out.ply").read_bytes()[:200]
    with zipfile.ZipFile(tmp_path / "out.3mf") as z:
        model = z.read("3D/3dmodel.model")
    assert b'unit="millimeter"' in model and model.count(b"<triangle ") == n_f
    code, out = cli("export", str(tmp_path / "out.xyz"))
    assert code == 2


def test_export_lod_stays_within_error(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(icosphere(10.0, 5)))
    code, out = cli("export", str(tmp_path / "lod.stl"), "--lod", "0.05")
    assert code == 0, out
    assert out["n_faces"] < out["lod"]["faces_before"]
    assert out["lod"]["lod_to_revision"] <= 0.05 and out["lod"]["revision_to_lod"] <= 0.05
    assert cli("info")[1]["n_faces"] == out["lod"]["faces_before"]  # no revision made


def test_report_package_lists_repairs(cli, stl, tmp_path: Path) -> None:
    cli("init", stl(torus(nu=48, nv=24)))
    cli("find", "handles")
    cli("close-handle", "--selection", "find.handles.1")
    cli("landmark", "set", "euryon_l", "--at", "-13", "0", "0")
    cli("landmark", "set", "euryon_r", "--at", "13", "0", "0")
    out_dir = tmp_path / "qa"
    code, out = cli("report", "--out", str(out_dir))
    assert code == 0, out
    assert set(out["package"]["files"]) == {"report.json", "report.md", "deviation.png"}
    md = (out_dir / "report.md").read_text()
    assert "close-handle" in md and "cranial_breadth" in md and "## Deviation from revision 0" in md
    data = json.loads((out_dir / "report.json").read_text())
    assert data["repairs"][0]["command"] == "close-handle"
    assert data["repairs"][0]["max_displacement"] > 0
