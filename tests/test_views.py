"""render --compare / --auto, --fields filtering and named regions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from conftest import icosphere, torus

from meshctl.core import api
from meshctl.core.workspace import Workspace


def _ws(tmp_path: Path) -> Workspace:
    return Workspace.open(tmp_path / ".meshwork")


def test_compare_puts_reference_left_and_picks_map_to_current(cli, stl, patch, tmp_path) -> None:
    cli("init", stl(icosphere()))
    cli("select", "all", "--all")
    top = max(cli("query", "all", "--limit", "1000")[1]["rows"], key=lambda r: r[3])
    cli("move", "--file", patch([{"id": top[0], "dz": 0.5}]))
    view = ["--view", "view", "--target", "0", "0", "10", "--elevation", "0", "--size", "200"]
    code, out = cli("render", *view, "--compare", "0")
    assert code == 0 and out["compare"] == 0
    assert out["width"] > 400 and len(out["tiles"]) == 1
    x0, y0, w, h = out["tiles"][0]["viewport"]
    assert x0 >= 200  # the current revision is the right column
    res = api.pick(_ws(tmp_path), Path(out["meta"]), [x0 + w / 2, y0 + h / 2, 20, y0 + h / 2])
    right, left = res["picks"]
    assert right["hit"] and left["reason"] == "outside every tile"


def test_auto_view_finds_an_open_direction(cli, stl) -> None:
    b = icosphere(5.0, 3)
    b.apply_translation([12, 0, 0])
    cli("init", stl(trimesh.util.concatenate([icosphere(5.0, 3), b])))
    # The +X side of the left ball faces the right ball: straight on, it is blocked.
    code, out = cli("render", "--auto", "--target", "5", "0", "0")
    assert code == 0, out
    auto = out["auto"]
    assert auto["visible"] >= 0.6 and "clip" not in auto and "clip" not in out
    assert out["view"] == "view" and out["width"] == 512


def test_auto_view_clips_into_a_cavity(cli, stl) -> None:
    cavity = icosphere(4.0, 3)
    cavity.invert()
    cli("init", stl(trimesh.util.concatenate([icosphere(10.0, 3), cavity])))
    code, out = cli("render", "--auto", "--target", "4", "0", "0")
    assert code == 0, out
    assert "clip" in out["auto"] and out["clip"]["radius"] == out["auto"]["clip"]


def test_fields_filters_json(cli, stl) -> None:
    cli("init", stl(trimesh.util.concatenate([torus(), torus().apply_translation([40, 0, 0])])))
    code, out = cli("--fields", "revision,n_faces", "info")
    assert code == 0 and set(out) == {"ok", "revision", "n_faces"}
    code, out = cli("--fields", "count,items.selection", "find", "handles")
    assert out["count"] == 2 and all(set(it) == {"selection"} for it in out["items"])


def test_regions_name_where_findings_are(cli, stl) -> None:
    cli("init", stl(trimesh.util.concatenate([torus(), torus().apply_translation([40, 0, 0])])))
    cli("select", "region.right", "--sphere", "40", "0", "0", "15")
    code, out = cli("regions")
    assert [r["region"] for r in out["regions"]] == ["right"]
    items = cli("find", "handles")[1]["items"]
    assert sorted(len(it["region"]) for it in items) == [0, 1]
    right = next(it for it in items if it["region"])
    assert right["region"] == ["right"] and right["centroid"][0] > 20
    assert cli("report")[1]["handles"]["by_region"] == {"right": 1}
    assert np.isclose(right["centroid"][0], 40, atol=15)
