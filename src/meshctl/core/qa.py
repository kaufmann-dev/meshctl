"""QA package text: a Markdown summary of a report, its repairs, landmarks and history."""

from __future__ import annotations

from typing import Any

import numpy as np

from .mesh import FloatArray

EDGES = (-np.inf, -1.0, -0.5, -0.1, -0.01, 0.01, 0.1, 0.5, 1.0, np.inf)


def histogram(d: FloatArray) -> list[dict[str, Any]]:
    """Signed deviations binned on fixed edges (outward positive)."""
    counts, _ = np.histogram(d, bins=np.array(EDGES))
    return [
        {"from": float(lo), "to": float(hi), "vertices": int(c)}
        for lo, hi, c in zip(EDGES[:-1], EDGES[1:], counts, strict=True)
    ]


def _table(header: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v).replace("|", "\\|")

    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def _range(lo: float, hi: float) -> str:
    if np.isinf(lo):
        return f"< {hi:g}"
    if np.isinf(hi):
        return f">= {lo:g}"
    return f"{lo:g} to {hi:g}"


def markdown(
    rep: dict[str, Any],
    *,
    units: str,
    histogram: list[dict[str, Any]] | None,
    repairs: list[dict[str, Any]],
    landmarks: dict[str, dict[str, Any]],
    measures: dict[str, dict[str, Any]],
    history: list[dict[str, Any]],
    image: str | None,
) -> str:
    info, q = rep["info"], rep["quality"]
    v = rep["validation"]
    checks = [
        ["Valid", "yes" if v["valid"] else ("unknown" if v["valid"] is None else "no")],
        ["Validation scope", v["scope"]],
        ["Vertices / faces", f"{info['n_vertices']} / {info['n_faces']}"],
        ["Shells (debris)", f"{rep['shells']['count']} ({rep['shells']['debris']})"],
        ["Genus", info["genus"]],
        [f"Surface area ({units}²)", info["surface_area"]],
        [f"Volume ({units}³)", info["volume"]],
        [f"Handles shorter than {rep['handles']['max_length']:g} {units}", rep["handles"]["count"]],
        [f"Pockets narrower than {rep['pockets']['width']:g} {units}", rep["pockets"]["count"]],
        [f"Thin area (< {rep['thin']['minimum']:g} {units}), %", rep["thin"]["pct_area"]],
        [f"Creases (> {rep['creases']['angle']:g}°)", rep["creases"]["count"]],
        ["Min face angle p5 (°)", q["min_angle"]["p5"]],
        ["Faces with an angle < 20°, %", q["min_angle"]["pct_below"]["20"]],
        [f"Edge length p50 ({units})", q["edge_length"]["p50"]],
    ]
    out = [
        f"# meshctl QA report: revision {rep['revision']}",
        "",
        _table(["Check", "Value"], checks),
    ]
    if "deviation" in rep and histogram is not None:
        dev = rep["deviation"]
        out += [
            "",
            f"## Deviation from revision {dev['reference']}",
            "",
            f"Largest distance of this surface from the reference: "
            f"{dev['head_to_reference']['max']:.4g} {units}; of the reference from this "
            f"surface: {dev['reference_to_head']['max']:.4g} {units}.",
            "",
            _table(
                [f"Signed deviation ({units}, + = outward)", "Vertices"],
                [[_range(h["from"], h["to"]), h["vertices"]] for h in histogram],
            ),
        ]
    if image:
        out += ["", f"![Deviation heatmap]({image})"]
    out += ["", "## Repairs", ""]
    if repairs:
        out.append(
            _table(
                ["Rev", "Command", "Region", "Change", f"Max displacement ({units})"],
                [
                    [
                        r["rev"],
                        r["command"],
                        r["region"] or "",
                        r["summary"],
                        "" if r["max_displacement"] is None else r["max_displacement"],
                    ]
                    for r in repairs
                ],
            )
        )
    else:
        out.append("None: this is the original mesh.")
    if landmarks:
        out += [
            "",
            "## Landmarks",
            "",
            _table(["Name", "X", "Y", "Z"], [[n, *m["point"]] for n, m in landmarks.items()]),
        ]
    if measures:
        out += [
            "",
            "## Measurements",
            "",
            _table(
                ["Measurement", "Between", f"Distance ({units})"],
                [[k, " – ".join(m["between"]), m["distance"]] for k, m in measures.items()],
            ),
        ]
    out += [
        "",
        "## History",
        "",
        _table(
            ["Rev", "Parent", "Time", "Faces", "Change"],
            [[h["rev"], h["parent"], h["timestamp"], h["n_faces"], h["summary"]] for h in history],
        ),
        "",
    ]
    return "\n".join(out)
