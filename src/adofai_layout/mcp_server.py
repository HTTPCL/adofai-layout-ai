"""MCP surface for the layout workbench.

The tool names are intentionally about layout and preview, not about converting
a timestamp list into a file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .generate import build_chart
from .metrics import compute_metrics
from .parser import export_chart, load_chart
from .render import save_svg
from .train import score_chart as score_with_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "mcp"


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze_chart(path: str, output_dir: str = "") -> dict[str, Any]:
    """Analyze an existing .adofai file and return shape/timing metrics."""
    chart = load_chart(path)
    metrics = compute_metrics(chart)
    out = Path(output_dir) if output_dir else DEFAULT_OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    svg_path = out / f"{stem}.svg"
    json_path = out / f"{stem}.metrics.json"
    save_svg(chart, metrics, str(svg_path), title=f"ADOFAI layout: {stem}")
    _write_json(json_path, metrics)
    return {
        "ok": True,
        "chart": str(Path(path).resolve()),
        "preview_svg": str(svg_path.resolve()),
        "metrics_json": str(json_path.resolve()),
        "metrics": metrics,
    }


def preview_chart(path: str, output_path: str = "") -> dict[str, Any]:
    """Render a chart preview without changing the chart."""
    chart = load_chart(path)
    metrics = compute_metrics(chart)
    out = Path(output_path) if output_path else DEFAULT_OUTPUT / (Path(path).stem + ".svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_svg(chart, metrics, str(out), title=f"ADOFAI layout: {Path(path).stem}")
    return {
        "ok": True,
        "preview_svg": str(out.resolve()),
        "metrics": metrics,
    }


def generate_layout(
    timestamps_ms: list[float],
    bpm: float,
    pattern: str = "rosette",
    output_path: str = "",
    start_angle: float = 0.0,
    seed: int = 7,
) -> dict[str, Any]:
    """Generate one layout candidate from timestamps, with preview and metrics."""
    chart, diagnostics = build_chart(
        timestamps_ms,
        bpm,
        pattern,
        start_angle=start_angle,
        seed=seed,
    )
    out = Path(output_path) if output_path else DEFAULT_OUTPUT / f"{pattern}.adofai"
    out.parent.mkdir(parents=True, exist_ok=True)
    export_chart(chart, out)
    metrics = compute_metrics(chart)
    svg_path = out.with_suffix(".svg")
    json_path = out.with_suffix(".metrics.json")
    save_svg(chart, metrics, str(svg_path), title=f"ADOFAI layout: {pattern}")
    _write_json(json_path, metrics)
    return {
        "ok": True,
        "chart": str(out.resolve()),
        "preview_svg": str(svg_path.resolve()),
        "metrics_json": str(json_path.resolve()),
        "diagnostics": diagnostics,
        "metrics": metrics,
    }


def score_chart(chart_path: str, model_path: str = "") -> dict[str, Any]:
    """Score one chart with a trained taste model."""
    model = Path(model_path) if model_path else PROJECT_ROOT / "models" / "taste.json"
    return score_with_model(chart_path, model)


def compare_layouts(
    timestamps_ms: list[float],
    bpm: float,
    patterns: list[str] | None = None,
    output_dir: str = "",
) -> dict[str, Any]:
    """Generate several candidates from the same timestamps and rank them."""
    names = patterns or ["rosette", "square_wave", "star5", "random"]
    out = Path(output_dir) if output_dir else DEFAULT_OUTPUT / "compare"
    out.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        chart, diagnostics = build_chart(timestamps_ms, bpm, name, seed=index + 1)
        chart_path = out / f"{index + 1:02d}_{name}.adofai"
        export_chart(chart, chart_path)
        metrics = compute_metrics(chart)
        svg_path = chart_path.with_suffix(".svg")
        save_svg(chart, metrics, str(svg_path), title=f"ADOFAI layout: {name}")
        candidates.append(
            {
                "pattern": name,
                "chart": str(chart_path.resolve()),
                "preview_svg": str(svg_path.resolve()),
                "scores": metrics["scores"],
                "metrics": metrics,
                "diagnostics": diagnostics,
            }
        )
    candidates.sort(key=lambda item: item["scores"]["overall_proxy"], reverse=True)
    return {"ok": True, "candidates": candidates}


def build_server():
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError(
            "The optional 'mcp' package is not installed. "
            "Install it with: pip install --proxy= mcp"
        ) from exc

    server = MCPServer(
        "adofai-layout-ai",
        instructions=(
            "Aesthetic-first ADOFAI layout workbench. Analyze existing charts, "
            "generate candidate direction sequences from timestamps, and preview "
            "shape plus effective BPM before exporting."
        ),
    )
    server.add_tool(analyze_chart)
    server.add_tool(preview_chart)
    server.add_tool(generate_layout)
    server.add_tool(compare_layouts)
    server.add_tool(score_chart)
    return server


def main() -> None:
    server = build_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
