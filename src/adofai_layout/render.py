"""Standalone SVG preview: track shape plus effective BPM curve."""

from __future__ import annotations

import html
import math
from typing import Any, Iterable

from .geometry import track_points
from .model import Chart
from .timing import simulate_times

Point = tuple[float, float]


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fit_transform(
    points: list[Point], x: float, y: float, w: float, h: float, pad: float = 24.0
) -> tuple[Any, float]:
    """Return a transform that fits the main point cloud into a panel.

    Hit markers must use the same transform as the track, otherwise a single
    intersection would be fitted to its own tiny bounding box.
    """
    if not points:
        return (lambda pts: []), 1.0
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    spanx = max(maxx - minx, 1e-9)
    spany = max(maxy - miny, 1e-9)
    scale = min((w - 2 * pad) / spanx, (h - 2 * pad) / spany)
    offset_x = x + (w - spanx * scale) / 2.0 - minx * scale
    offset_y = y + (h - spany * scale) / 2.0 - miny * scale

    def transform(pts: list[Point]) -> list[Point]:
        return [(offset_x + px * scale, offset_y + py * scale) for px, py in pts]

    return transform, scale


def _path(points: list[Point]) -> str:
    if not points:
        return ""
    parts = [f"M {points[0][0]:.2f} {points[0][1]:.2f}"]
    parts.extend(f"L {x:.2f} {y:.2f}" for x, y in points[1:])
    return " ".join(parts)


def _polyline(points: list[Point]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def _metric_rows(metrics: dict[str, Any]) -> list[tuple[str, str]]:
    sym = metrics.get("symmetry", {})
    bpm = metrics.get("bpm", {})
    scores = metrics.get("scores", {})
    return [
        ("tiles", f"{metrics.get('tile_count', 0)}"),
        ("duration", f"{metrics.get('duration_ms', 0) / 1000:.2f} s"),
        ("self-intersections", f"{metrics.get('self_intersection_count', 0)}"),
        ("closure error", f"{metrics.get('closure_error', 0):.4f}"),
        ("symmetry", f"{sym.get('kind', '-')} {sym.get('order', '-')} / {sym.get('score', 0):.3f}"),
        ("BPM range", f"{bpm.get('min', 0):.1f} - {bpm.get('max', 0):.1f}"),
        ("speed changes", f"{bpm.get('speed_change_count', 0)}"),
        ("max |log2 jump|", f"{bpm.get('max_multiplier_jump_log2', 0):.3f}"),
        ("shape score", f"{scores.get('shape', 0):.3f}"),
        ("flow score", f"{scores.get('flow', 0):.3f}"),
        ("variation score", f"{scores.get('variation', 0):.3f}"),
        ("overall proxy", f"{scores.get('overall_proxy', 0):.3f}"),
    ]


def render_svg(chart: Chart, metrics: dict[str, Any], title: str = "ADOFAI layout preview") -> str:
    times, bpms = simulate_times(chart)
    points = track_points(chart.angle_data)
    transform, _ = _fit_transform(points, 52, 150, 560, 390, pad=28)
    fitted = transform(points)

    hit_points = []
    for hit in metrics.get("self_intersections", []):
        try:
            hit_points.append((float(hit["x"]), float(hit["y"])))
        except (KeyError, TypeError, ValueError):
            continue
    fitted_hits = transform(hit_points) if hit_points else []

    # BPM chart geometry.
    bx, by, bw, bh = 700, 148, 268, 180
    if bpms:
        bmin, bmax = min(bpms), max(bpms)
        if abs(bmax - bmin) < 1e-9:
            bmin -= 1.0
            bmax += 1.0
        tmax = max(times[-1], 1.0)
        bpm_pts = [
            (bx + (t / tmax) * bw, by + bh - ((b - bmin) / (bmax - bmin)) * bh)
            for t, b in zip(times, bpms)
        ]
        grid = []
        for k in range(5):
            y = by + bh * k / 4.0
            value = bmax - (bmax - bmin) * k / 4.0
            grid.append((y, value))
    else:
        bpm_pts = []
        grid = []

    rows = _metric_rows(metrics)
    metrics_svg = []
    for idx, (label, value) in enumerate(rows):
        y = 404 + idx * 14
        metrics_svg.append(
            f'<text x="676" y="{y}" font-size="12" fill="#667085">{_esc(label)}</text>'
            f'<text x="956" y="{y}" font-size="12" fill="#101828" text-anchor="end">{_esc(value)}</text>'
        )

    path_d = _path(fitted)
    start = fitted[0] if fitted else (0.0, 0.0)
    end = fitted[-1] if fitted else (0.0, 0.0)

    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620" role="img">
<title>{_esc(title)}</title>
<desc>Track shape and effective BPM curve for an ADOFAI chart.</desc>
<style>
  text {{ font-family: "Segoe UI", "Microsoft YaHei", Arial, sans-serif; }}
  .title {{ font-size: 22px; font-weight: 700; fill: #101828; }}
  .subtitle {{ font-size: 13px; fill: #667085; }}
  .panel-title {{ font-size: 14px; font-weight: 600; fill: #344054; }}
  .axis {{ font-size: 11px; fill: #98a2b3; }}
  .metric {{ font-size: 12px; fill: #667085; }}
</style>
<rect x="0" y="0" width="1000" height="620" fill="#ffffff"/>
<text class="title" x="32" y="42">{_esc(title)}</text>
<text class="subtitle" x="32" y="66">Shape first, speed second. Proxy metrics are not yet calibrated against your taste.</text>

<rect x="32" y="92" width="600" height="480" rx="16" fill="#fbfbfd" stroke="#e4e7ec"/>
<text class="panel-title" x="52" y="122">Track shape</text>
<text class="axis" x="52" y="140">start = green, end = red, self-intersections = red dots</text>
<path d="{path_d}" fill="none" stroke="#1f6feb" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="{start[0]:.2f}" cy="{start[1]:.2f}" r="5" fill="#ffffff" stroke="#16a34a" stroke-width="3"/>
<circle cx="{end[0]:.2f}" cy="{end[1]:.2f}" r="4" fill="#dc2626"/>
{''.join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="#dc2626" opacity="0.85"/>' for x, y in fitted_hits)}

<rect x="656" y="92" width="312" height="240" rx="16" fill="#fbfbfd" stroke="#e4e7ec"/>
<text class="panel-title" x="676" y="122">Effective BPM</text>
{''.join(f'<line x1="{bx}" y1="{y:.2f}" x2="{bx + bw}" y2="{y:.2f}" stroke="#eaecf0" stroke-width="1"/><text class="axis" x="{bx - 8}" y="{y + 4:.2f}" text-anchor="end">{value:.1f}</text>' for y, value in grid)}
<polyline points="{_polyline(bpm_pts)}" fill="none" stroke="#7c3aed" stroke-width="2.5" stroke-linejoin="round"/>
<text class="axis" x="{bx}" y="{by + bh + 20}">0 ms</text>
<text class="axis" x="{bx + bw}" y="{by + bh + 20}" text-anchor="end">{times[-1] / 1000 if times else 0:.2f} s</text>

<rect x="656" y="348" width="312" height="224" rx="16" fill="#fbfbfd" stroke="#e4e7ec"/>
<text class="panel-title" x="676" y="378">Measurements</text>
{''.join(metrics_svg)}
</svg>'''


def section_slice(chart: Chart, tiles: int = 280, center: float = 0.55) -> tuple[list[float], int, int]:
    """Take a fixed-length window of the chart so long levels stay readable.

    A 5000-tile level fitted to one panel collapses into a needle, which makes
    shape comparison meaningless. Comparing equal-length sections is both more
    legible and closer to what a charter actually designs.
    """
    angles = list(chart.angle_data)
    if tiles <= 0 or len(angles) <= tiles:
        return angles, 0, len(angles)
    start = int(round(len(angles) * center - tiles / 2))
    start = max(0, min(start, len(angles) - tiles))
    return angles[start : start + tiles], start, start + tiles


def _align_principal_axis(points: list[Point]) -> list[Point]:
    """Rotate so the section's long axis is horizontal.

    Purely a display transform: relative angles and the shape are unchanged,
    but a diagonal section then fills the panel instead of using a corner.
    """
    if len(points) < 3:
        return points
    n = float(len(points))
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    sxx = sum((p[0] - cx) ** 2 for p in points) / n
    syy = sum((p[1] - cy) ** 2 for p in points) / n
    sxy = sum((p[0] - cx) * (p[1] - cy) for p in points) / n
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    cos_t, sin_t = math.cos(-theta), math.sin(-theta)
    return [
        ((p[0] - cx) * cos_t - (p[1] - cy) * sin_t, (p[0] - cx) * sin_t + (p[1] - cy) * cos_t)
        for p in points
    ]


def render_ab_svg(
    chart: Chart,
    title: str = "ADOFAI layout",
    *,
    tiles: int = 280,
    center: float = 0.55,
) -> str:
    """Score-free, name-free preview for blind A/B calibration: shape only."""
    angles, start_index, end_index = section_slice(chart, tiles, center)
    points = _align_principal_axis(track_points(angles))
    transform, _ = _fit_transform(points, 40, 40, 920, 540, pad=30)
    fitted = transform(points)
    path_d = _path(fitted)
    start = fitted[0] if fitted else (0.0, 0.0)
    end = fitted[-1] if fitted else (0.0, 0.0)
    note = f"tiles {start_index + 1}-{end_index} of {len(chart.angle_data)}"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620" role="img">
<title>{_esc(title)}</title>
<desc>Blind track shape section for A/B preference calibration.</desc>
<rect x="0" y="0" width="1000" height="620" fill="#ffffff"/>
<rect x="20" y="20" width="960" height="580" rx="16" fill="#fbfbfd" stroke="#e4e7ec"/>
<text x="44" y="52" font-family="Segoe UI, Microsoft YaHei, Arial, sans-serif" font-size="13" fill="#98a2b3">{_esc(note)}</text>
<path d="{path_d}" fill="none" stroke="#1f6feb" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
<circle cx="{start[0]:.2f}" cy="{start[1]:.2f}" r="5" fill="#ffffff" stroke="#16a34a" stroke-width="3"/>
<circle cx="{end[0]:.2f}" cy="{end[1]:.2f}" r="4" fill="#dc2626"/>
</svg>'''


def save_ab_svg(
    chart: Chart,
    path: str,
    title: str = "ADOFAI layout",
    *,
    tiles: int = 280,
    center: float = 0.55,
) -> str:
    svg = render_ab_svg(chart, title, tiles=tiles, center=center)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)
    return path


def save_svg(chart: Chart, metrics: dict[str, Any], path: str, title: str = "ADOFAI layout preview") -> str:
    svg = render_svg(chart, metrics, title)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)
    return path
