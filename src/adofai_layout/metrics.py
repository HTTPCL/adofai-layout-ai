"""Proxy aesthetic and playability metrics.

These are measurements, not a trained taste model. They are the ruler that will
be calibrated against the user's reference charts.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .geometry import (
    closure_error,
    heading_deltas,
    path_length,
    self_intersections,
    symmetry,
    track_points,
)
from .geometry_fast import count_intersections, symmetry_fast
from .model import Chart
from .timing import simulate_times


def _entropy(counter: Counter[float]) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    value = 0.0
    for count in counter.values():
        p = count / total
        value -= p * math.log2(p)
    max_entropy = math.log2(max(2, len(counter)))
    return value / max_entropy if max_entropy > 0 else 0.0


def _sample_points(points: list[tuple[float, float]], limit: int) -> list[tuple[float, float]]:
    """Downsample long tracks so O(n^2) metrics stay usable on 1000+ charts."""
    if len(points) <= limit:
        return points
    step = len(points) / limit
    sampled = [points[min(len(points) - 1, int(i * step))] for i in range(limit)]
    if sampled[-1] != points[-1]:
        sampled.append(points[-1])
    return sampled


def compute_metrics(
    chart: Chart,
    *,
    details: bool = True,
    intersection_count: int | None = None,
    symmetry: dict[str, Any] | None = None,
    points: list[Any] | None = None,
) -> dict[str, Any]:
    """Measure one chart.

    ``details=False`` skips the intersection coordinate list, which is only
    needed for drawing, and uses the vectorised counters. Feature extraction
    uses that path: it is several times faster and returns the same numbers.
    """
    times, bpms = simulate_times(chart)
    if points is None:
        points = track_points(chart.angle_data)
    analysis_points = _sample_points(points, 400)
    if details:
        intersections = self_intersections(analysis_points)
        intersection_count = len(intersections)
    else:
        intersections = []
        if intersection_count is None:
            intersection_count = count_intersections(analysis_points)
    sym = symmetry if symmetry is not None else symmetry_fast(_sample_points(points, 256))
    closure = closure_error(points)
    length = path_length(points)
    deltas = heading_deltas(chart.angle_data)

    hist: Counter[float] = Counter(round(abs(d), 1) for d in deltas)
    speed_actions = chart.speed_actions()
    jumps: list[float] = []
    for action in speed_actions:
        if action.get("speedType") == "Multiplier":
            try:
                value = float(action.get("bpmMultiplier", 1.0))
            except (TypeError, ValueError):
                continue
            if value > 0:
                jumps.append(abs(math.log2(value)))

    duration_ms = times[-1] if times else 0.0
    duration_s = duration_ms / 1000.0
    effective = bpms[1:] if len(bpms) > 1 else bpms
    bpm_min = min(effective) if effective else chart.bpm
    bpm_max = max(effective) if effective else chart.bpm
    bpm_mean = sum(effective) / len(effective) if effective else chart.bpm

    self_count = intersection_count
    closure_score = max(0.0, 1.0 - closure)
    # A knotted track is a hard visual failure, not a small deduction.
    intersection_score = 1.0 if self_count == 0 else max(0.0, 1.0 - self_count / 2.0)
    shape_score = 0.40 * float(sym["score"]) + 0.40 * closure_score + 0.20 * intersection_score

    max_jump = max(jumps) if jumps else 0.0
    flow_score = max(0.0, 1.0 - min(max_jump / 4.0, 1.0))
    variation_score = _entropy(hist)

    # Shape dominates; speed smoothness is a strong second; variation is a bonus.
    overall = 0.60 * shape_score + 0.25 * flow_score + 0.15 * variation_score

    return {
        "tile_count": chart.tile_count,
        "segment_count": chart.segment_count,
        "duration_ms": round(duration_ms, 3),
        "density_per_s": round(chart.segment_count / duration_s, 3) if duration_s > 0 else 0.0,
        "path_length": round(length, 6),
        "closure_error": round(closure, 6),
        "self_intersection_count": self_count,
        "self_intersections": intersections[:20],
        "symmetry": sym,
        "angle_histogram": {str(k): v for k, v in sorted(hist.items())},
        "angle_entropy": round(variation_score, 6),
        "bpm": {
            "base": chart.bpm,
            "min": round(bpm_min, 6),
            "max": round(bpm_max, 6),
            "mean": round(bpm_mean, 6),
            "speed_change_count": len(speed_actions),
            "max_multiplier_jump_log2": round(max_jump, 6),
        },
        "scores": {
            "shape": round(shape_score, 6),
            "flow": round(flow_score, 6),
            "variation": round(variation_score, 6),
            "overall_proxy": round(overall, 6),
            "note": "proxy only; not calibrated against user taste yet",
        },
    }
