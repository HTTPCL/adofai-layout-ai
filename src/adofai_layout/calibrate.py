"""Pick generator settings by matching the corpus instead of by taste.

The three quality complaints (too many Twirls, too many pauses, tilted tails)
are all "does this look like a chart a human made" questions, and the corpus
answers them numerically: 768 charts give a distribution for Twirl density,
pause density, speed density, crossing density and path spread. Instead of
guessing a bend period, try a handful and keep the one closest to that band.

    python -m adofai_layout.cli from-ticks --ticks t.txt --out out --side-pattern auto

Targets come from `data/corpus_stats.json` when it exists (regenerate it with
`scripts/corpus_stats.py data/good`), otherwise from the medians measured on the
768-chart corpus in this repository.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

from .metrics import compute_metrics

#: Median / p90 per 1000 tiles measured over the 768 chart corpus.
DEFAULT_TARGETS = {
    "twirl_per1000": (208.6, 292.4),
    "pause_per1000": (1.7, 8.1),
    "speed_per1000": (28.0, 80.1),
    "cross_per1000": (5.2, 86.4),
}


def load_targets(path: str | Path = "data/corpus_stats.json") -> dict[str, tuple[float, float]]:
    file = Path(path)
    if not file.exists():
        return dict(DEFAULT_TARGETS)
    summary = json.loads(file.read_text(encoding="utf-8")).get("summary", {})
    targets: dict[str, tuple[float, float]] = {}
    for key in DEFAULT_TARGETS:
        entry = summary.get(key)
        if isinstance(entry, dict) and "median" in entry and "p90" in entry:
            targets[key] = (float(entry["median"]), float(entry["p90"]))
    return targets or dict(DEFAULT_TARGETS)


def penalty(metrics: dict[str, float], targets: dict[str, tuple[float, float]]) -> float:
    """Distance outside the corpus band, in units of the band's width.

    Being under a p90 is fine; being over it costs in proportion to how far.
    Twirls are allowed up to the median without cost, because the corpus itself
    varies by a factor of two here.
    """
    cost = 0.0
    for key, (median, p90) in targets.items():
        value = metrics.get(key, 0.0)
        if value > p90:
            cost += (value - p90) / max(p90, 1.0)
        elif key == "twirl_per1000" and value < median * 0.6:
            # Too few Twirls is not free either: it means the path is being
            # forced into one long coil.
            cost += (median * 0.6 - value) / max(median, 1.0)
    return cost


def choose_pattern(
    build: Callable[[str], Any],
    measure: Callable[[Any], dict[str, float]],
    score: Callable[[Any], float],
    targets: dict[str, tuple[float, float]],
    patterns: Sequence[str] = ("+++++---", "+++++++---", "+++++++++---", "++++++++++++---", "++++++++++++++---"),
) -> tuple[str, list[dict]]:
    """Try each bend period, keep the one with the least band violation."""
    rows: list[dict] = []
    for pattern in patterns:
        chart, _report = build(pattern)
        metrics = measure(chart)
        rows.append(
            {
                "pattern": pattern,
                "penalty": round(penalty(metrics, targets), 4),
                "score": round(score(chart), 4),
                **{key: round(value, 1) for key, value in metrics.items()},
            }
        )
    # Band violation first, taste score second.
    rows.sort(key=lambda row: (round(row["penalty"], 3), -row["score"]))
    return rows[0]["pattern"], rows


def path_points(chart) -> list[tuple[float, float]]:
    points = [(0.0, 0.0)]
    heading = 0.0
    for index in range(1, len(chart.angle_data)):
        rotation = (180.0 - (chart.angle_data[index - 1] - chart.angle_data[index])) % 360.0
        if index in chart.mid_twirl:
            rotation = 180.0
        heading += 180.0 - rotation
        x, y = points[-1]
        points.append((x + math.cos(math.radians(heading)), y + math.sin(math.radians(heading))))
    return points


def spread(chart) -> float:
    """Radius of gyration per sqrt(tiles): 0.35 a tight knot, 0.7 a long stick."""
    points = path_points(chart)
    n = len(points)
    if n < 3:
        return 0.0
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    rg = math.sqrt(sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 for p in points) / n)
    return rg / math.sqrt(n)


def chart_stats(chart) -> dict[str, float]:
    """Per-1000-tile event densities, so cheap and dense charts compare fairly."""
    tiles = len(chart.angle_data)
    metrics = compute_metrics(chart, details=False)
    duration_s = (metrics["duration_ms"] / 1000.0) or 1.0
    turns = 0
    for index in range(1, tiles):
        rotation = (180.0 - (chart.angle_data[index - 1] - chart.angle_data[index])) % 360.0
        if abs(rotation - 180.0) > 1.0:
            turns += 1
    actions = chart.actions
    per1000 = 1000.0 / max(1, tiles)
    twirls = sum(1 for a in actions if a.get("eventType") == "Twirl")
    pauses = sum(1 for a in actions if a.get("eventType") == "Pause")
    speeds = sum(1 for a in actions if a.get("eventType") == "SetSpeed")
    return {
        "tiles": tiles,
        "duration_s": round(duration_s, 2),
        "density": round(tiles / duration_s, 2),
        "twirl_per1000": round(twirls * per1000, 1),
        "pause_per1000": round(pauses * per1000, 1),
        "speed_per1000": round(speeds * per1000, 1),
        "cross_per1000": round(metrics["self_intersection_count"] * per1000, 1),
        "turn_share": round(turns / max(1, tiles - 1), 3),
        "spread": round(spread(chart), 3),
    }


def tilt(chart) -> dict:
    """How far the heading strays from the 90 degree grid.

    Only the turning magnitude matters here: `rotation mod 90` is the same
    whether the tile spins 45 degrees one way or 315 the other, so a sign flip
    (a Twirl) cannot repair a tilt. That is exactly why the refinement pass has
    to be told about it - it optimises shape and happily re-tilts the tail.
    """
    heading = 0.0
    flags: list[bool] = []
    for index in range(1, len(chart.angle_data)):
        rotation = (180.0 - (chart.angle_data[index - 1] - chart.angle_data[index])) % 360.0
        if index in chart.mid_twirl:
            rotation = 180.0
        heading = (heading + rotation) % 360.0
        flags.append(abs(heading % 90.0) > 1e-6)
    longest = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return {
        "tilted_tiles": sum(1 for f in flags if f),
        "longest_run": longest,
        "ends_on_grid": (not flags[-1]) if flags else True,
    }
