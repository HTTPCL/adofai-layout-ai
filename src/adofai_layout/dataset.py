"""Dataset ingestion and handcrafted features for implicit taste learning.

The user does not need to explain why a chart is good. A curated folder is the
positive label. The first model is a linear discriminator over these features,
trained against timing-preserving synthetic corruptions.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .geometry import heading_deltas, track_points
from .geometry_fast import count_intersections_batch, symmetry_many
from .metrics import _sample_points, compute_metrics
from .model import Chart
from .parser import load_chart
from .timing import simulate_times

FEATURE_NAMES: tuple[str, ...] = (
    "log_tile_count",
    "duration_s",
    "density_per_s",
    "log_path_length",
    "bbox_aspect",
    "log_compactness",
    "closure_error",
    "self_intersection_count",
    "symmetry_score",
    "symmetry_order",
    "straight_ratio",
    "sharp_turn_ratio",
    "angle_entropy",
    "hist_0_30",
    "hist_30_60",
    "hist_60_90",
    "hist_90_120",
    "hist_120_150",
    "hist_150_180",
    "bpm_min",
    "bpm_max",
    "bpm_mean",
    "bpm_std",
    "bpm_range_ratio",
    "speed_change_count",
    "speed_change_rate",
    "max_multiplier_jump_log2",
    "twirl_count",
    "mid_twirl_count",
)


# Speed-encoding features. They describe how a file stores its speed curve, not
# what the track looks like, so a model trained on them can learn the encoding of
# the negative generator instead of the layout. Kept for diagnostics, excluded
# from shape-only taste models.
SPEED_FEATURES: tuple[str, ...] = (
    "bpm_min",
    "bpm_max",
    "bpm_mean",
    "bpm_std",
    "bpm_range_ratio",
    "speed_change_count",
    "speed_change_rate",
    "max_multiplier_jump_log2",
    "twirl_count",
    "mid_twirl_count",
)

GEOMETRY_FEATURES: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name not in SPEED_FEATURES
)

# Two geometry features whose sign the model keeps learning backwards:
# `closure_error` should mean "the track fails to come back to its start" and
# `log_compactness` should mean "sprawling", yet a scorer trained on synthetic
# negatives assigns both a positive weight, because random turns curl the path
# into a tight knot. A counterfactual check on one refined chart showed 0.78 of
# a 0.81 "improvement" came from those two alone. `shape` excludes them so the
# score reflects crossings, symmetry and angle mix instead of that artifact.
ARTIFACT_FEATURES: tuple[str, ...] = ("closure_error", "log_compactness")

SHAPE_FEATURES: tuple[str, ...] = tuple(
    name for name in GEOMETRY_FEATURES if name not in ARTIFACT_FEATURES
)


# Order features. Everything above this point is a global statistic: histograms,
# symmetry, density. A chart whose blocks are shuffled keeps every one of those
# numbers, so the shape set cannot see the damage - that is exactly why the
# hardest negative sat at 0.90 and stopped moving as the corpus grew. These
# features describe the *sequence* of turns instead of its distribution.
ORDER_FEATURES: tuple[str, ...] = (
    "turn_switch_rate",
    "bend_run_mean",
    "turn_jump_mean",
    "turn_jump_sharp_rate",
    "turn_bigram_entropy",
    "repeat16_rate",
    "straight_run_mean",
)

SHAPE_ORDER_FEATURES: tuple[str, ...] = SHAPE_FEATURES + ORDER_FEATURES


def _wrap_turn(degrees: float) -> float:
    """Fold into (-180, 180]; a 180 degree turn and a -180 one are the same move."""
    value = math.fmod(degrees, 360.0)
    if value > 180.0:
        value -= 360.0
    elif value <= -180.0:
        value += 360.0
    return value


def _turn_series(chart: Chart) -> list[float]:
    """Signed geometric turn per tile, in degrees.

    `heading_deltas` gives the change in stored heading; the rotation the planet
    actually performs is its negative (rotation = 180 - delta, and 180 is a
    straight line, so the turn is -delta). Sign matters here: left and right are
    what a shuffle destroys.
    """
    return [-_wrap_turn(delta) for delta in heading_deltas(chart.angle_data)]


def order_features(turns: list[float]) -> dict[str, float]:
    count = len(turns)
    if count < 4:
        return {
            "turn_switch_rate": 0.0,
            "bend_run_mean": 0.0,
            "turn_jump_mean": 0.0,
            "turn_jump_sharp_rate": 0.0,
            "turn_bigram_entropy": 0.0,
            "repeat16_rate": 0.0,
            "straight_run_mean": 0.0,
        }

    turning = [t for t in turns if abs(t) > 5.0]
    signs = [1 if t > 5.0 else (-1 if t < -5.0 else 0) for t in turns]

    switches = 0
    pairs = 0
    previous = 0
    for sign in signs:
        if sign == 0:
            continue
        if previous:
            pairs += 1
            if sign != previous:
                switches += 1
        previous = sign

    runs: list[int] = []
    run = 0
    current = 0
    for sign in signs:
        if sign == 0:
            if run:
                runs.append(run)
            run, current = 0, 0
            continue
        if sign == current:
            run += 1
        else:
            if run:
                runs.append(run)
            run, current = 1, sign
    if run:
        runs.append(run)

    straight_runs: list[int] = []
    straight = 0
    for turn in turns:
        if abs(turn) <= 5.0:
            straight += 1
        elif straight:
            straight_runs.append(straight)
            straight = 0
    if straight:
        straight_runs.append(straight)

    jumps = [abs(b - a) for a, b in zip(turns, turns[1:])]
    jump_mean = sum(jumps) / len(jumps) / 180.0
    sharp = sum(1 for j in jumps if j > 90.0) / len(jumps)

    # A straight-line run and a 45 degree bend are different symbols even when
    # they are one tile apart, so bucket by magnitude and keep the sign.
    def bucket(turn: float) -> tuple[int, int]:
        magnitude = abs(turn)
        side = 1 if turn >= 0 else -1
        if magnitude < 5.0:
            return (0, 0)
        if magnitude < 45.0:
            return (1, side)
        if magnitude < 90.0:
            return (2, side)
        if magnitude < 135.0:
            return (3, side)
        return (4, side)

    symbols = [bucket(t) for t in turns]
    bigrams = Counter(zip(symbols, symbols[1:]))
    total = sum(bigrams.values())
    entropy = -sum((n / total) * math.log(n / total) for n in bigrams.values()) if total else 0.0
    entropy /= math.log(100.0 * 100.0)  # 100 bigram cells, both sides possible

    windows = Counter(tuple(turns[i : i + 16]) for i in range(0, count - 15))
    repeats = sum(n for n in windows.values() if n > 1)
    repeat_rate = repeats / max(1, sum(windows.values()))

    return {
        "turn_switch_rate": switches / pairs if pairs else 0.0,
        "bend_run_mean": sum(runs) / len(runs) if runs else 0.0,
        "turn_jump_mean": jump_mean,
        "turn_jump_sharp_rate": sharp,
        "turn_bigram_entropy": entropy,
        "repeat16_rate": repeat_rate,
        "straight_run_mean": sum(straight_runs) / len(straight_runs) if straight_runs else 0.0,
    }


def _safe_log(value: float) -> float:
    return math.log1p(max(0.0, value))


def extract_features(
    chart: Chart,
    *,
    intersection_count: int | None = None,
    symmetry: dict[str, Any] | None = None,
) -> dict[str, float]:
    points = track_points(chart.angle_data)
    metrics = compute_metrics(
        chart,
        details=False,
        intersection_count=intersection_count,
        symmetry=symmetry,
        points=points,
    )
    times, bpms = simulate_times(chart)
    deltas = heading_deltas(chart.angle_data)
    abs_deltas = [abs(d) for d in deltas]

    duration_s = (times[-1] / 1000.0) if times else 0.0
    segments = max(1, len(deltas))
    bpm_values = bpms[1:] if len(bpms) > 1 else [chart.bpm]
    bpm_mean = sum(bpm_values) / len(bpm_values)
    bpm_std = statistics.pstdev(bpm_values) if len(bpm_values) > 1 else 0.0

    if points:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        width = max(xs) - min(xs)
        height = max(ys) - min(ys)
    else:
        width = height = 0.0
    bbox_area = max(width * height, 1e-9)
    aspect = width / height if height > 1e-9 else 0.0
    path_length = metrics.get("path_length", 0.0)

    bins = [0.0] * 6
    for value in abs_deltas:
        index = min(5, int(value // 30))
        bins[index] += 1.0
    bins = [b / segments for b in bins]

    twirl_count = sum(1 for a in chart.actions if a.get("eventType") == "Twirl")
    speed_change_count = sum(1 for a in chart.actions if a.get("eventType") == "SetSpeed")

    features = {
        "log_tile_count": _safe_log(len(chart.angle_data)),
        "duration_s": duration_s,
        "density_per_s": segments / duration_s if duration_s > 0 else 0.0,
        "log_path_length": _safe_log(path_length),
        "bbox_aspect": aspect,
        "log_compactness": _safe_log((path_length * path_length) / bbox_area),
        "closure_error": float(metrics.get("closure_error", 0.0)),
        "self_intersection_count": float(metrics.get("self_intersection_count", 0)),
        "symmetry_score": float(metrics.get("symmetry", {}).get("score", 0.0)),
        "symmetry_order": float(metrics.get("symmetry", {}).get("order", 0)),
        "straight_ratio": sum(1 for d in abs_deltas if d < 5.0) / segments,
        "sharp_turn_ratio": sum(1 for d in abs_deltas if d >= 135.0) / segments,
        "angle_entropy": float(metrics.get("angle_entropy", 0.0)),
        "bpm_min": min(bpm_values),
        "bpm_max": max(bpm_values),
        "bpm_mean": bpm_mean,
        "bpm_std": bpm_std,
        "bpm_range_ratio": (max(bpm_values) - min(bpm_values)) / bpm_mean if bpm_mean > 0 else 0.0,
        "speed_change_count": float(speed_change_count),
        "speed_change_rate": speed_change_count / duration_s if duration_s > 0 else 0.0,
        "max_multiplier_jump_log2": float(metrics.get("bpm", {}).get("max_multiplier_jump_log2", 0.0)),
        "twirl_count": float(twirl_count),
        "mid_twirl_count": float(len(chart.mid_twirl)),
    }
    for index, value in enumerate(bins):
        low = index * 30
        high = low + 30
        features[f"hist_{low}_{high}"] = value
    features.update(order_features(_turn_series(chart)))
    return {
        name: float(features.get(name, 0.0)) for name in FEATURE_NAMES + ORDER_FEATURES
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    return [float(features.get(name, 0.0)) for name in FEATURE_NAMES]


def scan_charts(root: str | Path) -> Iterable[Path]:
    base = Path(root)
    if base.is_file() and base.suffix.lower() == ".adofai":
        yield base
        return
    for path in sorted(base.rglob("*.adofai")):
        if path.is_file():
            yield path


def chart_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_features_many(charts: list[Chart], chunk: int = 8) -> list[dict[str, float]]:
    """Features for many charts, counting intersections in one GPU batch.

    Per-chart calls cannot use the GPU: a 400-point chart is far too small to
    pay for a kernel launch. Feeding a whole batch amortises that, which is the
    only reason batching exists here.
    """
    if not charts:
        return []
    coarse = [_sample_points(track_points(chart.angle_data), 400) for chart in charts]
    fine = [_sample_points(track_points(chart.angle_data), 256) for chart in charts]
    counts = count_intersections_batch(coarse, chunk=chunk)
    syms = symmetry_many(fine, chunk=max(1, chunk // 2))
    return [
        extract_features(chart, intersection_count=count, symmetry=sym)
        for chart, count, sym in zip(charts, counts, syms)
    ]


def build_manifest(root: str | Path, output: str | Path) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    batch_paths: list[Path] = []
    batch_charts: list[Chart] = []

    def flush() -> None:
        if not batch_charts:
            return
        try:
            features_list = extract_features_many(batch_charts)
        except Exception:
            # A batched failure must not lose the whole chunk: fall back per chart
            # so one pathological file reports itself instead of poisoning 63 good
            # charts.
            features_list = []
            for chart in batch_charts:
                try:
                    features_list.append(extract_features(chart))
                except Exception as exc:
                    errors.append({"path": "", "error": f"{type(exc).__name__}: {exc}"})
                    features_list.append({})
        for path, chart, features in zip(batch_paths, batch_charts, features_list):
            if not features:
                continue
            entries.append(
                {
                    "path": str(path.resolve()),
                    "sha256": chart_hash(path),
                    "features": features,
                    "tile_count": chart.tile_count,
                    "bpm": chart.bpm,
                }
            )
            if len(entries) % 100 == 0:
                print(f"ingested {len(entries)} charts...")
        batch_paths.clear()
        batch_charts.clear()

    for path in scan_charts(root):
        try:
            chart = load_chart(path)
        except Exception as exc:  # keep the batch going; report bad files
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        batch_paths.append(Path(path))
        batch_charts.append(chart)
        if len(batch_charts) >= 64:
            flush()
    flush()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    summary = {
        "root": str(Path(root).resolve()),
        "manifest": str(out.resolve()),
        "charts": len(entries),
        "errors": errors,
        "feature_names": list(FEATURE_NAMES),
    }
    return summary


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries
