"""Timing-preserving synthetic negatives.

The user supplies positives only. We create negatives by keeping the original
timestamps and destroying the layout: random turn signs, shuffled motifs,
perturbed angles. This turns curation into a contrastive learning problem.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

from .dataset import extract_features, extract_features_many
from .generate import build_chart
from .geometry import heading_deltas
from .model import Chart
from .parser import load_chart
from .timing import simulate_times


def _random_deltas(length: int, rng: random.Random) -> list[float]:
    choices = [-150.0, -135.0, -120.0, -90.0, -60.0, -45.0, -30.0, 30.0, 45.0, 60.0, 90.0, 120.0, 135.0, 150.0]
    return [rng.choice(choices) for _ in range(length)]


def _shuffle_blocks(deltas: list[float], rng: random.Random) -> list[float]:
    if len(deltas) < 4:
        return _random_deltas(len(deltas), rng)
    blocks: list[list[float]] = []
    index = 0
    while index < len(deltas):
        size = min(len(deltas) - index, rng.randint(3, 6))
        blocks.append(deltas[index : index + size])
        index += size
    rng.shuffle(blocks)
    return [value for block in blocks for value in block]


def _perturb(deltas: list[float], rng: random.Random) -> list[float]:
    out: list[float] = []
    for value in deltas:
        noise = rng.choice([-45.0, -30.0, -15.0, 15.0, 30.0, 45.0])
        shifted = value + noise
        if shifted > 180.0:
            shifted -= 360.0
        elif shifted < -180.0:
            shifted += 360.0
        out.append(shifted)
    return out


def _flip_subset(deltas: list[float], rng: random.Random, ratio: float = 0.08) -> list[float]:
    """Flip the sign of a few turns: shape drifts, timing is untouched.

    This is the hard case: a handful of wrong left/right choices is what a
    merely-average layout looks like next to a designed one.
    """
    out = list(deltas)
    count = max(1, int(round(len(out) * ratio)))
    for index in rng.sample(range(len(out)), min(count, len(out))):
        out[index] = -out[index]
    return out


def _jitter_subset(deltas: list[float], rng: random.Random, ratio: float = 0.1) -> list[float]:
    """Nudge only a tenth of the turns by one 15-degree step."""
    out = list(deltas)
    count = max(1, int(round(len(out) * ratio)))
    for index in rng.sample(range(len(out)), min(count, len(out))):
        shifted = out[index] + rng.choice([-15.0, 15.0])
        if shifted > 180.0:
            shifted -= 360.0
        elif shifted < -180.0:
            shifted += 360.0
        out[index] = shifted
    return out


# Ordered from destructive to subtle: asking for more negatives walks down
# this list, so `--negatives 2` stays easy and `--negatives 5` adds the hard cases.
NEGATIVE_VARIANTS: tuple[str, ...] = (
    "random",
    "block_shuffle",
    "perturb",
    "subtle_flip",
    "subtle_jitter",
)


def _in_bounds(features: dict[str, float], bounds: dict[str, tuple[float, float]]) -> bool:
    for name, (low, high) in bounds.items():
        if not low <= float(features.get(name, 0.0)) <= high:
            return False
    return True


def make_negative(
    chart: Chart, variant: str, seed: int = 0
) -> tuple[str, Chart] | None:
    """Build a single negative variant. Cheaper than rebuilding all of them."""
    timestamps = simulate_times(chart)[0]
    if len(timestamps) < 3:
        return None
    if any(t1 <= t0 for t0, t1 in zip(timestamps, timestamps[1:])):
        return None
    base = heading_deltas(chart.angle_data)
    rng = random.Random(seed)
    factories = {
        "random": lambda: _random_deltas(len(base), rng),
        "block_shuffle": lambda: _shuffle_blocks(base, rng),
        "perturb": lambda: _perturb(base, rng),
        "subtle_flip": lambda: _flip_subset(base, rng),
        "subtle_jitter": lambda: _jitter_subset(base, rng),
    }
    factory = factories.get(variant)
    if factory is None:
        raise ValueError(f"unknown negative variant: {variant}")
    deltas = factory()
    if len(deltas) != len(timestamps) - 1:
        return None
    negative, _ = build_chart(
        timestamps,
        chart.bpm,
        deltas=deltas,
        song=chart.settings.get("song", ""),
        author="synthetic-negative",
        seed=seed,
    )
    return variant, negative


def make_negatives(chart: Chart, count: int = 3, seed: int = 0) -> list[tuple[str, Chart]]:
    out: list[tuple[str, Chart]] = []
    for name in NEGATIVE_VARIANTS[: max(0, count)]:
        built = make_negative(chart, name, seed=seed)
        if built is not None:
            out.append(built)
    return out


# Features where synthetic negatives drift away from real charts just because of
# how they were built. If left unbalanced, the model learns "sprawling and open =
# real" instead of learning anything about layout quality.
MATCH_FEATURES = ("log_compactness", "closure_error")


def _quantiles(values: list[float], lows: float = 0.05, highs: float = 0.95) -> tuple[float, float]:
    ordered = sorted(values)
    if not ordered:
        return 0.0, 1.0
    low = ordered[int(lows * (len(ordered) - 1))]
    high = ordered[int(highs * (len(ordered) - 1))]
    if high <= low:
        high = low + 1e-6
    return low, high


def build_training_manifest(
    positives_manifest: str | Path,
    output: str | Path,
    negatives_per_chart: int = 3,
    max_charts: int | None = None,
    *,
    match_negatives: bool = False,
    retries: int = 3,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    positives = 0
    negatives = 0

    with open(positives_manifest, encoding="utf-8") as handle:
        entries = [json.loads(line) for line in handle if line.strip()]
    if max_charts is not None:
        entries = entries[:max_charts]

    bounds: dict[str, tuple[float, float]] = {}
    if match_negatives and entries:
        cache: dict[str, dict[str, float]] = {}
        for entry in entries:
            try:
                cache[entry["path"]] = entry.get("features") or extract_features(load_chart(entry["path"]))
            except Exception:
                continue
        for name in MATCH_FEATURES:
            values = [float(f.get(name, 0.0)) for f in cache.values()]
            if values:
                bounds[name] = _quantiles(values)

    matched = 0
    rejected = 0
    pending: list[tuple[str, str, Chart]] = []

    def flush_pending() -> None:
        nonlocal negatives
        if not pending:
            return
        try:
            feature_list = extract_features_many([item[2] for item in pending])
        except Exception:
            feature_list = []
            for item in pending:
                try:
                    feature_list.append(extract_features(item[2]))
                except Exception:
                    feature_list.append({})
        for (sha, variant, _chart), features in zip(pending, feature_list):
            if not features:
                continue
            rows.append(
                {
                    "path": "",
                    "sha256": sha,
                    "label": 0,
                    "variant": variant,
                    "features": features,
                }
            )
            negatives += 1
        pending.clear()

    for index, entry in enumerate(entries, start=1):
        path = entry["path"]
        if index % 25 == 0:
            print(
                f"  [negatives] {index}/{len(entries)} charts, kept={negatives} rejected={rejected}",
                flush=True,
            )
        try:
            chart = load_chart(path)
            features = entry.get("features") or extract_features(chart)
        except Exception as exc:
            errors.append({"path": path, "error": f"{type(exc).__name__}: {exc}"})
            continue
        rows.append(
            {
                "path": path,
                "sha256": entry.get("sha256", ""),
                "label": 1,
                "variant": "curated_positive",
                "features": features,
            }
        )
        positives += 1
        try:
            for variant in NEGATIVE_VARIANTS[: max(0, negatives_per_chart)]:
                built = make_negative(chart, variant, seed=positives)
                if built is None:
                    continue
                if bounds:
                    features = extract_features(built[1])
                else:
                    # No bounds to check, so the feature pass can wait for a
                    # batch: 64 charts at a time is where the GPU actually pays
                    # off. Emitted later, in the same order.
                    pending.append((entry.get("sha256", ""), variant, built[1]))
                    if len(pending) >= 64:
                        flush_pending()
                    continue
                if bounds:
                    attempt = 1
                    while attempt <= retries and not _in_bounds(features, bounds):
                        retry = make_negative(chart, variant, seed=positives * 100 + attempt)
                        if retry is None:
                            break
                        features = extract_features(retry[1])
                        attempt += 1
                    if not _in_bounds(features, bounds):
                        rejected += 1
                        continue
                    matched += 1
                rows.append(
                    {
                        "path": "",
                        "sha256": entry.get("sha256", ""),
                        "label": 0,
                        "variant": variant,
                        "features": features,
                    }
                )
                negatives += 1
        except Exception as exc:
            errors.append({"path": path, "error": f"negative: {type(exc).__name__}: {exc}"})

    flush_pending()

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "output": str(out.resolve()),
        "positives": positives,
        "negatives": negatives,
        "matched_negatives": matched,
        "rejected_negatives": rejected,
        "match_bounds": {k: [round(v[0], 4), round(v[1], 4)] for k, v in bounds.items()},
        "total": len(rows),
        "errors": errors,
    }
