"""Compare linear taste models on an archive-disjoint holdout."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from adofai_layout.dataset import SHAPE_FEATURES
from adofai_layout.train import _auc, _sigmoid


HARD_VARIANTS = ("subtle_flip", "subtle_jitter")
CONFIGURATIONS = ((1.0, 0.0), (3.0, 0.0), (1.0, 0.5), (3.0, 0.5), (5.0, 0.8))


def read_dataset(path: Path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Training dataset is empty")
    positive_indices: dict[str, int] = {}
    archive_by_sha: dict[str, str] = {}
    for index, row in enumerate(rows):
        if row["label"] == 1:
            sha = row["sha256"]
            if not sha or sha in positive_indices:
                raise ValueError("Each positive must have a unique SHA-256")
            positive_indices[sha] = index
            stem = Path(row["path"]).stem
            archive_by_sha[sha] = stem.partition("__")[0]
    if any(row["sha256"] not in positive_indices for row in rows):
        raise ValueError("Every negative must reference an existing positive by SHA-256")
    archives = np.array([archive_by_sha[row["sha256"]].casefold() for row in rows])
    x = np.array([[row["features"][key] for key in SHAPE_FEATURES] for row in rows], dtype=float)
    y = np.array([row["label"] for row in rows])
    variants = np.array([row["variant"] for row in rows])
    reference = np.array([positive_indices[row["sha256"]] for row in rows])
    if not np.isfinite(x).all():
        raise ValueError("Training data contains non-finite shape features")
    return x, y, variants, reference, archives


def split_archives(archives: np.ndarray, seed: int):
    groups = sorted(set(archives))
    if len(groups) < 8:
        raise ValueError("At least eight source groups are required")
    count = round(len(groups) * 0.2)
    random.Random(seed).shuffle(groups)
    test = np.isin(archives, groups[:count])
    validation = np.isin(archives, groups[count : 2 * count])
    return ~(test | validation), validation, test


def fit(x, y, variants, reference, mask, hard_weight, pair_fraction):
    xt, yt = x[mask], y[mask]
    if len(np.unique(yt)) != 2:
        raise ValueError("Training split must contain both labels")
    mean = xt.mean(axis=0)
    std = xt.std(axis=0)
    std[std < 1e-9] = 1.0
    xt = (xt - mean) / std
    hard = np.isin(variants, HARD_VARIANTS)
    importance = np.where(hard[mask], hard_weight, 1.0)
    importance /= importance.sum()
    pair_mask = mask & hard
    differences = (x[reference[pair_mask]] - x[pair_mask]) / std
    if pair_fraction and not len(differences):
        raise ValueError("Training split has no subtle pairs")
    weights = np.zeros(x.shape[1])
    bias = 0.0
    for _ in range(3000):
        error = importance * (_sigmoid(xt @ weights + bias) - yt)
        # Blend absolute classification with ordering within the same chart.
        gradient = (1 - pair_fraction) * (xt.T @ error) + 1e-3 * weights
        if pair_fraction:
            pair_error = _sigmoid(-(differences @ weights))
            gradient -= pair_fraction * (differences.T @ pair_error) / len(differences)
        weights -= 0.08 * gradient
        bias -= 0.08 * (1 - pair_fraction) * error.sum()
    return {
        "feature_names": list(SHAPE_FEATURES), "mean": mean.tolist(), "std": std.tolist(),
        "weights": weights.tolist(), "bias": float(bias), "threshold": 0.5,
    }


def evaluate(model, x, y, variants, reference, mask):
    logits = ((x - model["mean"]) / model["std"]) @ model["weights"] + model["bias"]
    result = {"positives": int(y[mask].sum()), "auc": _auc(y[mask], logits[mask]), "variants": {}}
    for variant in HARD_VARIANTS:
        pairs = mask & (variants == variant)
        if not pairs.any() or not mask[reference[pairs]].all():
            raise ValueError(f"Invalid evaluation pairs for {variant}")
        margins = logits[reference[pairs]] - logits[pairs]
        result["variants"][variant] = {
            "pairs": int(pairs.sum()),
            "pair_accuracy": float(np.mean(np.where(abs(margins) < 1e-10, 0.5, margins > 0))),
        }
    result["hard_pair_accuracy"] = float(np.mean([
        result["variants"][variant]["pair_accuracy"] for variant in HARD_VARIANTS
    ]))
    return result


def optimize(dataset: Path, output: Path, seed: int):
    x, y, variants, reference, archives = read_dataset(dataset)
    train, validation, test = split_archives(archives, seed)
    scores = {}
    for config in CONFIGURATIONS:
        model = fit(x, y, variants, reference, train, *config)
        scores[config] = evaluate(model, x, y, variants, reference, validation)
    selected = max(CONFIGURATIONS, key=lambda c: (scores[c]["hard_pair_accuracy"], scores[c]["auc"]))
    baseline = fit(x, y, variants, reference, ~test, *CONFIGURATIONS[0])
    candidate = fit(x, y, variants, reference, ~test, *selected)
    before = evaluate(baseline, x, y, variants, reference, test)
    after = evaluate(candidate, x, y, variants, reference, test)
    variants_stable = all(
        after["variants"][variant]["pair_accuracy"] >= before["variants"][variant]["pair_accuracy"] - 0.02
        for variant in HARD_VARIANTS
    )
    improved = (
        after["hard_pair_accuracy"] - before["hard_pair_accuracy"] >= 0.01
        and after["auc"] >= before["auc"] - 0.025
        and variants_stable
    )
    report = {
        "dataset": str(dataset.resolve()), "rows": len(y), "positives": int(y.sum()),
        "archive_groups": len(set(archives)), "seed": seed,
        "train_groups": len(set(archives[train])), "validation_groups": len(set(archives[validation])),
        "test_groups": len(set(archives[test])),
        "selected": {"hard_weight": selected[0], "pair_fraction": selected[1]},
        "validation": [{"hard_weight": c[0], "pair_fraction": c[1], **scores[c]} for c in CONFIGURATIONS],
        "test_baseline": before, "test_candidate": after, "passes_promotion_gate": improved,
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, artifact in (("benchmark.json", report), ("baseline.json", baseline), ("candidate.json", candidate)):
        if filename != "benchmark.json":
            config = selected if filename == "candidate.json" else CONFIGURATIONS[0]
            artifact["training"] = {
                "feature_set": "shape", "rows": int((~test).sum()), "positives": int(y[~test].sum()),
                "holdout_positives": before["positives"], "hard_weight": config[0], "pair_fraction": config[1],
            }
        (output / filename).write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(optimize(args.dataset, args.out, args.seed), indent=2))
