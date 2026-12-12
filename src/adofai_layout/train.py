"""Train a small linear taste discriminator from curated positives + synthetic negatives."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import (
    SHAPE_ORDER_FEATURES,
    FEATURE_NAMES,
    GEOMETRY_FEATURES,
    SHAPE_FEATURES,
    extract_features,
    feature_vector,
)
from .parser import load_chart


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


def _auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[y_true == 1]
    negative = scores[y_true == 0]
    if len(positive) == 0 or len(negative) == 0:
        return 0.5
    wins = 0.0
    for value in positive:
        wins += float(np.sum(value > negative)) + 0.5 * float(np.sum(value == negative))
    return wins / (len(positive) * len(negative))


def load_dataset(
    path: str | Path, *, names: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise ValueError("training dataset is empty")
    selected = names or list(FEATURE_NAMES)
    x = np.array(
        [[float(row["features"].get(name, 0.0)) for name in selected] for row in rows],
        dtype=np.float64,
    )
    y = np.array([int(row["label"]) for row in rows], dtype=np.float64)
    groups = [str(row.get("sha256") or row.get("path") or index) for index, row in enumerate(rows)]
    variants = [str(row.get("variant", "")) for row in rows]
    return x, y, groups, variants


def split_groups(
    groups: Sequence[str], *, seed: int = 7, test_fraction: float = 0.2
) -> np.ndarray:
    """Hold out whole charts, not rows: the variants of one chart must stay together."""
    unique_groups = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(unique_groups)
    test_count = (
        max(1, int(round(len(unique_groups) * test_fraction))) if len(unique_groups) >= 3 else 0
    )
    test_groups = set(unique_groups[:test_count])
    return np.array([group in test_groups for group in groups])


def train(
    dataset_path: str | Path,
    output_path: str | Path,
    *,
    feature_set: str = "geometry",
    epochs: int = 3000,
    learning_rate: float = 0.08,
    l2: float = 1e-3,
    test_fraction: float = 0.2,
    seed: int = 7,
) -> dict[str, Any]:
    if feature_set == "all":
        names = list(FEATURE_NAMES)
    elif feature_set == "shape":
        names = list(SHAPE_FEATURES)
    elif feature_set == "order":
        names = list(SHAPE_ORDER_FEATURES)
    else:
        names = list(GEOMETRY_FEATURES)
    x, y, groups, variants = load_dataset(dataset_path, names=names)
    if len(np.unique(y)) < 2:
        raise ValueError("dataset must contain both positives and negatives")

    test_mask = split_groups(groups, seed=seed, test_fraction=test_fraction)
    train_mask = ~test_mask
    if train_mask.sum() < 4 or len(np.unique(y[train_mask])) < 2:
        train_mask = np.ones(len(y), dtype=bool)
        test_mask = np.zeros(len(y), dtype=bool)

    mean = x[train_mask].mean(axis=0)
    std = x[train_mask].std(axis=0)
    std[std < 1e-9] = 1.0
    xs = (x - mean) / std

    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    xt = xs[train_mask]
    yt = y[train_mask]
    for _ in range(epochs):
        logits = xt @ weights + bias
        probabilities = _sigmoid(logits)
        error = probabilities - yt
        grad_w = (xt.T @ error) / len(yt) + l2 * weights
        grad_b = float(error.mean())
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    scores = _sigmoid(xs @ weights + bias)
    train_auc = _auc(yt, scores[train_mask])
    test_auc = _auc(y[test_mask], scores[test_mask]) if test_mask.any() else None
    predicted = scores >= 0.5
    accuracy = float((predicted[train_mask] == yt).mean())

    # An overall AUC near 1.0 mostly says "destroyed layouts are detectable".
    # The useful number is how the model does on the subtlest destruction, which
    # is the regime where real layouts differ from good layouts.
    positive_scores = scores[y == 1]
    per_variant: dict[str, dict[str, Any]] = {}
    for variant in sorted(set(variants) - {"curated_positive"}):
        mask = np.array([value == variant for value in variants])
        if not mask.any():
            continue
        negative_scores = scores[mask]
        wins = (positive_scores[:, None] > negative_scores[None, :]).sum()
        ties = (positive_scores[:, None] == negative_scores[None, :]).sum()
        auc = float(wins + 0.5 * ties) / float(len(positive_scores) * len(negative_scores))
        per_variant[variant] = {
            "rows": int(mask.sum()),
            "auc": round(auc, 4),
            "positive_mean": round(float(positive_scores.mean()), 4),
            "negative_mean": round(float(negative_scores.mean()), 4),
        }

    hardest = min(per_variant.items(), key=lambda item: item[1]["auc"])[0] if per_variant else None

    model = {
        "feature_names": names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": weights.tolist(),
        "bias": bias,
        "threshold": 0.5,
        "training": {
            "feature_set": feature_set,
            "seed": seed,
            "rows": int(len(y)),
            "positives": int((y == 1).sum()),
            "negatives": int((y == 0).sum()),
            "groups": len(set(groups)),
            "train_auc": round(float(train_auc), 6),
            "test_auc": round(float(test_auc), 6) if test_auc is not None else None,
            "train_accuracy": round(accuracy, 6),
            "variants": sorted(set(variants)),
            "per_variant": per_variant,
            "hardest_variant": hardest,
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    return model["training"] | {"model": str(out.resolve())}


def score_logit(features: dict[str, float], model: dict[str, Any]) -> float:
    """The model's raw output, before the sigmoid.

    Comparisons belong in this space. A converged model pushes good layouts to
    0.99, where the probability scale has a derivative near zero: a flip that
    removes 40 self-intersections moves the probability by 0.001 and looks like
    noise, so the refinement pass refuses it. Logits keep the ordering and the
    margin at every level of confidence.
    """
    names = model["feature_names"]
    vector = np.array([float(features.get(name, 0.0)) for name in names], dtype=np.float64)
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)
    weights = np.array(model["weights"], dtype=np.float64)
    return float((((vector - mean) / std) @ weights) + float(model["bias"]))


def score_features(features: dict[str, float], model: dict[str, Any]) -> float:
    value = score_logit(features, model)
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, value))))


def score_chart(chart_path: str | Path, model_path: str | Path) -> dict[str, Any]:
    chart = load_chart(chart_path)
    features = extract_features(chart)
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    score = score_features(features, model)
    return {
        "chart": str(Path(chart_path).resolve()),
        "score": round(score, 6),
        "threshold": model.get("threshold", 0.5),
        "accepted": score >= float(model.get("threshold", 0.5)),
        "features": features,
    }
