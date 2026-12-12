"""Fold several seed runs of the taste model into one predictor.

Training the same logistic regression with three different seeds gives three
different weight vectors and, on the hardest negatives, three quite different
AUCs (0.93, 0.93, 0.93 on one dataset; 0.947, 0.565, 0.564 on another). The
spread is not a property of the data - it is the optimizer landing in different
corners of an under-determined problem, because the shape features are highly
collinear on a 700-chart corpus.

Averaging the seeds fixes the symptom without touching the label set: the mean
of K logits has lower variance than any single one, and it costs nothing at
inference time because the mean of linear models is itself a linear model.

    logit_k(x) = x . (w_k / s_k) - (m_k / s_k) . w_k + b_k
    (1/K) sum_k logit_k(x) = x . mean_k(w_k / s_k) + mean_k(b_k - (m_k/s_k).w_k)

So the ensemble collapses exactly into the existing model format - `mean` becomes
zero, `std` becomes one, and `weights`/`bias` absorb the per-member scaling. No
new inference path, no runtime cost, and `score_features` keeps working as is.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .train import load_dataset, split_groups, _auc


def fingerprint(model: dict[str, Any]) -> tuple:
    """The model's linear form, so two files describing one predictor compare equal.

    Two of the runs on disk are byte-for-byte the same fit saved twice under
    different names. Averaging both would silently give that predictor double
    weight, which is not what "average the seeds" means.
    """
    std = np.array(model["std"], dtype=np.float64)
    weights = np.array(model["weights"], dtype=np.float64)
    mean = np.array(model["mean"], dtype=np.float64)
    effective = np.round(weights / std, 9)
    offset = round(float(model["bias"]) - float(mean @ (weights / std)), 9)
    return tuple(effective.tolist()) + (offset,)


def seed_from_name(path: str | Path) -> int | None:
    """Older runs predate the `seed` field, but the file name carries it."""
    match = re.search(r"_s(\d{2})", Path(path).name)
    return int(match.group(1)) if match else None


def load_members(
    paths: Iterable[str | Path], *, dedupe: bool = True
) -> list[dict[str, Any]]:
    members: list[dict[str, Any]] = []
    seen: dict[tuple, str] = {}
    for path in paths:
        member = json.loads(Path(path).read_text(encoding="utf-8"))
        if members and list(member["feature_names"]) != list(members[0]["feature_names"]):
            raise ValueError(f"{path} uses a different feature set")
        key = fingerprint(member)
        if dedupe and key in seen:
            continue
        training = member.setdefault("training", {})
        if not training.get("seed"):
            training["seed"] = seed_from_name(path)
        member.setdefault("source_path", str(Path(path).as_posix()))
        seen[key] = str(path)
        members.append(member)
    if not members:
        raise ValueError("an ensemble needs at least one member")
    return members


def logits(matrix: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    mean = np.array(model["mean"], dtype=np.float64)
    std = np.array(model["std"], dtype=np.float64)
    weights = np.array(model["weights"], dtype=np.float64)
    return ((matrix - mean) / std) @ weights + float(model["bias"])


def collapse(members: Sequence[dict[str, Any]], *, threshold: float | None = None) -> dict[str, Any]:
    """Return one model whose logit equals the mean logit of the members."""
    names = list(members[0]["feature_names"])
    stacked = []
    offsets = []
    for member in members:
        std = np.array(member["std"], dtype=np.float64)
        weights = np.array(member["weights"], dtype=np.float64)
        mean = np.array(member["mean"], dtype=np.float64)
        stacked.append(weights / std)
        offsets.append(float(member["bias"]) - float(mean @ (weights / std)))
    weights = np.mean(stacked, axis=0)
    bias = float(np.mean(offsets))
    return {
        "feature_names": names,
        # The per-member normalisation has been folded into the weights above, so
        # a collapsed model is already centred and scaled.
        "mean": [0.0] * len(names),
        "std": [1.0] * len(names),
        "weights": weights.tolist(),
        "bias": bias,
        "threshold": float(threshold if threshold is not None else np.mean([m.get("threshold", 0.5) for m in members])),
        "ensemble": {
            "method": "mean logit",
            "size": len(members),
            "members": [
                {
                    "path": m.get("source_path", ""),
                    "positives": m.get("training", {}).get("positives"),
                    "seed": m.get("training", {}).get("seed"),
                    "test_auc": m.get("training", {}).get("test_auc"),
                    "hardest_variant": m.get("training", {}).get("hardest_variant"),
                    "hardest_auc": _hardest_auc(m),
                }
                for m in members
            ],
        },
    }


def _hardest_auc(member: dict[str, Any]) -> float | None:
    training = member.get("training") or {}
    hardest = training.get("hardest_variant")
    if not hardest:
        return None
    return (training.get("per_variant") or {}).get(hardest, {}).get("auc")


def evaluate(
    model: dict[str, Any],
    dataset_path: str | Path,
    *,
    seed: int = 7,
    test_fraction: float = 0.2,
) -> dict[str, Any]:
    """Score a model on the same group split `train` uses.

    `test_auc` is the honest number; `per_variant` is computed over every row the
    way `train` reports it, so the two tables can be read side by side.
    """
    x, y, groups, variants = load_dataset(dataset_path, names=model["feature_names"])
    test_mask = split_groups(groups, seed=seed, test_fraction=test_fraction)
    values = logits(x, model)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))

    positive = probabilities[y == 1]
    per_variant: dict[str, Any] = {}
    for variant in sorted(set(variants) - {"curated_positive"}):
        mask = np.array([value == variant for value in variants])
        if not mask.any():
            continue
        negative = probabilities[mask]
        per_variant[variant] = {
            "rows": int(mask.sum()),
            "auc": round(float((positive[:, None] > negative[None, :]).sum()) / float(len(positive) * len(negative)), 4),
            "positive_mean": round(float(positive.mean()), 4),
            "negative_mean": round(float(negative.mean()), 4),
        }
    hardest = min(per_variant, key=lambda k: per_variant[k]["auc"]) if per_variant else None
    return {
        "test_auc": round(float(_auc(y[test_mask], probabilities[test_mask])), 4) if test_mask.any() else None,
        "rows": int(len(y)),
        "positives": int((y == 1).sum()),
        "per_variant": per_variant,
        "hardest_variant": hardest,
        "hardest_auc": per_variant[hardest]["auc"] if hardest else None,
        "score_mean": round(float(probabilities[y == 1].mean()), 4),
        "score_spread": round(float(probabilities[y == 1].std()), 4),
    }
