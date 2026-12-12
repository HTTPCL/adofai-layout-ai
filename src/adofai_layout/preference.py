"""Learn a personal preference layer from blind A/B choices.

The A/B page exports ``{"choices": [{"pair": 0, "winner": "A", "left": "<key>",
"right": "<key>"}, ...]}``. Each choice says one chart is preferred over another
without saying why, which is exactly a pairwise (Bradley-Terry) label.

The community prior model from ``train.py`` is used as the starting point, so a
few dozen choices only need to nudge the weights toward this user's taste
instead of relearning everything from scratch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import FEATURE_NAMES, extract_features, feature_vector
from .parser import load_chart


def _sigmoid(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


def _chart_key(entry: dict[str, Any]) -> str:
    return str(entry.get("sha256") or entry.get("path"))


def load_pairs(
    choices_path: str | Path,
    manifest_path: str | Path,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[str]]:
    """Return (winner_vector, loser_vector) pairs using normalized features."""
    manifest = {}
    with open(manifest_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entry = json.loads(line)
                manifest[_chart_key(entry)] = entry

    payload = json.loads(Path(choices_path).read_text(encoding="utf-8"))
    raw_choices = payload.get("choices", payload) if isinstance(payload, dict) else payload

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    skipped: list[str] = []
    for choice in raw_choices:
        winner = str(choice.get("winner", "")).upper()
        if winner not in {"A", "B"}:
            continue
        left = manifest.get(str(choice.get("left")))
        right = manifest.get(str(choice.get("right")))
        if left is None or right is None:
            skipped.append(str(choice.get("pair")))
            continue
        win, lose = (left, right) if winner == "A" else (right, left)
        pairs.append(
            (
                np.array(feature_vector(win["features"]), dtype=np.float64),
                np.array(feature_vector(lose["features"]), dtype=np.float64),
            )
        )
    if not pairs:
        raise ValueError("no usable A/B choices (both charts must be in the manifest)")
    return pairs, skipped


def train_personal(
    choices_path: str | Path,
    manifest_path: str | Path,
    base_model_path: str | Path,
    output_path: str | Path,
    *,
    epochs: int = 2000,
    learning_rate: float = 0.05,
    l2: float = 5e-3,
    seed: int = 7,
) -> dict[str, Any]:
    base = json.loads(Path(base_model_path).read_text(encoding="utf-8"))
    names = list(base["feature_names"])
    mean = np.array(base["mean"], dtype=np.float64)
    std = np.array(base["std"], dtype=np.float64)
    weights = np.array(base["weights"], dtype=np.float64)

    pairs, skipped = load_pairs(choices_path, manifest_path)
    normalized = [((w - mean) / std, (l - mean) / std) for w, l in pairs]

    # Bradley-Terry: maximize log sigmoid(w · (winner - loser)).
    losses: list[float] = []
    for _ in range(epochs):
        grad = np.zeros_like(weights)
        total = 0.0
        for win, lose in normalized:
            diff = win - lose
            margin = float(diff @ weights)
            p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, margin))))
            total += -math.log(max(p, 1e-9))
            grad -= (1.0 - p) * diff
        grad = grad / len(normalized) + l2 * weights
        weights -= learning_rate * grad
        losses.append(total / len(normalized))

    correct = 0
    margins: list[float] = []
    for win, lose in normalized:
        margin = float((win - lose) @ weights)
        margins.append(margin)
        if margin > 0:
            correct += 1

    # Leave-one-out is the honest number at this sample size.
    loo_correct = 0
    for holdout in range(len(normalized)):
        trial = weights.copy()
        for _ in range(max(200, epochs // 4)):
            grad = np.zeros_like(trial)
            for index, (win, lose) in enumerate(normalized):
                if index == holdout:
                    continue
                diff = win - lose
                p = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, float(diff @ trial)))))
                grad -= (1.0 - p) * diff
            trial -= learning_rate * (grad / max(1, len(normalized) - 1) + l2 * trial)
        win, lose = normalized[holdout]
        if float((win - lose) @ trial) > 0:
            loo_correct += 1

    model = {
        "feature_names": names,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": weights.tolist(),
        "bias": float(base.get("bias", 0.0)),
        "threshold": 0.5,
        "base_model": str(Path(base_model_path).resolve()),
        "training": {
            "pairs": len(pairs),
            "skipped_choices": len(skipped),
            "train_accuracy": round(correct / len(normalized), 4),
            "loo_accuracy": round(loo_correct / len(normalized), 4),
            "mean_margin": round(float(np.mean(margins)), 4),
            "final_loss": round(losses[-1], 6),
            "epochs": epochs,
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    return model["training"] | {"model": str(out.resolve())}


def weight_shift(base_model_path: str | Path, personal_model_path: str | Path, top: int = 8) -> list[dict[str, Any]]:
    """Report which features the user's choices pushed up or down."""
    base = json.loads(Path(base_model_path).read_text(encoding="utf-8"))
    personal = json.loads(Path(personal_model_path).read_text(encoding="utf-8"))
    names = list(personal["feature_names"])
    base_w = np.array(base["weights"], dtype=np.float64)
    new_w = np.array(personal["weights"], dtype=np.float64)
    delta = new_w - base_w
    order = np.argsort(-np.abs(delta))[:top]
    return [
        {"feature": names[i], "base": round(float(base_w[i]), 4), "personal": round(float(new_w[i]), 4), "delta": round(float(delta[i]), 4)}
        for i in order
    ]
