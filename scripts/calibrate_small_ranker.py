"""Fine-tune the experimental layout rankers on exported same-chart choices."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from adofai_layout.dataset import SHAPE_FEATURES
from train_small_ranker import FEATURE_NAMES, VERSION, ranker, score_checkpoint, write_json


def read_choices(run_dir: Path, files: list[Path]) -> tuple[np.ndarray, list[str], Counter]:
    split = json.loads((run_dir / "split.json").read_text(encoding="utf-8"))
    chart_groups = {chart["sha256"]: chart["group"] for chart in split["charts"]}
    batches = {}
    for path in sorted(run_dir.glob("ab-*/pairs.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["feature_version"] != VERSION or data["batch"] in batches:
            raise ValueError(f"Unexpected feature version or duplicate batch: {path}")
        batches[data["batch"]] = {row["id"]: row for row in data["pairs"]}

    # An export can be partial. Repeated exports are accepted if they agree;
    # conflicting exports must be resolved rather than silently picking a voter.
    selections = {}
    for path in files:
        exported = json.loads(path.read_text(encoding="utf-8-sig"))
        batch = exported.get("batch")
        if batch not in batches:
            raise ValueError(f"Unknown batch in {path}")
        for item in exported["choices"]:
            pair_id = item["pair"]
            pair = batches[batch].get(pair_id)
            winner = item["winner"]
            if (pair is None or item["left"] != pair["left"] or item["right"] != pair["right"]
                    or winner not in {"A", "B", "tie", "skip"}):
                raise ValueError(f"Invalid choice in {path}: pair {pair_id}")
            if (chart_groups.get(pair["sha256"]) != pair["group"]
                    or split["groups"].get(pair["group"]) != "validation"):
                raise ValueError(f"Pair {pair_id} is outside the calibration sources")
            key = (batch, pair_id)
            if key in selections and selections[key] != winner:
                raise ValueError(f"Conflicting answers for {batch} pair {pair_id}; use the intended export")
            selections[key] = winner

    vectors, groups = [], []
    counts = Counter(selections.values())
    for (batch, pair_id), winner in sorted(selections.items()):
        if winner not in {"A", "B"}:
            continue
        pair = batches[batch][pair_id]
        first, second = ("left", "right") if winner == "A" else ("right", "left")
        vectors.append([pair["vectors"][pair[side]]["features"] for side in (first, second)])
        groups.append(pair["group"])
    values = np.asarray(vectors, dtype=np.float32)
    if values.shape != (len(groups), 2, len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise ValueError("No usable decisive choices or invalid feature vectors")
    return values, groups, counts


def calibrate(checkpoint: Path, training: np.ndarray, device: torch.device, steps: int) -> dict:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["feature_version"] != VERSION or saved["feature_names"] != list(FEATURE_NAMES):
        raise ValueError(f"Checkpoint feature version mismatch: {checkpoint}")
    model = ranker(saved["model"]).to(device)
    model.load_state_dict(saved["state_dict"])
    mean, std = saved["mean"].to(device), saved["std"].to(device)
    values = (torch.as_tensor(training, device=device) - mean) / std
    # A small learning rate and an anchor to the pretrained weights keep a
    # handful of human choices from erasing the weak supervision outright.
    original = [param.detach().clone() for param in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    for _ in range(steps):
        raw = model(values).squeeze(-1)
        anchor = sum((param - start).square().sum() for param, start in zip(model.parameters(), original))
        loss = F.softplus(raw[:, 1] - raw[:, 0]).mean() + 0.01 * anchor
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    saved["state_dict"] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    saved["calibration"] = {"pairs": len(training), "steps": steps, "device": str(device)}
    return saved


def agreement(scores: np.ndarray) -> float:
    margins = scores[:, 0] - scores[:, 1]
    return float(np.mean(np.where(np.abs(margins) <= 1e-7, 0.5, margins > 0)))


def run(args):
    if args.steps < 1:
        raise ValueError("Steps must be positive")
    values, groups, counts = read_choices(args.run, args.choices)
    unique = sorted(set(groups))
    if len(unique) < 5:
        raise ValueError("Need decisive choices from at least five source groups")
    random.Random(args.seed).shuffle(unique)
    holdout = set(unique[:max(1, round(len(unique) * 0.2))])
    validation = np.array([group in holdout for group in groups])
    device = torch.device(args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access it")
    incumbent = json.loads(args.incumbent.read_text(encoding="utf-8"))
    if incumbent["feature_names"] != list(SHAPE_FEATURES):
        raise ValueError("Unexpected feature ordering in incumbent")
    global_features = values[validation, :, :len(SHAPE_FEATURES)]
    incumbent_scores = ((global_features - incumbent["mean"]) / incumbent["std"]) @ incumbent["weights"]
    args.out.mkdir(parents=True, exist_ok=False)
    result = {"incumbent": {"agreement": agreement(incumbent_scores)}}
    for kind in ("linear", "mlp"):
        previous = args.run / f"{kind}.pt"
        current = args.out / f"{kind}.pt"
        torch.save(calibrate(previous, values[~validation], device, args.steps), current)
        result[kind] = {
            "pretrained_agreement": agreement(score_checkpoint(previous, values[validation])),
            "calibrated_agreement": agreement(score_checkpoint(current, values[validation])),
        }
    report = {
        "choice_files": [str(path.resolve()) for path in args.choices], "choice_counts": dict(counts),
        "seed": args.seed, "device": str(device), "train_pairs": int((~validation).sum()),
        "validation_pairs": int(validation.sum()), "validation_groups": sorted(holdout), "results": result,
        "evaluation_note": "Development holdout only. No default model changes.",
    }
    write_json(args.out / "report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--choices", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, default=Path("models/taste_ensemble.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=100)
    run(parser.parse_args())
