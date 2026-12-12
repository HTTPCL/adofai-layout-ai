"""Pretrain the experimental layout ranker and build its human calibration set."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adofai_layout.ab_pairs import _render_page
from adofai_layout.dataset import SHAPE_FEATURES, chart_hash, extract_features_many, load_manifest, scan_charts
from adofai_layout.geometry import heading_deltas, track_points
from adofai_layout.geometry_fast import backend_report, count_intersections
from adofai_layout.negatives import NEGATIVE_VARIANTS, make_negative
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.reshape import flip_ranges, phrase_ranges
from adofai_layout.timing import simulate_times


VERSION = "shape17-local16-v1"
WEAK_TRAIN_VARIANTS = {"random", "perturb"}
LOCAL_NAMES = ("crossing_density", "straight_ratio", "sharp_ratio", "turn_consistency")
FEATURE_NAMES = (*SHAPE_FEATURES, *(f"segment_{i}_{name}" for i in range(4) for name in LOCAL_NAMES))


def max_drift(before: list[float], after: list[float]) -> float:
    if len(before) != len(after) or not all(math.isfinite(t) for t in (*before, *after)):
        return math.inf
    return max((abs(a - b) for a, b in zip(before, after)), default=0.0)


def local_features(angles: list[float], span: tuple[int, int]) -> list[float]:
    first, last = span
    context = angles[max(0, first - 16) : min(len(angles), last + 17)]
    deltas = np.array(heading_deltas(context))
    points = track_points(context)
    boundaries = np.linspace(0, len(deltas), 5, dtype=int)
    result = []
    for start, end in zip(boundaries, boundaries[1:]):
        turns = deltas[start:end]
        if not len(turns):
            result.extend([0.0] * 4)
            continue
        signed = turns[(np.abs(turns) > 1e-7) & (np.abs(turns) < 180 - 1e-7)]
        consistency = np.mean(np.sign(signed[1:]) == np.sign(signed[:-1])) if len(signed) >= 2 else 0.0
        result.extend((
            count_intersections(points[start : end + 1]) / len(turns),
            np.mean(np.abs(turns) < 5.0),
            np.mean(np.abs(turns) >= 135.0 - 1e-7),
            consistency,
        ))
    return [float(value) for value in result]


def _source_key(path: Path) -> str:
    prefix = path.stem.partition("__")[0]
    # Imported names contain the artist and song before the chart author.
    return re.sub(r"^\[[^]]+\]\s*", "", prefix).casefold().split(" by ", 1)[0].strip()


def split_entries(entries: list[dict], seed: int) -> dict[str, str]:
    # Merge both source aliases and exact normalized layouts, transitively.
    parents = {row["sha256"]: row["sha256"] for row in entries}

    def root(key):
        while key != parents[key]:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    aliases = {}
    for row in entries:
        path = Path(row["path"])
        chart = load_chart(path)
        turns = np.round(heading_deltas(chart.angle_data), 4)
        turns[turns == 0] = 0.0
        mirror = -turns
        mirror[mirror == 0] = 0.0
        layout = hashlib.sha256(min(turns.tobytes(), mirror.tobytes())).hexdigest()
        for alias in (("source", _source_key(path)), ("layout", layout)):
            key = row["sha256"]
            if alias in aliases:
                left, right = sorted((root(key), root(aliases[alias])))
                parents[right] = left
            else:
                aliases[alias] = key

    groups = sorted({root(key) for key in parents})
    if len(groups) < 5:
        raise ValueError("At least five source groups are required")
    random.Random(seed).shuffle(groups)
    hold = max(1, round(len(groups) * 0.2))
    partitions = {group: ("test" if i < hold else "validation" if i < 2 * hold else "train")
                  for i, group in enumerate(groups)}
    for row in entries:
        row["group"] = root(row["sha256"])
    return partitions


def checked_entries(manifest: Path, corpus: Path) -> list[dict]:
    entries = load_manifest(manifest)
    observed = {path.resolve() for path in scan_charts(corpus)}
    declared = {Path(row["path"]).resolve() for row in entries}
    if observed != declared or len(declared) != len(entries):
        raise ValueError("Manifest does not match the corpus; run ingest first")
    hashes = set()
    for row in entries:
        digest = chart_hash(row["path"])
        if row["sha256"] != digest or digest in hashes:
            raise ValueError(f"Stale manifest or duplicate bytes: {row['path']}")
        hashes.add(digest)
    return sorted(entries, key=lambda row: row["sha256"])


def draft_pairs(entries: list[dict], splits: dict[str, str], seed: int):
    counters = Counter()
    pairs, pending = [], []

    def flush():
        if not pending:
            return
        features = extract_features_many([pair[1] for pair in pending], chunk=4)
        for (record, candidate), global_fields in zip(pending, features, strict=True):
            record["right"] = [global_fields[name] for name in SHAPE_FEATURES] + local_features(
                candidate.angle_data, record["span"]
            )
            if np.isfinite([record["left"], record["right"]]).all():
                pairs.append(record)
            else:
                counters["nonfinite_features"] += 1
        pending.clear()

    for index, row in enumerate(entries, 1):
        chart = load_chart(row["path"])
        times = simulate_times(chart)[0]
        if len(times) < 3:
            counters["too_short"] += 1
            continue
        if any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            counters["nonincreasing_or_nonfinite_time"] += 1
            continue
        chart_seed = int(row["sha256"][:12], 16) ^ seed
        rng = random.Random(chart_seed)
        global_fields = [row["features"][name] for name in SHAPE_FEATURES]
        split = splits[row["group"]]
        for variant in NEGATIVE_VARIANTS:
            try:
                built = make_negative(chart, variant, seed=rng.randrange(2**32))
            except (ArithmeticError, ValueError):
                counters[f"build_failed_{variant}"] += 1
                continue
            if built is None:
                counters[f"unsupported_{variant}"] += 1
                continue
            candidate = built[1]
            drift = max_drift(times, simulate_times(candidate)[0])
            if drift > 1.0:
                counters[f"timing_rejected_{variant}"] += 1
                continue
            ranges = phrase_ranges(chart.tile_count, rng.choice((16, 32)))
            span = rng.choice(ranges)
            origin = local_features(chart.angle_data, span)
            pending.append(({
                "sha256": row["sha256"], "group": row["group"], "split": split,
                "span": span, "variant": variant, "drift_ms": drift, "left": global_fields + origin,
            }, candidate))
            if len(pending) >= 24:
                flush()
        if index % 100 == 0:
            print(f"Features: {index}/{len(entries)} charts", flush=True)

    flush()
    return pairs, counters


def ranker(kind: str) -> nn.Module:
    if kind == "linear":
        return nn.Linear(33, 1)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(33, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    raise ValueError(f"Unsupported model type: {kind}")


def fit(kind: str, values, train_mask, valid_mask, epochs: int, seed: int):
    torch.manual_seed(seed)
    device = values.device
    model = ranker(kind).to(device)
    training = values[train_mask]
    mean = training.flatten(0, 1).mean(dim=0)
    std = training.flatten(0, 1).std(dim=0, unbiased=False).clamp_min(1e-6)
    training = (training - mean) / std
    validation = (values[valid_mask] - mean) / std
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    best_loss, best = math.inf, None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(training), device=device).split(512):
            scores = model(training[indices]).squeeze(-1)
            loss = F.softplus(scores[:, 1] - scores[:, 0]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = model(validation).squeeze(-1)
            val_loss = F.softplus(scores[:, 1] - scores[:, 0]).mean().item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if best is None:
        raise ValueError("No finite validation loss")
    model.load_state_dict(best)
    checkpoint = {
        "model": kind, "feature_version": VERSION, "feature_names": list(FEATURE_NAMES),
        "mean": mean.cpu(), "std": std.cpu(), "state_dict": best, "seed": seed,
        "epoch": best_epoch, "validation_loss": best_loss,
    }
    with torch.no_grad():
        raw = model((values - mean) / std).squeeze(-1).cpu().numpy()
    return checkpoint, raw


def score_checkpoint(path: Path, values: np.ndarray) -> np.ndarray:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["feature_version"] != VERSION or saved["feature_names"] != list(FEATURE_NAMES):
        raise ValueError("Checkpoint feature mapping does not match")
    model = ranker(saved["model"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        return model((torch.as_tensor(values, dtype=torch.float32) - saved["mean"]) / saved["std"]).squeeze(-1).numpy()


def report_scores(scores: np.ndarray, pairs: list[dict], split: str) -> dict:
    margins = scores[:, 0] - scores[:, 1]
    result = {}
    for variant in NEGATIVE_VARIANTS:
        part = margins[[p["split"] == split and p["variant"] == variant for p in pairs]]
        if len(part):
            result[variant] = {"pairs": len(part), "original_ranked_higher": float(np.mean(
                np.where(np.abs(part) <= 1e-7, 0.5, part > 0)
            ))}
    return result


def _paired_preview(left, right, span, whole: bool) -> tuple[str, str]:
    if whole:
        a, b = track_points(left.angle_data), track_points(right.angle_data)
    else:
        start, end = span
        start, end = max(0, start - 16), end + 17
        a, b = track_points(left.angle_data[start:end]), track_points(right.angle_data[start:end])
    x, y = zip(*(a + b))
    low_x, low_y = min(x), min(y)
    scale = min(560 / max(max(x) - low_x, 1), 295 / max(max(y) - low_y, 1))

    def polyline(points, width):
        return '<polyline fill="none" stroke="#2563eb" stroke-linejoin="round" ' + (
            f'stroke-width="{width}" points="' + ' '.join(
                f'{20 + (px - low_x) * scale:.2f},{20 + (py - low_y) * scale:.2f}' for px, py in points
            ) + '"/>'
        )

    width = 1.2 if whole else 2.5
    return polyline(a, width), polyline(b, width)


def pilot(entries: list[dict], splits: dict[str, str], out: Path, seed: int, count: int) -> int:
    rng = random.Random(seed ^ 314159)
    pool = [row for row in entries if splits[row["group"]] == "validation"]
    rng.shuffle(pool)
    previews = out / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    page_pairs, records = [], []
    seen = set()
    max_delay = 0.0
    for row in pool:
        if len(records) >= count:
            break
        if row["group"] in seen:
            continue
        original = load_chart(row["path"])
        if original.mid_twirl:
            continue
        times = simulate_times(original)[0]
        ranges = phrase_ranges(original.tile_count, rng.choice((16, 32)))
        rng.shuffle(ranges)
        original_turns = np.asarray(heading_deltas(original.angle_data))
        for span in ranges[:8]:
            try:
                trial = flip_ranges(original, [span])
            except ValueError:
                continue
            difference = np.asarray(heading_deltas(trial.angle_data)) - original_turns
            if not np.any(np.abs((difference + 180) % 360 - 180) > 1e-7):
                continue
            drift = max_drift(times, simulate_times(trial)[0])
            if drift > 1e-6:
                continue
            pair_id = len(records)
            chart_path = previews / f"{pair_id:02d}-candidate.adofai"
            export_chart(trial, chart_path)
            trial = load_chart(chart_path)
            drift = max_drift(times, simulate_times(trial)[0])
            if drift > 1e-6:
                chart_path.unlink()
                continue
            local = _paired_preview(original, trial, span, whole=False)
            full = _paired_preview(original, trial, span, whole=True)
            sides = []
            chart_features = extract_features_many([original, trial], chunk=2)
            vectors = {}
            flip_order = rng.randrange(2)
            for side in range(2):
                chart_index = side ^ flip_order
                name = f"{pair_id:02d}-{side}.svg"
                chart = (original, trial)[chart_index]
                side_key = hashlib.sha256(f"{row['sha256']}:{span}:{chart_index}".encode()).hexdigest()
                vectors[side_key] = {
                    "features": [chart_features[chart_index][field] for field in SHAPE_FEATURES]
                    + local_features(chart.angle_data, span),
                    "role": ("original", "flip")[chart_index],
                }
                (previews / name).write_text(
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 720">'
                    '<rect width="600" height="720" fill="#fafbff"/>'
                    '<text x="20" y="20" fill="#374151">Local</text>'
                    f'<g transform="translate(0,20)">{local[chart_index]}</g>'
                    '<text x="20" y="370" fill="#374151">Full chart</text>'
                    f'<g transform="translate(0,375)">{full[chart_index]}</g></svg>', encoding="utf-8",
                )
                sides.append({"key": side_key, "preview": f"previews/{name}"})
            page_pairs.append({"id": pair_id, "left": sides[0], "right": sides[1]})
            records.append({
                "id": pair_id, "group": row["group"], "source": row["path"], "sha256": row["sha256"],
                "span": span, "drift_ms": drift, "left": sides[0]["key"], "right": sides[1]["key"],
                "candidate": chart_path.relative_to(out).as_posix(), "vectors": vectors,
            })
            seen.add(row["group"])
            max_delay = max(max_delay, drift)
            break
    batch = hashlib.sha256(json.dumps(page_pairs, sort_keys=True).encode()).hexdigest()[:16]
    page = _render_page(page_pairs, batch=f"ranker-{batch}", same_chart=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    write_json(out / "pairs.json", {"batch": f"ranker-{batch}", "feature_version": VERSION,
                                   "max_export_drift_ms": max_delay, "pairs": records})
    return len(records)


def write_json(path: Path, contents):
    path.write_text(json.dumps(contents, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(args):
    if args.epochs < 1 or args.pilot < 1:
        raise ValueError("Epochs and pilot count must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access it")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    entries = checked_entries(args.manifest, args.corpus)
    splits = split_entries(entries, args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    manifest_hash = chart_hash(args.manifest)
    write_json(args.out / "split.json", {
        "manifest_sha256": manifest_hash, "seed": args.seed, "groups": splits,
        "charts": [{"sha256": row["sha256"], "path": row["path"], "group": row["group"]} for row in entries],
    })
    print(f"Training device: {device}; {len(entries)} charts; {len(splits)} groups", flush=True)
    pairs, skipped = draft_pairs(entries, splits, args.seed)
    with (args.out / "weak-pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, allow_nan=False) + "\n")
    values = np.asarray([[pair["left"], pair["right"]] for pair in pairs], dtype=np.float32)
    train = [pair["split"] == "train" and pair["variant"] in WEAK_TRAIN_VARIANTS for pair in pairs]
    valid = [pair["split"] == "validation" and pair["variant"] in WEAK_TRAIN_VARIANTS for pair in pairs]
    if not any(train) or not any(valid):
        raise ValueError("No eligible weak pairs in training or validation")
    data = torch.as_tensor(values, device=device)
    ensemble = json.loads(args.incumbent.read_text(encoding="utf-8"))
    if ensemble["feature_names"] != list(SHAPE_FEATURES):
        raise ValueError("Unexpected feature ordering in incumbent")
    globals_only = values[:, :, : len(SHAPE_FEATURES)]
    reference = ((globals_only - ensemble["mean"]) / ensemble["std"]) @ ensemble["weights"] + ensemble["bias"]
    results = {"incumbent_reference": report_scores(reference, pairs, "test")}
    checkpoints = {}
    for kind in ("linear", "mlp"):
        saved, scores = fit(kind, data, train, valid, args.epochs, args.seed)
        saved["manifest_sha256"] = manifest_hash
        saved["training_device"] = str(device)
        location = args.out / f"{kind}.pt"
        torch.save(saved, location)
        cpu_scores = score_checkpoint(location, values)
        np.testing.assert_allclose(cpu_scores, scores, atol=2e-4, rtol=2e-4)
        results[kind] = report_scores(cpu_scores, pairs, "test")
        checkpoints[kind] = {"epoch": saved["epoch"], "validation_loss": saved["validation_loss"],
                             "parameters": sum(tensor.numel() for tensor in saved["state_dict"].values())}
        print(f"{kind}: best epoch {saved['epoch']}, weak validation loss {saved['validation_loss']:.4f}", flush=True)

    pilot_count = pilot(entries, splits, args.out / "ab-pilot", args.seed, args.pilot)
    report = {
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "geometry_backend": backend_report(), "feature_version": VERSION,
        "charts": len(entries), "groups_by_split": dict(Counter(splits.values())),
        "charts_by_split": dict(Counter(splits[row["group"]] for row in entries)),
        "weak_training_variants": sorted(WEAK_TRAIN_VARIANTS), "weak_train_pairs": sum(train),
        "weak_validation_pairs": sum(valid), "total_synthetic_pairs": len(pairs), "skipped": dict(skipped),
        "results": results, "checkpoints": checkpoints, "unlabeled_pilot_pairs": pilot_count,
        "pilot_batch": "ab-pilot/pairs.json", "promoted": False,
        "evaluation_note": "Synthetic diagnostics only; incumbent may have seen overlapping sources. Real flips are unlabeled.",
    }
    write_json(args.out / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=Path("data/good"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, default=Path("models/taste_ensemble.json"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--pilot", type=int, default=30)
    run(parser.parse_args())
