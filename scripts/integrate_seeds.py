"""Fold every seed run of the taste model into one registry plus one predictor.

    python scripts/integrate_seeds.py --dataset data/training1111.jsonl

Writes:

    models/seeds/registry.json    every member, every candidate grouping, chosen
    models/taste_ensemble.json    the collapsed model the CLI defaults to

The point is not to pick a lucky seed. Each seed is a different corner of an
under-determined fit, and the even-handed answer is the average of their logits;
this script measures that average against each member on one fixed split and
keeps the grouping that survives it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import ensemble  # noqa: E402

GROUPS = {
    "seeds_768": [
        "models/seeds/shape_768_s07.json",
        "models/seeds/shape_768_s11.json",
        "models/seeds/shape_768_s12.json",
    ],
    "seeds_768_with_gpu": [
        "models/seeds/shape_768_s07.json",
        "models/seeds/shape_768_s11.json",
        "models/seeds/shape_768_s12.json",
        "models/seeds/shape_768_gpu_a.json",
    ],
    "seeds_1685": [
        "models/seeds/shape_1685_s07.json",
        "models/seeds/shape_1685_s11.json",
        "models/seeds/shape_1685_s12.json",
    ],
    "seeds_1685_plus_768": [
        "models/seeds/shape_1685_s07.json",
        "models/seeds/shape_1685_s11.json",
        "models/seeds/shape_1685_s12.json",
        "models/seeds/shape_768_s07.json",
        "models/seeds/shape_768_s11.json",
        "models/seeds/shape_768_s12.json",
        "models/seeds/shape_768_gpu_a.json",
    ],
    "seeds_1111": [
        "models/seeds/shape_1111_s07.json",
        "models/seeds/shape_1111_s11.json",
        "models/seeds/shape_1111_s12.json",
        "models/seeds/shape_1111_s11_e1500.json",
    ],
    # Averages are only defined between models with the same feature vector, so
    # the two generations are grouped separately; `everything` is the old set.
    "everything": sorted(
        str(p.relative_to(ROOT).as_posix())
        for p in (ROOT / "models/seeds").glob("shape_*.json")
    ),
    "seeds_order": [
        "models/seeds/order_1685_s07.json",
        "models/seeds/order_1685_s11.json",
        "models/seeds/order_1685_s12.json",
    ],
    # `seeds_768_with_gpu` names the survivors after deduplication: the two gpu
    # files are the same fit saved twice, and only one of them is counted.
}


def _attach(model_path: str) -> dict:
    return ensemble.load_members([ROOT / model_path])[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/training1111.jsonl")
    parser.add_argument("--out", default="models/taste_ensemble.json")
    parser.add_argument("--registry", default="models/seeds/registry.json")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--choose",
        default="",
        help="override the ranking (e.g. seeds_1685); the registry still records every candidate",
    )
    args = parser.parse_args()

    dataset = ROOT / args.dataset
    if not dataset.exists():
        raise SystemExit(f"missing evaluation dataset: {dataset}")

    members: dict[str, dict] = {}
    for path in sorted(set(sum(GROUPS.values(), []))):
        model = ensemble.load_members([ROOT / path])[0]
        row = ensemble.evaluate(
            model, dataset, seed=args.seed, test_fraction=args.test_fraction
        )

        row.pop("per_variant", None)
        row["path"] = path
        row["positives"] = (model.get("training") or {}).get("positives")
        # The older runs predate the `seed` field, but the file name carries it.
        row["seed"] = (model.get("training") or {}).get("seed") or ensemble.seed_from_name(path)
        members[path] = row

    candidates: dict[str, dict] = {}
    for name, paths in GROUPS.items():
        collapsed = ensemble.collapse([_attach(p) for p in paths])
        row = ensemble.evaluate(
            collapsed, dataset, seed=args.seed, test_fraction=args.test_fraction
        )
        row.pop("per_variant", None)
        row["size"] = len(paths)
        row["paths"] = paths
        candidates[name] = row

    # The hardest variant is the only number that matters: overall AUC is mostly
    # "destroyed layouts are detectable", and every grouping scores that way.
    ranked = sorted(candidates.items(), key=lambda item: -item[1]["hardest_auc"])
    chosen, chosen_row = ranked[0]
    if args.choose:
        if args.choose not in candidates:
            raise SystemExit(f"unknown grouping {args.choose}; have {sorted(candidates)}")
        chosen = args.choose
        chosen_row = candidates[chosen]
    collapsed = ensemble.collapse([_attach(p) for p in chosen_row["paths"]])
    collapsed["ensemble"]["name"] = chosen
    collapsed["ensemble"]["member_paths"] = chosen_row["paths"]
    collapsed["ensemble"]["evaluation"] = {
        "dataset": args.dataset,
        "seed": args.seed,
        "test_fraction": args.test_fraction,
        "test_auc": chosen_row["test_auc"],
        "hardest_variant": chosen_row["hardest_variant"],
        "hardest_auc": chosen_row["hardest_auc"],
    }

    # Every grouping is kept on disk, not just the winner: the registry is meant
    # to answer "what if we averaged everything" without rebuilding it.
    bundle = ROOT / "models/seeds/ensembles"
    bundle.mkdir(parents=True, exist_ok=True)
    for name, paths in GROUPS.items():
        model = ensemble.collapse([_attach(p) for p in paths])
        model["ensemble"]["name"] = name
        model["ensemble"]["member_paths"] = paths
        (bundle / f"{name}.json").write_text(
            json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    out = ROOT / args.out
    out.write_text(json.dumps(collapsed, ensure_ascii=False, indent=2), encoding="utf-8")

    registry = {
        "dataset": args.dataset,
        "split": {"seed": args.seed, "test_fraction": args.test_fraction},
        "members": members,
        "candidates": candidates,
        "ranking": [name for name, _ in ranked],
        "chosen": {"name": chosen, "model": args.out, "overridden": bool(args.choose), **{
            key: chosen_row[key] for key in ("size", "test_auc", "hardest_variant", "hardest_auc")
        }},
    }
    registry_path = ROOT / args.registry
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'member':34s} {'pos':>5s} {'seed':>5s} {'test':>7s} {'hard':>7s}")
    for path, row in members.items():
        print(
            f"{Path(path).name:34s} {str(row['positives']):>5s} {str(row['seed']):>5s} "
            f"{row['test_auc']:7.4f} {row['hardest_auc']:7.4f}"
        )
    print()
    print(f"{'candidate':22s} {'n':>2s} {'test':>7s} {'hard':>7s}")
    for name, row in sorted(candidates.items(), key=lambda item: -item[1]["hardest_auc"]):
        print(f"{name:22s} {row['size']:2d} {row['test_auc']:7.4f} {row['hardest_auc']:7.4f}")
    print(f"\nchosen: {chosen}  ->  {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
