"""Command line entry points for the layout workbench."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

from .ab_pairs import build_ab_page
from .archive_import import import_archives
from .compose import compose, refine
from .curate import curate
from . import ensemble as ensemble_lib
from .dataset import build_manifest
from .generate import build_chart, pattern_deltas, timestamps_for_pattern
from .inventory import write_inventory
from .metrics import compute_metrics
from .negatives import build_training_manifest
from .preference import train_personal, weight_shift
from .parser import export_chart, load_chart
from .render import save_svg
from .train import score_chart, train


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _configure_output() -> None:
    """Keep CLI diagnostics printable on consoles with a narrow code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def _report(label: str, chart, metrics: dict[str, Any], diagnostics: dict[str, Any] | None = None) -> None:
    scores = metrics.get("scores", {})
    print(f"[{label}] tiles={chart.tile_count} duration={metrics['duration_ms'] / 1000:.2f}s")
    print(
        f"  shape={scores.get('shape', 0):.3f} flow={scores.get('flow', 0):.3f} "
        f"variation={scores.get('variation', 0):.3f} overall={scores.get('overall_proxy', 0):.3f}"
    )
    print(
        f"  self-intersections={metrics['self_intersection_count']} "
        f"closure={metrics['closure_error']:.4f} "
        f"symmetry={metrics['symmetry']['kind']}:{metrics['symmetry']['order']} "
        f"({metrics['symmetry']['score']:.3f})"
    )
    bpm = metrics.get("bpm", {})
    print(
        f"  bpm={bpm.get('min', 0):.1f}..{bpm.get('max', 0):.1f} "
        f"speed_changes={bpm.get('speed_change_count', 0)} "
        f"max_jump={bpm.get('max_multiplier_jump_log2', 0):.3f}"
    )
    if diagnostics is not None:
        print(
            f"  timing_error max={diagnostics.get('max_timing_error_ms', 0):.6f}ms "
            f"twirls={diagnostics.get('twirl_count', 0)} "
            f"set_speed={diagnostics.get('set_speed_count', 0)}"
        )


def cmd_demo(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(args.bpm, deltas)
    specs = [
        ("rosette", timestamps, 7),
        ("random", timestamps, 7),
    ]
    for name, times, seed in specs:
        chart, diagnostics = build_chart(
            times,
            args.bpm,
            name,
            song=f"{name} demo",
            seed=seed,
        )
        chart_path = out / f"{name}.adofai"
        export_chart(chart, chart_path)
        metrics = compute_metrics(chart)
        _write_json(out / f"{name}.metrics.json", metrics)
        save_svg(chart, metrics, str(out / f"{name}.svg"), title=f"ADOFAI layout: {name}")
        _report(name, chart, metrics, diagnostics)
        print(f"  wrote {chart_path}")
        print(f"  wrote {out / (name + '.svg')}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    chart = load_chart(args.chart)
    metrics = compute_metrics(chart)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.chart).stem
    _write_json(out / f"{stem}.metrics.json", metrics)
    save_svg(chart, metrics, str(out / f"{stem}.svg"), title=f"ADOFAI layout: {stem}")
    _report(stem, chart, metrics)
    print(f"  wrote {out / (stem + '.svg')}")
    print(f"  wrote {out / (stem + '.metrics.json')}")
    return 0


def _read_timestamps(path: str) -> list[float]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("timestamps_ms") or data.get("timestamps") or data.get("points")
    if not isinstance(data, list):
        raise ValueError("timestamps file must be a JSON array or contain timestamps_ms")
    out: list[float] = []
    for item in data:
        if isinstance(item, dict):
            item = item.get("t_ms", item.get("t", item.get("time")))
        out.append(float(item))
    return out


def cmd_generate(args: argparse.Namespace) -> int:
    timestamps = _read_timestamps(args.timestamps)
    chart, diagnostics = build_chart(
        timestamps,
        args.bpm,
        args.pattern,
        start_angle=args.start_angle,
        song=args.song,
        seed=args.seed,
    )
    out = Path(args.out)
    export_chart(chart, out)
    metrics = compute_metrics(chart)
    _write_json(out.with_suffix(".metrics.json"), metrics)
    save_svg(chart, metrics, str(out.with_suffix(".svg")), title=f"ADOFAI layout: {args.pattern}")
    _report(args.pattern, chart, metrics, diagnostics)
    print(f"  wrote {out}")
    print(f"  wrote {out.with_suffix('.svg')}")
    return 0


def cmd_import_archive(args: argparse.Namespace) -> int:
    result = import_archives(
        args.root,
        args.out,
        args.manifest,
        strip=not args.no_strip,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_curate(args: argparse.Namespace) -> int:
    result = curate(
        args.root,
        rejected_dir=args.rejected,
        output_manifest=args.manifest,
        min_tiles=args.min_tiles,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_refine(args: argparse.Namespace) -> int:
    report = refine(
        args.chart,
        args.out,
        args.model,
        phrase=args.phrase,
        passes=args.passes,
        min_gain=args.min_gain,
        section_tiles=args.tiles,
    )
    print(json.dumps({k: report[k] for k in ("chart","start_score","final_score","gain","flips","timing_drift_ms","out")}, ensure_ascii=False, indent=2))
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    result = compose(
        args.chart,
        args.out,
        args.model,
        candidates=args.candidates,
        seed=args.seed,
        section_tiles=args.tiles,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_from_ticks(args: argparse.Namespace) -> int:
    from .rhythm import chart_from_ticks

    rotations = tuple(float(x) for x in args.rotations.split(",")) if args.rotations else (45.0, 90.0, 180.0)
    untangle_passes = args.untangle_passes
    if untangle_passes is None:
        untangle_passes = 0 if args.pipeline == "segmented" else 24
    report = chart_from_ticks(
        args.ticks,
        args.out,
        bpm=args.bpm,
        min_spread=args.min_spread,
        side_pattern=args.side_pattern,
        pause_min_beats=args.pause_min_beats,
        shape_bias=args.shape_bias,
        twirl_switch_cost=args.twirl_cost,
        rotations=rotations,
        pipeline=args.pipeline,
        split_rhythm=args.split_rhythm,
        speed_pricing=args.speed_pricing,
        orthogonal=args.orthogonal,
        refine_phrase=args.refine_phrase,
        refine_passes=args.passes,
        untangle_passes=untangle_passes,
        untangle_min_gap=args.untangle_gap,
        untangle_budget=args.untangle_budget,
        model_path=args.model,
        song=args.song,
        song_file=args.song_file,
        section_tiles=args.tiles,
    )
    print(json.dumps(report["final"], ensure_ascii=False, indent=2))
    print("grid:", json.dumps(report["grid"], ensure_ascii=False))
    print("out:", report["out"])
    return 0


def cmd_bdg_export(args: argparse.Namespace) -> int:
    from .bdg_export import build_bdg_chart, parse_bdg_request

    try:
        request = parse_bdg_request(json.loads(Path(args.request).read_text(encoding="utf-8-sig")))
        report = build_bdg_chart(request, args.out, seed=args.seed)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_inventory(args: argparse.Namespace) -> int:
    report = write_inventory(args.root, args.out)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_personalize(args: argparse.Namespace) -> int:
    report = train_personal(
        args.choices,
        args.manifest,
        args.base,
        args.out,
        epochs=args.epochs,
        learning_rate=args.lr,
        l2=args.l2,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if Path(args.base).exists() and Path(args.out).exists():
        print("top weight shifts (community -> your taste):")
        for row in weight_shift(args.base, args.out, top=8):
            print(f"  {row['feature']:<24} {row['base']:+.3f} -> {row['personal']:+.3f}")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    summary = build_manifest(args.root, args.out)
    print(f"charts={summary['charts']} errors={len(summary['errors'])}")
    print(f"manifest: {summary['manifest']}")
    for error in summary["errors"][:10]:
        print(f"  error: {error['path']} -> {error['error']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    dataset = Path(args.dataset)
    if args.positives_manifest:
        build = build_training_manifest(
            args.positives_manifest,
            dataset,
            negatives_per_chart=args.negatives,
            max_charts=args.max_charts or None,
            match_negatives=args.match_negatives,
        )
        print(
            f"dataset: positives={build['positives']} negatives={build['negatives']} "
            f"total={build['total']} matched={build.get('matched_negatives', 0)} "
            f"rejected={build.get('rejected_negatives', 0)}"
        )
        for error in build["errors"][:5]:
            print(f"  error: {error['path']} -> {error['error']}")
    report = train(
        dataset,
        args.out,
        feature_set=args.feature_set,
        epochs=args.epochs,
        learning_rate=args.lr,
        l2=args.l2,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_ensemble(args: argparse.Namespace) -> int:
    patterns = args.members or ["models/seeds/shape_*.json"]
    paths: list[str] = []
    for pattern in patterns:
        matched = sorted(glob.glob(pattern))
        paths.extend(matched if matched else [pattern])
    paths = list(dict.fromkeys(paths))
    if not paths:
        print(json.dumps({"error": "no member models matched"}, ensure_ascii=False))
        return 1
    if len(paths) == 1:
        print(json.dumps({"error": f"only one member ({paths[0]}), nothing to average"}, ensure_ascii=False))
        return 1

    members = ensemble_lib.load_members(paths)
    collapsed = ensemble_lib.collapse(members)
    collapsed["ensemble"]["member_paths"] = [str(Path(path).as_posix()) for path in paths]

    report: dict[str, Any] = {
        "members": [
            {"path": str(Path(path).as_posix()), "positives": m.get("training", {}).get("positives"),
             "seed": m.get("training", {}).get("seed"),
             "test_auc": m.get("training", {}).get("test_auc"),
             "hardest_auc": ensemble_lib._hardest_auc(m)}
            for path, m in zip(paths, members)
        ]
    }
    if args.dataset and Path(args.dataset).exists():
        per_member = []
        for path, member in zip(paths, members):
            row = ensemble_lib.evaluate(member, args.dataset, seed=args.seed)
            row["path"] = str(Path(path).as_posix())
            per_member.append(row)
        combined = ensemble_lib.evaluate(collapsed, args.dataset, seed=args.seed)
        combined.pop("per_variant", None)
        report["evaluated_on"] = {"dataset": args.dataset, "seed": args.seed, "rows": combined["rows"]}
        report["per_member"] = per_member
        report["ensemble"] = combined
        collapsed["ensemble"]["evaluation"] = {
            **report["evaluated_on"],
            **{key: combined[key] for key in ("test_auc", "hardest_variant", "hardest_auc")},
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collapsed, ensure_ascii=False, indent=2), encoding="utf-8")
    report["model"] = str(out.as_posix())
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    result = build_ab_page(
        args.manifest,
        args.out,
        pairs=args.pairs,
        seed=args.seed,
        tiles=args.tiles,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    result = score_chart(args.chart, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adofai-layout")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="generate the synthetic rosette/random demo")
    demo.add_argument("--bpm", type=float, default=100.0)
    demo.add_argument("--out", default="output/demo")
    demo.set_defaults(func=cmd_demo)

    analyze = sub.add_parser("analyze", help="analyze an existing .adofai chart")
    analyze.add_argument("chart")
    analyze.add_argument("--out", default="output/analyze")
    analyze.set_defaults(func=cmd_analyze)

    generate = sub.add_parser("generate", help="generate a chart from timestamps")
    generate.add_argument("--timestamps", required=True, help="JSON array of milliseconds")
    generate.add_argument("--bpm", type=float, required=True)
    generate.add_argument("--pattern", default="rosette")
    generate.add_argument("--start-angle", type=float, default=0.0)
    generate.add_argument("--song", default="")
    generate.add_argument("--seed", type=int, default=7)
    generate.add_argument("--out", default="output/generated.adofai")
    generate.set_defaults(func=cmd_generate)

    importer = sub.add_parser("import-archive", help="extract local zip/.adofai files and strip visual effects")
    importer.add_argument("--root", required=True, help="folder containing local .zip or .adofai files")
    importer.add_argument("--out", default="data/good")
    importer.add_argument("--manifest", default="data/import_manifest.jsonl")
    importer.add_argument("--no-strip", action="store_true", help="keep effects")
    importer.set_defaults(func=cmd_import_archive)

    ref = sub.add_parser("refine", help="mirror phrases while the structural score improves")
    ref.add_argument("--chart", required=True)
    ref.add_argument("--out", default="output/refine")
    ref.add_argument("--model", default="models/taste_ensemble.json")
    ref.add_argument("--phrase", type=int, default=32)
    ref.add_argument("--passes", type=int, default=3)
    ref.add_argument(
        "--min-gain",
        type=float,
        default=0.02,
        help="minimum logit gain before a phrase flip is accepted",
    )
    ref.add_argument("--tiles", type=int, default=280)
    ref.set_defaults(func=cmd_refine)

    comp = sub.add_parser("compose", help="generate and rank alternative layouts for one chart")
    comp.add_argument("--chart", required=True)
    comp.add_argument("--out", default="output/compose")
    comp.add_argument("--model", default="models/taste_ensemble.json")
    comp.add_argument("--candidates", type=int, default=8)
    comp.add_argument("--seed", type=int, default=7)
    comp.add_argument("--tiles", type=int, default=280)
    comp.set_defaults(func=cmd_compose)

    ticks_cmd = sub.add_parser("from-ticks", help="build a chart from hit timestamps")
    ticks_cmd.add_argument("--ticks", required=True, help="text file, one millisecond per line")
    ticks_cmd.add_argument("--out", default="output/from-ticks")
    ticks_cmd.add_argument("--bpm", type=float, default=None, help="default: infer from the gaps")
    ticks_cmd.add_argument(
        "--side-pattern",
        dest="side_pattern",
        default="++++++---",
        help="bend direction pattern; shorter periods mean more Twirls but a tighter coil",
    )
    ticks_cmd.add_argument(
        "--min-spread",
        dest="min_spread",
        type=float,
        default=0.0,
        help="reject a refinement that coils the layout below this spread; "
        "off by default because this generator's own builds sit at 1.0-1.7 "
        "while the corpus p25 is 2.0, so a corpus floor rejects every candidate",
    )
    ticks_cmd.add_argument(
        "--pause-min-beats",
        dest="pause_min_beats",
        type=float,
        default=3.0,
        help="minimum hold duration in beats for emitting a Pause",
    )
    ticks_cmd.add_argument("--shape-bias", dest="shape_bias", type=float, default=4.0)
    ticks_cmd.add_argument("--twirl-cost", dest="twirl_cost", type=float, default=0.2)
    ticks_cmd.add_argument(
        "--rotations", default="45,90,180",
        help="comma-separated angles (preferred values in segmented mode)",
    )
    ticks_cmd.add_argument(
        "--pipeline",
        default="segmented",
        choices=("segmented", "grid"),
        help="segmented = detect rhythm sections, lock their BPMs and repeat same-rate patterns; "
        "grid = the previous per-tile planner",
    )
    ticks_cmd.add_argument(
        "--split-rhythm",
        dest="split_rhythm",
        action="store_true",
        default=True,
        help="allow BPM transitions at input rhythm boundaries (default on); "
        "--no-split-rhythm locks one effective BPM for the chart",
    )
    ticks_cmd.add_argument("--no-split-rhythm", dest="split_rhythm", action="store_false")
    ticks_cmd.add_argument(
        "--orthogonal", action="store_true",
        help="prefer horizontal and vertical strokes and disable shallow arcs in segmented mode",
    )
    ticks_cmd.add_argument(
        "--speed-pricing",
        dest="speed_pricing",
        default="events",
        choices=("events", "tempo"),
        help="use the standard SetSpeed transition cost, or a higher cost with 'tempo'",
    )
    ticks_cmd.add_argument("--refine-phrase", type=int, default=8)
    ticks_cmd.add_argument("--passes", type=int, default=3)
    ticks_cmd.add_argument(
        "--untangle-passes",
        dest="untangle_passes",
        type=int,
        default=None,
        help="mirror arcs that cross distant track (default: 0 in segmented mode, 24 in grid mode)",
    )
    ticks_cmd.add_argument("--untangle-gap", dest="untangle_gap", type=int, default=4)
    ticks_cmd.add_argument("--untangle-budget", dest="untangle_budget", type=int, default=400)
    ticks_cmd.add_argument("--model", default="models/taste_ensemble.json")
    ticks_cmd.add_argument("--song", default="")
    ticks_cmd.add_argument(
        "--song-file",
        dest="song_file",
        default="",
        help="audio file name inside the chart folder, e.g. song.ogg (auto-detected when unique)",
    )
    ticks_cmd.add_argument("--tiles", type=int, default=300)
    ticks_cmd.set_defaults(func=cmd_from_ticks)

    bdg_cmd = sub.add_parser("bdg-export", help="export a BDG project snapshot as an ADOFAI chart")
    bdg_cmd.add_argument("--request", required=True, help="versioned BDG export request JSON")
    bdg_cmd.add_argument("--out", required=True, help="destination .adofai file")
    bdg_cmd.add_argument("--seed", type=int, default=7, help="reproducible layout seed")
    bdg_cmd.set_defaults(func=cmd_bdg_export)

    inv = sub.add_parser("inventory", help="record which events the original archives used")
    inv.add_argument("--root", required=True)
    inv.add_argument("--out", default="data/event_inventory.jsonl")
    inv.set_defaults(func=cmd_inventory)

    personalize = sub.add_parser("personalize", help="learn a personal preference layer from A/B choices")
    personalize.add_argument("--choices", default="data/ab_choices.json")
    personalize.add_argument("--manifest", default="data/good_manifest.jsonl")
    personalize.add_argument("--base", default="models/taste.json")
    personalize.add_argument("--out", default="models/taste_personal.json")
    personalize.add_argument("--epochs", type=int, default=2000)
    personalize.add_argument("--lr", type=float, default=0.05)
    personalize.add_argument("--l2", type=float, default=5e-3)
    personalize.set_defaults(func=cmd_personalize)

    curate_cmd = sub.add_parser(
        "curate",
        help="drop duplicate layouts and implausibly short charts from an imported folder",
    )
    curate_cmd.add_argument("--root", default="data/good")
    curate_cmd.add_argument("--rejected", default="data/rejected")
    curate_cmd.add_argument("--manifest", default="data/curated_manifest.jsonl")
    curate_cmd.add_argument("--min-tiles", type=int, default=64)
    curate_cmd.add_argument("--dry-run", action="store_true")
    curate_cmd.set_defaults(func=cmd_curate)

    ingest = sub.add_parser("ingest", help="scan curated .adofai files into a feature manifest")
    ingest.add_argument("--root", required=True, help="folder containing curated .adofai files")
    ingest.add_argument("--out", default="data/good_manifest.jsonl")
    ingest.set_defaults(func=cmd_ingest)

    train_cmd = sub.add_parser("train", help="train the taste discriminator")
    train_cmd.add_argument("--positives-manifest", default="", help="manifest from the ingest command")
    train_cmd.add_argument("--dataset", default="data/training.jsonl")
    train_cmd.add_argument("--out", default="models/taste.json")
    train_cmd.add_argument(
        "--feature-set",
        default="geometry",
        choices=("shape", "order", "geometry", "all"),
        help="shape excludes speed encoding and the two artifact-prone features; "
        "order adds the turn-sequence features on top of shape; "
        "geometry excludes speed encoding only",
    )
    train_cmd.add_argument("--negatives", type=int, default=3)
    train_cmd.add_argument("--max-charts", type=int, default=0)
    train_cmd.add_argument(
        "--match-negatives",
        action="store_true",
        help="resample negatives until compactness/closure match the positive distribution",
    )
    train_cmd.add_argument("--epochs", type=int, default=3000)
    train_cmd.add_argument("--lr", type=float, default=0.08)
    train_cmd.add_argument("--l2", type=float, default=1e-3)
    train_cmd.add_argument("--test-fraction", type=float, default=0.2)
    train_cmd.add_argument("--seed", type=int, default=7)
    train_cmd.set_defaults(func=cmd_train)

    ab = sub.add_parser("ab", help="build a local A/B preference page")
    ab.add_argument("--manifest", default="data/good_manifest.jsonl")
    ab.add_argument("--out", default="output/ab")
    ab.add_argument("--pairs", type=int, default=40)
    ab.add_argument("--seed", type=int, default=7)
    ab.add_argument("--tiles", type=int, default=280, help="tiles per compared section")
    ab.set_defaults(func=cmd_ab)

    ens = sub.add_parser("ensemble", help="average several seed runs into one linear model")
    ens.add_argument(
        "--members",
        nargs="*",
        default=[],
        help="model files or globs; defaults to models/seeds/shape_*.json",
    )
    ens.add_argument("--dataset", default="data/training1111.jsonl")
    ens.add_argument("--out", default="models/taste_ensemble.json")
    ens.add_argument("--report", default="models/seeds/registry.json")
    ens.add_argument("--seed", type=int, default=7)
    ens.set_defaults(func=cmd_ensemble)

    score = sub.add_parser("score", help="score one chart with a trained taste model")
    score.add_argument("--chart", required=True)
    score.add_argument("--model", default="models/taste.json")
    score.set_defaults(func=cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
