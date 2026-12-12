"""Three arms, one beam, one segmentation, one tempo plan.

    beam   - the current default (no plan)
    rule   - plans from `seat.propose_rule`, tried by the same beam
    model  - the same proposals, ordered by the learned ranker

The point is to isolate one variable: who decides where the phrase goes. Timing,
slots, phrase cuts, beam width and candidate budget are held fixed, and every
number is read back off the exported chart.

Usage:
    py -3.12 scripts/seat_ablation.py --ticks data/ticks/side-story.txt \
        --arms beam,rule,model --json output/seat/side-story.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout import audit, calibrate, seat, seat_ranker, segment, shape, skeleton, speedplan, untangle  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks  # noqa: E402


def snap_to(ticks: list[float], step: float) -> list[float]:
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def stats(path: Path, ticks: list[float], bounds) -> dict:
    chart = load_chart(path)
    profile = untangle.crossing_profile(chart)
    drawing = shape.summary(chart.angle_data, bounds)
    kinds = Counter(action.get("eventType") for action in chart.actions)
    return {
        "tiles": len(chart.angle_data),
        "speeds": kinds["SetSpeed"],
        "twirls": kinds["Twirl"],
        "pauses": kinds["Pause"],
        "far": profile["far"],
        "total": profile["total"],
        "tiny": profile["tiny"],
        "short": profile["short"],
        "tilt_run": untangle.longest_tilt_run(chart),
        "spread": round(calibrate.spread(chart), 2),
        "drift_us": audit.drift_ms(chart, ticks) * 1e3,
        "loader": validate(path) or "ok",
        **{key: round(value, 2) for key, value in drawing.items()},
    }


def run_arm(
    name: str,
    slots,
    gaps,
    bounds,
    bpm: float,
    working: list[float],
    ticks: list[float],
    out_dir: Path,
    *,
    ranker,
    beam_width: int,
    trials: int,
    anchor_weight: float,
    deviation_limit: float,
    heading_weight: float,
    anchor_weight2: float,
    blueprint: bool = False,
) -> dict:
    options = skeleton.SkeletonOptions(
        beam=beam_width,
        anchor_weight=anchor_weight2,
        heading_weight=heading_weight,
        use_blueprint=blueprint,
    )
    started = time.time()
    signs = None
    log = None
    if name == "beam":
        signs, search = skeleton.layout(slots, gaps, options=options)
    else:
        signs, search = seat.layout_with_plans(
            slots,
            gaps,
            ranker=seat_ranker.rank(ranker) if name == "model" else None,
            options=options,
            bounds=bounds,
            trials=trials,
        )
        log = search.get("log")
        search_seconds = time.time() - started
    if name == "beam":
        search_seconds = time.time() - started

    chart, build = build_with_pause(
        working, bpm, presets=slots, signs=signs, pause_jump=4.0
    )
    path = export_chart(chart, out_dir / f"{name}.adofai")
    row = {
        "arm": name,
        "search_seconds": round(search_seconds, 1),
        "planned_twirls": search.get("twirls"),
        "build_drift_ms": build["timing_drift_ms"],
        "build_twirls": build["twirls"],
        "build_speeds": build["speed_events"],
        **stats(path, ticks, bounds),
    }
    if log:
        misses = sum(
            1 for entry in log for item in entry["proposed"] if not item["feasible"]
        )
        row["phrases_planned"] = len(log)
        row["proposals_tried"] = sum(len(entry["proposed"]) for entry in log)
        row["proposal_misses"] = misses
        row["chosen_first"] = sum(1 for entry in log if entry["chosen"] == 0)
        first = log[0]["proposed"] if log else []
        row["first_plan"] = first[0]["plan"] if first else ""
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", action="append", required=True)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--arms", default="beam,rule,model")
    parser.add_argument("--beam", type=int, default=6)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--anchor-weight", type=float, default=0.6)
    parser.add_argument("--deviation-limit", type=float, default=0.3)
    parser.add_argument("--heading-weight", type=float, default=0.25)
    parser.add_argument("--anchor", type=float, default=2.0, help="cost per unit of landing error")
    parser.add_argument("--blueprint", action="store_true", help="follow the plan tile by tile")
    parser.add_argument("--ranker", default="models/seat_ranker.json")
    parser.add_argument("--out-dir", default="output/seat")
    parser.add_argument("--json", default=None)
    parser.add_argument("--rotations", default="45,90,135,180,225,270")
    args = parser.parse_args()

    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    rotations = tuple(float(value) for value in args.rotations.split(","))
    ranker = seat_ranker.load(args.ranker)
    out_dir = Path(args.out_dir)
    rows: list[dict] = []

    for ticks_path in args.ticks:
        ticks = read_ticks(ticks_path)
        info = infer_grid(ticks)
        bpm = args.bpm or info["bpm"]
        working = snap_to(ticks, info["grid_ms"])
        gaps = [b - a for a, b in zip(working, working[1:])]
        bounds = segment.phrase_bounds(gaps)
        slots, plan = speedplan.plan_segmented(gaps, bpm, bounds)
        stem = Path(ticks_path).stem
        lengths = [end - start for start, end in bounds]
        print(
            f"# {stem}: {len(working)} tiles, bpm {bpm:.1f}, "
            f"{len(bounds)} phrases (median {sorted(lengths)[len(lengths) // 2]} tiles), "
            f"planned speeds {plan['speed_changes']}->{plan['speed_changes_after_realign']}"
        )
        for arm in arms:
            row = run_arm(
                arm,
                slots,
                gaps,
                bounds,
                bpm,
                working,
                ticks,
                out_dir / stem,
                ranker=ranker if arm == "model" else None,
                beam_width=args.beam,
                trials=args.trials,
                anchor_weight=args.anchor_weight,
                deviation_limit=args.deviation_limit,
                heading_weight=args.heading_weight,
                anchor_weight2=args.anchor,
                blueprint=args.blueprint,
            )
            row["chart"] = stem
            row["bpm"] = bpm
            row["phrases"] = len(bounds)
            rows.append(row)
            print(
                f"{arm:6s} speed {row['speeds']:4d} twirl {row['twirls']:4d} "
                f"far {row['far']:4d} total {row['total']:4d} tiny {row['tiny']:3d} "
                f"| phrase {row.get('phrases_planned', 0):2d} miss {row.get('proposal_misses', 0):3d} "
                f"first {row.get('chosen_first', 0):2d} "
                f"| median {row.get('phrase_tiles_median', 0):3.0f} "
                f"eff {row.get('efficiency_median', 0):.2f} step {row.get('centroid_step_median', 0):.1f} "
                f"cov {row.get('coverage', 0):.2f} loop {row.get('loops', 0):2.0f} rmax {row.get('radius_max', 0):.0f} "
                f"| drift {row['drift_us']:.2f}us {row['search_seconds']:5.1f}s {row['loader']}"
            )

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
