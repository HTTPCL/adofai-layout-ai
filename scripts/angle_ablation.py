"""Hold the geometry policy fixed and vary the tempo plan.

Three things are being separated on purpose, because they trade against each
other and only one of them may move at a time:

* `pricing` - how the tempo DP prices a switch. `tempo` is the old rule (one
  charge per nominal phrase-tempo change); `events` is the number of `SetSpeed`
  events the file will actually carry, counted from the base tempo through every
  tile's effective tempo, shared with `build_with_pause`.
* `split` - whether a phrase may hand one extra switch point to the tempo DP at
  the seam where its note value changes most.
* `budget` - how many untangle evaluations to spend. 0 is "ship the beam's own
  output"; the long charts are often already under target before it runs.

Everything else is pinned: working ticks, phrase boundaries (the beam's, never
the tempo plan's), the angle set, the side policy, and the beam width. Every row
is measured on a chart that was exported and re-read, and `audit.compare` checks
it tile by tile against the plan.

    python scripts/angle_ablation.py --ticks data/ticks/first-town.txt --bpm 170 \
        --groups base --pricing tempo,events --splits 0,1 --budgets 0,80
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import audit, calibrate, grid, skeleton, speedplan, untangle  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks  # noqa: E402

GROUPS: dict[str, tuple[float, ...]] = {
    "base": (45.0, 90.0, 135.0, 180.0, 225.0, 270.0),
    "wide": (30.0, 45.0, 90.0, 135.0, 150.0, 180.0, 225.0, 270.0),
    "wide3": (30.0, 45.0, 75.0, 90.0, 135.0, 150.0, 180.0, 225.0, 270.0, 300.0),
}


def snap_to(ticks: list[float], step: float) -> list[float]:
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def stats(chart, slots, signs, ticks: list[float], *, expect_sides: bool) -> dict:
    """Everything a row needs, read off one chart.

    `expect_sides` is only true for a chart that has not been untangled:
    untangling mirrors arcs on purpose, so after it the sides are *supposed* to
    differ from the plan. Its rotations are not supposed to differ, though -
    that is the invariant `flip_ranges` exists to keep.
    """
    profile = untangle.crossing_profile(chart)
    straight = sum(1 for slot in slots if abs(slot.rotation - 180.0) <= 1e-9)
    seen = audit.compare(chart, slots, signs)
    return {
        "tiles": len(chart.angle_data),
        "speeds": sum(1 for a in chart.actions if a.get("eventType") == "SetSpeed"),
        "pauses": sum(1 for a in chart.actions if a.get("eventType") == "Pause"),
        "twirls": sum(1 for a in chart.actions if a.get("eventType") == "Twirl"),
        "straight": round(100.0 * straight / max(1, len(slots)), 1),
        "far": profile["far"],
        "total": profile["total"],
        "tiny": profile["tiny"],
        "tilt": untangle.tilt_tiles(chart),
        "tilt_run": untangle.longest_tilt_run(chart),
        "spread": round(calibrate.spread(chart), 2),
        "drift_ms": audit.drift_ms(chart, ticks),
        "wrong_turn": seen["wrong_turn"] if expect_sides else -1,
        "mirrored": seen["mirrored"],
        "wrong_rotation": seen["wrong_rotation"],
        "straight_twirls": seen["straight_twirls"],
    }


def run_row(
    *,
    chart_name: str,
    group: str,
    angles: tuple[float, ...],
    working: list[float],
    bpm: float,
    bounds,
    out_dir: Path,
    side: str,
    beam: int,
    twirl_weight: float,
    pricing: str,
    split: bool,
    budget: int,
    event_cost: float,
) -> dict:
    gaps = [b - a for a, b in zip(working, working[1:])]

    plan_started = time.perf_counter()
    slots, plan = speedplan.plan_segmented(
        gaps, bpm, bounds, angles=angles, pricing=pricing, split_rhythm=split,
        event_cost=event_cost,
    )
    plan_seconds = time.perf_counter() - plan_started

    searched = time.perf_counter()
    if side in {"pattern", "beam"}:
        options = skeleton.SkeletonOptions(mode=side, beam=beam, twirl_weight=twirl_weight)
        signs, sk = skeleton.layout(slots, gaps, options=options)
        chart, build = build_with_pause(working, bpm, presets=slots, signs=signs, pause_jump=4.0)
    else:
        chart, build = build_with_pause(working, bpm, presets=slots, pause_jump=4.0)
        signs, sk = build["signs"], {"phrases": len(bounds), "twirls": build["twirls"]}
    search_seconds = time.perf_counter() - searched

    label = (
        f"{side}-w{twirl_weight:g}-{pricing[:3]}x{event_cost:g}"
        f"{'s' if split else 'p'}-b{budget}-{group}"
    )
    before = stats(chart, slots, signs, working, expect_sides=True)
    first = export_chart(chart, out_dir / f"{label}.adofai")
    reloaded = load_chart(first)
    reread = stats(reloaded, slots, signs, working, expect_sides=True)

    untangle_seconds = 0.0
    if budget:
        untangle_started = time.perf_counter()
        final, unt = untangle.untangle(reloaded, min_gap=4, passes=32, budget=budget)
        untangle_seconds = time.perf_counter() - untangle_started
        export_chart(final, out_dir / f"{label}-fixed.adofai")
        final = load_chart(out_dir / f"{label}-fixed.adofai")
        after = stats(final, slots, signs, working, expect_sides=False)
    else:
        final, unt = reloaded, {
            "evaluations": 0,
            "edits": [],
            "before": {"local": 0, "long": before["far"]},
            "after": {"local": 0, "long": before["far"]},
        }
        after = dict(reread, wrong_turn=-1)

    return {
        "chart": chart_name,
        "group": group,
        "side": side,
        "beam": beam if side in {"pattern", "beam"} else None,
        "twirl_weight": twirl_weight if side in {"pattern", "beam"} else None,
        "pricing": pricing,
        "split": bool(split),
        "event_cost": event_cost,
        "budget": budget,
        "label": label,
        "angles": list(angles),
        "phrases": sk["phrases"],
        "pieces": len(plan["pieces"]),
        "sk_twirls": sk.get("twirls"),
        "sk_far": sk.get("far"),
        "planned_events": plan["speed_changes"],
        "events_after_realign": plan["speed_changes_after_realign"],
        "realign_bends": len(plan.get("realign", {}).get("corrections", [])),
        "before": before,
        "reread": reread,
        "after": after,
        "untangle": {
            "evaluations": unt["evaluations"],
            "edits": len(unt["edits"]),
        },
        "build_drift_ms": build["timing_drift_ms"],
        "plan_seconds": round(plan_seconds, 2),
        "search_seconds": round(search_seconds, 2),
        "untangle_seconds": round(untangle_seconds, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", nargs="+", required=True)
    parser.add_argument("--groups", default="base")
    parser.add_argument("--sides", default="beam", help="beam | pattern | greedy")
    parser.add_argument("--pricing", default="tempo,events", help="tempo | events")
    parser.add_argument("--splits", default="0,1", help="0 | 1 (rhythm switch point)")
    parser.add_argument("--event-costs", default="1", help="price per SetSpeed event")
    parser.add_argument("--budgets", default="0,80", help="untangle evaluation budgets")
    parser.add_argument("--twirl-sweep", default="0.5")
    parser.add_argument("--beam", type=int, default=6)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--out", default="output/angle-ablation")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    sides = [s.strip() for s in args.sides.split(",") if s.strip()]
    pricings = [p.strip() for p in args.pricing.split(",") if p.strip()]
    splits = [s.strip() in {"1", "true", "yes"} for s in args.splits.split(",") if s.strip()]
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    weights = [float(w) for w in args.twirl_sweep.split(",") if w.strip()]
    event_costs = [float(e) for e in args.event_costs.split(",") if e.strip()]
    rows: list[dict] = []

    for ticks_path in args.ticks:
        ticks = read_ticks(ticks_path)
        info = infer_grid(ticks)
        bpm = args.bpm or info["bpm"]
        working = snap_to(ticks, info["grid_ms"])
        gaps = [b - a for a, b in zip(working, working[1:])]
        seed = grid.plan(gaps, bpm, GROUPS["base"], pause_min_beats=3.0, straight_cost=0.2)
        bounds = skeleton.phrase_bounds(seed, gaps)
        stem = Path(ticks_path).stem
        print(f"# {stem}: {len(working)} ticks, bpm {bpm:.2f}, grid {info['grid_ms']:.4f} ms, "
              f"{len(bounds)} phrases")
        print(f"{'label':30s} {'spd':>5s} {'str':>7s} {'twirl':>6s} {'far':>5s} "
              f"{'tot/tin':>9s} {'tilt/run':>9s} {'spread':>6s} {'drift ns':>9s} {'sec':>5s}")

        for side in sides:
            for weight in (weights if side in {"pattern", "beam"} else [0.0]):
                for pricing in pricings:
                    for event_cost in (event_costs if pricing == "events" else [1.0]):
                        for split in splits:
                            for budget in budgets:
                                for group in groups:
                                    row = run_row(
                                        chart_name=stem, group=group, angles=GROUPS[group],
                                        working=working, bpm=bpm, bounds=bounds, out_dir=out_dir / stem,
                                        side=side, beam=args.beam, twirl_weight=weight,
                                        pricing=pricing, split=split, budget=budget,
                                        event_cost=event_cost,
                                    )
                                    rows.append(row)
                                    a = row["after"]
                                    print(
                                        f"{row['label']:30s} {a['speeds']:5d} {a['straight']:6.1f}% "
                                        f"{a['twirls']:6d} {a['far']:5d} {a['total']:5d}/{a['tiny']:<4d} "
                                        f"{a['tilt']:5d}/{a['tilt_run']:<3d} {a['spread']:6.2f} "
                                        f"{a['drift_ms']*1e6:9.1f} "
                                        f"{row['plan_seconds']+row['search_seconds']:5.1f}"
                                    )

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
