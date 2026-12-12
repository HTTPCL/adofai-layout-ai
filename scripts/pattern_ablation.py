"""Section-level arrangements: fixed patterns instead of a per-tile beam.

The route arm chooses a drawing per phrase and then lets the beam fill in the
tiles; this arm chooses one *arrangement* per section from a small vocabulary
(`+` same side, `+-` alternating, `++--` four-tile unit, ...) and keeps the best
prefixes alive across sections, so a section that hands over badly can be
replaced by its neighbour's alternative instead of being optimised in isolation.

    py -3.12 scripts/pattern_ablation.py --ticks data/ticks/first-town.txt --bpm 170
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import audit, calibrate, segment, speedplan, skeleton, untangle  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def evaluate(name: str, signs, slots, ticks, working, bpm, bounds, out_dir: Path) -> dict:
    chart, _ = build_with_pause(working, bpm, presets=slots, signs=signs, pause_jump=4.0)
    path = export_chart(chart, out_dir / f"{name}.adofai")
    reloaded = load_chart(path)
    profile = untangle.crossing_profile(reloaded)
    from adofai_layout import shape

    drawing = shape.summary(reloaded.angle_data, bounds)
    return {
        "arm": name,
        "twirls": len(reloaded.twirl_floors()),
        "far": profile["far"],
        "total": profile["total"],
        "tiny": profile["tiny"],
        "drift_us": round(audit.drift_ms(reloaded, ticks) * 1e3, 2),
        "loader": validate(path) or "ok",
        **{key: round(value, 2) for key, value in drawing.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--policies", default="+ ,+-,++--,+++---")
    parser.add_argument("--out-dir", default="output/segment-negotiation/patterns")
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    gaps = [b - a for a, b in zip(working, working[1:])]
    slots, plan = speedplan.plan_sections(gaps, args.bpm)
    bounds = segment.section_windows(plan["pieces"], 96)
    out_dir = Path(args.out_dir) / Path(args.ticks).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"# {Path(args.ticks).stem}: {plan['segments']} sections, {len(bounds)} windows, "
          f"{plan['speed_changes']} speed changes")

    for name, modes in (("beam", "beam"), ("pattern", "pattern")):
        options = skeleton.SkeletonOptions(beam=args.beam)
        if modes == "pattern":
            options.mode = "pattern"
        signs, report = skeleton.layout(slots, gaps, options=options, bounds=bounds)
        row = evaluate(name, signs, slots, ticks, working, args.bpm, bounds, out_dir)
        print(
            f"{name:8s} twirl {row['twirls']:4d} far {row['far']:3d} total {row['total']:4d} "
            f"tiny {row['tiny']:3d} | step {row.get('centroid_step_median', 0):5.1f} "
            f"cov {row.get('coverage', 0):.2f} loop {row.get('loops', 0):2.0f} "
            f"rmax {row.get('radius_max', 0):4.0f} | drift {row['drift_us']:.2f}us {row['loader']}"
        )
        if report.get("trace"):
            patterns = [
                f"{item.get('phrase', '?')}:{item.get('pattern', '-')}"
                f"{'*' if item.get('tiles', 0) >= 24 else ''}"
                for item in report["trace"]
                if isinstance(item, dict)
            ]
            print("   patterns " + " ".join(patterns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
