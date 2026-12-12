"""One section replaced by a real straight run, under two suffix policies.

The 680 BPM "alternating" experiment was a different thing: at 90 degrees of play
rotation the track keeps turning the same way unless the sign flips, and a fixed
sign sequence pays a Twirl per tile. A straight run is 180 degrees of play
rotation - at a 44.118 ms gap that is 1360 BPM - and the parity is already what
it needs to be, so the section costs no Twirl at all.

Two suffixes, same prefix:

* `keep`  - keep every later tile's tempo and turn sequence, recompute the
            coordinates from the new exit, then re-measure the whole chart;
* `research` - hold the same prefix, then let the chain choose the later
            sections again from the new exit.

    py -3.12 scripts/straight_section.py --ticks data/ticks/first-town.txt --bpm 170 \
        --sections 367-398,701-732 --policies keep
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import audit, segment, seat_routes, shape, skeleton, speedplan, untangle  # noqa: E402
from adofai_layout.grid import Slot  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def straighten(slots: list[Slot], start: int, end: int, base_bpm: float) -> list[Slot]:
    """Set a section to 180 degrees of play rotation, i.e. a straight run.

    The multiplier is derived, not chosen: `rotation = gap * 3 * bpm / 1000`, so
    180 degrees at this gap is a specific tempo. Returns a new list.
    """
    out = list(slots)
    for index in range(start, end):
        rotation = out[index].rotation
        # Recover the gap from the rotation the planner chose at its own tempo.
        # `rotation = gap * 3 * bpm_effective / 1000`, and slot.multiplier is the
        # tempo relative to base, so gap = rotation * 1000 / (3 * base * multiplier).
        gap = rotation * 1000.0 / (3.0 * base_bpm * out[index].multiplier)
        multiplier = 180.0 * 1000.0 / (3.0 * gap * base_bpm)
        out[index] = Slot(180.0, 0.0, multiplier)
    return out


def straight_chart(working, base_bpm, slots, signs, ticks, name, out_dir: Path, bounds) -> dict:
    chart, _ = build_with_pause(working, base_bpm, presets=slots, signs=signs, pause_jump=4.0)
    path = export_chart(chart, out_dir / f"{name}.adofai")
    reloaded = load_chart(path)
    profile = untangle.crossing_profile(reloaded)
    drawing = shape.summary(reloaded.angle_data, bounds)
    return {
        "arm": name,
        "speeds": len(reloaded.speed_actions()),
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
    parser.add_argument("--sections", default="367-398,701-732")
    parser.add_argument("--policies", default="keep")
    parser.add_argument("--out-dir", default="output/straight-section")
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    gaps = [b - a for a, b in zip(working, working[1:])]
    slots, plan = speedplan.plan_sections(gaps, args.bpm)
    bounds = segment.section_windows(plan["pieces"], 96)
    options = skeleton.SkeletonOptions()
    # Same arm as `seat_routes_round --policies chain8-bucket`: the motif runs
    # inherit the alternating phase. Without this the baseline is 399 Twirls
    # instead of 507, and every comparison below is against the wrong chart.
    options.alternate_at = segment.motif_continuations(plan["motif_runs"])
    signs, report = seat_routes.layout_with_chain_beam(
        slots, gaps, options=options, bounds=bounds,
        width=12, keep=5, chain=8, frontier="bucket", preview=False,
    )
    out_dir = Path(args.out_dir) / Path(args.ticks).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    base = straight_chart(working, args.bpm, slots, signs, ticks, "baseline", out_dir, bounds)
    print(f"baseline speeds {base['speeds']} twirl {base['twirls']} "
          f"far/total/tiny {base['far']}/{base['total']}/{base['tiny']} "
          f"step {base['centroid_step_median']} rmax {base['radius_max']}")

    spans = []
    for part in args.sections.split(","):
        part = part.strip()
        if not part:
            continue
        low, high = part.split("-")
        spans.append((int(low), int(high)))
    for low, high in spans:
        start, end = low - 1, high
        changed = straighten(slots, start, end, args.bpm)
        for policy in [item.strip() for item in args.policies.split(",") if item.strip()]:
            name = f"straight-{low}-{high}-{policy}"
            if policy == "keep":
                picked = signs
            elif policy == "research":
                # The landed prefix is pinned tile by tile; everything from the
                # replaced section onward is chosen again from the new exit.
                pinned = skeleton.SkeletonOptions()
                pinned.alternate_at = options.alternate_at
                pinned.forced_signs = {index: signs[index] for index in range(start)}
                picked, _ = seat_routes.layout_with_chain_beam(
                    changed, gaps, options=pinned, bounds=bounds,
                    width=12, keep=5, chain=8, frontier="bucket", preview=False,
                )
            else:
                raise SystemExit(f"unknown policy: {policy}")
            row = straight_chart(
                working, args.bpm, changed, picked, ticks, name, out_dir, bounds
            )
            chart = load_chart(out_dir / f"{name}.adofai")
            inside = sum(1 for floor in chart.twirl_floors() if low <= floor <= high)
            print(f"{low}-{high} {policy:8s} speeds {row['speeds']} twirl {row['twirls']} "
                  f"(inside {inside}) far/total/tiny {row['far']}/{row['total']}/{row['tiny']} "
                  f"step {row['centroid_step_median']} rmax {row['radius_max']} "
                  f"drift {row['drift_us']}us {row['loader']}")
            row["section"] = [low, high]
            row["policy"] = policy
            row["twirls_inside"] = inside
            (out_dir / f"{name}.json").write_text(json.dumps(row, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
