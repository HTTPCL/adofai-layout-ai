"""Let a section change its plan, and let its neighbour change with it.

The 701-732 straight run is the case this exists for: alone it leaves three wide
crossings around floors 714-715 against 654-656, and those come from the entry
the section inherits, not from the straight run. Pinning the prefix one section
earlier (from 681) changes that entry and clears them - without unlocking the
whole chart.

A candidate is only adopted when the exported chart passes: far = 0, total and
tiny no worse than the baseline, drift <= 0.001 ms, loader clean. Everything else
falls back to the original arrangement, so a section that cannot find a passing
neighbour stays where it was.

    py -3.12 scripts/segment_negotiate.py --ticks data/ticks/first-town.txt --bpm 170 \
        --candidates "367-398:straight|701-732:straight@681" --out-dir output/segment-negotiation/v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adofai_layout import audit, segment, seat_routes, shape, skeleton, speedplan, untangle  # noqa: E402
from adofai_layout.grid import Slot  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks  # noqa: E402
from straight_section import snapped, straighten  # noqa: E402

#: Acceptance bar, in the order the plan states it.
MAX_DRIFT_US = 1.0


def parse_candidate(text: str) -> tuple[list[tuple[int, int, str]], int | None]:
    """`367-398:straight|701-732:straight@681` -> spans + negotiation floor."""
    spans: list[tuple[int, int, str]] = []
    negotiate: int | None = None
    if not text or text == "baseline":
        return spans, negotiate
    for part in text.split("|"):
        part = part.strip()
        if not part:
            continue
        body, _, at = part.partition("@")
        if at:
            negotiate = int(at)
        span, _, kind = body.partition(":")
        low, high = span.split("-")
        spans.append((int(low), int(high), kind or "straight"))
    return spans, negotiate


def build_case(
    working, ticks, base_bpm, slots, gaps, bounds, base_signs, spans, negotiate, out_dir, name
):
    changed = list(slots)
    patterns: dict[int, str] = {}
    pattern_spans: list[tuple[int, int, str]] = []
    for low, high, kind in spans:
        if kind == "straight":
            changed = straighten(changed, low - 1, high, base_bpm)
        elif kind == "repeat4":
            pattern_spans.append((low, high, "++--"))
        elif kind == "keep":
            continue
        else:
            raise SystemExit(f"unknown plan: {kind}")

    # No negotiation floor means "keep the landed suffix": change only this
    # section's tempo/rotation and rebuild the coordinates. Re-running the chain
    # without a pinned prefix is a different experiment (the whole suffix is
    # re-chosen), and it is not what a section plan promises.
    if negotiate is None and not patterns:
        signs = list(base_signs)
    else:
        options = skeleton.SkeletonOptions()
        options.alternate_at = segment.motif_continuations(
            speedplan.plan_sections(gaps, base_bpm)[1]["motif_runs"]
        )
        options.forced_patterns = patterns
        if negotiate is not None:
            # Pin the landed prefix tile by tile up to the negotiation floor; the
            # neighbour and everything after it are chosen again.
            options.forced_signs = {
                index: base_signs[index] for index in range(0, min(negotiate - 1, len(base_signs)))
            }
        signs, _ = seat_routes.layout_with_chain_beam(
            changed, gaps, options=options, bounds=bounds,
            width=12, keep=5, chain=8, frontier="bucket", preview=False,
        )
    # An arrangement is a side sequence for this section, written after the rest
    # of the chart has been decided. Forcing it inside the beam can make a tile
    # unreachable (a pattern wants a side the parity does not offer), and the
    # fallback then leaves the prefix short of the next section - the crash the
    # first version hit. Writing it here keeps the tile count exact and lets the
    # export recount the Twirls.
    signs = list(signs)
    for low, high, pattern in pattern_spans:
        for index in range(low - 1, min(high, len(signs))):
            signs[index] = 1 if pattern[(index - (low - 1)) % len(pattern)] == "+" else -1
    chart, _ = build_with_pause(working, base_bpm, presets=changed, signs=signs, pause_jump=4.0)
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
        "drift_us": round(audit.drift_ms(reloaded, ticks) * 1e3, 3),
        "loader": validate(path) or "ok",
        **{key: round(value, 2) for key, value in drawing.items()},
    }, signs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--candidates", default="baseline")
    parser.add_argument("--out-dir", default="output/segment-negotiation/v2")
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    gaps = [b - a for a, b in zip(working, working[1:])]
    slots, plan = speedplan.plan_sections(gaps, args.bpm)
    bounds = segment.section_windows(plan["pieces"], 96)
    out_dir = Path(args.out_dir) / Path(args.ticks).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    options = skeleton.SkeletonOptions()
    options.alternate_at = segment.motif_continuations(plan["motif_runs"])
    base_signs, _ = seat_routes.layout_with_chain_beam(
        slots, gaps, options=options, bounds=bounds,
        width=12, keep=5, chain=8, frontier="bucket", preview=False,
    )
    base, _ = build_case(
        working, ticks, args.bpm, slots, gaps, bounds, base_signs, [], None, out_dir, "baseline"
    )
    print(f"baseline speeds {base['speeds']} twirl {base['twirls']} "
          f"far/total/tiny {base['far']}/{base['total']}/{base['tiny']}")

    rows = []
    for raw in args.candidates.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        spans, negotiate = parse_candidate(raw)
        name = raw.replace("|", "+").replace(":", "_").replace("@", "at").replace("-", "")
        name = "cand-" + name[:60]
        row, _ = build_case(
            working, ticks, args.bpm, slots, gaps, bounds, base_signs, spans, negotiate, out_dir, name
        )
        passed = (
            row["far"] == 0
            and row["total"] <= base["total"]
            and row["tiny"] <= base["tiny"]
            and row["drift_us"] <= MAX_DRIFT_US
            and row["loader"] == "ok"
        )
        reasons = []
        if row["far"] > 0:
            reasons.append(f"far {row['far']}>0")
        if row["total"] > base["total"]:
            reasons.append(f"total {row['total']}>{base['total']}")
        if row["tiny"] > base["tiny"]:
            reasons.append(f"tiny {row['tiny']}>{base['tiny']}")
        if row["drift_us"] > MAX_DRIFT_US:
            reasons.append(f"drift {row['drift_us']}us")
        if row["loader"] != "ok":
            reasons.append("loader")
        row["candidate"] = raw
        row["passed"] = passed
        row["reasons"] = reasons
        rows.append(row)
        print(f"{raw or 'baseline':55s} speeds {row['speeds']:2d} twirl {row['twirls']:4d} "
              f"far/total/tiny {row['far']}/{row['total']}/{row['tiny']} "
              f"{'PASS' if passed else 'FAIL ' + ', '.join(reasons)}")

    # Only the first passing candidate replaces the plan; a failure is not a
    # reason to try something weaker silently.
    # Among the candidates that pass the bar, take the one that spends the
    # fewest Twirls; a section plan that passes but buys nothing is not a reason
    # to change the chart.
    passing = [row for row in rows if row["passed"]]
    chosen = min(passing, key=lambda row: (row["twirls"], row["total"])) if passing else None
    summary = {
        "baseline": base,
        "candidates": rows,
        "chosen": chosen["candidate"] if chosen else "baseline (fallback)",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nchosen: {summary['chosen']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
