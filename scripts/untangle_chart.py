"""Untangle a finished chart without touching its timing.

`untangle` (see `adofai_layout.untangle`) mirrors the arc that carries one part
of the track across another part far away. It never changes a rotation, only
which side a range of turns bends to, so every tile keeps its exact duration and
the chart still lands on the same milliseconds.

    python scripts/untangle_chart.py output/ticks-order/chart.adofai --out output/ticks-untangled
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout import calibrate, untangle  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.render import save_ab_svg  # noqa: E402
from adofai_layout.timing import simulate_times  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chart")
    parser.add_argument("--out", required=True)
    parser.add_argument("--min-gap", dest="min_gap", type=int, default=untangle.DEFAULT_MIN_GAP)
    parser.add_argument("--passes", type=int, default=24)
    parser.add_argument("--budget", type=int, default=400)
    parser.add_argument("--tiles", type=int, default=300)
    parser.add_argument(
        "--pause-jump",
        dest="pause_jump",
        type=float,
        default=4.0,
        help="offset the track this far right after each Pause (0 disables)",
    )
    args = parser.parse_args()

    source = load_chart(args.chart)
    fixed, info = untangle.untangle(
        source, min_gap=args.min_gap, passes=args.passes, budget=args.budget
    )

    if args.pause_jump:
        from adofai_layout.rhythm import insert_pause_jumps

        fixed, jumps = insert_pause_jumps(fixed, magnitude=args.pause_jump)
    else:
        jumps = []

    before, _ = simulate_times(source)
    after, _ = simulate_times(fixed)
    drift = max((abs(a - b) for a, b in zip(before, after)), default=0.0)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_chart(fixed, out / "chart.adofai")
    save_ab_svg(fixed, str(out / "final.svg"), title="untangled", tiles=args.tiles)

    report = {
        "source": str(Path(args.chart).resolve()),
        "tiles": len(fixed.angle_data),
        "timing_drift_ms": drift,
        "crossings": {"before": info["before"], "after": info["after"]},
        "profile": {
            "before": untangle.crossing_profile(source),
            "after": untangle.crossing_profile(fixed),
        },
        "tilted_tiles": {"before": untangle.tilt_tiles(source), "after": untangle.tilt_tiles(fixed)},
        "spread": round(calibrate.spread(fixed), 3),
        "twirls": sum(1 for a in fixed.actions if a.get("eventType") == "Twirl"),
        "pause_jumps": jumps,
        "edits": info["edits"],
        "evaluations": info["evaluations"],
        "out": str(out.resolve()),
    }
    (out / "untangle.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(untangle.report(source, fixed, info))
    print(f"timing drift {drift:.9f} ms, wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
