"""Pull the hit timestamps out of a chart so they can be re-laid-out.

A chart's timing is the one thing worth keeping: the rotation each tile is
allowed to take is fixed by the gap before it, so feeding these numbers back
into `build_with_pause` reproduces the rhythm exactly while throwing away the
old geometry.

Two details matter. Charts in the wild contain duplicate timestamps - two tiles
that land on the same millisecond - and `read_ticks` refuses a non-increasing
list, so they are merged here and counted, never silently dropped. And a chart
that changes speed has its own internal beat, so the numbers are true
milliseconds, not beats.

    python scripts/extract_ticks.py data/classic/"First Town Of This Journey.adofai" \
        --out data/ticks/first-town.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout.parser import load_chart  # noqa: E402
from adofai_layout.rhythm import infer_grid  # noqa: E402
from adofai_layout.timing import simulate_times  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("chart")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--merge-ms",
        dest="merge_ms",
        type=float,
        default=0.5,
        help="timestamps closer than this are treated as one hit",
    )
    args = parser.parse_args()

    chart = load_chart(args.chart)
    times, _ = simulate_times(chart)

    kept: list[float] = []
    merged = 0
    for value in times:
        if kept and value - kept[-1] <= args.merge_ms:
            merged += 1
            continue
        kept.append(value)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(f"{value:.3f}" for value in kept) + "\n", encoding="utf-8")

    grid = infer_grid(kept)
    gaps = [b - a for a, b in zip(kept, kept[1:])]
    report = {
        "source": str(Path(args.chart).resolve()),
        "tiles_in_chart": len(chart.angle_data),
        "ticks_written": len(kept),
        "merged_duplicates": merged,
        "duration_s": round(kept[-1] / 1000.0, 3),
        "bpm": chart.bpm,
        "grid_ms": round(grid["grid_ms"], 4),
        "grid_bpm": round(grid["bpm"], 3),
        "gap_units_histogram": {},
        "speed_events_in_source": sum(
            1 for a in chart.actions if a.get("eventType") == "SetSpeed"
        ),
        "twirls_in_source": sum(1 for a in chart.actions if a.get("eventType") == "Twirl"),
    }
    histogram: dict[int, int] = {}
    for gap in gaps:
        units = round(gap / grid["grid_ms"])
        histogram[units] = histogram.get(units, 0) + 1
    report["gap_units_histogram"] = dict(sorted(histogram.items())[:14])

    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
