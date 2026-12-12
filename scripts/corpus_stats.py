"""Measure what a real chart looks like, so the generator can aim at it.

Taste is hard to state but the corpus states it implicitly: how often a chart
uses a Twirl, how rarely it holds a pause, how tightly it packs its path. These
numbers are the reference the builder is tuned against; `--side-pattern` and
`--pause-min-beats` are not arbitrary knobs, they are chosen to land inside the
band below.

    python scripts/corpus_stats.py data/good --out data/corpus_stats.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout.calibrate import chart_stats  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402


def stats(chart, source: str = "") -> dict:
    row = chart_stats(chart)
    row["source"] = source
    return row


def summarise(rows: list[dict]) -> dict:
    out = {"charts": len(rows)}
    for key in (
        "density",
        "twirl_per1000",
        "pause_per1000",
        "speed_per1000",
        "cross_per1000",
        "turn_share",
        "spread",
    ):
        values = sorted(row[key] for row in rows)
        out[key] = {
            "p25": round(values[len(values) // 4], 2),
            "median": round(statistics.median(values), 2),
            "p75": round(values[len(values) * 3 // 4], 2),
            "p90": round(values[int(len(values) * 0.9)], 2),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--out", default="data/corpus_stats.json")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    files = sorted(Path(args.root).glob("*.adofai"))
    if args.limit:
        files = files[: args.limit]
    rows: list[dict] = []
    for path in files:
        try:
            chart = load_chart(path)
        except Exception:
            continue
        if len(chart.angle_data) < 64:
            continue
        rows.append(stats(chart, path.name))

    payload = {"summary": summarise(rows), "charts": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
