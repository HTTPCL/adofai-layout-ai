"""Put two finished charts side by side on the numbers that decide quality."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout import calibrate, untangle  # noqa: E402
from adofai_layout.geometry import track_points  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402


def row(name: str, chart) -> dict:
    points = track_points(chart.angle_data)
    n = len(points)
    length = sum(math.dist(points[i - 1], points[i]) for i in range(1, n))
    twirls = sum(1 for a in chart.actions if a.get("eventType") == "Twirl")
    pauses = sum(1 for a in chart.actions if a.get("eventType") == "Pause")
    speeds = sum(1 for a in chart.actions if a.get("eventType") == "SetSpeed")
    profile = untangle.crossing_profile(chart)
    return {
        "name": name,
        "tiles": n,
        "cross": profile["total"],
        "tiny": profile["tiny"],
        "short": profile["short"],
        "far": profile["far"],
        "widest": profile["widest"],
        "twirl": round(twirls * 1000 / max(1, n)),
        "pauses": pauses,
        "speeds": speeds,
        "tilt": untangle.tilt_tiles(chart),
        "spread": round(calibrate.spread(chart), 2),
        "direct": round(math.dist(points[0], points[-1]) / length, 3) if length else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("charts", nargs="+", help="path[=label] pairs")
    args = parser.parse_args()

    rows = []
    for item in args.charts:
        path, _, label = item.partition("=")
        rows.append(row(label or Path(path).stem, load_chart(path)))

    columns = ["tiles", "cross", "tiny", "short", "far", "widest", "twirl", "pauses", "speeds", "tilt", "spread", "direct"]
    print(f"{'chart':22s}" + "".join(f"{c:>8s}" for c in columns))
    for data in rows:
        print(f"{data['name']:22s}" + "".join(f"{data[c]:>8}" for c in columns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
