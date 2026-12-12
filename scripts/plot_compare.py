"""Draw two layouts on the same axes so a before/after can be judged by eye.

Dark thin lines on a dark background read as a smudge at this scale, so the
canvas is light and the path is one solid colour. Crossings that span more than
`--min-gap` tiles are circled - those are the ones that read as "tangled".

    python scripts/plot_compare.py before.adofai after.adofai --out output/compare.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from adofai_layout import untangle  # noqa: E402
from adofai_layout.geometry import track_points  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402
from plot_path import Canvas  # noqa: E402

PAPER = (247, 247, 245)
INK = (58, 72, 96)
FAR = (214, 48, 40)
MARK = (240, 148, 24)


def paint(canvas: Canvas, chart, box, offset: int, width: int, min_gap: int) -> int:
    points = track_points(chart.angle_data)
    pairs = [(i, j) for i, j in untangle.crossing_pairs(chart) if j - i >= min_gap]
    minx, maxx, miny, maxy = box
    span = max(maxx - minx, maxy - miny) or 1.0
    scale = (width - 40) / span

    def to_px(point):
        return (
            int((point[0] - minx) * scale) + 20 + offset,
            width - 20 - int((point[1] - miny) * scale),
        )

    for index in range(len(points) - 1):
        canvas.line(*to_px(points[index]), *to_px(points[index + 1]), INK)

    for i, j in pairs:
        a, b = points[i], points[j]
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        cx, cy = to_px(mid)
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                ring = 20 <= dx * dx + dy * dy <= 30
                if ring:
                    canvas.dot(cx + dx, cy + dy, FAR)
    return len(pairs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=760)
    parser.add_argument("--gap", type=int, default=26)
    parser.add_argument("--min-gap", dest="min_gap", type=int, default=8)
    args = parser.parse_args()

    charts = [load_chart(args.before), load_chart(args.after)]
    tracks = [track_points(chart.angle_data) for chart in charts]
    xs = [p[0] for track in tracks for p in track]
    ys = [p[1] for track in tracks for p in track]
    box = (min(xs), max(xs), min(ys), max(ys))

    width = args.size
    canvas = Canvas(width * 2 + args.gap, width)
    canvas.pixels = bytearray(bytes(PAPER) * (canvas.width * canvas.height))
    far = []
    for index, chart in enumerate(charts):
        offset = index * (width + args.gap)
        far.append(paint(canvas, chart, box, offset, width, args.min_gap))
    for y in range(width):
        for x in range(width, width + args.gap):
            canvas.dot(x, y, (228, 228, 224))
    Path(args.out).write_bytes(canvas.png())
    print(f"far crossings: before {far[0]}, after {far[1]} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
