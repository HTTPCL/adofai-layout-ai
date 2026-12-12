"""Compare whole-chart geometry and the same hit ranges in playable exports.

The inset tile strips are a clearance visualization, not the game's sprite
mesh. Keep all source floors between matching hits, including midspins.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from adofai_layout import audit, lane_layout, shape, untangle
from adofai_layout.parser import load_chart
from adofai_layout.rhythm import read_ticks
from adofai_layout.timing import simulate_times


def hit_floors(chart, ticks):
    times, _ = simulate_times(chart)
    floors = []
    for i, time in enumerate(times):
        if not floors or time - times[floors[-1]] > .5:
            floors.append(i)
    if len(floors) != len(ticks) or max(abs(times[i] - t) for i, t in zip(floors, ticks)) > .001:
        raise ValueError("chart does not match the input hits within 1 microsecond")
    return floors


def draw_strip(ax, points):
    edges = np.diff(points, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    unit = edges / np.maximum(lengths[:, None], 1e-12)
    across = lane_layout.TILE_HALF_WIDTH * np.column_stack((-unit[:, 1], unit[:, 0]))
    start = points[:-1] + lane_layout.TILE_INSET * edges
    end = points[1:] - lane_layout.TILE_INSET * edges
    tiles = np.stack((start + across, end + across, end - across, start - across), axis=1)
    ax.add_collection(PolyCollection(tiles, facecolors="#d8a143", edgecolors="#785321", linewidths=.35))
    ax.plot(*points.T, color="#785321", alpha=.45, linewidth=.45)


def compare(ticks, sources, spans, output, *, shared_scale=False):
    fig, axes = plt.subplots(len(spans) + 1, len(sources), squeeze=False,
                             figsize=(4.5 * len(sources), 2.8 * (len(spans) + 1)))
    report = {}
    for col, (label, path) in enumerate(sources):
        chart = load_chart(path)
        floors = hit_floors(chart, ticks)
        points = np.asarray(untangle.placed_points(chart))
        ax = axes[0, col]
        ax.plot(*points.T, lw=.7, color="#506b7f")
        ax.scatter(*points[[0, -1]].T, s=17, c=["#178249", "#b7252e"])
        ax.set_title(f"{label}: whole chart")
        row = report[label] = {
            "file": str(path), "tiles": len(points), "distinct_hits": len(floors),
            "twirls": len(chart.twirl_floors()), "set_speed": len(chart.speed_actions()),
            **untangle.profile_pairs(untangle.crossing_pairs(chart)),
            "excerpts": [],
        }
        if len(floors) == len(points):
            row.update(drift_us=audit.drift_ms(chart, ticks) * 1000, **shape.local_progress(chart.angle_data))
        for i, (start, end) in enumerate(spans, 1):
            left, right = floors[start - 1], floors[end]
            part = points[left:right + 1]
            dx, dy = part[-1] - part[0]
            angles = chart.angle_data[left:right + 1]
            row["excerpts"].append({
                "outgoing_edges": [start, end], "raw_floor_range": [left + 1, right + 1],
                "dx": round(float(dx), 2), "dy": round(float(dy), 2),
                "pairs_below_0.29": len(lane_layout.clearance_pairs(part, .29)),
                "separate_pairs_below_0.42": len(lane_layout.clearance_pairs(part, .42, min_gap=4)),
                "tile_strip_overlap_pairs": len(lane_layout.tile_overlap_pairs(part)),
                **shape.orthogonal_summary(angles),
            })
            ax = axes[i, col]
            draw_strip(ax, part)
            ax.scatter(*part[[0, -1]].T, s=15, c=["#178249", "#b7252e"])
            for hit in range(start, end + 1, max(16, (end - start) // 8)):
                ax.annotate(str(hit), points[floors[hit - 1]], xytext=(2, 4),
                            textcoords="offset points", fontsize=6, color="#184d71")
            ax.set_title(f"{start}–{end} | displacement ({dx:+.1f}, {dy:+.1f})", fontsize=9)
    if shared_scale:
        for row in axes:
            limits = [(ax.get_xlim(), ax.get_ylim()) for ax in row]
            width, height = (max(hi - lo for lo, hi in dimension) for dimension in zip(*limits))
            for ax, ((x0, x1), (y0, y1)) in zip(row, limits):
                ax.set_xlim((x0 + x1 - width) / 2, (x0 + x1 + width) / 2)
                ax.set_ylim((y0 + y1 - height) / 2, (y0 + y1 + height) / 2)
    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.suptitle("Hit-aligned layout comparison  •  tile strips are a visibility proxy")
    fig.tight_layout()
    fig.savefig(output.with_suffix(".png"), dpi=170)
    plt.close(fig)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--chart", nargs=2, action="append", required=True, metavar=("LABEL", "PATH"))
    parser.add_argument("--span", type=int, nargs=2, action="append", required=True, metavar=("FIRST", "LAST"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--shared-scale", action="store_true", help="use one scale per row across all charts")
    args = parser.parse_args()
    ticks = read_ticks(args.ticks)
    if any(not 1 <= start <= end < len(ticks) for start, end in args.span):
        parser.error("span must specify one-based outgoing edge numbers within the chart")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    compare(ticks, args.chart, args.span, args.out, shared_scale=args.shared_scale)


if __name__ == "__main__":
    main()
