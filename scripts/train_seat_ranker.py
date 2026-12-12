"""Fit the seating ranker on the human chart, used as a teacher.

Only one human chart is available, so this is a weak first experiment and the
report says so: the ranker is trained and scored on windows of the same chart,
which cannot show transfer. What it *can* show is whether the feature set carries
any signal at all, and whether ordering plans by it beats the hand rule on the
two development charts.

Usage:
    py -3.12 scripts/train_seat_ranker.py --chart data/classic/First\\ Town\\ Of\\ This\\ Journey.adofai \
        --out models/seat_ranker.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout import seat_ranker  # noqa: E402
from adofai_layout.geometry import heading_deltas  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402
from adofai_layout.seat import Canvas, Plan  # noqa: E402


def window_plan(points, angles, start: int, end: int) -> Plan:
    segment_points = points[start : end + 1]
    cx = sum(p[0] for p in segment_points) / len(segment_points)
    cy = sum(p[1] for p in segment_points) / len(segment_points)
    dx = points[end][0] - points[start][0]
    dy = points[end][1] - points[start][1]
    heading = math.degrees(math.atan2(dy, dx)) if abs(dx) + abs(dy) > 1e-9 else angles[start]
    closed = math.dist(points[start], points[end]) < 0.25 * max(1, end - start)
    # The route vocabulary replaced the blueprint one: a plan is now per-tile
    # turns plus the displacement they add up to. A window's own drawing is the
    # positive: its turns are exactly the heading changes it makes.
    turns = tuple(
        angles[index] - angles[index - 1] for index in range(start + 1, end + 1)
    )
    offset = (points[end][0] - points[start][0], points[end][1] - points[start][1])
    return Plan(turns, offset, heading, angles[end - 1], (cx, cy), closed)


def perturb(plan: Plan, position, turn: float, scale: float) -> Plan:
    dx = plan.anchor[0] - position[0]
    dy = plan.anchor[1] - position[1]
    rad = math.radians(turn)
    ax = position[0] + (dx * math.cos(rad) - dy * math.sin(rad)) * scale
    ay = position[1] + (dx * math.sin(rad) + dy * math.cos(rad)) * scale
    offset = (ax - position[0], ay - position[1])
    return Plan(plan.turns, offset, plan.heading + turn, plan.exit + turn, (ax, ay), plan.closed)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chart", default="data/classic/First Town Of This Journey.adofai")
    parser.add_argument("--window", type=int, default=80)
    parser.add_argument("--out", default="models/seat_ranker.json")
    args = parser.parse_args()

    chart = load_chart(args.chart)
    angles = chart.angle_data
    points = [(0.0, 0.0)]
    x = y = 0.0
    for angle in angles[:-1]:
        x += math.cos(math.radians(angle))
        y += math.sin(math.radians(angle))
        points.append((x, y))

    pairs: list[tuple[list[float], list[float]]] = []
    windows = 0
    for start in range(0, len(points) - args.window - 1, args.window):
        end = start + args.window
        canvas = Canvas(cell=3.0)
        for index in range(start):
            canvas.used.add(
                (int(math.floor(points[index][0] / 3.0)), int(math.floor(points[index][1] / 3.0)))
            )
        context = {
            "position": points[start],
            "entry": angles[start],
            "radius": math.hypot(*points[start]),
            "tiles": float(end - start),
            "count": float(len(points)),
            "canvas": canvas,
            "straight": sum(1 for a, b in zip(angles[start:end], angles[start + 1 : end + 1]) if abs(a - b) < 1e-9)
            / max(1, end - start),
        }
        positive = window_plan(points, angles, start, end)
        positive_features = seat_ranker.features(positive, context)
        for turn, scale in ((90, 1.0), (-135, 1.0), (45, 0.6), (180, 1.4)):
            negative = perturb(positive, points[start], turn, scale)
            pairs.append((positive_features, seat_ranker.features(negative, context)))
        windows += 1

    weights = seat_ranker.train(pairs, epochs=600, lr=0.05, l2=1e-3)
    correct = 0
    for positive, negative in pairs:
        diff = [a - b for a, b in zip(positive, negative)]
        if sum(w * d for w, d in zip(weights, diff)) > 0.0:
            correct += 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "weights": weights,
                "window": args.window,
                "chart": args.chart,
                "windows": windows,
                "pairs": len(pairs),
                "pair_accuracy": round(correct / max(1, len(pairs)), 3),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"windows {windows}, pairs {len(pairs)}, pair accuracy {correct / max(1, len(pairs)):.3f}")
    print("weights", [round(w, 4) for w in weights])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
