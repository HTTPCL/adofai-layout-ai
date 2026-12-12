"""A tiny ranker that reads a rhythm summary and the canvas, and orders plans.

This is the "model" arm of the seating experiment, and it is deliberately small:
the question on the table is not whether a 1.5B model can draw, it is whether
*any* learned preference over (where to go, which way, how to hand over) beats a
hand rule. A linear pairwise model is the cheapest honest way to ask that; if it
cannot beat the rule, a bigger model has no head start to inherit.

Training signal comes from the human chart, used as a teacher: for each 80-tile
window take the window's own landing spot, net direction, handover heading and
whether it closes, then learn to rank that above perturbations of it. Features
are all frame-relative (angles against the entry heading, distance against the
phrase length, radius as a delta), because the absolute canvas differs between a
human chart and a generated one and would not transfer.

The ranker only *orders* proposals. It cannot invent a plan, so a bad model
costs beam runs, never correctness.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from .seat import Canvas, Plan

__all__ = ["features", "train", "load", "rank", "Ranker"]


def _wrap(degrees: float) -> float:
    value = math.fmod(degrees, 360.0)
    if value > 180.0:
        value -= 360.0
    elif value < -180.0:
        value += 360.0
    return value


def features(plan: Plan, context: dict[str, object]) -> list[float]:
    px, py = context["position"]  # type: ignore[misc]
    entry = math.radians(float(context["entry"]))
    radius_now = float(context["radius"])
    count = max(1.0, float(context["count"]))
    tiles = max(1.0, float(context["tiles"]))
    canvas: Canvas = context["canvas"]  # type: ignore[assignment]

    ax, ay = plan.anchor
    dx, dy = ax - px, ay - py
    distance = math.hypot(dx, dy)
    bearing = math.atan2(dy, dx)
    heading = math.radians(plan.heading)
    exit_heading = math.radians(plan.exit)

    density = canvas.density(plan.anchor, 3.0)
    cell_x = int(math.floor(ax / canvas.cell))
    cell_y = int(math.floor(ay / canvas.cell))
    room = sum(
        1
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        if (cell_x + ox, cell_y + oy) not in canvas.used
    )

    return [
        1.0,
        math.cos(entry - bearing),
        math.sin(entry - bearing),
        distance / tiles,
        (math.hypot(ax, ay) - radius_now) / (4.2 * math.sqrt(count)),
        math.cos(entry - heading),
        math.sin(entry - heading),
        math.cos(entry - exit_heading),
        math.sin(entry - exit_heading),
        abs(_wrap(plan.heading - plan.exit)) / 45.0,
        float(plan.closed),
        density / (1.0 + 0.05 * tiles),
        room / 4.0,
        float(context.get("straight", 0.0)),
        tiles / 96.0,
    ]


class Ranker:
    def __init__(self, weights: Sequence[float]) -> None:
        self.weights = list(weights)

    def score(self, plan: Plan, context: dict[str, object]) -> float:
        return sum(w * x for w, x in zip(self.weights, features(plan, context)))

    def rank(self, plans: list[Plan], context: dict[str, object]) -> list[Plan]:
        return sorted(plans, key=lambda plan: -self.score(plan, context))


def _sigmoid(value: float) -> float:
    if value > 30.0:
        return 1.0
    if value < -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-value))


def train(
    pairs: Sequence[tuple[Sequence[float], Sequence[float]]],
    *,
    epochs: int = 400,
    lr: float = 0.05,
    l2: float = 1e-3,
) -> list[float]:
    """Pairwise logistic regression: push the human plan above its perturbation."""
    if not pairs:
        raise ValueError("no pairs")
    width = len(pairs[0][0])
    weights = [0.0] * width
    for _epoch in range(epochs):
        gradient = [0.0] * width
        for positive, negative in pairs:
            diff = [a - b for a, b in zip(positive, negative)]
            margin = sum(w * d for w, d in zip(weights, diff))
            step = (1.0 - _sigmoid(margin)) / len(pairs)
            for index in range(width):
                gradient[index] -= step * diff[index]
        for index in range(1, width):
            gradient[index] += l2 * weights[index]
        weights = [w - lr * g for w, g in zip(weights, gradient)]
    return weights


def load(path: str | Path) -> Ranker | None:
    file = Path(path)
    if not file.exists():
        return None
    payload = json.loads(file.read_text(encoding="utf-8"))
    return Ranker(payload["weights"])


def rank(ranker: Ranker | None):
    """Adapter with the signature `seat.layout_with_plans` expects."""
    if ranker is None:
        return None

    def _sort(plans: list[Plan], context: dict[str, object]) -> list[Plan]:
        return ranker.rank(plans, context)

    return _sort
