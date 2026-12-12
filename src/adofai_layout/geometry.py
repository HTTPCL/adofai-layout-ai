"""Track geometry, self-intersection and symmetry metrics."""

from __future__ import annotations

import math
from typing import Iterable

Point = tuple[float, float]


def track_points(angle_data: Iterable[float], step: float = 1.0) -> list[Point]:
    """Turtle-walk the chart using each angleData value as a heading."""
    angles = list(angle_data)
    if not angles:
        return []
    points: list[Point] = [(0.0, 0.0)]
    x = y = 0.0
    for angle in angles[:-1]:
        rad = math.radians(angle)
        x += step * math.cos(rad)
        y += step * math.sin(rad)
        points.append((x, y))
    return points


def path_length(points: list[Point]) -> float:
    return sum(math.dist(points[i - 1], points[i]) for i in range(1, len(points)))


def closure_error(points: list[Point]) -> float:
    length = path_length(points)
    if length <= 0:
        return 0.0
    return math.dist(points[0], points[-1]) / length


def _cross(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: Point, b: Point, p: Point, eps: float = 1e-9) -> bool:
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
        and abs(_cross(a, b, p)) <= eps
    )


def _segment_intersection(
    p1: Point, p2: Point, p3: Point, p4: Point, eps: float = 1e-9
) -> Point | None:
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)

    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    ):
        # Proper crossing. Solve p1 + t(p2-p1) = p3 + u(p4-p3).
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) <= eps:
            return None
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))

    # Collinear overlap: report the first shared endpoint as an intersection.
    if abs(d1) <= eps and _on_segment(p3, p4, p1):
        return p1
    if abs(d2) <= eps and _on_segment(p3, p4, p2):
        return p2
    if abs(d3) <= eps and _on_segment(p1, p2, p3):
        return p3
    if abs(d4) <= eps and _on_segment(p1, p2, p4):
        return p4
    return None


def self_intersections(points: list[Point], eps: float = 1e-7) -> list[dict[str, float]]:
    """Find intersections between non-adjacent segments."""
    if len(points) < 4:
        return []
    segments = [(points[i], points[i + 1]) for i in range(len(points) - 1)]
    out: list[dict[str, float]] = []
    for i in range(len(segments)):
        a1, a2 = segments[i]
        for j in range(i + 2, len(segments)):
            b1, b2 = segments[j]
            # First and last segments meet at the closure point; they are adjacent.
            if i == 0 and j == len(segments) - 1 and math.dist(points[0], points[-1]) <= eps:
                continue
            if (
                math.dist(a1, b1) <= eps
                or math.dist(a1, b2) <= eps
                or math.dist(a2, b1) <= eps
                or math.dist(a2, b2) <= eps
            ):
                continue
            hit = _segment_intersection(a1, a2, b1, b2)
            if hit is not None:
                out.append({"i": i, "j": j, "x": hit[0], "y": hit[1]})
    return out


def _nearest_distance(point: Point, cloud: list[Point]) -> float:
    return min(math.dist(point, other) for other in cloud)


def symmetry(points: list[Point]) -> dict[str, float | int | str]:
    """Best rotational or mirror symmetry score.

    Score is 1 - mean nearest-neighbour error / (2 * RMS radius), clamped to
    [0, 1]. It is a proxy, not a proof of exact symmetry.
    """
    if len(points) < 4:
        return {"kind": "none", "order": 0, "score": 0.0}
    cx = sum(p[0] for p in points) / len(points)
    cy = sum(p[1] for p in points) / len(points)
    centered = [(p[0] - cx, p[1] - cy) for p in points]
    rms = math.sqrt(sum(x * x + y * y for x, y in centered) / len(centered))
    if rms <= 1e-9:
        return {"kind": "point", "order": 0, "score": 1.0}

    best = {"kind": "none", "order": 0, "score": 0.0}
    for order in range(2, 9):
        angle = 2.0 * math.pi / order
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rotated = [
            (x * cos_a - y * sin_a, x * sin_a + y * cos_a) for x, y in centered
        ]
        original = [(x, y) for x, y in centered]
        mean_error = sum(_nearest_distance(p, original) for p in rotated) / len(rotated)
        score = max(0.0, min(1.0, 1.0 - mean_error / (2.0 * rms)))
        if score > best["score"]:
            best = {"kind": "rotation", "order": order, "score": score}

    mirrored = [(-x, y) for x, y in centered]
    original = [(x, y) for x, y in centered]
    mean_error = sum(_nearest_distance(p, original) for p in mirrored) / len(mirrored)
    score = max(0.0, min(1.0, 1.0 - mean_error / (2.0 * rms)))
    if score > best["score"]:
        best = {"kind": "mirror", "order": 1, "score": score}

    return best


def axis_error(heading: float) -> float:
    """Degrees to the nearest horizontal or vertical heading."""
    return abs(math.remainder(heading, 90.0))


def shallow_turn(bend: float) -> bool:
    """A nonstraight, sub-right-angle turn (with numerical slack)."""
    return 1e-6 < bend < 90.0 - 1e-6


def heading_deltas(angle_data: list[float]) -> list[float]:
    out: list[float] = []
    for i in range(1, len(angle_data)):
        delta = math.fmod(angle_data[i] - angle_data[i - 1], 360.0)
        if delta > 180.0:
            delta -= 360.0
        elif delta < -180.0:
            delta += 360.0
        out.append(delta)
    return out
