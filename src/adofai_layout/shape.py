"""Shape metrics: what the drawing does, as opposed to what the timing does.

Every number here is read off a reloaded chart, never off the planner's intent.
That is deliberate: the planner's own bookkeeping agreed with itself while the
exported track circled 33 times, so the checks that matter live on the file.
"""

from __future__ import annotations

import math
from typing import Sequence

from .geometry import axis_error, heading_deltas, shallow_turn

__all__ = ["phrase_table", "loops", "frontier_coverage", "summary", "orthogonal_summary", "window_progress"]

OPENING_EDGES = 54
LOCAL_PROGRESS_SPANS = (6, 12, 16)


def local_progress(angle_data: Sequence[float], *, span: int = LOCAL_PROGRESS_SPANS[-1]) -> dict:
    """Count short stretches that fold back to within a quarter of their length."""
    points = _points(angle_data)
    advances = [math.dist(a, b) / span for a, b in zip(points, points[span:])]
    return {
        "low_progress_spans": sum(advance < 0.25 - 1e-9 for advance in advances),
        "mean_local_advance": round(sum(advances) / max(1, len(advances)), 4),
    }


def orthogonal_summary(angle_data: Sequence[float]) -> dict[str, int]:
    """Measure drawn edges only; the last heading has no outgoing edge."""
    edges = list(angle_data[:-1])
    turns = heading_deltas(edges)
    off_axis = [axis_error(angle) > 0.01 for angle in edges]
    shallow = [1 if turn > 0 else -1 if turn < 0 else 0 for turn in turns]
    shallow = [side if shallow_turn(abs(turn)) else 0 for side, turn in zip(shallow, turns)]
    return {
        "off_axis": sum(off_axis),
        "off_axis_opening": sum(off_axis[:OPENING_EDGES]),
        "straight_edges": sum(abs(turn) <= 1e-6 for turn in turns),
        "slanted_straight_edges": sum(off and abs(turn) <= 1e-6 for off, turn in zip(off_axis[1:], turns)),
        "shallow_arc_triples": sum(a != 0 and a == b == c for a, b, c in zip(shallow, shallow[1:], shallow[2:])),
    }


def window_progress(angle_data: Sequence[float], bounds: Sequence[tuple[int, int]]) -> dict[str, float]:
    """Mean forward displacement and backtracking on each window's own axis."""
    points = _points(angle_data)
    advance = []
    backtrack = []
    for start, end in bounds:
        if not 0 <= start < end < len(points):
            continue
        dx = points[end][0] - points[start][0]
        dy = points[end][1] - points[start][1]
        distance = math.hypot(dx, dy)
        advance.append(distance / (end - start))
        # A closed route has no net axis; measure reversals along its entry.
        if distance <= 1e-9:
            angle = math.radians(angle_data[start])
            ux, uy = math.cos(angle), math.sin(angle)
        else:
            ux, uy = dx / distance, dy / distance
        projections = [
            (x1 - x0) * ux + (y1 - y0) * uy
            for (x0, y0), (x1, y1) in zip(points[start:end], points[start + 1:end + 1])
        ]
        backtrack.append(sum(max(0, -p) for p in projections) / (end - start))
    return {
        "mean_window_advance": round(sum(advance) / max(1, len(advance)), 4),
        "mean_window_backtrack": round(sum(backtrack) / max(1, len(backtrack)), 4),
    }


def span_displacements(points: Sequence[tuple[float, float]], bounds: Sequence[tuple[int, int]]) -> list[dict]:
    """Measure net advance using the chart's axes, without rotating the excerpt."""
    return [
        {"first_edge": start + 1, "last_edge": end,
         "dx": round(points[end][0] - points[start][0], 4),
         "dy": round(points[end][1] - points[start][1], 4)}
        for start, end in bounds
    ]


def _points(angle_data: Sequence[float]) -> list[tuple[float, float]]:
    points = [(0.0, 0.0)]
    x = y = 0.0
    for angle in angle_data[:-1]:
        x += math.cos(math.radians(angle))
        y += math.sin(math.radians(angle))
        points.append((x, y))
    return points


def phrase_table(
    angle_data: Sequence[float], bounds: Sequence[tuple[int, int]]
) -> list[dict[str, float]]:
    """One row per phrase: length, net turn, how far it actually went, where it sat."""
    points = _points(angle_data)
    turns = heading_deltas(list(angle_data))
    rows: list[dict[str, float]] = []
    for start, end in bounds:
        if end <= start or end >= len(points):
            continue
        x0, y0 = points[start]
        x1, y1 = points[end - 1]
        sx = [p[0] for p in points[start:end]]
        sy = [p[1] for p in points[start:end]]
        rows.append(
            {
                "tiles": end - start,
                "net_turn": sum(turns[start:end]),
                "efficiency": math.dist((x0, y0), (x1, y1)) / max(1, end - start),
                "centroid_x": sum(sx) / len(sx),
                "centroid_y": sum(sy) / len(sy),
                "radius_start": math.hypot(x0, y0),
                "radius_end": math.hypot(x1, y1),
            }
        )
    return rows


def loops(
    angle_data: Sequence[float], min_span: int = 12, max_span: int = 40, net_turn: float = 300.0
) -> list[dict[str, float]]:
    """Windows that turn most of a circle and come back close to where they started."""
    points = _points(angle_data)
    turns = heading_deltas(list(angle_data))
    found: list[dict[str, float]] = []
    index = 0
    while index < len(turns) - min_span:
        total = 0.0
        hit = None
        for offset in range(min_span, min(max_span, len(turns) - index) + 1):
            total += turns[index + offset - 1]
            if abs(total) >= net_turn and math.dist(points[index], points[index + offset]) < 1.5:
                hit = (offset, total)
                break
        if hit is None:
            index += 1
            continue
        found.append({"start": float(index), "span": float(hit[0]), "net_turn": hit[1]})
        index += max(1, hit[0])
    return found


def frontier_coverage(angle_data: Sequence[float], cell: float = 2.0) -> float:
    """Share of visited cells that were new when the path first entered them.

    A path that keeps drawing in the same place re-enters cells it already owns;
    a path that composes keeps finding fresh ground. This is the cheapest proxy
    for "was the canvas used", and it is what the fixed-radius beam lost.
    """
    points = _points(angle_data)
    seen: set[tuple[int, int]] = set()
    fresh = 0
    for x, y in points:
        key = (int(math.floor(x / cell)), int(math.floor(y / cell)))
        if key not in seen:
            seen.add(key)
            fresh += 1
    return fresh / max(1, len(points))


def summary(
    angle_data: Sequence[float], bounds: Sequence[tuple[int, int]]
) -> dict[str, float]:
    rows = phrase_table(angle_data, bounds)
    if not rows:
        return {}
    lengths = sorted(row["tiles"] for row in rows)
    efficiency = sorted(row["efficiency"] for row in rows)
    net = sorted(abs(row["net_turn"]) for row in rows)
    steps = [
        math.dist(
            (rows[index - 1]["centroid_x"], rows[index - 1]["centroid_y"]),
            (rows[index]["centroid_x"], rows[index]["centroid_y"]),
        )
        for index in range(1, len(rows))
    ]
    radii = [math.hypot(x, y) for x, y in _points(angle_data)]
    middle = len(lengths) // 2
    return {
        "phrases": float(len(rows)),
        "phrase_tiles_median": float(lengths[middle]),
        "fragments": float(sum(1 for value in lengths if value < 4)),
        "efficiency_median": float(efficiency[len(efficiency) // 2]),
        "net_turn_median": float(net[len(net) // 2]),
        "centroid_step_median": float(sorted(steps)[len(steps) // 2]) if steps else 0.0,
        "radius_max": float(max(radii)),
        "radius_median": float(sorted(radii)[len(radii) // 2]),
        "loops": float(len(loops(angle_data))),
        "coverage": frontier_coverage(angle_data),
    }
