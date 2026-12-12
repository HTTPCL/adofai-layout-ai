"""Change left/right choices without changing rhythm.

ADOFAI derives the travelled rotation of a tile from the absolute headings:

    rotation = 180 - (angle[i] - angle[i-1])      (twirl off)
    rotation = 180 + (angle[i] - angle[i-1])      (twirl on)

So turning one way costs `x` degrees and the other way costs `360 - x`. Flipping
a single tile's direction would therefore change its duration. But flipping a
*range* of tiles and toggling `Twirl` at both ends cancels out exactly:

    delta -> -delta,  twirl -> not twirl   ⇒   same rotation, same duration

That makes the left/right choice a genuinely free design variable at range
granularity: no `SetSpeed` compensation is needed, and every beat lands on the
same millisecond. This module implements exactly that operation and refuses to
return anything whose timing moved.
"""

from __future__ import annotations

import math

from .geometry import heading_deltas
from .model import Chart
from .timing import simulate_times


def _normalize(angle: float) -> float:
    value = math.fmod(angle, 360.0)
    if value < 0:
        value += 360.0
    return value


def flip_ranges(chart: Chart, ranges: list[tuple[int, int]]) -> Chart:
    """Mirror the turn direction of each half-open range of tiles.

    Ranges are tile indices into the heading chain: range (s, e) flips tiles
    s..e-1, i.e. the segments ending at those tiles. Adjacent ranges are merged
    so a single `Twirl` pair is emitted per contiguous run.
    """
    if chart.mid_twirl:
        raise ValueError("chart contains mid-spin (999) tiles")
    n = len(chart.angle_data)
    deltas = heading_deltas(chart.angle_data)
    if len(deltas) != n - 1:
        raise ValueError("angle sequence is not a linear heading chain")

    cleaned: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        start = max(0, int(start))
        end = min(len(deltas), int(end))
        if end <= start:
            continue
        if cleaned and start <= cleaned[-1][1]:
            cleaned[-1] = (cleaned[-1][0], max(cleaned[-1][1], end))
        else:
            cleaned.append((start, end))
    if not cleaned:
        return chart.clone()

    for start, end in cleaned:
        for index in range(start, end):
            deltas[index] = -deltas[index]

    angles = [_normalize(chart.angle_data[0])]
    for delta in deltas:
        angles.append(_normalize(angles[-1] + delta))

    out = chart.clone()
    out.angle_data = angles
    actions = [dict(action) for action in chart.actions]

    # What matters is the parity of Twirls on each floor, not their count. If a
    # boundary already carries a Twirl (from the original chart, or from an
    # earlier flip), appending a second one cancels it and silently reverses the
    # rest of the chart. So toggle: remove one when the parity is odd.
    twirl_index: dict[int, list[int]] = {}
    for index, action in enumerate(actions):
        if action.get("eventType") == "Twirl":
            try:
                floor = int(action.get("floor", 0))
            except (TypeError, ValueError):
                continue
            twirl_index.setdefault(floor, []).append(index)

    cancelled: set[int] = set()
    for start, end in cleaned:
        # Twirl on floor f affects the segment that ends at f, so a range of
        # segments s..e-1 is bracketed by floors s+1 and e+1.
        for floor in (start + 1, end + 1):
            if not 0 <= floor < n:
                continue
            live = [i for i in twirl_index.get(floor, []) if i not in cancelled]
            if live:
                cancelled.add(live[-1])
            else:
                actions.append({"floor": floor, "eventType": "Twirl"})
                twirl_index.setdefault(floor, []).append(len(actions) - 1)

    out.actions = [a for i, a in enumerate(actions) if i not in cancelled]

    before, _ = simulate_times(chart)
    after, _ = simulate_times(out)
    drift = max((abs(a - b) for a, b in zip(before, after)), default=0.0)
    if drift > 1e-6:
        raise ValueError(f"flip changed timing by {drift * 1000:.3f} ms")
    return out


def phrase_ranges(tile_count: int, phrase: int = 32) -> list[tuple[int, int]]:
    """Split a chart into consecutive candidate phrases."""
    total = max(0, tile_count - 1)
    return [(start, min(total, start + phrase)) for start in range(0, total, phrase)]
