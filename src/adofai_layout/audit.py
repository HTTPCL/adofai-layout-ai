"""Read an exported chart the way the game reads it, and compare with intent.

`build_with_pause` decides a geometric side per tile, then writes `angleData`
plus a `Twirl` on every floor that has to spin the long way. The game does the
opposite: it takes the angles and the Twirls and derives a rotation per tile.
The two views agree only if the side and the Twirl state were kept apart - and
when they are not, nothing else in the project notices. Timing still lands,
crossings still count, the file still loads; the track simply bends the other
way on every tile faster than a half turn.

This module is the closed loop. `read_turns` walks the exported chart exactly
like `timing.simulate_times` does, `compare` puts that next to what the planner
asked for, and the difference is a number that has to be zero.
"""

from __future__ import annotations

from typing import Any, Sequence

from .geometry import heading_deltas
from .model import Chart
from .timing import simulate_times


def _twirl_parity(chart: Chart) -> list[int]:
    """Twirl state per floor (1-based floors, index = floor - 1)."""
    count = len(chart.angle_data)
    parity = [1] * max(count, 1)
    toggles: dict[int, int] = {}
    for action in chart.actions:
        if not isinstance(action, dict) or action.get("eventType") != "Twirl":
            continue
        try:
            floor = int(action.get("floor", 0))
        except (TypeError, ValueError):
            continue
        toggles[floor] = toggles.get(floor, 0) + 1
    state = 1
    for floor in range(1, count + 1):
        if toggles.get(floor, 0) % 2:
            state = -state
        parity[floor - 1] = state
    return parity


def read_turns(chart: Chart) -> list[dict[str, float]]:
    """Per tile: the bend the player sees and the rotation the game plays.

    `turn` is `angleData[i] - angleData[i-1]`, taken the short way, which is the
    heading change of tile `i`; `rotation` is that turn folded back through the
    Twirl state, i.e. the number that decides the tile's duration.
    """
    deltas = heading_deltas(chart.angle_data)
    parity = _twirl_parity(chart)
    rows: list[dict[str, float]] = []
    for index, turn in enumerate(deltas):
        # The turn at `deltas[index]` is `angleData[index+1] - angleData[index]`,
        # which `timing.simulate_times` reads at floor `index + 1`; the Twirl the
        # generator writes for that same tile sits on floor `index + 1` too, i.e.
        # in slot `index` of a floor-1-indexed parity table.
        state = parity[index]
        rotation = 180.0 - turn if state > 0 else 180.0 + turn
        rotation %= 360.0
        if rotation <= 1e-9:
            rotation += 360.0
        rows.append({"tile": index + 1, "turn": turn, "rotation": rotation, "twirl": state})
    return rows


def compare(
    chart: Chart, slots: Sequence[Any], signs: Sequence[int], *, tolerance_deg: float = 1e-6
) -> dict[str, Any]:
    """Intent vs export, tile by tile.

    `slots[i].rotation` is the duration the rhythm demands and `signs[i]` the
    side the planner chose, so the intended bend is `signs[i] * |180 - rotation|`
    and the intended playback rotation is `slots[i].rotation` itself.

    The builder is allowed to mirror the *whole* chart when the opening tile's
    parity would otherwise need a Twirl on floor 1 - that is the same level,
    reflected - so both the asked-for sequence and its mirror are tried and
    `mirrored` says which one the file actually is.
    """
    rows = read_turns(chart)
    count = min(len(rows), len(slots), len(signs))
    if count == 0:
        return {"tiles": 0, "wrong_turn": 0, "wrong_rotation": 0, "mirrored": False}

    def scan(sequence: Sequence[int]) -> tuple[int, int, list[int]]:
        wrong_turn = 0
        straight_twirls = 0
        first_bad: list[int] = []
        for index in range(count):
            row = rows[index]
            slot = slots[index]
            sign = 1 if sequence[index] >= 0 else -1
            magnitude = abs(180.0 - slot.rotation)
            if abs(row["turn"] - sign * magnitude) > tolerance_deg:
                wrong_turn += 1
                if len(first_bad) < 20:
                    first_bad.append(index + 1)
            if magnitude <= 1e-9 and row["twirl"] < 0:
                straight_twirls += 1
        return wrong_turn, straight_twirls, first_bad

    asked = scan([1 if s >= 0 else -1 for s in signs])
    flipped = scan([-1 if s >= 0 else 1 for s in signs])
    mirrored = flipped[0] < asked[0] and any(abs(180.0 - slot.rotation) > 1e-9 for slot in slots[:count])
    chosen = flipped if mirrored else asked

    wrong_rotation = 0
    wrong_rotation_tiles: list[int] = []
    for index in range(count):
        if abs(rows[index]["rotation"] - slots[index].rotation) > 1e-6:
            wrong_rotation += 1
            if len(wrong_rotation_tiles) < 20:
                wrong_rotation_tiles.append(index + 1)
    return {
        "tiles": count,
        "wrong_turn": chosen[0],
        "wrong_turn_tiles": chosen[2],
        "wrong_rotation": wrong_rotation,
        "wrong_rotation_tiles": wrong_rotation_tiles,
        "straight_twirls": chosen[1],
        "mirrored": mirrored,
        "twirls": sum(1 for row in rows[:count] if row["twirl"] < 0),
        "twirl_events": sum(1 for a in chart.actions if a.get("eventType") == "Twirl"),
    }


def drift_ms(chart: Chart, ticks: Sequence[float]) -> float:
    """Worst per-tile timing error against the ticks the chart was built from.

    `simulate_times` is relative to the first tile, so the ticks are rebased the
    same way; the chart's `offset` setting is what puts them back on the song.
    """
    times, _ = simulate_times(chart)
    start = ticks[0]
    return max(
        (abs(time - (tick - start)) for time, tick in zip(times, ticks)), default=0.0
    )


__all__ = ["compare", "drift_ms", "read_turns"]
