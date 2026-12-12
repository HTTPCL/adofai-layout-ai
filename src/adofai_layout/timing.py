"""ADOFAI timing model.

The key relation is:

    milliseconds = rotation_degrees * 1000 / (3 * effective_bpm)

A SetSpeed event changes effective_bpm. The event applies to the segment that
ends at its floor. Twirl flips the planet's rotation direction for that segment.
"""

from __future__ import annotations

import math
from typing import Any

from .model import Chart


def _speed_value(action: dict[str, Any]) -> float | None:
    try:
        if action.get("speedType") == "Multiplier":
            value = float(action.get("bpmMultiplier", 1.0))
        else:
            value = float(action.get("beatsPerMinute", 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def simulate_times(chart: Chart) -> tuple[list[float], list[float]]:
    """Return per-tile cumulative milliseconds and effective BPM.

    Index 0 is the starting tile at time 0. Index i corresponds to the segment
    from tile i-1 to tile i, matching ADOFAI's TimeData convention.
    """
    n = len(chart.angle_data)
    if n == 0:
        return [], []

    times = [0.0] * n
    bpms = [float(chart.bpm)] * n

    speed_by_floor: dict[int, list[dict[str, Any]]] = {}
    # A Pause event fires when the planet steps onto its floor and holds it
    # there for `duration` beats. One pause beat is the time of a 180-degree
    # tile, i.e. 60000/bpm ms, so the delay is duration * 60000 / bpm. Because
    # the planet is held *on* floor f, it is the segment from f to f+1 that
    # grows, and rotation is untouched: a pause never changes the shape.
    #
    # Floors are 1-based: angleData[0] is floor 1, and floor `n` is the last
    # tile. That is why the lookup below is `i` and not `i - 1`. When it was
    # `i - 1`, every pause silently landed one tile early, which put a long
    # silence in front of a note that is actually dense.
    pause_by_floor: dict[int, float] = {}
    # Twirl is a toggle, and two Twirls on the same floor cancel out. Storing
    # floors in a set silently collapsed duplicates into a single toggle, which
    # flipped every following segment and made most of the chart's timing wrong.
    twirl_by_floor: dict[int, int] = {}
    for action in chart.actions:
        if not isinstance(action, dict):
            continue
        try:
            floor = int(action.get("floor", 0))
        except (TypeError, ValueError):
            continue
        if floor < 0 or floor >= n:
            continue
        if action.get("eventType") == "SetSpeed":
            speed_by_floor.setdefault(floor, []).append(action)
        elif action.get("eventType") == "Twirl":
            twirl_by_floor[floor] = twirl_by_floor.get(floor, 0) + 1
        elif action.get("eventType") == "Pause":
            try:
                beats = float(action.get("duration", 0.0))
            except (TypeError, ValueError):
                continue
            if math.isfinite(beats) and beats > 0:
                pause_by_floor[floor] = pause_by_floor.get(floor, 0.0) + beats

    current_bpm = float(chart.bpm)
    twirl = twirl_by_floor.get(0, 0) % 2 == 1
    for action in speed_by_floor.get(0, []):
        value = _speed_value(action)
        if value is not None:
            current_bpm = value if action.get("speedType") != "Multiplier" else current_bpm * value
    bpms[0] = current_bpm

    cumulative_ms = 0.0
    for i in range(1, n):
        for action in speed_by_floor.get(i, []):
            value = _speed_value(action)
            if value is None:
                continue
            if action.get("speedType") == "Multiplier":
                current_bpm *= value
            else:
                current_bpm = value
        if current_bpm <= 0 or not math.isfinite(current_bpm):
            current_bpm = float(chart.bpm)

        if twirl_by_floor.get(i, 0) % 2 == 1:
            twirl = not twirl

        rotation = chart.angle_data[i - 1] - chart.angle_data[i] + 180.0
        if twirl:
            rotation = -rotation
        rotation = math.fmod(rotation, 360.0)
        if rotation <= 1e-9:
            rotation += 360.0
        elif rotation > 360.0:
            rotation -= 360.0

        if i in chart.mid_twirl:
            rotation = 0.0

        bpms[i] = current_bpm
        cumulative_ms += rotation * 1000.0 / (3.0 * current_bpm)
        # Iteration i renders the move from floor i to floor i+1, which is the
        # segment a pause sitting on floor i stretches.
        pause_beats = pause_by_floor.get(i, 0.0)
        if pause_beats:
            cumulative_ms += pause_beats * 60000.0 / current_bpm
        times[i] = cumulative_ms

    return times, bpms


def intervals_ms(times_ms: list[float]) -> list[float]:
    return [times_ms[i] - times_ms[i - 1] for i in range(1, len(times_ms))]


def rotation_for_delta(delta_deg: float) -> float:
    """Rotation around a tile for a heading change of delta_deg.

    A straight line (delta 0) takes a 180-degree rotation; a 90-degree heading
    change takes 90 degrees. A 180-degree reversal takes a full 360 degrees.
    """
    delta = math.fmod(delta_deg, 360.0)
    if delta > 180.0:
        delta -= 360.0
    elif delta < -180.0:
        delta += 360.0
    rotation = 180.0 - abs(delta)
    if rotation <= 1e-9:
        rotation = 360.0
    return rotation


def required_bpm(rotation_deg: float, dt_ms: float) -> float:
    if dt_ms <= 0:
        raise ValueError("time interval must be positive")
    return rotation_deg * 1000.0 / (3.0 * dt_ms)


def required_multipliers(
    rotations: list[float], timestamps_ms: list[float], base_bpm: float
) -> tuple[list[float], list[float]]:
    """Return required effective BPM per segment and relative multipliers.

    multipliers[i] is the SetSpeed multiplier at floor i+1 relative to the
    previous segment's BPM.
    """
    if len(timestamps_ms) < 2:
        raise ValueError("at least two timestamps are required")
    if len(rotations) != len(timestamps_ms) - 1:
        raise ValueError("rotations must have len(timestamps)-1 entries")
    bpms: list[float] = []
    multipliers: list[float] = []
    previous = float(base_bpm)
    for rotation, t0, t1 in zip(rotations, timestamps_ms, timestamps_ms[1:]):
        bpm = required_bpm(rotation, t1 - t0)
        bpms.append(bpm)
        multipliers.append(bpm / previous)
        previous = bpm
    return bpms, multipliers
