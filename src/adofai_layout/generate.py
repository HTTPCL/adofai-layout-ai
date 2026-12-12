"""Generate candidate charts from timestamps.

The generator chooses heading deltas (shape), then solves the SetSpeed
multipliers needed to keep the requested timestamps. It emits Twirl events to
select the fast rotation direction for left turns.
"""

from __future__ import annotations

import math
import random
from typing import Any

from .model import Chart
from .parser import DEFAULT_SETTINGS, normalize_angle
from .timing import intervals_ms, required_multipliers, rotation_for_delta, simulate_times


def _repeat_to_length(base: list[float], length: int) -> list[float]:
    if not base:
        return [0.0] * length
    return [base[i % len(base)] for i in range(length)]


def pattern_deltas(name: str, length: int, seed: int = 7) -> list[float]:
    name = name.lower()
    if name == "rosette":
        return _repeat_to_length([60.0, 60.0, -60.0], length)
    if name == "hexagon":
        return _repeat_to_length([60.0], length)
    if name == "square":
        return _repeat_to_length([90.0], length)
    if name == "square_wave":
        return _repeat_to_length([90.0, 90.0, -90.0, -90.0], length)
    if name == "star5":
        return _repeat_to_length([144.0], length)
    if name == "star8":
        return _repeat_to_length([135.0], length)
    if name == "random":
        rng = random.Random(seed)
        return [rng.choice([-120.0, -90.0, -60.0, 60.0, 90.0, 120.0]) for _ in range(length)]
    if name == "straight":
        return [0.0] * length
    raise ValueError(f"unknown pattern: {name}")


def make_timestamps(bpm: float, rotation_deg: float, segments: int, start_ms: float = 0.0) -> list[float]:
    dt = rotation_deg * 1000.0 / (3.0 * bpm)
    return [start_ms + i * dt for i in range(segments + 1)]


def timestamps_for_pattern(bpm: float, deltas: list[float], start_ms: float = 0.0) -> list[float]:
    times = [start_ms]
    for delta in deltas:
        rotation = rotation_for_delta(delta)
        times.append(times[-1] + rotation * 1000.0 / (3.0 * bpm))
    return times


def build_chart(
    timestamps_ms: list[float],
    bpm: float,
    pattern: str = "rosette",
    *,
    deltas: list[float] | None = None,
    start_angle: float = 0.0,
    song: str = "",
    author: str = "ADOFAI Layout AI",
    seed: int = 7,
) -> tuple[Chart, dict[str, Any]]:
    if len(timestamps_ms) < 2:
        raise ValueError("at least two timestamps are required")
    for a, b in zip(timestamps_ms, timestamps_ms[1:]):
        if b <= a:
            raise ValueError("timestamps must be strictly increasing")

    if deltas is None:
        deltas = pattern_deltas(pattern, len(timestamps_ms) - 1, seed=seed)
    else:
        deltas = [float(d) for d in deltas]
        if len(deltas) != len(timestamps_ms) - 1:
            raise ValueError("deltas length must equal len(timestamps) - 1")
        pattern = "custom"
    rotations = [rotation_for_delta(d) for d in deltas]
    required_bpms, multipliers = required_multipliers(rotations, timestamps_ms, bpm)

    angle_data = [normalize_angle(start_angle)]
    for delta in deltas:
        angle_data.append(normalize_angle(angle_data[-1] + delta))

    actions: list[dict[str, Any]] = []
    for i, multiplier in enumerate(multipliers):
        if abs(multiplier - 1.0) > 1e-9:
            actions.append(
                {
                    "floor": i + 1,
                    "eventType": "SetSpeed",
                    "speedType": "Multiplier",
                    "beatsPerMinute": 100,
                    "bpmMultiplier": round(multiplier, 8),
                    "angleOffset": 0,
                }
            )

    twirl = False
    for i, delta in enumerate(deltas):
        if abs(delta) < 1e-9:
            continue
        desired = delta < 0
        if desired != twirl:
            actions.append({"floor": i + 1, "eventType": "Twirl"})
            twirl = desired

    settings = dict(DEFAULT_SETTINGS)
    settings.update(
        {
            "song": song,
            "author": author,
            "bpm": bpm,
            "levelDesc": f"generated pattern={pattern}",
            "levelTags": "layout-ai,generated",
        }
    )
    chart = Chart(angle_data=angle_data, bpm=bpm, settings=settings, actions=actions)
    actual_times, actual_bpms = simulate_times(chart)
    errors = [abs(a - b) for a, b in zip(actual_times, timestamps_ms)]
    diagnostics = {
        "pattern": pattern,
        "segments": len(deltas),
        "target_timestamps_ms": timestamps_ms,
        "actual_timestamps_ms": [round(t, 6) for t in actual_times],
        "max_timing_error_ms": round(max(errors), 6) if errors else 0.0,
        "mean_timing_error_ms": round(sum(errors) / len(errors), 6) if errors else 0.0,
        "required_bpms": [round(v, 6) for v in required_bpms],
        "multipliers": [round(v, 8) for v in multipliers],
        "actual_bpms": [round(v, 6) for v in actual_bpms],
        "action_count": len(actions),
        "twirl_count": sum(1 for a in actions if a.get("eventType") == "Twirl"),
        "set_speed_count": sum(1 for a in actions if a.get("eventType") == "SetSpeed"),
    }
    return chart, diagnostics


def retime(chart: Chart, timestamps_ms: list[float]) -> tuple[Chart, dict[str, Any]]:
    """Re-solve speed multipliers for an existing angle sequence."""
    if len(timestamps_ms) != len(chart.angle_data):
        raise ValueError("timestamps length must equal angleData length")
    rotations = []
    twirls = chart.twirl_floors()
    twirl = 0 in twirls
    for i in range(1, len(chart.angle_data)):
        if i in twirls:
            twirl = not twirl
        rotation = chart.angle_data[i - 1] - chart.angle_data[i] + 180.0
        if twirl:
            rotation = -rotation
        rotation = math.fmod(rotation, 360.0)
        if rotation <= 1e-9:
            rotation += 360.0
        rotations.append(rotation)
    _, multipliers = required_multipliers(rotations, timestamps_ms, chart.bpm)
    actions = [a for a in chart.actions if a.get("eventType") != "SetSpeed"]
    for i, multiplier in enumerate(multipliers):
        if abs(multiplier - 1.0) > 1e-9:
            actions.append(
                {
                    "floor": i + 1,
                    "eventType": "SetSpeed",
                    "speedType": "Multiplier",
                    "beatsPerMinute": 100,
                    "bpmMultiplier": round(multiplier, 8),
                    "angleOffset": 0,
                }
            )
    out = chart.clone()
    out.actions = actions
    actual, _ = simulate_times(out)
    errors = [abs(a - b) for a, b in zip(actual, timestamps_ms)]
    return out, {
        "max_timing_error_ms": round(max(errors), 6) if errors else 0.0,
        "set_speed_count": sum(1 for a in actions if a.get("eventType") == "SetSpeed"),
    }
