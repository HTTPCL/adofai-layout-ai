"""BDG snapshot validation and pseudo-press route-turn generation."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BDG_EXPORT_SCHEMA_VERSION = 1
MIN_EFFECTIVE_BPM = 20.0
MAX_EFFECTIVE_BPM = 4000.0
MAX_PLAY_ROTATION = 300.0


@dataclass(frozen=True)
class BDGMarkerGroup:
    beat: float
    time_ms: float
    bpm: float
    count: int


@dataclass(frozen=True)
class BDGExportRequest:
    groups: tuple[BDGMarkerGroup, ...]
    song: str = ""


@dataclass(frozen=True)
class ExpandedBDGInput:
    target_ticks_ms: list[float]
    original_hit_indices: list[int]
    pseudo_tile_indices: list[int]
    pseudo_tiles: list[dict[str, float | int]]
    bpm_by_tile: list[float]
    tail_extension_ms: float
    turn_adjustments: list[float]


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be a finite number")
    return result


def parse_bdg_request(data: object) -> BDGExportRequest:
    if not isinstance(data, dict):
        raise ValueError("request must be a JSON object")
    if data.get("schema_version") != BDG_EXPORT_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version: {data.get('schema_version')!r}")
    raw_groups = data.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("groups must contain at least one marker group")
    groups: list[BDGMarkerGroup] = []
    for index, row in enumerate(raw_groups):
        if not isinstance(row, dict):
            raise ValueError(f"groups[{index}] must be an object")
        beat = _finite_number(row.get("beat"), f"groups[{index}].beat")
        time_ms = _finite_number(row.get("time_ms"), f"groups[{index}].time_ms")
        bpm = _finite_number(row.get("bpm"), f"groups[{index}].bpm")
        count = row.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"groups[{index}].count must be a positive integer")
        if beat < 0 or time_ms < 0:
            raise ValueError(f"groups[{index}] beat and time_ms must be non-negative")
        if bpm <= 0:
            raise ValueError(f"groups[{index}].bpm must be positive")
        if groups and (beat <= groups[-1].beat or time_ms <= groups[-1].time_ms):
            raise ValueError("marker groups must be strictly increasing in beat and time")
        groups.append(BDGMarkerGroup(beat, time_ms, bpm, count))
    song = data.get("song", "")
    if not isinstance(song, str):
        raise ValueError("song must be a string")
    return BDGExportRequest(tuple(groups), song)


def base_pseudo_angle(bpm: float) -> float:
    """User-confirmed route-heading deflection, not playback rotation."""
    value = _finite_number(bpm, "bpm")
    if value <= 0:
        raise ValueError("bpm must be positive")
    return min(30.0, 15.0 + 0.125 * max(0.0, value - 60.0))


def expand_pseudo_presses(request: BDGExportRequest) -> ExpandedBDGInput:
    """Interleave N-1 pseudo tiles into each following source interval.

    Route turn is a geometric heading delta. Interval duration is independent;
    it is recovered later from the actual interval and the chosen tile rotation.
    """
    if len(request.groups) < 2:
        raise ValueError("at least two different ordinary marker positions are required")
    ticks: list[float] = [request.groups[0].time_ms]
    original_indices = [0]
    pseudo_indices: list[int] = []
    pseudo_tiles: list[dict[str, float | int]] = []
    bpm_by_tile: list[float] = [request.groups[0].bpm]
    turn_adjustments: list[float] = []

    for group_index, (group, next_group) in enumerate(zip(request.groups, request.groups[1:])):
        count = group.count
        interval = next_group.time_ms - group.time_ms
        sub_count = max(1, count)
        base_turn = base_pseudo_angle(group.bpm) / max(1, count - 1) if count > 1 else 0.0
        # Route turn is a geometry choice. Do not use it to fake a time fit:
        # shrinking the route turn moves playback rotation toward 180°, which
        # can require an even higher effective BPM for a fixed short interval.
        for ordinal in range(1, sub_count + 1):
            ticks.append(group.time_ms + interval * ordinal / sub_count)
            bpm_by_tile.append(group.bpm)
            if ordinal < sub_count:
                pseudo_indices.append(len(ticks) - 1)
                pseudo_tiles.append({
                    "group_index": group_index,
                    "ordinal": ordinal,
                    "requested_angle_deg": base_pseudo_angle(group.bpm) / max(1, count - 1),
                    "applied_angle_deg": base_turn,
                    "bpm": group.bpm,
                })
                turn_adjustments.append(base_turn)
            else:
                # The arrival at the next original hit compensates the inserted
                # route deflections and retains the original route endpoint.
                turn_adjustments.append(-base_turn * max(0, count - 1))
        original_indices.append(len(ticks) - 1)

    tail_extension_ms = 0.0
    last = request.groups[-1]
    if last.count > 1:
        angle = base_pseudo_angle(last.bpm) / (last.count - 1)
        interval_ms = 180.0 * 1000.0 / (3.0 * last.bpm)
        for ordinal in range(1, last.count):
            ticks.append(ticks[-1] + interval_ms)
            bpm_by_tile.append(last.bpm)
            pseudo_indices.append(len(ticks) - 1)
            pseudo_tiles.append({
                "group_index": len(request.groups) - 1,
                "ordinal": ordinal,
                "requested_angle_deg": angle,
                "applied_angle_deg": angle,
                "bpm": last.bpm,
            })
            turn_adjustments.append(angle)
        # There is no following original hit to absorb the counter-turn; append
        # it as a final tail tile so the pseudo motif remains geometrically closed.
        turn_adjustments.append(-angle * (last.count - 1))
        ticks.append(ticks[-1] + interval_ms)
        bpm_by_tile.append(last.bpm)
        tail_extension_ms = interval_ms * last.count

    if len(turn_adjustments) != len(ticks) - 1:
        raise AssertionError("internal route-turn schedule does not match expanded ticks")
    return ExpandedBDGInput(
        target_ticks_ms=ticks,
        original_hit_indices=original_indices,
        pseudo_tile_indices=pseudo_indices,
        pseudo_tiles=pseudo_tiles,
        bpm_by_tile=bpm_by_tile,
        tail_extension_ms=tail_extension_ms,
        turn_adjustments=turn_adjustments,
    )


def _rotation_for_turn(turn: float) -> float:
    # Without Twirl, a signed heading turn maps to the complementary playback
    # rotation. Keep it in the game's representable [0, 360) domain.
    rotation = (180.0 - turn) % 360.0
    if rotation < 1e-9:
        rotation = 360.0
    return rotation


def build_bdg_chart(request: BDGExportRequest, out_file: str | Path, *, seed: int = 7) -> dict[str, Any]:
    """Build and validate a route-adjusted chart; publish only after validation."""
    from .loader_check import validate
    from .model import Chart
    from .parser import dump_chart, parse_chart_text
    from .settings import default_settings
    from .timing import simulate_times

    expanded = expand_pseudo_presses(request)
    origin = expanded.target_ticks_ms[0]
    angles = [0.0]
    actions: list[dict[str, Any]] = []
    generated_bpms: list[float] = []
    for index, (turn, current, nxt) in enumerate(zip(
        expanded.turn_adjustments, expanded.target_ticks_ms, expanded.target_ticks_ms[1:]
    ), start=1):
        heading_turn = max(-179.999999, min(179.999999, turn))
        angles.append((angles[-1] + heading_turn) % 360.0)
        duration_ms = nxt - current
        rotation = _rotation_for_turn(heading_turn)
        bpm = rotation * 1000.0 / (3.0 * duration_ms)
        if not MIN_EFFECTIVE_BPM <= bpm <= MAX_EFFECTIVE_BPM or rotation > MAX_PLAY_ROTATION:
            raise ValueError(
                f"segment {index} cannot preserve its hit interval within ADOFAI limits "
                f"(rotation={rotation:.6g}°, BPM={bpm:.6g})"
            )
        generated_bpms.append(bpm)
        actions.append({"floor": index, "eventType": "SetSpeed", "speedType": "Bpm", "beatsPerMinute": bpm})

    chart = Chart(
        angle_data=angles,
        bpm=generated_bpms[0],
        settings=default_settings(bpm=generated_bpms[0], offset=round(origin, 3), song=request.song),
        actions=actions,
        decorations=[],
    )
    text = dump_chart(chart)
    problems = validate(text)
    if problems:
        raise ValueError("serialized chart failed validation: " + "; ".join(problems))
    reloaded, _ = parse_chart_text(text, source="<BDG export>")
    actual_times, actual_bpms = simulate_times(reloaded)
    expected = [tick - origin for tick in expanded.target_ticks_ms]
    if len(actual_times) != len(expected):
        raise ValueError("serialized chart tile count does not match expanded input")
    drift = max(abs(a - b) for a, b in zip(actual_times, expected, strict=True))
    if drift > 0.001:
        raise ValueError(f"serialized timing drift is {drift:.6f} ms (limit 0.001 ms)")

    output = Path(out_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    report_output = output.with_suffix(output.suffix + ".report.json")
    if output.exists() or report_output.exists():
        raise FileExistsError(f"refusing to overwrite existing output or report: {output}")
    temp_chart: str | None = None
    temp_report: str | None = None
    report = {
        "schema_version": BDG_EXPORT_SCHEMA_VERSION,
        "angle_formula": "min(30, 15 + 0.125 * max(0, bpm - 60))",
        "angle_semantics": "route heading turn; playback rotation is separately tempo-planned",
        "out": str(output.resolve()),
        "tiles": reloaded.tile_count,
        "original_hits": len(expanded.original_hit_indices),
        "pseudo_tiles": expanded.pseudo_tiles,
        "tail_extension_ms": expanded.tail_extension_ms,
        "original_hit_timing_drift_ms": drift,
        "generated_effective_bpm_range": [min(actual_bpms), max(actual_bpms)],
        "seed": seed,
    }
    chart_published = False
    report_published = False
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", dir=output.parent, delete=False, suffix=".adofai") as handle:
            handle.write(text)
            temp_chart = handle.name
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=output.parent, delete=False, suffix=".json") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            temp_report = handle.name
        os.link(temp_chart, output)
        chart_published = True
        os.link(temp_report, report_output)
        report_published = True
    except Exception:
        if chart_published:
            output.unlink(missing_ok=True)
        if report_published:
            report_output.unlink(missing_ok=True)
        raise
    finally:
        if temp_chart:
            Path(temp_chart).unlink(missing_ok=True)
        if temp_report:
            Path(temp_report).unlink(missing_ok=True)
    return report
