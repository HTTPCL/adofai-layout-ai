"""Replay the First Town straight-spine experiment against the frozen v6 route."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from section_search import edge_span, ring_progress, shared_bounds, snapped

from adofai_layout import audit, lane_layout, shape, speedplan, untangle
from adofai_layout.geometry import heading_deltas
from adofai_layout.grid import Slot
from adofai_layout.loader_check import validate
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks
from adofai_layout.timing import intervals_ms, simulate_times


def spine_pattern(gaps, grid_ms):
    """Identify a six-tick backbone with occasional 1+5 subdivisions."""
    units = [round(gap / grid_ms) for gap in gaps]
    if any(abs(gap - unit * grid_ms) > 1e-5 for gap, unit in zip(gaps, units)):
        return None
    pairs = []
    index = 0
    while index < len(units):
        if units[index] == 6:
            index += 1
        elif units[index:index + 2] == [1, 5]:
            pairs.append(index)
            index += 2
        else:
            return None
    return pairs if len(pairs) >= 3 and units.count(6) >= 8 else None


def two_tempo_motif(gaps, pairs, grid_ms, base_bpm, policy):
    # At the spine tempo, 6 ticks play as 180°. Doubling the tempo only
    # during a 1+5 pair gives 60°/300° playback (opposite 120° bends).
    # Use actual gaps in every slot, not rounded rotations.
    spine_bpm = 60_000 / (6 * grid_ms)
    slots = [Slot(gap * .003 * spine_bpm, multiplier=spine_bpm / base_bpm) for gap in gaps]
    sides = [1] * len(gaps)
    side = 1
    for index, start in enumerate(pairs):
        if index and (policy == "alternate" or (policy == "groups" and start > pairs[index - 1] + 2)):
            side = -side
        for offset in range(2):
            gap = gaps[start + offset]
            slots[start + offset] = Slot(gap * .006 * spine_bpm, multiplier=2 * spine_bpm / base_bpm)
        sides[start:start + 2] = [side, -side]
    return slots, sides


def measure(path, ticks, bounds, horizontal, patterns, *, progress=shape.local_progress):
    chart = load_chart(path)
    points = untangle.placed_points(chart)
    turns = heading_deltas(chart.angle_data)
    spans = shape.span_displacements(points, horizontal)
    rings = ring_progress(chart, bounds, len(ticks) - 1)
    row = {
        "tiles": chart.tile_count,
        "drift_us": audit.drift_ms(chart, ticks) * 1000,
        "loader_errors": validate(path),
        "twirls": len(chart.twirl_floors()),
        "speeds": len(chart.speed_actions()),
        "crossings": len(untangle.crossing_pairs(chart)),
        "corner_clearance_pairs": len(lane_layout.clearance_pairs(points, lane_layout.CORNER_CLEARANCE)),
        "track_clearance_pairs": len(lane_layout.clearance_pairs(points, lane_layout.TRACK_CLEARANCE, min_gap=4)),
        "overlaps": len(lane_layout.tile_overlap_pairs(points)),
        "manual_events": sum(action.get("eventType") in {"Pause", "PositionTrack"} for action in chart.actions),
        **progress(chart.angle_data),
        **shape.orthogonal_summary(chart.angle_data),
        **rings,
        "horizontal_misses": [f"{span['first_edge']}–{span['last_edge']}" for span in spans
                              if not lane_layout.horizontal_landing(span["dx"], span["dy"],
                                                                    span["last_edge"] - span["first_edge"] + 1)],
        "motifs": [],
    }
    for (start, end, pairs), part in zip(patterns, shape.span_displacements(points, [(a, b) for a, b, _ in patterns])):
        ornament_indices = {start + index + offset for index in pairs for offset in range(2)}
        part["straight_backbone"] = sum(abs(turns[i]) < 1e-6 for i in range(start, end) if i not in ornament_indices)
        part["backbone_hits"] = end - start - len(ornament_indices)
        part["paired_return"] = sum(abs(turns[start + i] + turns[start + i + 1]) < 1e-6 for i in pairs)
        part["pair_count"] = len(pairs)
        row["motifs"].append(part)
    row["passed"] = (
        row["tiles"] == len(ticks) and math.isfinite(row["drift_us"]) and row["drift_us"] < 1
        and not chart.mid_twirl and row["on_ring"] == row["windows"]
        and not any(row[key] for key in (
            "loader_errors", "crossings", "corner_clearance_pairs", "track_clearance_pairs", "overlaps",
            "manual_events", "low_progress_spans", "shallow_arc_triples", "horizontal_misses",
        ))
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="frozen playable v6")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--horizontal", type=edge_span, action="append", required=True)
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    grid_ms = infer_grid(ticks)["grid_ms"]
    working = snapped(ticks)
    gaps = intervals_ms(working)
    baseline = load_chart(args.baseline)
    bpm = baseline.bpm
    if not gaps or any(gap <= 0 for gap in gaps) or any(end > len(gaps) for _, end in args.horizontal):
        parser.error("expected distinct increasing hits and in-range horizontal spans")
    _, plan = speedplan.plan_sections(gaps, bpm)
    bounds = shared_bounds(plan["pieces"])
    patterns = []
    for start, end in plan["pieces"]:
        pairs = spine_pattern(gaps[start:end], grid_ms)
        if pairs is not None and abs(math.remainder(baseline.angle_data[end] - baseline.angle_data[start], 360)) < 1e-6:
            patterns.append((start, end, pairs))
    if len(patterns) != 2:
        parser.error("expected two complete spine-pattern sections with unchanged headings at their exits")
    control = measure(args.baseline, ticks, bounds, args.horizontal, patterns)
    if not control["passed"]:
        parser.error(f"baseline failed validation: {control}")

    _, old_bpms = simulate_times(baseline)
    old_slots = [Slot(gap * .003 * tempo, multiplier=tempo / bpm) for gap, tempo in zip(gaps, old_bpms[1:], strict=True)]
    old_sides = [1 if turn >= 0 else -1 for turn in heading_deltas(baseline.angle_data)]
    spine_bpm = 60_000 / (6 * grid_ms)
    constant = []
    for start, end, _ in patterns:
        sub = gaps[start:end]
        routes = lane_layout.section_routes(sub, bpm, width=240, extra_bpms=(spine_bpm,), require_16_advance=True)
        route = next((r for r in routes if r.exit_quarter == 0 and abs(r.bpm - spine_bpm) < 1e-6), None)
        if route is None:
            parser.error(f"no constant-tempo trial for {start + 1}–{end}")
        constant.append((lane_layout.route_slots(route, sub, bpm), route.signs))

    arms = {
        "constant": ("constant", "constant"),
        "same-side": ("same", "same"),
        "alternate-each-pair": ("alternate", "alternate"),
        "alternate-groups": ("groups", "groups"),
        "hybrid-same-side": ("constant", "same"),
        "hybrid-groups": ("constant", "groups"),
    }
    report = {"baseline": control}
    with TemporaryDirectory() as temp:
        for name, policies in arms.items():
            slots, sides = old_slots.copy(), old_sides.copy()
            for i, ((start, end, pairs), policy) in enumerate(zip(patterns, policies)):
                replacement = (constant[i] if policy == "constant" else
                               two_tempo_motif(gaps[start:end], pairs, grid_ms, bpm, policy))
                slots[start:end], sides[start:end] = replacement
            chart, _ = build_with_pause(working, bpm, presets=slots, signs=sides, start_angle=baseline.angle_data[0])
            chart.settings = baseline.settings.copy()
            path = export_chart(chart, Path(temp) / f"{name}.adofai")
            row = report[name] = measure(path, ticks, bounds, args.horizontal, patterns)
            segments = [(0, patterns[0][0]), (patterns[0][1], patterns[1][0]), (patterns[1][1], len(gaps))]
            reloaded = load_chart(path)
            if any(abs(math.remainder(reloaded.angle_data[i] - baseline.angle_data[i], 360)) > 1e-6
                   for left, right in segments for i in range(left, right + 1)):
                row["passed"] = False
                row["seam_heading_changed"] = True
        # Prefer a complete recognizable pattern in the focus passage. Among
        # those, retain the backbone in both sections and use fewer tempo events.
        options = [name for name in arms if report[name]["passed"] and
                   report[name]["motifs"][-1]["paired_return"] == report[name]["motifs"][-1]["pair_count"]]
        if not options:
            raise ValueError(f"no trial preserves the focus motif and baseline geometry gates: {report}")
        winner = min(options, key=lambda name: (
            -sum(m["straight_backbone"] for m in report[name]["motifs"]),
            report[name]["speeds"], report[name]["twirls"],
        ))
        args.out_dir.mkdir(parents=True, exist_ok=True)
        dest = args.out_dir / "first-town-human-motif.adofai"
        data = (Path(temp) / f"{winner}.adofai").read_bytes()
        if not dest.exists():
            with dest.open("xb") as file:
                file.write(data)
        elif dest.read_bytes() != data:
            raise ValueError(f"refusing to replace existing delivery: {dest}")
    (args.out_dir / "trial.json").write_text(json.dumps({"winner": winner, "arms": report}, indent=2), encoding="utf-8")
    print(winner, dest, {key: report[winner][key] for key in ("tiles", "drift_us", "twirls", "speeds", "on_ring")})


if __name__ == "__main__":
    main()
