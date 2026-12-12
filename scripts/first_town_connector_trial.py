"""Fit a vertical connector and two grouped motifs to the First Town route."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from first_town_motif_trial import measure, spine_pattern, two_tempo_motif
from section_search import shared_bounds, snapped

from adofai_layout import lane_layout, segment, shape, speedplan, untangle
from adofai_layout.geometry import heading_deltas
from adofai_layout.grid import Slot
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks
from adofai_layout.timing import intervals_ms, simulate_times


# Zero-based, half-open gap ranges. The three replacement banks steer the
# entry, main corner, and final handoff without changing the next straight.
CONNECTOR = (1314, 1503)
STROKE = (1503, 1535)
PATTERN_SPANS = ((1535, 1571), (1579, 1657))
TEMPLATES = ((1270, 1314, 1020, 0), (1378, 1483, 204, 3), (1483, 1503, 680, 0))
HORIZONTAL = (
    (74, 167), (74, 244), (167, 227), (227, 366), (366, 398),
    (575, 680), (575, 732), (700, 732), (700, 997), (732, 796),
    (796, 889), (889, 997), (997, 1136), (997, 1168), (1136, 1168),
    STROKE, (1503, 1666), (1535, 1874), PATTERN_SPANS[-1],
)
STRAIGHTS = ((366, 398), (700, 732), (1136, 1168), STROKE)
FOLDS = ((), (1, 2), (12, 13), (1, 2, 9, 10))  # zero-based short-pair IDs


def grouped_variant(gaps, pairs, grid_ms, bpm, folds=()):
    """Return-to-heading pairs, with optional paired half-turns as a variation."""
    slots, sides = two_tempo_motif(gaps, pairs, grid_ms, bpm, "same")
    spine_bpm = 60_000 / (6 * grid_ms)
    fold_sign = 1
    side = 1
    previous_end = None
    for pair_id, start in enumerate(pairs):
        if pair_id in folds:
            for i in (start, start + 1):
                slots[i] = Slot(gaps[i] * .003 * spine_bpm, multiplier=spine_bpm / bpm)
            sides[start:start + 2] = [fold_sign, fold_sign]
            fold_sign = -fold_sign
        else:
            if previous_end is not None and start > previous_end:
                side = -side
            sides[start:start + 2] = [side, -side]
        previous_end = start + 2
    return slots, sides


def finish_metrics(path, row, gaps):
    chart = load_chart(path)
    points = untangle.placed_points(chart)
    focus = (CONNECTOR, (1314, 1378), (1378, 1483), STROKE, *PATTERN_SPANS, (1503, 1666))
    row["spans"] = shape.span_displacements(points, focus)
    row["straight_strokes"] = sum(
        abs(abs(points[b][0] - points[a][0]) - 32) < 1e-6 and abs(points[b][1] - points[a][1]) < 1e-6
        for a, b in STRAIGHTS
    )
    turns = heading_deltas(chart.angle_data)
    _, bpms = simulate_times(chart)
    row["phase_breaks"] = sum(
        abs(turns[i] + turns[i - 1]) > segment.STEADY_TOLERANCE_MS * .003 * bpms[i + 1] + 1e-6
        for i in segment.motif_continuations(segment.steady_runs(gaps))
    )
    body, *legs = row["spans"][:3]
    row["vertical_connector"] = (
        body["dy"] <= -40 and abs(body["dx"]) <= .32 * abs(body["dy"])
        and all(leg["dy"] < 0 and abs(leg["dx"]) < abs(leg["dy"]) for leg in legs)
    )
    row["passed"] &= row["vertical_connector"] and not row["phase_breaks"] and row["straight_strokes"] == 4
    row["passed"] &= row["slanted_straight_edges"] <= 1
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    grid_ms = infer_grid(ticks)["grid_ms"]
    gaps = intervals_ms(working)
    baseline = load_chart(args.baseline)
    if baseline.tile_count != len(ticks) or len(gaps) != 1874:
        parser.error("expected the frozen First Town hit series and the previous motif chart")
    bpm = baseline.bpm
    _, plan = speedplan.plan_sections(gaps, bpm)
    bounds = shared_bounds(plan["pieces"])
    patterns = [(a, b, spine_pattern(gaps[a:b], grid_ms)) for a, b in PATTERN_SPANS]
    if any(pairs is None for _, _, pairs in patterns):
        parser.error("the expected First Town short-pair patterns did not match")
    protected = segment.motif_continuations(segment.steady_runs(gaps))
    _, bpms = simulate_times(baseline)
    old_slots = [Slot(gap * .003 * tempo, multiplier=tempo / bpm) for gap, tempo in zip(gaps, bpms[1:], strict=True)]
    old_sides = [1 if turn >= 0 else -1 for turn in heading_deltas(baseline.angle_data)]

    banks = []
    for a, b, tempo, exit_quarter in TEMPLATES:
        routes = lane_layout.section_routes(
            gaps[a:b], bpm, width=240, extra_bpms=(tempo,), twirl_weight=.65,
            alternate_at={i - a for i in protected if a < i < b}, require_16_advance=True,
        )
        bank = [r for r in routes if r.exit_quarter == exit_quarter and abs(r.bpm - tempo) < 1e-5]
        if not bank:
            parser.error(f"no template for {a + 1}–{b}")
        banks.append(bank)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "candidate.adofai"

        def evaluate(indices, folds):
            slots, sides = old_slots.copy(), old_sides.copy()
            for (a, b, _, _), bank, index in zip(TEMPLATES, banks, indices, strict=True):
                route = bank[index]
                slots[a:b] = lane_layout.route_slots(route, gaps[a:b], bpm)
                sides[a:b] = route.signs
            for interval, (a, b, pairs) in enumerate(patterns):
                slots[a:b], sides[a:b] = grouped_variant(gaps[a:b], pairs, grid_ms, bpm, folds if interval else ())
            chart, _ = build_with_pause(working, bpm, presets=slots, signs=sides, start_angle=baseline.angle_data[0])
            chart.settings = baseline.settings.copy()
            export_chart(chart, path)
            row = finish_metrics(path, measure(path, ticks, bounds, HORIZONTAL, patterns), gaps)
            row["template_indices"] = indices
            row["fold_pairs"] = [i + 1 for i in folds]
            row["passed"] &= all(
                abs(math.remainder(chart.angle_data[i] - baseline.angle_data[i], 360)) < 1e-6
                for a, b in ((0, 1270), (1503, 1535), (1571, 1579), (1657, len(gaps)))
                for i in range(a, b + 1)
            )
            return row

        connectors = [evaluate(indices, ()) for indices in product(*(range(len(bank)) for bank in banks))]
        candidates = [row for row in connectors if row["passed"]]
        if not candidates:
            raise ValueError("no connector passed the full-chart checks")
        # Keep the axis clear and prefer fewer extra Twirls among similar shapes.
        def connector_key(row):
            span = row["spans"][0]
            return abs(span["dx"] / span["dy"]) + .01 * row["twirls"]

        best = min(candidates, key=connector_key)
        variants = []
        for folds in FOLDS:
            row = evaluate(best["template_indices"], folds)
            variants.append((row, path.read_bytes()))
        # Trim tempo switches only if the near-horizontal group retains its
        # backbone, the full chart clears, and its net sideways drift is small.
        eligible = [(row, data) for row, data in variants if row["passed"] and abs(row["motifs"][-1]["dy"]) <= 2.1
                    and all(m["straight_backbone"] == m["backbone_hits"] for m in row["motifs"])]
        winner, data = min(eligible, key=lambda item: (item[0]["speeds"], item[0]["twirls"]))
        dest = args.out_dir / "first-town-human-connector.adofai"
        if not dest.exists():
            with dest.open("xb") as file:
                file.write(data)
        elif dest.read_bytes() != data:
            raise ValueError(f"refusing to replace existing delivery: {dest}")

    report = {
        "baseline": finish_metrics(args.baseline, measure(args.baseline, ticks, bounds, HORIZONTAL, patterns), gaps),
        "connectors": connectors, "motif_variants": [row for row, _ in variants], "winner": winner,
    }
    (args.out_dir / "trial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(dest, {key: winner[key] for key in ("twirls", "speeds", "on_ring", "drift_us", "fold_pairs", "spans")})


if __name__ == "__main__":
    main()
