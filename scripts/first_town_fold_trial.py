"""Test compact, alternating short-pair folds on the frozen First Town connector."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from first_town_connector_trial import HORIZONTAL, PATTERN_SPANS, finish_metrics
from first_town_motif_trial import measure, spine_pattern
from section_search import shared_bounds, snapped

from adofai_layout import lane_layout, speedplan, untangle
from adofai_layout.geometry import heading_deltas, track_points
from adofai_layout.grid import Slot
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause, infer_grid, read_ticks
from adofai_layout.timing import intervals_ms, simulate_times


def fold_slots(gaps, pairs, grid_ms, base_bpm, pitch, side):
    """Six ticks draw a row; 1+5 turns 180° onto the next row."""
    spine_bpm = 60_000 / (6 * grid_ms)
    slots = [Slot(gap * .003 * spine_bpm, multiplier=spine_bpm / base_bpm) for gap in gaps]
    sides = [1] * len(gaps)
    for start in pairs:
        for i, rotation in ((start, pitch), (start + 1, 180 - pitch)):
            slots[i] = Slot(rotation, multiplier=rotation / (gaps[i] * .003 * base_bpm))
            sides[i] = side
        side = -side
    return slots, sides


def fold_progress(angles, folds):
    """Keep the ordinary 16-edge gate except across verified compact rows.

    For windows crossing a handoff, add the signed contributions of each leg:
    the leftward connectors and the designated vertical direction of each fold.
    An inactive or backtracking fold does not qualify for the exception.
    """
    points = np.asarray(track_points(angles))
    edges = np.diff(points, axis=0)
    signed = -edges[:, 0].copy()
    in_fold = np.zeros(len(edges), dtype=int)
    folds_ok = True
    for start, end, direction in folds:
        leg = direction * edges[start:end, 1]
        signed[start:end] = leg
        in_fold[start:end] = 1
        folds_ok &= bool(min(leg) >= -1e-6 and leg.sum() >= 4 - 1e-6)
    distance = np.linalg.norm(points[16:] - points[:-16], axis=1)
    low = distance < 4 - 1e-8
    contacts = np.convolve(in_fold, np.ones(16, dtype=int), "valid") > 0
    advance = np.convolve(signed, np.ones(16), "valid")
    accepted = low & contacts & (advance >= 1.5 - 1e-6) & folds_ok
    return {
        "low_progress_spans": int(np.count_nonzero(low & ~accepted)),
        "fold_directions_valid": folds_ok,
        "raw_low_progress_spans": int(np.count_nonzero(low)),
        "fold_progress_windows": int(np.count_nonzero(accepted)),
        "min_signed_advance_in_fold_windows": round(float(min(advance[contacts])), 4) if contacts.any() else None,
        "mean_local_advance": round(float(distance.mean() / 16), 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    gaps = intervals_ms(working)
    grid_ms = infer_grid(ticks)["grid_ms"]
    baseline = load_chart(args.baseline)
    bpm = baseline.bpm
    if len(ticks) != 1875 or len(ticks) != baseline.tile_count or abs(bpm - 170) > 1e-6:
        parser.error("expected the frozen First Town hit series and connector chart")
    _, plan = speedplan.plan_sections(gaps, bpm)
    bounds = shared_bounds(plan["pieces"])
    patterns = [(a, b, spine_pattern(gaps[a:b], grid_ms)) for a, b in PATTERN_SPANS]
    if any(not pairs or len(pairs) % 2 for _, _, pairs in patterns):
        parser.error("expected two repeat sections with an even number of folds")
    control = finish_metrics(args.baseline, measure(args.baseline, ticks, bounds, HORIZONTAL, patterns), gaps)
    if not control["passed"]:
        parser.error("connector control failed its original gates")
    _, bpms = simulate_times(baseline)
    old_slots = [Slot(gap * .003 * tempo, multiplier=tempo / bpm) for gap, tempo in zip(gaps, bpms[1:], strict=True)]
    old_sides = [1 if turn >= 0 else -1 for turn in heading_deltas(baseline.angle_data)]
    # The old gate required the focus passage itself to head left. Its broader
    # phrase (1504–1666), the tail, and all other horizontal gates still apply.
    horizontal = tuple(span for span in HORIZONTAL if span != PATTERN_SPANS[-1])
    rows = []
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "fold.adofai"
        winner = None
        for pitch, sides in product((30, 45, 60), product((1, -1), repeat=len(patterns))):
            slots, signs = old_slots.copy(), old_sides.copy()
            for (a, b, pairs), side in zip(patterns, sides, strict=True):
                slots[a:b], signs[a:b] = fold_slots(gaps[a:b], pairs, grid_ms, bpm, pitch, side)
            chart, _ = build_with_pause(working, bpm, presets=slots, signs=signs, start_angle=baseline.angle_data[0])
            chart.settings = baseline.settings.copy()
            export_chart(chart, path)
            # The entry in this trial is west, so a positive first fold moves south.
            folds = [(a, b, -side) for (a, b, _), side in zip(patterns, sides, strict=True)]
            row = measure(path, ticks, bounds, horizontal, patterns, progress=lambda angles: fold_progress(angles, folds))
            finish_metrics(path, row, gaps)
            reloaded = load_chart(path)
            points = np.asarray(untangle.placed_points(reloaded))
            row["pitch_degrees"] = pitch
            row["vertical_directions"] = [direction for _, _, direction in folds]
            row["seam_clearance_048"] = len(lane_layout.clearance_pairs(points[1503:1667], .48, min_gap=4))
            row["seam_heading_changes"] = sum(
                abs(math.remainder(angle - previous, 360)) > 1e-6
                for i, (angle, previous) in enumerate(zip(reloaded.angle_data, baseline.angle_data, strict=True))
                if not any(a < i < b for a, b, _ in folds)
            )
            for (a, b, direction), motif in zip(folds, row["motifs"], strict=True):
                width, height = np.ptp(points[a:b + 1], axis=0)
                motif["footprint"] = [round(float(width), 4), round(float(height), 4)]
                row["passed"] &= (abs(motif["dx"]) < 1e-4 and width <= 10 and direction * motif["dy"] >= 4
                                  and motif["straight_backbone"] == motif["backbone_hits"])
            row["passed"] &= (row["fold_directions_valid"] and not row["seam_heading_changes"]
                              and not row["seam_clearance_048"])
            # Price tempo changes first, then sideways drift of the complete
            # horizontal phrase, then Twirls. All tested inputs stay in the log.
            row["selection_key"] = [row["speeds"], abs(row["spans"][-1]["dy"]), row["twirls"]]
            rows.append(row)
            if row["passed"] and (winner is None or row["selection_key"] < winner["selection_key"]):
                winner, data = row, path.read_bytes()
        if winner is None:
            raise ValueError("no compact pair passed the full-chart geometry checks")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / "first-town-human-fold.adofai"
    if not dest.exists():
        with dest.open("xb") as file:
            file.write(data)
    elif dest.read_bytes() != data:
        raise ValueError(f"refusing to replace existing delivery: {dest}")
    report = {"baseline": control, "candidates": rows, "winner": winner}
    (args.out_dir / "trial.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(dest, {key: winner[key] for key in ("vertical_directions", "selection_key", "fold_progress_windows", "drift_us")})


if __name__ == "__main__":
    main()
