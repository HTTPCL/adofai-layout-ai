import runpy
from itertools import accumulate
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from adofai_layout import audit, lane_layout, untangle
from adofai_layout.rhythm import build_with_pause


def test_compact_fold_progress_requires_the_actual_direction_and_preserves_gate_elsewhere(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    trial = runpy.run_path(str(scripts / "first_town_fold_trial.py"))
    grid = 60_000 / (170 * 24)
    units = [6, 6, 1, 5] * 8
    gaps = [unit * grid for unit in units]
    ticks = list(accumulate(gaps, initial=0))
    pairs = trial["spine_pattern"](gaps, grid)
    slots, sides = trial["fold_slots"](gaps, pairs, grid, 170, 30, 1)
    chart, _ = build_with_pause(ticks, 170, presets=slots, signs=sides, start_angle=180)
    assert audit.drift_ms(chart, ticks) < .001
    assert not lane_layout.tile_overlap_pairs(untangle.placed_points(chart))

    progress = trial["fold_progress"]
    full = (0, len(gaps))
    down = progress(chart.angle_data, [(*full, -1)])
    up = progress(chart.angle_data, [(*full, 1)])
    ordinary = progress(chart.angle_data, [])
    assert down["fold_directions_valid"] and down["fold_progress_windows"] > 0
    assert down["low_progress_spans"] == 0
    assert not up["fold_directions_valid"] and up["fold_progress_windows"] == 0
    assert up["low_progress_spans"] == ordinary["low_progress_spans"] == down["raw_low_progress_spans"]
