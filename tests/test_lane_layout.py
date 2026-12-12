from itertools import accumulate
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from adofai_layout import audit, lane_layout, shape, untangle
from adofai_layout.loader_check import validate
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause, read_ticks
from adofai_layout.timing import intervals_ms


def test_clearance_detects_a_fold_that_does_not_cross():
    points = [(0, 0), (3, 0), (4, 1), (4, 2), (3, 0.35), (0, 0.35)]
    assert (0, 4) not in lane_layout.clearance_pairs(points, .29, min_gap=4)
    assert lane_layout.clearance_pairs(points, .42, min_gap=4) == [(0, 4)]
    assert (0, 4) in lane_layout.tile_overlap_pairs(points)


@pytest.mark.parametrize("twirl_weight", [None, .65])
def test_first_town_motif_lands_on_horizontal_straight_without_retiming(tmp_path, twirl_weight):
    # Starts at the mixed passage that folded back in 613. The following
    # 32 equal intervals can be drawn as a single stroke at 1360 BPM.
    ticks_file = Path(__file__).resolve().parents[1] / "data/ticks/first-town.txt"
    if not ticks_file.exists():
        pytest.skip("third-party tick fixture is not distributed with the repository")
    ticks = read_ticks(str(ticks_file))[997:1169]
    grid_ms = 60_000 / (170 * 24)
    gaps = [round(gap / grid_ms) * grid_ms for gap in intervals_ms(ticks)]
    pieces = [(0, 139), (139, len(gaps))]
    slots, sides, trace = lane_layout.lay_sections(
        gaps, 170, pieces, width=120, chain=42, horizontal_spans=pieces, require_16_advance=True,
        twirl_weight=twirl_weight,
    )
    assert sides, trace
    assert trace["bpms"][-1] == pytest.approx(1360)
    chart, _ = build_with_pause(list(accumulate(gaps, initial=0.0)), 170, presets=slots, signs=sides)
    path = export_chart(chart, tmp_path / "first-town-handoff.adofai")
    assert not validate(path)
    reloaded = load_chart(path)
    assert len(reloaded.angle_data) == len(ticks)
    assert audit.drift_ms(reloaded, ticks) < .001
    assert len(reloaded.twirl_floors()) == trace["parity_switches_after_first_bend"]
    assert not shape.local_progress(reloaded.angle_data)["low_progress_spans"]
    points = untangle.placed_points(reloaded)
    assert not lane_layout.clearance_pairs(points, lane_layout.CORNER_CLEARANCE)
    assert not lane_layout.clearance_pairs(points, lane_layout.TRACK_CLEARANCE, min_gap=4)
    assert not lane_layout.tile_overlap_pairs(points)
    mixed, stroke = shape.span_displacements(points, pieces)
    assert abs(mixed["dx"]) > 65 and abs(mixed["dy"]) < 8
    assert abs(stroke["dx"]) == pytest.approx(32)
    assert stroke["dy"] == pytest.approx(0)
