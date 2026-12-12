from itertools import accumulate

import pytest

from adofai_layout import audit, seat_routes, section_plans, shape, skeleton
from adofai_layout.geometry import axis_error, heading_deltas, track_points
from adofai_layout.grid import Slot
from adofai_layout.loader_check import validate
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause


@pytest.mark.parametrize(
    ("layout", "split"),
    [(skeleton.layout, 16), (seat_routes.layout_with_chain_beam, 23)],
)
def test_opening_handoff_does_not_leave_a_long_stroke_diagonal(tmp_path, layout, split):
    # First Town's recurring short pair followed by a straight stroke. The
    # signs can differ without changing either short note's play rotation.
    rotations = [30, 150] + [180] * 5 + [30, 150, 180, 30, 150] + [180] * 3
    rotations += [30, 150] + [180] * 6
    slots = [Slot(rotation, 0, 1) for rotation in rotations]
    gaps = [r * 1000 / (3 * 680) for r in rotations]
    ticks = list(accumulate(gaps, initial=0.0))
    bounds = [(0, split)] + ([(split, len(slots))] if split < len(slots) else [])
    control, _ = layout(slots, gaps, bounds=bounds)
    control_chart, _ = build_with_pause(ticks, 680, presets=slots, signs=control)
    assert control_chart.angle_data[17:23] == pytest.approx([60] * 6)

    signs, _ = layout(
        slots, gaps, options=skeleton.SkeletonOptions(orthogonal=True),
        bounds=bounds,
    )
    chart, _ = build_with_pause(ticks, 680, presets=slots, signs=signs)
    path = export_chart(chart, tmp_path / "opening.adofai")
    assert not validate(path)
    reloaded = load_chart(path)
    assert len(reloaded.angle_data) == len(ticks)
    assert audit.drift_ms(reloaded, ticks) < 0.001
    assert all(axis_error(a) < 0.01 for a in reloaded.angle_data[17:23])


def test_orthogonal_mode_excludes_curves_but_allows_square_corners():
    rotations = [150, 150, 150, 90, 90, 180]
    slots = [Slot(rotation, 0, 1) for rotation in rotations]
    gaps = [r * 1000 / (3 * 600) for r in rotations]
    signs, _ = skeleton.layout(
        slots, gaps, options=skeleton.SkeletonOptions(orthogonal=True),
        bounds=[(0, 2), (2, len(slots))],
    )
    assert abs(sum(signs[:3])) == 1  # no three shallow turns in one direction across a window cut
    chart, _ = build_with_pause(list(accumulate(gaps, initial=0.0)), 600, presets=slots, signs=signs)
    assert list(map(abs, heading_deltas(chart.angle_data)[3:5])) == pytest.approx([90, 90])
    assert shape.orthogonal_summary(chart.angle_data)["shallow_arc_triples"] == 0


def test_incompatible_pinned_curve_does_not_fall_back_to_curve():
    slots = [Slot(150, 0, 1)] * 4
    gaps = [150 * 1000 / (3 * 600)] * 4
    options = skeleton.SkeletonOptions(
        orthogonal=True, strict_sides=True, forced_signs={0: 1, 1: 1, 2: 1},
    )
    signs, trace = seat_routes.layout_with_chain_beam(
        slots, gaps, options=options, bounds=[(0, 2), (2, 4)],
    )
    assert not signs
    assert trace["died_at"] == 3


def test_mixed_section_has_exact_orthogonal_candidate_without_repeat4():
    gaps = [50.0, 100.0, 150.0, 100.0] * 4 + [50.0] * 16
    # Start from another legal section tempo, so the mixed proposal is new.
    slots = [Slot(g * 1.5, 0, 5 / 6) for g in gaps[:16]] + [Slot(90, 0, 1)] * 16
    plans = section_plans.propose(gaps, slots, [(0, 16), (16, 32)], 600, orthogonal=True)
    assert [p.kind for p in plans] == ["orthogonal", "straight"]
    mixed = plans[0].apply(slots)
    assert [s.rotation for s in mixed[:4]] == pytest.approx([90, 180, 270, 180])
    assert {s.multiplier for s in mixed[:16]} == {1.0}
    assert section_plans.timing_error_us(mixed, gaps, 600, 0, 16) < 1e-6


def test_mixed_section_does_not_force_illegal_square_tempo():
    gaps = [50.0, 250.0] * 8
    slots = [Slot(g * 1.2, 0, 1) for g in gaps]
    assert section_plans.propose(gaps, slots, [(0, 16)], 400, orthogonal=True) == []


def test_partial_square_tempo_keeps_exact_gaps_and_one_section_bpm(tmp_path):
    gaps = [50.0, 100.0, 125.0, 100.0] * 4
    slots = [Slot(g * 1.5, 0, 5 / 6) for g in gaps]
    assert not section_plans.propose(gaps, slots, [(0, 16)], 600, orthogonal=True)
    plan, = section_plans.propose(gaps, slots, [(0, 16)], 600, orthogonal=True, mixed=True)
    assert plan.kind == "mixed"
    proposed = plan.apply(slots)
    assert [s.rotation for s in proposed[:4]] == pytest.approx([90, 180, 225, 180])
    assert {s.multiplier for s in proposed} == {1.0}
    assert all(s.pause == 0 for s in proposed)
    ticks = list(accumulate(gaps, initial=0.0))
    signs, _ = seat_routes.layout_with_chain_beam(
        proposed, gaps, bounds=[(0, 16)],
        options=skeleton.SkeletonOptions(orthogonal=True, stroke_lookahead=True),
    )
    chart, _ = build_with_pause(ticks, 600, presets=proposed, signs=signs)
    path = export_chart(chart, tmp_path / "mixed.adofai")
    reloaded = load_chart(path)
    assert not validate(path)
    assert not reloaded.speed_actions()
    assert audit.drift_ms(reloaded, ticks) < 0.001

    slots[0] = Slot(75, 1, 5 / 6, "pause")
    assert not section_plans.propose(gaps, slots, [(0, 16)], 600, orthogonal=True, mixed=True)


def test_chain_looks_past_window_cut_inside_connector():
    rotations = [30, 150] + [180] * 5 + [30, 150, 180, 30, 150] + [180] * 3
    rotations += [30, 150] + [180] * 6
    slots = [Slot(rotation, 0, 1) for rotation in rotations]
    gaps = [r * 1000 / (3 * 680) for r in rotations]
    bound = [(0, 16), (16, len(slots))]
    options = skeleton.SkeletonOptions(orthogonal=True)
    control, _ = seat_routes.layout_with_chain_beam(slots, gaps, options=options, bounds=bound)
    options.stroke_lookahead = True
    trial, _ = seat_routes.layout_with_chain_beam(slots, gaps, options=options, bounds=bound)
    ticks = list(accumulate(gaps, initial=0.0))
    old, _ = build_with_pause(ticks, 680, presets=slots, signs=control)
    new, _ = build_with_pause(ticks, 680, presets=slots, signs=trial)
    assert old.angle_data[17:23] == pytest.approx([60] * 6)
    assert all(axis_error(a) < 0.01 for a in new.angle_data[17:23])


def test_connector_keeps_following_staircase_on_grid(tmp_path):
    rotations = [30, 240, 30] + [90] * 12
    slots = [Slot(rotation, 0, 1) for rotation in rotations]
    gaps = [rotation * 1000 / (3 * 680) for rotation in rotations]
    ticks = list(accumulate(gaps, initial=0.0))
    bounds = [(0, 3), (3, len(slots))]
    options = skeleton.SkeletonOptions(
        orthogonal=True, stroke_lookahead=True, local_progress_weight=5,
        alternate_at=frozenset(range(4, len(slots))),
    )
    signs, _ = seat_routes.layout_with_chain_beam(
        slots, gaps, bounds=bounds, options=options,
        width=6, keep=4, chain=3, frontier="bucket",
    )
    chart, _ = build_with_pause(ticks, 680, presets=slots, signs=signs)
    path = export_chart(chart, tmp_path / "staircase.adofai")
    reloaded = load_chart(path)
    assert not validate(path)
    assert all(axis_error(heading) < 0.01 for heading in reloaded.angle_data[3:-1])
    turns = heading_deltas(reloaded.angle_data)[3:]
    assert turns == pytest.approx([turns[0], -turns[0]] * 6)
    assert abs(turns[0]) == pytest.approx(90)
    assert audit.drift_ms(reloaded, ticks) < 0.001


@pytest.mark.parametrize("run", [[180] * 12, [90, 180, 90, 180] * 3])
def test_horizontal_phrase_preference_survives_connector_cut(tmp_path, run):
    # Both exits are square. A pair of same-side 45° bends leaves vertically;
    # opposite sides leave horizontally while keeping both hit intervals.
    rotations = [135, 135] + run
    slots = [Slot(r, 0, 1) for r in rotations]
    gaps = [r * 1000 / (3 * 680) for r in rotations]
    ticks = list(accumulate(gaps, initial=0.0))
    bounds = [(0, 1), (1, 2), (2, 8), (8, len(slots))]
    options = skeleton.SkeletonOptions(
        orthogonal=True, stroke_lookahead=True, local_progress_weight=3,
        diverse_handoffs=True,
    )
    if all(rotation == 180 for rotation in run):
        control, _ = seat_routes.layout_with_chain_beam(
            slots, gaps, options=options, bounds=bounds,
            width=8, keep=4, chain=3, frontier="bucket",
        )
        old, _ = build_with_pause(ticks, 680, presets=slots, signs=control)
        assert abs(track_points(old.angle_data)[-1][1] - track_points(old.angle_data)[2][1]) == pytest.approx(12)

    options.horizontal_spans = ((2, len(slots)),)
    signs, _ = seat_routes.layout_with_chain_beam(
        slots, gaps, options=options, bounds=bounds,
        width=8, keep=4, chain=3, frontier="bucket",
    )
    chart, _ = build_with_pause(ticks, 680, presets=slots, signs=signs)
    path = export_chart(chart, tmp_path / "horizontal.adofai")
    chart = load_chart(path)
    points = track_points(chart.angle_data)
    dx = abs(points[-1][0] - points[2][0])
    dy = abs(points[-1][1] - points[2][1])
    assert dx > dy + 1
    if all(rotation == 180 for rotation in run):
        assert dx == pytest.approx(12)
    assert not validate(path)
    assert audit.drift_ms(chart, ticks) < 0.001
