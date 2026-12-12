from adofai_layout import segment, speedplan
from adofai_layout.geometry import heading_deltas
from adofai_layout.loader_check import validate
from adofai_layout.parser import export_chart, load_chart
from adofai_layout.rhythm import build_with_pause
from adofai_layout.timing import simulate_times


def test_isolated_off_grid_gap_does_not_make_a_speed_up_and_down(tmp_path) -> None:
    ticks = [100.0 * i for i in range(19)]
    ticks += [ticks[-1] + 28.571428571 + 100.0 * i for i in range(19)]
    chart, _ = build_with_pause(ticks, 340.0, segmented=True, skeleton=True, split_rhythm=True)
    path = export_chart(chart, tmp_path / "steady.adofai")
    assert not validate(path)
    times, bpms = simulate_times(load_chart(path))
    assert max(abs(actual - expected) for actual, expected in zip(times, ticks, strict=True)) < 1e-3
    assert max(bpms[1:]) - min(bpms[1:]) < 1e-8


def test_equal_hit_intervals_repeat_one_arrangement_through_a_search_cut() -> None:
    # A tempo that puts this interval on a curve makes free left/right choice
    # visible; a 96-tile search cut must not change the repeated unit.
    from itertools import accumulate

    ticks = list(accumulate([90.0] * 110 + [180.0, 200.0] * 3, initial=0.0))
    chart, report = build_with_pause(ticks, 340.0, segmented=True, skeleton=True, split_rhythm=True)
    assert report["segments"]["pieces"] == [[0, 116]]
    turns = heading_deltas(chart.angle_data)[:110]
    assert abs(turns[0]) > 1.0
    assert all(abs(a + b) < 1e-7 for a, b in zip(turns, turns[1:]))


def test_exported_chart_can_reverse_at_sections_but_not_inside(tmp_path) -> None:
    ticks = [0.0]
    for gap in [705.882] * 32 + [44.118] * 64 + [705.882] * 32:
        ticks.append(ticks[-1] + gap)
    chart, report = build_with_pause(ticks, 340.0, segmented=True, skeleton=True)
    path = export_chart(chart, tmp_path / "sections.adofai")
    assert not validate(path)
    reloaded = load_chart(path)
    times, bpms = simulate_times(reloaded)
    assert report["segments"]["pieces"] == [[0, 32], [32, 96], [96, 128]]
    assert max(abs(actual - expected) for actual, expected in zip(times, ticks, strict=True)) < 1e-3
    assert {a["bpmMultiplier"] > 1.0 for a in reloaded.speed_actions()} == {False, True}
    assert all(action["floor"] - 1 in {0, 32, 96} for action in reloaded.speed_actions())
    for start, end in report["segments"]["pieces"]:
        assert len(set(bpms[start + 1 : end + 1])) == 1


def test_a_final_silence_does_not_slow_the_preceding_run() -> None:
    ticks = [100.0 * i for i in range(21)] + [4400.0]
    chart, report = build_with_pause(ticks, 600.0, segmented=True, skeleton=True)
    assert report["pause_tiles"] == 1
    assert not chart.speed_actions()
    times, _ = simulate_times(chart)
    assert max(abs(actual - expected) for actual, expected in zip(times, ticks, strict=True)) < 1e-3


def test_tempo_constraints_bracket_dense_run() -> None:
    # The regression the plan opens with: a 32-tile run of 44.118 ms gaps sits
    # between two runs of ordinary 705.882 ms notes. The dense run *could* be
    # 680 BPM (90 degrees of play rotation); the ordinary notes cap the sections
    # either side at 141.667, and one-direction speed cannot cross that.
    gaps = [705.882] * 8 + [44.118] * 32 + [705.882] * 8
    slots, plan = speedplan.plan_sections(gaps, 170.0, one_direction=True, segmentation="legacy")
    constraints = plan["tempo_constraints"]
    sections = constraints["sections"]
    assert [section["tiles"] for section in sections] == [[1, 8], [9, 40], [41, 48]]

    slow, dense, tail = sections
    assert abs(slow["ceiling_bpm"] - 141.667) < 0.01
    assert abs(tail["ceiling_bpm"] - 141.667) < 0.01
    assert slow["binding_gap_ms"] == 705.882
    assert slow["pause_escape_bpm"] is None

    assert abs(dense["target_90_bpm"] - 680.0) < 0.5
    assert dense["bpm"] < 300.0
    assert max(dense["reach_bpm"]) <= slow["ceiling_bpm"] + 0.01
    assert dense["reason"].startswith("held down")

    # What the conflict costs on the drawing: every dense tile bends back.
    assert dense["large_bends"] == 32
    assert dense["max_bend"] > 150.0
    assert dense["straight_share"] == 0.0
    # No hold is invented to route around it.
    assert all(slot.assist != "pause" for slot in slots)


def test_auto_sections_detect_equal_distribution_rhythm_change() -> None:
    gaps = [60.0, 120.0] * 24 + [60.0, 60.0, 120.0, 120.0] * 12
    pieces, evidence = segment.detect_sections(gaps)
    assert pieces == [(0, 48), (48, 96)]
    assert list(evidence) == [48]
    assert evidence[48]["pattern"] > 0


def test_auto_sections_detect_sustained_density_change_in_mixed_rhythm() -> None:
    gaps = [80.0, 160.0, 80.0] * 16 + [40.0, 80.0, 40.0] * 16
    pieces, evidence = segment.detect_sections(gaps)
    assert pieces == [(0, 48), (48, 96)]
    assert evidence[48]["density"] > 0


def test_auto_sections_ignore_search_windows_and_isolated_long_gap() -> None:
    gaps = [60.0, 120.0, 60.0] * 81
    gaps[98] = 1400.0
    pieces, evidence = segment.detect_sections(gaps)
    assert pieces == [(0, len(gaps))]
    assert not evidence
    assert len(segment.section_windows(pieces)) == 3


def test_auto_sections_choose_one_boundary_after_silence() -> None:
    gaps = [90.0] * 24 + [1800.0] + [35.0] * 24
    pieces, evidence = segment.detect_sections(gaps)
    assert pieces == [(0, 25), (25, 49)]
    assert evidence[25]["silence"] > 0


def test_rests_do_not_split_an_intro_before_the_rhythm_changes() -> None:
    # The Side Story intro has a few long rests among otherwise similar beats.
    intro = [1, 1, 1, 10, 1, 1, 1, 1, 1, 1, 11, 1, 1, 2, 1, 1, 8, 2, 2, 1, 1, 1, 13, 1, 1, 1, 2]
    gaps = [step * 176.47 for step in intro + [1] * 14 + [2] + [1] * 11 + [2, 1, 2, 4, 1, 2, 1, 1, 2, 1, 1, 2, 4, 1, 3, 3, 2]]
    gaps += [88.235, 88.235, 176.47] * 12
    pieces, _ = segment.detect_sections(gaps)
    assert pieces[0] == (0, 53)
