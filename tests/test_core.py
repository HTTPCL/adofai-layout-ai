from __future__ import annotations

import math

from adofai_layout.archive_import import EFFECT_ACTIONS, strip_effects
from adofai_layout.generate import build_chart, pattern_deltas, timestamps_for_pattern
from adofai_layout.negatives import make_negatives
from adofai_layout.geometry import closure_error, self_intersections, track_points
from adofai_layout.metrics import compute_metrics
from adofai_layout.model import Chart
from adofai_layout.reshape import flip_ranges
from adofai_layout.parser import export_chart, parse_chart_text, load_chart
from adofai_layout.timing import simulate_times


def test_rosette_timing_matches_requested_timestamps() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, diagnostics = build_chart(timestamps, 100.0, "rosette")
    actual, _ = simulate_times(chart)
    assert max(abs(a - b) for a, b in zip(actual, timestamps)) < 1e-6
    assert diagnostics["max_timing_error_ms"] < 1e-6


def test_rosette_geometry_is_closed_and_clean() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    points = track_points(chart.angle_data)
    assert closure_error(points) < 1e-6
    assert self_intersections(points) == []


def test_rosette_has_a_symmetry_proxy() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    metrics = compute_metrics(chart)
    assert metrics["symmetry"]["score"] > 0.55
    assert metrics["symmetry"]["order"] in {3, 6}


def test_roundtrip_preserves_angles_and_timing(tmp_path) -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    path = tmp_path / "rosette.adofai"
    export_chart(chart, path)
    loaded = load_chart(path)
    assert len(loaded.angle_data) == len(chart.angle_data)
    for a, b in zip(loaded.angle_data, chart.angle_data):
        assert math.isclose(a, b, abs_tol=1e-6)
    original, _ = simulate_times(chart)
    restored, _ = simulate_times(loaded)
    assert max(abs(a - b) for a, b in zip(original, restored)) < 1e-6


def test_strip_effects_preserves_timing() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    chart.actions.extend(
        [
            {"floor": 3, "eventType": "AddDecoration"},
            {"floor": 4, "eventType": "MoveCamera"},
            {"floor": 5, "eventType": "Flash"},
        ]
    )
    chart.decorations = [{"floor": 1, "eventType": "AddDecoration", "tag": "x"}]
    before, _ = simulate_times(chart)
    stripped, report = strip_effects(chart)
    after, _ = simulate_times(stripped)
    assert report["ok"]
    assert report["removed_action_count"] == 3
    assert report["removed_decorations"] == 1
    assert stripped.decorations == []
    assert all(action.get("eventType") not in EFFECT_ACTIONS for action in stripped.actions)
    assert max(abs(a - b) for a, b in zip(before, after)) < 1e-6


def test_synthetic_negatives_preserve_timestamps() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    negatives = make_negatives(chart, count=3, seed=1)
    assert len(negatives) == 3
    for _, negative in negatives:
        actual, _ = simulate_times(negative)
        assert max(abs(a - b) for a, b in zip(actual, timestamps)) < 0.01


def test_synthetic_negatives_skip_non_increasing_timestamps() -> None:
    chart = Chart(angle_data=[0.0, 90.0, 180.0], bpm=100.0, mid_twirl={1})
    assert make_negatives(chart, count=3, seed=1) == []


def test_random_pattern_requires_speed_changes() -> None:
    deltas = pattern_deltas("rosette", 18)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, diagnostics = build_chart(timestamps, 100.0, "random", seed=7)
    assert diagnostics["max_timing_error_ms"] < 0.01
    assert diagnostics["set_speed_count"] > 0


def test_parse_repairs_real_world_defects() -> None:
    # Charts in the wild contain raw newlines inside comment strings and
    # action arrays written without separators; the game tolerates both.
    control = '{"angleData":[0,90],"settings":{"bpm":100},"actions":[{"floor":0,"eventType":"EditorComment","comment":"12.5\n"},{"floor":1,"eventType":"Twirl"}]}'
    chart, repairs = parse_chart_text(control)
    assert "control_chars" in repairs
    assert len(chart.actions) == 2

    no_commas = '{"angleData":[0,90],"settings":{"bpm":100},"actions":[{"floor":0,"eventType":"Twirl"}\n{"floor":1,"eventType":"Twirl"}]}'
    chart, repairs = parse_chart_text(no_commas)
    assert "missing_commas" in repairs
    assert len(chart.actions) == 2


def test_clean_chart_reports_no_repairs() -> None:
    chart_in = '{"angleData":[0,90],"settings":{"bpm":100},"actions":[]}'
    _, repairs = parse_chart_text(chart_in)
    assert repairs == []


def test_flip_ranges_preserves_timing_exactly() -> None:
    deltas = pattern_deltas("rosette", 120)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    before, _ = simulate_times(chart)
    for ranges in ([(0, 40)], [(10, 20), (60, 75)], [(0, 119)], [(7, 8)]):
        flipped = flip_ranges(chart, ranges)
        after, _ = simulate_times(flipped)
        assert len(after) == len(before)
        assert max(abs(a - b) for a, b in zip(before, after)) < 1e-6
    # Flipping everything twice returns the original shape.
    twice = flip_ranges(flip_ranges(chart, [(0, 119)]), [(0, 119)])
    assert max(abs(a - b) for a, b in zip(chart.angle_data, twice.angle_data)) < 1e-6


def test_flip_ranges_does_not_touch_speed_events() -> None:
    deltas = pattern_deltas("rosette", 60)
    timestamps = timestamps_for_pattern(100.0, deltas)
    chart, _ = build_chart(timestamps, 100.0, "rosette")
    before_speeds = sum(1 for a in chart.actions if a.get("eventType") == "SetSpeed")
    flipped = flip_ranges(chart, [(5, 25)])
    after_speeds = sum(1 for a in flipped.actions if a.get("eventType") == "SetSpeed")
    assert before_speeds == after_speeds


def test_vectorised_metrics_match_reference() -> None:
    from adofai_layout.geometry import self_intersections, symmetry, track_points
    from adofai_layout.geometry_fast import count_intersections, symmetry_fast
    from adofai_layout.metrics import _sample_points

    for pattern in ("rosette", "random", "square_wave"):
        deltas = pattern_deltas(pattern, 400, seed=3)
        timestamps = timestamps_for_pattern(140.0, deltas)
        chart, _ = build_chart(timestamps, 140.0, pattern, seed=3)
        points = _sample_points(track_points(chart.angle_data), 400)
        assert count_intersections(points) == len(self_intersections(points))
        sym_points = _sample_points(track_points(chart.angle_data), 256)
        reference = symmetry(sym_points)
        fast = symmetry_fast(sym_points)
        assert reference["kind"] == fast["kind"]
        assert reference["order"] == fast["order"]
        assert abs(float(reference["score"]) - float(fast["score"])) < 1e-9


def test_fast_path_does_not_change_metrics() -> None:
    deltas = pattern_deltas("random", 300, seed=11)
    timestamps = timestamps_for_pattern(120.0, deltas)
    chart, _ = build_chart(timestamps, 120.0, "random", seed=11)
    full = compute_metrics(chart)
    light = compute_metrics(chart, details=False)
    assert full["self_intersection_count"] == light["self_intersection_count"]
    assert abs(full["symmetry"]["score"] - light["symmetry"]["score"]) < 1e-9
    assert light["self_intersections"] == []


def test_parse_repairs_missing_comma_between_object_members() -> None:
    # Seen in the wild: the actions array closes with ] and the next key starts
    # without a comma. A "}{" heuristic cannot catch this; the parser offset can.
    text = '{"angleData":[0,90],"settings":{"bpm":100},"actions":[{"floor":0,"eventType":"Twirl"}]\n\t"decorations":[{"tag":"x"}]}'
    chart, repairs = parse_chart_text(text)
    assert "missing_commas" in repairs
    assert len(chart.actions) == 1
    assert len(chart.decorations) == 1


def test_parse_does_not_loop_forever_on_unrepairable_text() -> None:
    # A truncated file must fail loudly, not be "repaired" into something wrong.
    broken = '{"angleData":[0,90],"settings":{"bpm":100},"actions":[{"floor":0,'
    import pytest

    with pytest.raises(Exception):
        parse_chart_text(broken)


def test_overlapping_flips_keep_timing_stable() -> None:
    # Regression: every flip toggles Twirl at its boundary floors. Appending a
    # second Twirl on a floor that already had one cancels it and reverses the
    # rest of the chart, so boundary floors must toggle parity, not accumulate.
    deltas = pattern_deltas("rosette", 200)
    timestamps = timestamps_for_pattern(150.0, deltas)
    chart, _ = build_chart(timestamps, 150.0, "rosette")
    before, _ = simulate_times(chart)

    current = chart
    for ranges in ([(0, 16)], [(16, 32)], [(1, 5)], [(0, 40)], [(120, 140)]):
        current = flip_ranges(current, ranges)
        after, _ = simulate_times(current)
        assert max(abs(a - b) for a, b in zip(before, after)) < 1e-6

    twice = flip_ranges(flip_ranges(chart, [(100, 116)]), [(100, 116)])
    restored, _ = simulate_times(twice)
    assert max(abs(a - b) for a, b in zip(before, restored)) < 1e-6
    assert max(abs(a - b) for a, b in zip(chart.angle_data, twice.angle_data)) < 1e-6


def test_gpu_batch_matches_cpu_reference() -> None:
    # The GPU path exists only for speed; if it ever disagrees with the CPU
    # implementation by even one crossing, every manifest built with it is wrong.
    import importlib.util

    if not importlib.util.find_spec("torch"):
        import pytest

        pytest.skip("torch not installed")
    from adofai_layout.dataset import extract_features, extract_features_many
    from adofai_layout.geometry_fast import (
        backend_report,
        count_intersections,
        count_intersections_batch,
        symmetry_fast,
        symmetry_many,
    )
    from adofai_layout.geometry import track_points
    from adofai_layout.metrics import _sample_points

    if backend_report()["backend"] != "cuda":
        import pytest

        pytest.skip("CUDA not available")

    charts = []
    for pattern, count in (("rosette", 400), ("random", 260), ("square_wave", 120)):
        deltas = pattern_deltas(pattern, count, seed=5)
        timestamps = timestamps_for_pattern(150.0, deltas)
        chart, _ = build_chart(timestamps, 150.0, pattern, seed=5)
        charts.append(chart)

    coarse = [_sample_points(track_points(c.angle_data), 400) for c in charts]
    fine = [_sample_points(track_points(c.angle_data), 256) for c in charts]
    assert count_intersections_batch(coarse) == [count_intersections(p) for p in coarse]
    for reference, fast in zip([symmetry_fast(p) for p in fine], symmetry_many(fine)):
        assert reference["kind"] == fast["kind"]
        assert reference["order"] == fast["order"]
        assert abs(float(reference["score"]) - float(fast["score"])) < 1e-9
    per_chart = [extract_features(c) for c in charts]
    batched = extract_features_many(charts)
    for a, b in zip(per_chart, batched):
        for name in a:
            assert abs(a[name] - b[name]) < 1e-9, name


def test_pause_tiles_extend_the_following_segment() -> None:
    # One pause beat is the time of a 180 degree tile, i.e. 60000/bpm ms, and it
    # delays departure from the floor it sits on.
    from adofai_layout.model import Chart

    plain = Chart(angle_data=[0, 0, 0], bpm=120.0, settings={"bpm": 120.0}, actions=[], decorations=[])
    assert [round(t, 6) for t in simulate_times(plain)[0]] == [0.0, 500.0, 1000.0]

    # Floors are 1-based and angleData[0] is floor 1, so a pause on floor 1
    # stretches the first segment, not the second one.
    paused = Chart(
        angle_data=[0, 0, 0],
        bpm=120.0,
        settings={"bpm": 120.0},
        actions=[{"floor": 1, "eventType": "Pause", "duration": 1}],
        decorations=[],
    )
    assert [round(t, 6) for t in simulate_times(paused)[0]] == [0.0, 1000.0, 1500.0]

    twice = Chart(
        angle_data=[0, 0, 0],
        bpm=120.0,
        settings={"bpm": 120.0},
        actions=[{"floor": 2, "eventType": "Pause", "duration": 2}],
        decorations=[],
    )
    assert [round(t, 6) for t in simulate_times(twice)[0]] == [0.0, 500.0, 2000.0]

    # A pause on the last floor has nothing after it, so it must not shift time.
    tail = Chart(
        angle_data=[0, 0, 0],
        bpm=120.0,
        settings={"bpm": 120.0},
        actions=[{"floor": 3, "eventType": "Pause", "duration": 1}],
        decorations=[],
    )
    assert [round(t, 6) for t in simulate_times(tail)[0]] == [0.0, 500.0, 1000.0]


def test_infer_grid_recovers_a_known_tempo() -> None:
    from adofai_layout.rhythm import infer_grid

    grid = 60000.0 / (170.0 * 8)
    ticks = [0.0]
    # A unit of 1 is essential: with only multiples of 4 a four-times-coarser
    # grid explains the same gaps, and the inference would (correctly) prefer it.
    for units in (16, 8, 1, 4, 32, 8):
        ticks.append(ticks[-1] + units * grid)
    found = infer_grid(ticks)
    assert abs(found["bpm"] * found["subdivision"] - 170.0 * 8) < 1e-6
    assert found["mean_sq_error"] < 1e-9


def test_build_with_pause_hits_every_timestamp() -> None:
    from adofai_layout.rhythm import build_with_pause

    grid = 60000.0 / (340.0 * 16)
    units = [16] * 12 + [32] * 4 + [64] * 2 + [1] * 6 + [128] * 2
    ticks = [0.0]
    for count in units:
        ticks.append(ticks[-1] + count * grid)
    chart, report = build_with_pause(ticks, 340.0, rotations=(45.0, 90.0, 180.0))
    assert report["timing_drift_ms"] < 1e-9
    actual, _ = simulate_times(chart)
    assert max(abs(a - b) for a, b in zip(actual, ticks)) < 1e-9
    assert report["pause_tiles"] > 0
    assert any(a.get("eventType") == "Pause" for a in chart.actions)


def test_build_from_ticks_is_exact_without_pauses() -> None:
    from adofai_layout.rhythm import build_from_ticks

    grid = 60000.0 / (170.0 * 8)
    ticks = [0.0]
    for units in (16, 8, 4, 32, 64, 128):
        ticks.append(ticks[-1] + units * grid)
    chart, report = build_from_ticks(ticks, 170.0)
    assert report["timing_drift_ms"] < 1e-9
    assert not any(a.get("eventType") == "Pause" for a in chart.actions)


def test_exported_chart_loads_like_the_game(tmp_path) -> None:
    """Regression: `"version": "3.0.0"` made the game throw on Convert.ToInt32."""
    from adofai_layout.loader_check import validate
    from adofai_layout.parser import export_chart
    from adofai_layout.rhythm import build_with_pause

    grid = 60000.0 / (340.0 * 16)
    ticks = [0.0]
    for count in (16, 32, 1, 64, 8, 128, 16, 4):
        ticks.append(ticks[-1] + count * grid)
    chart, _ = build_with_pause(ticks, 340.0, song="test", song_file="song.ogg")
    out = export_chart(chart, tmp_path / "chart.adofai")
    problems = validate(out)
    assert problems == [], problems
    assert chart.settings["songFilename"] == "song.ogg"
    assert isinstance(chart.settings["version"], int)


def test_validator_rejects_a_string_version(tmp_path) -> None:
    from adofai_layout.loader_check import validate

    path = tmp_path / "broken.adofai"
    path.write_text(
        '{"angleData": [0.0, 90.0], "settings": {"version": "3.0.0", "bpm": 120.0}, '
        '"actions": [], "decorations": []}',
        encoding="utf-8-sig",
    )
    problems = validate(path)
    assert any("settings.version" in p for p in problems)


def test_exported_angles_stay_below_360() -> None:
    """A heading that rounds up to 360 is written as zero, not as a full spin.

    Export keeps eight decimals, so the fold only fires inside half an ulp of
    the boundary; a heading that merely *looks* like 360 (359.99997) is a legal
    angle and has to survive, or a tenth of a millisecond of timing goes with it.
    """
    from adofai_layout.model import Chart
    from adofai_layout.parser import ANGLE_DECIMALS, dump_chart

    assert ANGLE_DECIMALS >= 8, "four decimals drifted past the 1e-3 ms budget"

    near = 10.0 ** (-(ANGLE_DECIMALS + 2))
    chart = Chart(
        angle_data=[0.0, 359.99997, 360.0 - near, 180.0], bpm=120.0, settings={"version": 15}
    )
    angles = __import__("json").loads(dump_chart(chart))["angleData"]
    assert all(0.0 <= a < 360.0 for a in angles)
    assert angles[1] == 359.99997
    assert angles[2] == 0.0


def test_planner_refuses_a_short_pause() -> None:
    """A held note is not a silence: a 2-beat gap at 340 BPM is not a 1-beat hold."""
    from adofai_layout import grid

    gap = 2 * 60000.0 / 340.0
    slots = grid.plan([gap], 340.0, pause_min_beats=3.0)
    assert slots[0].pause == 0.0
    assert slots[0].assist == "speed"
    assert abs(slots[0].multiplier - 0.5) < 0.02

    long_gap = 5 * 60000.0 / 340.0
    slots = grid.plan([long_gap], 340.0, pause_min_beats=3.0)
    assert slots[0].assist == "pause"
    assert slots[0].pause >= 3.0


def test_planner_keeps_the_track_on_the_grid() -> None:
    from adofai_layout import grid

    beat = 60000.0 / 340.0
    gaps = [0.5 * beat] * 4 + [1.0 * beat] * 20 + [0.25 * beat] + [1.0 * beat] * 20
    slots, report = grid.realign(
        gaps, grid.plan(gaps, 340.0), 340.0, max_tilt_tiles=12
    )
    assert report["longest_tilt_run"] <= 12, report
    assert report["ends_on_grid"] or report["longest_tilt_run"] <= 12
    # A bend must not move any timestamp: the gap keeps its length exactly.
    for slot, gap in zip(slots, gaps):
        duration = slot.rotation * 1000.0 / (3.0 * 340.0) + slot.pause * 60000.0 / 340.0
        if slot.assist == "speed":
            duration = slot.rotation * 1000.0 / (3.0 * 340.0 * slot.multiplier) + slot.pause * 60000.0 / 340.0
        assert abs(duration - gap) < 1e-6


def test_twirls_are_far_below_one_per_tile() -> None:
    from adofai_layout.rhythm import build_with_pause

    beat = 60000.0 / 340.0
    units = [1.0] * 40 + [0.5] * 20 + [1.0] * 40
    ticks = [0.0]
    for unit in units:
        ticks.append(ticks[-1] + unit * beat)
    chart, report = build_with_pause(ticks, 340.0)
    assert report["twirls"] <= len(units) * 0.4, report["twirls"]
    # Every Twirl costs an action, so the chart must still reproduce the ticks.
    actual, _ = simulate_times(chart)
    assert max(abs(a - b) for a, b in zip(actual, ticks)) < 1e-9


def test_calibration_rejects_out_of_band_settings() -> None:
    from adofai_layout.calibrate import DEFAULT_TARGETS, penalty

    inside = {key: median for key, (median, _p90) in DEFAULT_TARGETS.items()}
    assert penalty(inside, DEFAULT_TARGETS) == 0.0

    wild = dict(inside)
    wild["twirl_per1000"] = 900.0
    wild["pause_per1000"] = 60.0
    assert penalty(wild, DEFAULT_TARGETS) > 1.0

    # Too few Twirls is also a signal: the path is being forced into one coil.
    coiled = dict(inside)
    coiled["twirl_per1000"] = 20.0
    assert penalty(coiled, DEFAULT_TARGETS) > 0.0


def test_calibration_measures_this_charts_own_build() -> None:
    from adofai_layout.calibrate import chart_stats
    from adofai_layout.rhythm import build_with_pause

    beat = 60000.0 / 340.0
    ticks = [0.0]
    for unit in [1.0] * 30 + [0.5] * 10 + [1.0] * 30:
        ticks.append(ticks[-1] + unit * beat)
    chart, _ = build_with_pause(ticks, 340.0)
    stats = chart_stats(chart)
    assert stats["tiles"] == 71
    assert stats["twirl_per1000"] <= 600, stats
    assert stats["pause_per1000"] == 0.0


def _toy_model(seed: int) -> dict:
    import random

    rng = random.Random(seed)
    names = ["a", "b", "c"]
    return {
        "feature_names": names,
        "mean": [rng.uniform(0.0, 2.0) for _ in names],
        "std": [rng.uniform(0.5, 2.0) for _ in names],
        "weights": [rng.uniform(-3.0, 3.0) for _ in names],
        "bias": rng.uniform(-2.0, 2.0),
        "threshold": 0.5,
    }


def test_ensemble_collapse_is_mean_of_logits() -> None:
    """The collapsed model must be the members' average logit, not the average probability."""
    import numpy as np

    from adofai_layout.ensemble import collapse, logits

    members = [_toy_model(seed) for seed in (1, 2, 3, 4)]
    combined = collapse(members)
    rng = np.random.default_rng(0)
    matrix = rng.normal(0.0, 1.5, size=(64, 3))
    expected = np.mean([logits(matrix, member) for member in members], axis=0)
    assert np.allclose(logits(matrix, combined), expected, atol=1e-12)
    # Folding the per-member normalisation into the weights is what makes this
    # exact; keeping it would leave each member's mean/std in the way.
    assert combined["mean"] == [0.0, 0.0, 0.0]
    assert combined["std"] == [1.0, 1.0, 1.0]


def test_ensemble_drops_a_duplicated_run(tmp_path) -> None:
    import json

    from adofai_layout.ensemble import load_members

    first, second = tmp_path / "a.json", tmp_path / "b.json"
    model = _toy_model(9)
    first.write_text(json.dumps(model), encoding="utf-8")
    second.write_text(json.dumps(model), encoding="utf-8")
    assert len(load_members([first, second])) == 1
    assert len(load_members([first, second], dedupe=False)) == 2


def test_checked_in_ensemble_covers_its_members(tmp_path) -> None:
    """The default model must name the runs it came from, and they must exist."""
    import json
    from pathlib import Path

    from adofai_layout.ensemble import collapse, load_members

    root = Path(__file__).resolve().parents[1]
    model_path = root / "models/taste_ensemble.json"
    if not model_path.exists():
        return
    model = json.loads(model_path.read_text(encoding="utf-8"))
    paths = model["ensemble"]["member_paths"]
    assert len(paths) >= 2
    for path in paths:
        assert (root / path).exists(), path
    rebuilt = collapse(load_members([root / path for path in paths]))
    assert rebuilt["weights"] == model["weights"]
    assert rebuilt["bias"] == model["bias"]


def test_order_features_see_what_global_statistics_miss() -> None:
    """Shuffling whole blocks keeps the turn multiset and destroys the sequence.

    Because the shuffled chart is rebuilt from the same turns, every histogram,
    the straight ratio and the angle entropy are identical to the original. The
    order features are the only ones that can tell the two apart - which is the
    whole point of adding them.
    """
    import random

    from adofai_layout.dataset import ORDER_FEATURES, extract_features
    from adofai_layout.model import Chart

    rng = random.Random(3)
    motif = [90.0, 90.0, 0.0, -90.0, 0.0, 45.0, 0.0, 0.0]
    turns = motif * 40
    shuffled = list(turns)
    blocks = [shuffled[i : i + 5] for i in range(0, len(shuffled), 5)]
    rng.shuffle(blocks)
    shuffled = [t for block in blocks for t in block]

    def build(sequence: list[float]) -> Chart:
        angles = [0.0]
        for turn in sequence:
            angles.append((angles[-1] + turn) % 360.0)
        return Chart(angle_data=angles, bpm=120.0, settings={})

    first = extract_features(build(turns))
    second = extract_features(build(shuffled))

    assert set(ORDER_FEATURES) <= set(first)
    # Global statistics are blind here: same turns, same histogram, same ratios.
    assert abs(first["straight_ratio"] - second["straight_ratio"]) < 1e-9
    for name in ("hist_90_120", "hist_120_150"):
        assert abs(first[name] - second[name]) < 1e-9

    assert first["repeat16_rate"] > 0.9 and second["repeat16_rate"] < 0.1
    assert first["turn_jump_mean"] < second["turn_jump_mean"]
    assert first["turn_jump_sharp_rate"] < second["turn_jump_sharp_rate"]


def test_logit_and_probability_agree() -> None:
    from adofai_layout.parser import load_chart
    from adofai_layout.dataset import extract_features
    from adofai_layout.train import score_features, score_logit
    import json
    import math
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    model_path = root / "models/taste_ensemble.json"
    sample = root / "output/ticks-order/chart.adofai"
    if not sample.exists():
        sample = root / "output/ticks-final/chart.adofai"
    if not model_path.exists() or not sample.exists():
        import pytest

        pytest.skip("trained model and generated chart are local experiment artifacts")
    model = json.loads(model_path.read_text(encoding="utf-8"))
    features = extract_features(load_chart(sample))
    logit = score_logit(features, model)
    assert abs(score_features(features, model) - 1 / (1 + math.exp(-logit))) < 1e-12
    assert abs(logit) < 40


def test_reference_opening_never_crosses_far() -> None:
    """The player's hand-made opening is the yardstick for "too much crossing".

    It doubles over itself six times in thirty-seven tiles, but never once more
    than three tiles apart: every one of those is a curl inside a single
    gesture. That is the bar `untangle` aims at, so it is worth pinning down.
    """
    import pytest
    from pathlib import Path
    from adofai_layout import untangle

    root = Path(__file__).resolve().parents[1]
    reference_path = root / "examples/reference-opening.adofai"
    if not reference_path.exists():
        pytest.skip("third-party reference chart is not distributed with the repository")
    reference = load_chart(reference_path)
    pairs = untangle.crossing_pairs(reference)
    assert pairs, "the reference should still show its little curls"
    widest = max(j - i for i, j in pairs)
    assert widest <= 3, f"reference crosses {widest} tiles apart"


def test_untangle_removes_far_crossings_without_moving_time() -> None:
    from adofai_layout import untangle

    # East six tiles, north two, west four, then back south-east over the
    # outbound line: two segments cut across a leg nine tiles behind them.
    headings = [0.0] * 6 + [90.0] * 2 + [180.0] * 4 + [315.0] * 3
    chart = Chart(angle_data=headings + [315.0], bpm=120.0, settings={})
    local, far = untangle.split_crossings(chart)
    assert far == 2

    fixed, info = untangle.untangle(chart, min_gap=4, passes=10, budget=100)
    assert info["after"]["long"] < far
    assert info["after"]["long"] == 0

    before, _ = simulate_times(chart)
    after, _ = simulate_times(fixed)
    assert max(abs(a - b) for a, b in zip(before, after)) < 1e-9


def test_untangle_is_a_noop_on_a_clean_chart() -> None:
    import pytest
    from pathlib import Path
    from adofai_layout import untangle

    root = Path(__file__).resolve().parents[1]
    reference_path = root / "examples/reference-opening.adofai"
    if not reference_path.exists():
        pytest.skip("third-party reference chart is not distributed with the repository")
    reference = load_chart(reference_path)
    fixed, info = untangle.untangle(reference, min_gap=4, passes=6, budget=60)
    assert info["edits"] == []
    assert fixed.angle_data == reference.angle_data


def test_pause_jump_separates_the_two_sides_of_a_hold() -> None:
    """A hold freezes the planet; the track has to move so you can tell.

    This is the one idea taken straight from the player's opening: every `Pause`
    there is followed by a `PositionTrack` of four tiles on the next floor.
    """
    from adofai_layout.rhythm import insert_pause_jumps

    chart = Chart(
        angle_data=[0.0] * 40,
        bpm=120.0,
        settings={},
        actions=[
            {"floor": 4, "eventType": "Pause", "duration": 4.0},
            {"floor": 12, "eventType": "Pause", "duration": 3.0},
        ],
    )
    fixed, jumps = insert_pause_jumps(chart, magnitude=4.0)
    floors = sorted(
        int(a["floor"]) for a in fixed.actions if a["eventType"] == "PositionTrack"
    )
    assert floors == [5, 13], "the jump belongs on the first tile after the hold"
    for action in fixed.actions:
        if action["eventType"] != "PositionTrack":
            continue
        dx, dy = action["positionOffset"]
        assert abs(math.hypot(dx, dy) - 4.0) < 1e-9
        assert action["relativeTo"] == [0, "ThisTile"]
        assert action["justThisTile"] is False

    before, _ = simulate_times(chart)
    after, _ = simulate_times(fixed)
    assert max(abs(a - b) for a, b in zip(before, after)) < 1e-9

    idle, none = insert_pause_jumps(Chart(angle_data=[0.0] * 10, bpm=120.0, settings={}))
    assert none == [] and len(idle.actions) == 0


def test_opening_tile_can_be_sent_either_way() -> None:
    """The first tile has no earlier floor to hang a Twirl on.

    So a negative first sign cannot be written as `270 degrees of angle change
    plus a Twirl`: there is no Twirl, the game reads 270 back, and the segment
    lasts three times as long as the gap allows. This chart at 160 BPM drifted
    by exactly one tile (375 ms) before the opening sign was mirrored instead.
    """
    from adofai_layout.rhythm import build_with_pause

    beat = 60000.0 / 160.0
    units = [1.0] * 12 + [0.5] * 8 + [1.0] * 12
    ticks = [0.0]
    for unit in units:
        ticks.append(ticks[-1] + unit * beat)

    for signs in ([-1] * len(units), [1] * len(units), [(-1) ** i for i in range(len(units))]):
        chart, report = build_with_pause(ticks, 160.0, signs=signs, pause_jump=0.0)
        assert report["timing_drift_ms"] < 1e-4, (signs[:3], report["timing_drift_ms"])
        actual, _ = simulate_times(chart)
        assert max(abs(a - b) for a, b in zip(actual, ticks)) < 1e-4

    # A side pattern that opens on the right used to hit the same wall through
    # the automatic path.
    chart, report = build_with_pause(ticks, 160.0, side_pattern="-+-+")
    assert report["timing_drift_ms"] < 1e-4


def test_mirroring_a_sign_sequence_keeps_the_chart() -> None:
    """Mirroring is offered as the fix, so it must not change the layout."""
    from adofai_layout import untangle
    from adofai_layout.rhythm import build_with_pause

    beat = 60000.0 / 200.0
    units = [1.0] * 10 + [0.5] * 10 + [1.0] * 10 + [0.5] * 10
    ticks = [0.0]
    for unit in units:
        ticks.append(ticks[-1] + unit * beat)
    signs = [1, -1, -1, 1, 1, 1, -1, 1, -1, -1] * 4

    left, _ = build_with_pause(ticks, 200.0, signs=signs, pause_jump=0.0)
    right, _ = build_with_pause(ticks, 200.0, signs=[-s for s in signs], pause_jump=0.0)

    assert len(left.angle_data) == len(right.angle_data)
    assert untangle.crossing_profile(left)["total"] == untangle.crossing_profile(right)["total"]
    for a, b in zip(left.angle_data, right.angle_data):
        # A reflection maps heading h to -h, which in the format's [0, 360)
        # domain is 360 - h (and 0 stays 0).
        assert abs(((360.0 - a) % 360.0) - b) < 1e-9 or abs(a - b) < 1e-9


# --- geometric side vs Twirl state -------------------------------------------


def _slots_for(rotations, bpm):
    from adofai_layout.grid import Slot

    return [Slot(float(r), 0.0, 1.0, "exact") for r in rotations]


def _ticks_for(rotations, bpm):
    ticks = [0.0]
    for rotation in rotations:
        ticks.append(ticks[-1] + rotation * 1000.0 / (3.0 * bpm))
    return ticks


def test_a_side_survives_a_rotation_past_a_half_turn() -> None:
    """The side is the bend the track makes; the rotation is what it costs.

    The generator used to write `angleData` as `180 - sign * rotation`, one
    number carrying both jobs. On a 270 degree tile that puts the bend the other
    way round, so the picture and the plan disagree on every fast tile of the
    chart - invisible to timing, visible to the player.
    """
    from adofai_layout import audit
    from adofai_layout.rhythm import build_with_pause

    bpm = 340.0
    rotations = [45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 90.0, 270.0, 180.0]
    slots = _slots_for(rotations, bpm)
    ticks = _ticks_for(rotations, bpm)
    signs = [1, -1, 1, 1, -1, 1, -1, -1, 1, 1]

    chart, report = build_with_pause(ticks, bpm, presets=slots, signs=signs, pause_jump=0.0)
    assert report["timing_drift_ms"] < 1e-9

    seen = audit.compare(chart, slots, signs)
    assert seen["wrong_turn"] == 0, seen["wrong_turn_tiles"]
    assert seen["wrong_rotation"] == 0, seen["wrong_rotation_tiles"]

    # Every bend in the file is exactly the side that was asked for.
    from adofai_layout.geometry import heading_deltas

    for turn, sign, rotation in zip(heading_deltas(chart.angle_data), signs, rotations):
        assert abs(turn - sign * abs(180.0 - rotation)) < 1e-9


def test_a_straight_tile_never_needs_a_twirl() -> None:
    """180 degrees is 180 degrees either way round, so flipping sides is free."""
    from adofai_layout import audit
    from adofai_layout.rhythm import build_with_pause

    rotations = [180.0] * 24
    slots = _slots_for(rotations, 200.0)
    ticks = _ticks_for(rotations, 200.0)
    signs = [1 if i % 2 == 0 else -1 for i in range(len(rotations))]

    chart, report = build_with_pause(ticks, 200.0, presets=slots, signs=signs, pause_jump=0.0)
    assert report["twirls"] == 0
    assert audit.compare(chart, slots, signs)["straight_twirls"] == 0
    assert report["timing_drift_ms"] < 1e-9


def test_twirl_parity_is_a_consequence_of_the_rotation() -> None:
    """A 270 degree tile can bend left only by spinning the long way.

    Keeping that tile's side means paying a Twirl; taking the other side means
    none. It is a parity, not a per-tile flag: one Twirl covers the whole run
    that needs it, and the next tile that disagrees pays again.
    """
    from adofai_layout import audit
    from adofai_layout.rhythm import build_with_pause

    rotations = [90.0, 270.0, 270.0, 270.0]
    slots = _slots_for(rotations, 340.0)
    ticks = _ticks_for(rotations, 340.0)

    cases = (
        ([1, 1, 1, 1], 1),  # one switch into "long way round", then it holds
        ([1, -1, -1, -1], 0),  # take the side the rotation already bends to
        ([1, -1, 1, -1], 2),  # every disagreement with the run costs one
    )
    for signs, expected in cases:
        chart, report = build_with_pause(
            ticks, 340.0, presets=slots, signs=signs, pause_jump=0.0
        )
        assert report["timing_drift_ms"] < 1e-9, (signs, report["timing_drift_ms"])
        assert report["twirls"] == expected, (signs, report["twirls"])
        assert audit.compare(chart, slots, signs)["wrong_turn"] == 0


def test_the_track_drawn_is_the_track_exported() -> None:
    """Preview and export have to be the same polyline, tile for tile.

    ADOFAI reads a move's rotation off the arrival tile, so a tile's bend lands
    on the vertex *after* its segment. Both the phrase planner and the per-tile
    builder used to turn first and draw second, which put every decision one
    tile ahead of the chart - the preview was scoring a shape nobody would play.
    """
    from adofai_layout import audit
    from adofai_layout.rhythm import build_with_pause

    bpm = 340.0
    rotations = [90.0, 45.0, 270.0, 180.0, 135.0, 225.0, 90.0, 180.0, 45.0]
    slots = _slots_for(rotations, bpm)
    ticks = _ticks_for(rotations, bpm)
    signs = [1, 1, -1, 1, -1, 1, 1, -1, 1]

    chart, _ = build_with_pause(ticks, bpm, presets=slots, signs=signs, pause_jump=0.0)

    # Walk the exported chart: each segment runs along the heading the previous
    # bends left it on, then the tile bends.
    expected = [(0.0, 0.0)]
    heading = 0.0
    for rotation, sign in zip(rotations, signs):
        x, y = expected[-1]
        expected.append((x + math.cos(math.radians(heading)), y + math.sin(math.radians(heading))))
        heading += sign * abs(180.0 - rotation)

    actual = track_points(chart.angle_data)
    assert len(actual) == len(expected)
    worst = max(math.dist(a, b) for a, b in zip(actual, expected))
    assert worst < 1e-6, worst
    assert audit.compare(chart, slots, signs)["wrong_turn"] == 0


def test_a_phrase_is_scored_against_its_own_tail() -> None:
    """A coiling phrase crosses itself before it ever meets the rest.

    Scoring only against committed phrases made every such tangle look clean,
    which is why the phrase planner could pick a 96-tile pattern that folded
    over its own middle and still call it free.
    """
    from adofai_layout.skeleton import Occupancy, SkeletonOptions, _score

    placed = [(0, (-1.0, 0.0, 1.0, 0.0))]
    for index in range(1, 9):
        placed.append((index, (100.0 + index, 100.0, 101.0 + index, 100.0)))
    placed.append((9, (0.0, -1.0, 0.0, 1.0)))

    points = [(0.0, 0.0)] * (len(placed) + 1)
    cost, detail = _score(
        Occupancy(), placed, points, [0.0] * 10, 0, 10, SkeletonOptions()
    )
    assert detail["far"] == 1, detail
    assert cost > 0.0


def test_the_beam_spends_fewer_twirls_than_fixed_patterns() -> None:
    """Eight shapes per phrase cannot follow the parity they inherit.

    Every 45-family turn can be drawn either way round, and which way is free
    depends on the parity the phrase inherited - a thing the pattern does not
    know and the beam carries as state. Same rhythm, same slots, same phrase
    cut: the beam should not spend more Twirls.
    """
    from adofai_layout import audit, skeleton
    from adofai_layout.grid import Slot
    from adofai_layout.rhythm import build_with_pause

    bpm = 340.0
    rotations = [90.0, 135.0, 270.0, 225.0, 90.0, 45.0, 270.0, 135.0] * 8
    slots = [Slot(rotation, 0.0, 1.0, "exact") for rotation in rotations]
    ticks = [0.0]
    for rotation in rotations:
        ticks.append(ticks[-1] + rotation * 1000.0 / (3.0 * bpm))
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]

    spend = {}
    for mode, width in (("pattern", 4), ("beam", 6)):
        options = skeleton.SkeletonOptions(mode=mode, beam=width)
        signs, report = skeleton.layout(slots, gaps, options=options)
        chart, built = build_with_pause(
            ticks, bpm, presets=slots, signs=signs, pause_jump=0.0
        )
        assert built["timing_drift_ms"] < 1e-9
        assert abs(built["twirls"] - report["twirls"]) <= 1
        assert audit.compare(chart, slots, signs)["wrong_turn"] == 0
        spend[mode] = built["twirls"]

    assert spend["beam"] < spend["pattern"], spend


def test_the_plan_prices_the_speed_events_the_file_gets() -> None:
    """The planner and the builder have to count the same events.

    One tile nudged and nudged back is two `SetSpeed` events, not one "phrase
    tempo change". When the two rules disagree the DP is costed in one currency
    and billed in another, which is how a plan that says 23 changes ends up
    writing 739.
    """
    from adofai_layout import speedplan
    from adofai_layout.grid import Slot
    from adofai_layout.rhythm import build_with_pause

    bpm = 340.0
    # A straight run, one tile nudged up, one nudged down, then a straight run.
    rotations = [180.0] * 6 + [90.0, 270.0] + [180.0] * 6
    multipliers = [1.0] * 6 + [2.0, 0.5] + [1.0] * 6
    slots = [
        Slot(rotation, 0.0, multiplier, "exact" if multiplier == 1.0 else "speed")
        for rotation, multiplier in zip(rotations, multipliers)
    ]
    ticks = [0.0]
    for slot in slots:
        ticks.append(
            ticks[-1] + slot.rotation * 1000.0 / (3.0 * bpm * slot.multiplier)
        )

    # 1 -> 2 -> 0.5 -> 1: entering, switching, leaving = three events.
    assert speedplan.count_speed_events(slots, bpm) == 3
    assert [index for index, _ in speedplan.speed_events(slots, bpm)] == [6, 7, 8]

    chart, report = build_with_pause(
        ticks, bpm, presets=slots, signs=[1] * len(slots), pause_jump=0.0
    )
    written = sum(1 for action in chart.actions if action.get("eventType") == "SetSpeed")
    assert written == speedplan.count_speed_events(slots, bpm)
    assert report["speed_events"] == written
    assert report["timing_drift_ms"] < 1e-9


# --- phrase cuts come from the ticks ---------------------------------------------


def test_a_pause_does_not_decide_where_a_phrase_ends() -> None:
    """The tempo planner spends long notes; the layout must not inherit its bookkeeping.

    Deriving phrase bounds from `slot.pause` made every silence a boundary, and on
    the 1875-tile chart 29 of them cut the chart into 26 phrases of one to three
    tiles. A phrase is a musical unit, and the evidence for it is in the gaps.
    """
    from adofai_layout import segment
    from adofai_layout.grid import Slot

    gaps = [90.0] * 200
    slots = [Slot(180.0, 0.0, 1.0, "exact") for _ in gaps]
    for index in range(20, 200, 20):
        slots[index] = Slot(180.0, 3.0, 1.0, "pause")  # 9 pauses, one every 20 tiles

    bounds = segment.phrase_bounds(gaps)
    assert all(end - start >= 16 for start, end in bounds)
    assert len(bounds) <= 4, bounds


def test_a_long_hold_is_a_boundary() -> None:
    """A silence out of scale with its neighbours is the one cue nobody misses."""
    from adofai_layout import segment

    gaps = [90.0] * 160
    gaps[79] = 900.0
    bounds = segment.phrase_bounds(gaps)
    assert any(abs(cut - 80) <= 2 for cut, _ in bounds[1:]), bounds


# --- seating: plans are drawn, measured, or dropped ------------------------------


def test_a_plan_is_only_a_drawing_that_can_be_reached() -> None:
    """Proposals are envelopes, not wishes.

    The first version placed anchors on a compass grid; on an 80-tile phrase that
    closes a circle those spots were unreachable and 34 of 40 trials missed by 12
    to 60 units. A blueprint's endpoint must be where its own turns lead.
    """
    from adofai_layout import seat
    from adofai_layout.grid import Slot
    from adofai_layout.skeleton import Occupancy, _State

    bpm = 340.0
    rotations = [90.0] * 24
    slots = [Slot(rotation, 0.0, 1.0, "exact") for rotation in rotations]
    magnitudes = [abs(180.0 - slot.rotation) for slot in slots]
    state = _State(0.0, 0.0, 0.0, 0.0, [], 1, 0, 0, 0, 0, Occupancy(), Occupancy())

    landings = seat.reachable_landings(state, magnitudes, 0, 24, slots)
    assert landings
    for item in landings:
        x, y, heading = 0.0, 0.0, 0.0
        for offset, turn in enumerate(item["turns"]):  # type: ignore[arg-type]
            x += math.cos(math.radians(heading))
            y += math.sin(math.radians(heading))
            heading += turn
        assert math.dist((x, y), item["anchor"]) < 1e-6  # type: ignore[arg-type]
        assert int(item["twirls"]) <= 2  # type: ignore[arg-type]


def test_a_plan_that_cannot_be_drawn_is_given_back_to_the_beam() -> None:
    """Forcing the least-bad plan makes a chart worse than no planner at all."""
    from adofai_layout import seat, segment, skeleton
    from adofai_layout.grid import Slot

    rotations = [90.0] * 96
    slots = [Slot(rotation, 0.0, 1.0, "exact") for rotation in rotations]
    gaps = [rotation * 1000.0 / (3.0 * 340.0) for rotation in rotations]

    options = skeleton.SkeletonOptions(anchor_weight=0.0)
    signs, report = seat.layout_with_plans(
        slots, gaps, options=options, bounds=segment.phrase_bounds(gaps), trials=1
    )
    assert len(signs) == len(slots)
    plain, _ = skeleton.layout(slots, gaps, options=options)
    # With every plan rejected, the phrase is drawn by the beam alone.
    assert signs == plain
