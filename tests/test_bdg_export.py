import pytest

from adofai_layout.bdg_export import (
    base_pseudo_angle,
    build_bdg_chart,
    expand_pseudo_presses,
    parse_bdg_request,
)


def request(groups):
    return parse_bdg_request({"schema_version": 1, "groups": groups, "song": "Test"})


@pytest.mark.parametrize(
    ("bpm", "expected"),
    [(40, 15), (60, 15), (100, 20), (140, 25), (180, 30), (300, 30)],
)
def test_base_pseudo_angle_is_bpm_dependent_and_capped(bpm, expected):
    assert base_pseudo_angle(bpm) == expected


def test_request_parser_rejects_unknown_schema_and_invalid_groups():
    with pytest.raises(ValueError, match="schema_version"):
        parse_bdg_request({"schema_version": 2, "groups": []})
    with pytest.raises(ValueError, match="at least one"):
        parse_bdg_request({"schema_version": 1, "groups": []})
    with pytest.raises(ValueError, match="finite"):
        request([{"beat": 0, "time_ms": float("nan"), "bpm": 120, "count": 1}])
    with pytest.raises(ValueError, match="count"):
        request([{"beat": 0, "time_ms": 0, "bpm": 120, "count": 0}])


def test_request_parser_rejects_non_monotonic_groups():
    with pytest.raises(ValueError, match="strictly increasing"):
        request([
            {"beat": 1, "time_ms": 100, "bpm": 120, "count": 1},
            {"beat": 2, "time_ms": 90, "bpm": 120, "count": 1},
        ])


def test_double_and_triple_press_expand_by_count_and_scale_angle():
    expanded = expand_pseudo_presses(request([
        {"beat": 0, "time_ms": 0, "bpm": 100, "count": 2},
        {"beat": 1, "time_ms": 1000, "bpm": 100, "count": 3},
    ]))
    assert expanded.target_ticks_ms == pytest.approx([0, 500, 1000, 1600, 2200, 2800])
    assert expanded.original_hit_indices == [0, 2]
    assert expanded.pseudo_tile_indices == [1, 3, 4]
    assert [x["applied_angle_deg"] for x in expanded.pseudo_tiles] == [20, 10, 10]
    assert expanded.turn_adjustments == [20, -20, 10, 10, -20]


def test_tight_interval_preserves_route_turn_and_source_hit_time():
    expanded = expand_pseudo_presses(request([
        {"beat": 0, "time_ms": 0, "bpm": 100, "count": 3},
        {"beat": 1, "time_ms": 2, "bpm": 100, "count": 1},
    ]))
    assert expanded.original_hit_indices == [0, 3]
    assert expanded.pseudo_tile_indices == [1, 2]
    assert expanded.target_ticks_ms == pytest.approx([0, 2 / 3, 4 / 3, 2])
    assert expanded.pseudo_tiles[0]["applied_angle_deg"] == pytest.approx(10)
    assert expanded.turn_adjustments == pytest.approx([10, 10, -20])


def test_terminal_group_extends_tail_and_reports_extension():
    expanded = expand_pseudo_presses(request([
        {"beat": 0, "time_ms": 0, "bpm": 100, "count": 2},
        {"beat": 1, "time_ms": 1000, "bpm": 100, "count": 2},
    ]))
    assert expanded.original_hit_indices == [0, 2]
    assert expanded.target_ticks_ms[-1] > 1000
    assert expanded.tail_extension_ms == pytest.approx(1200)


def test_chart_build_reloads_and_preserves_original_hits(tmp_path):
    from adofai_layout.audit import read_turns
    from adofai_layout.parser import load_chart

    req = request([
        {"beat": 0, "time_ms": 100, "bpm": 100, "count": 2},
        {"beat": 1, "time_ms": 1100, "bpm": 100, "count": 1},
    ])
    report = build_bdg_chart(req, tmp_path / "chart.adofai")
    assert report["original_hit_timing_drift_ms"] <= 0.001
    assert report["pseudo_tiles"][0]["applied_angle_deg"] == 20
    chart = load_chart(tmp_path / "chart.adofai")
    turns = read_turns(chart)
    assert turns[0]["turn"] == pytest.approx(20)
    assert turns[1]["turn"] == pytest.approx(-20)
    assert turns[0]["rotation"] != pytest.approx(20)  # route turn != duration rotation
    assert chart.speed_actions()
    assert (tmp_path / "chart.adofai").exists()
    assert (tmp_path / "chart.adofai.report.json").exists()


def test_unrepresentable_dense_multi_press_does_not_publish_file(tmp_path):
    req = request([
        {"beat": 0, "time_ms": 0, "bpm": 100, "count": 3},
        {"beat": 1, "time_ms": 0.01, "bpm": 100, "count": 1},
    ])
    output = tmp_path / "must-not-exist.adofai"
    with pytest.raises(ValueError, match="ADOFAI limits"):
        build_bdg_chart(req, output)
    assert not output.exists()


def test_cli_bdg_export_writes_chart_and_report(tmp_path, capsys):
    import json

    from adofai_layout.cli import main

    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps({
        "schema_version": 1,
        "groups": [
            {"beat": 0, "time_ms": 0, "bpm": 100, "count": 2},
            {"beat": 1, "time_ms": 1000, "bpm": 100, "count": 1},
        ],
    }), encoding="utf-8")
    output_path = tmp_path / "chart.adofai"
    assert main(["bdg-export", "--request", str(request_path), "--out", str(output_path)]) == 0
    assert output_path.exists()
    result = json.loads(capsys.readouterr().out)
    assert result["tiles"] == 3
    assert result["original_hit_timing_drift_ms"] <= 0.001

