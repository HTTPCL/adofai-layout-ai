from pathlib import Path
import runpy

import numpy as np
import pytest

torch = pytest.importorskip("torch")


EXPERIMENT = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "train_small_ranker.py")
)


def test_local_shape_features_ignore_global_rotation_and_mirror():
    from adofai_layout.geometry import heading_deltas

    angles = [0.0, 90.0, 180.0, 270.0, 0.0, 175.0, 45.0, 225.0] * 10
    feature = EXPERIMENT["local_features"]
    expected = feature(angles, (16, 48))
    assert len(expected) == 16
    assert len(heading_deltas(angles)) == len(angles) - 1
    np.testing.assert_allclose(feature([(angle + 60) % 360 for angle in angles], (16, 48)), expected)
    np.testing.assert_allclose(feature([(-angle) % 360 for angle in angles], (16, 48)), expected)


def test_layout_checkpoint_reloads_on_cpu(tmp_path):
    values = torch.randn(12, 2, 33, generator=torch.Generator().manual_seed(7))
    train = [True] * 8 + [False] * 4
    validation = [False] * 8 + [True] * 4
    saved, predictions = EXPERIMENT["fit"]("mlp", values, train, validation, epochs=2, seed=7)
    assert sum(parameter.numel() for parameter in saved["state_dict"].values()) == 1633
    torch.save(saved, tmp_path / "mlp.pt")
    np.testing.assert_allclose(
        EXPERIMENT["score_checkpoint"](tmp_path / "mlp.pt", values.numpy()), predictions
    )


@pytest.fixture
def reranker(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return runpy.run_path(str(scripts / "rerank_layout.py"))


def test_rerank_penalizes_broken_motif_only_when_rhythm_repeats(reranker):
    detect = reranker["motif_breaks"]
    penalty = reranker["rule_penalty"]
    turns = [90, -90] * 16
    gaps = [100, 200] * 16
    pieces = [(0, 32)]
    assert penalty(detect(turns, gaps, pieces)) == 0
    assert penalty(detect([0] * 32, gaps, pieces)) == 0
    # Irregular signs that cannot be explained by any of the allowed motif periods.
    turns = [90] * 32
    for index in (1, 4, 5, 9, 12, 15, 17, 22, 24, 25, 29):
        turns[index] = -90
    broken = detect(turns, gaps, pieces)
    assert penalty(broken) > 2  # more than the entire bounded model score range
    assert detect([-turn for turn in turns], gaps, pieces) == broken
    assert detect(turns, list(range(100, 132)), pieces) == []


def test_rerank_retains_only_a_tenth_of_the_symmetry_score_effect(tmp_path, reranker):
    feature_names = EXPERIMENT["FEATURE_NAMES"]
    model = EXPERIMENT["ranker"]("linear")
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
        model.weight[0, feature_names.index("symmetry_score")] = 2
        model.weight[0, feature_names.index("symmetry_order")] = 1
    checkpoint = tmp_path / "linear.pt"
    torch.save({"model": "linear", "feature_version": EXPERIMENT["VERSION"],
                "feature_names": list(feature_names), "state_dict": model.state_dict(),
                "mean": torch.ones(33), "std": torch.ones(33)}, checkpoint)
    baseline = np.ones((2, 33), dtype=np.float32)
    baseline[1, feature_names.index("symmetry_score")] += 0.25
    baseline[1, feature_names.index("symmetry_order")] += 1
    raw, symmetry, bounded = reranker["model_terms"](checkpoint, baseline)
    np.testing.assert_allclose(raw, [0, 1.5])
    np.testing.assert_allclose(symmetry, [0, 0.15])
    np.testing.assert_allclose(bounded, [0, np.tanh(0.15)], atol=1e-7)


def test_same_song_and_mirrored_layout_group_before_partition(tmp_path):
    from adofai_layout.dataset import chart_hash
    from adofai_layout.model import Chart
    from adofai_layout.parser import export_chart

    def entry(filename, angles):
        path = export_chart(Chart(angle_data=angles, bpm=100), tmp_path / filename)
        return {"path": str(path), "sha256": chart_hash(path)}

    same_song_a = entry("[A] Song by Author1__main.adofai", [0, 15, 40, 130])
    same_song_b = entry("[B] Song by Author2__backup.adofai", [0, 16, 60, 131])
    mirror = entry("Alias.adofai", [0, 345, 320, 230])
    others = [entry(f"Other {i}.adofai", [0, 55 + i, 60, 130]) for i in range(5)]
    entries = [same_song_a, same_song_b, mirror, *others]
    splits = EXPERIMENT["split_entries"](entries, seed=7)
    assert same_song_a["group"] == same_song_b["group"] == mirror["group"]
    assert set(splits.values()) == {"train", "validation", "test"}
