import json
import runpy
from pathlib import Path

import numpy as np

from adofai_layout.dataset import SHAPE_FEATURES


OPTIMIZER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "optimize_taste.py"))


def test_source_siblings_and_negatives_stay_in_same_split(tmp_path):
    filenames = ["source__level.adofai", "source__backup.adofai"]
    filenames.extend(f"other{i}__level.adofai" for i in range(10))
    dataset_path = tmp_path / "training.jsonl"
    with dataset_path.open("w", encoding="utf-8") as handle:
        for index, filename in enumerate(filenames):
            features = dict.fromkeys(SHAPE_FEATURES, 0.0)
            for label, variant in ((1, "curated_positive"), (0, "subtle_flip")):
                handle.write(json.dumps({
                    "path": filename if label else "", "sha256": str(index),
                    "features": features, "label": label, "variant": variant,
                }) + "\n")

    _, _, _, references, archives = OPTIMIZER["read_dataset"](dataset_path)
    train, validation, test = OPTIMIZER["split_archives"](archives, seed=7)
    assert np.all(train.astype(int) + validation + test == 1)
    assert len(set(archives[:4])) == 1
    for mask in (train, validation, test):
        assert mask.any()
        assert np.array_equal(mask[references], mask)
        assert np.all(mask[:4] == mask[0])


def test_pair_accuracy_compares_variant_to_its_own_positive():
    # Both pairs have the same margin even though the absolute score ranges differ.
    x = np.array([[10.0], [9.0], [2.0], [1.0]])
    y = np.array([1, 0, 1, 0])
    variants = np.array(["curated_positive", "subtle_flip", "curated_positive", "subtle_jitter"])
    references = np.array([0, 0, 2, 2])
    model = {"weights": [1.0], "mean": [0.0], "std": [1.0], "bias": 0.0}
    result = OPTIMIZER["evaluate"](model, x, y, variants, references, np.ones(4, dtype=bool))
    assert result["auc"] == 0.75
    assert result["hard_pair_accuracy"] == 1.0
