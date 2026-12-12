"""Validate and merge weighted human review exports for one survey batch."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


WEIGHTS = {"low": 1, "high": 2}
RATINGS = {1, 2, 3, 4, 5}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def validate_export(path: Path, raw: bytes, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    data = json.loads(raw.decode("utf-8-sig"))
    expected_batch = manifest["batch"]
    if not isinstance(data, dict) or data.get("version") != 1 or data.get("batch") != expected_batch:
        raise ValueError(f"{path}: expected version 1 and batch {expected_batch}")
    expected = {row["id"]: row for row in manifest["questions"]}
    evaluations = data.get("evaluations")
    if not isinstance(evaluations, list):
        raise ValueError(f"{path}: evaluations must be an array")
    seen = set()
    for evaluation in evaluations:
        if not isinstance(evaluation, dict):
            raise ValueError(f"{path}: evaluation must be an object")
        identifier = evaluation.get("id")
        if not isinstance(identifier, str) or identifier in seen or identifier not in expected:
            raise ValueError(f"{path}: duplicate or unknown question {identifier!r}")
        seen.add(identifier)
        hash_field = "full_sha256" if manifest.get("review_scope") == "whole_chart" else "sha256"
        if evaluation.get("sha256") != expected[identifier][hash_field]:
            raise ValueError(f"{path}: hash mismatch for {identifier}")
        rating = evaluation.get("rating")
        if rating is not None and (type(rating) is not int or rating not in RATINGS):
            raise ValueError(f"{path}: invalid rating for {identifier}: {rating!r}")
        tags = evaluation.get("tags")
        if (not isinstance(tags, list) or any(not isinstance(tag, str) or not tag for tag in tags)
                or not isinstance(evaluation.get("notes"), str) or type(evaluation.get("skipped")) is not bool):
            raise ValueError(f"{path}: invalid fields for {identifier}")
    return evaluations


def merge(manifest_path: Path, low_path: Path, high_path: Path, output: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    expected_batch = manifest.get("batch")
    if not expected_batch:
        raise ValueError(f"{manifest_path}: missing batch")
    sources = {"low": low_path, "high": high_path}
    originals = {level: path.read_bytes() for level, path in sources.items()}
    exports = {level: validate_export(path, originals[level], manifest) for level, path in sources.items()}

    by_level = {level: {row["id"]: row for row in evaluations} for level, evaluations in exports.items()}
    questions = {row["id"]: row for row in manifest["questions"]}
    merged = []
    rating_counts = {level: Counter() for level in WEIGHTS}
    tag_counts = {level: Counter() for level in WEIGHTS}
    weighted_tag_counts = Counter()
    disagreements = []
    for identifier, question in questions.items():
        rows = {level: by_level[level].get(identifier) for level in WEIGHTS}
        active = {level: row for level, row in rows.items() if row is not None and not row["skipped"]}
        ratings = {level: row["rating"] for level, row in active.items() if row.get("rating") is not None}
        weighted_sum = sum(rating * WEIGHTS[level] for level, rating in ratings.items())
        effective_weight = sum(WEIGHTS[level] for level in ratings)
        weighted_rating = weighted_sum / effective_weight if effective_weight else None
        if len(set(ratings.values())) > 1:
            disagreements.append({"id": identifier, "low": ratings.get("low"), "high": ratings.get("high")})
        tag_votes = Counter()
        for level, row in active.items():
            if level in ratings:
                rating_counts[level][ratings[level]] += 1
            for tag in set(row["tags"]):
                tag_counts[level][tag] += 1
                tag_votes[tag] += WEIGHTS[level]
        weighted_tag_counts.update(tag_votes)
        merged.append({
            "id": identifier,
            "sha256": question["full_sha256"] if manifest.get("review_scope") == "whole_chart" else question["sha256"],
            "kind": question.get("kind"),
            "source_file": question.get("source_file"),
            "review_span": question.get("source_tiles"),
            "responses": rows,
            "rating_weighted_sum": weighted_sum,
            "rating_effective_weight": effective_weight,
            "rating_weighted_mean": weighted_rating,
            "tag_effective_votes": dict(sorted(tag_votes.items())),
        })

    report = {
        "version": 1,
        "batch": expected_batch,
        "manifest": str(manifest_path.resolve()),
        "weights": WEIGHTS,
        "questions": len(merged),
        "low_records": len(exports["low"]),
        "high_records": len(exports["high"]),
        "low_rated": sum(rating_counts["low"].values()),
        "high_rated": sum(rating_counts["high"].values()),
        "low_skipped": sum(1 for row in exports["low"] if row["skipped"]),
        "high_skipped": sum(1 for row in exports["high"] if row["skipped"]),
        "rating_counts": {level: {str(rating): counts[rating] for rating in sorted(RATINGS)}
                          for level, counts in rating_counts.items()},
        "effective_rating_votes": sum(row["rating_effective_weight"] for row in merged),
        "tag_counts": {level: dict(sorted(counts.items())) for level, counts in tag_counts.items()},
        "tag_effective_votes": dict(sorted(weighted_tag_counts.items())),
        "rating_disagreements": disagreements,
        "evaluation_note": "Ratings and checked tags count twice for high and once for low. Skips and missing fields cast no vote; notes retain their source.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with TemporaryDirectory(prefix="review-feedback-", dir=output.parent) as temp:
        staging = Path(temp) / "feedback"
        staging.mkdir()
        for level, raw in originals.items():
            (staging / f"{level}_weight.json").write_bytes(raw)
        with (staging / "weighted_feedback.jsonl").open("w", encoding="utf-8") as handle:
            for row in merged:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staging / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--low", type=Path, required=True)
    parser.add_argument("--high", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(merge(args.manifest, args.low, args.high, args.out), ensure_ascii=False, indent=2))
