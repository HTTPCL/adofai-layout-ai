"""Build a local survey of 100 real, full-length charts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from adofai_layout.dataset import scan_charts
from adofai_layout.geometry import heading_deltas, track_points
from adofai_layout.loader_check import validate
from adofai_layout.model import Chart
from adofai_layout.parser import dump_chart, load_chart
from adofai_layout.render import _fit_transform, _path
from adofai_layout.settings import default_settings
from adofai_layout.timing import simulate_times


TIMING_EVENTS = {"Twirl", "Pause", "SetSpeed"}
SPECIAL_EVENTS = {"MultiPlanet", "Hold", "FreeRoam", "FreeRoamRemove", "ScaleRadius", "SetPlanetRotation"}
REVIEW_PROMPTS = {
    "ambiguous_axis": "这段能找到一条有意义的中轴吗？如果不能，哪几格最破坏这种感觉？",
    "ambiguous_completion": "这段有没有值得补全的结构？如果有，你会补在哪一端、从第几格开始，还是保留现在的收尾？",
    "varied_repeat": "你会在哪里把这段切开？哪些格的手法相同，哪里是在变奏、过渡，或者其实是另一种手法？",
    "timing_contrast": "这段的走线和敲击节奏给你的感觉一致吗？如果你觉得有一段是匀速的，请写清是哪几格、指 BPM 还是敲击间隔。",
    "phrase_boundary": "哪里像一个手法结束、另一个手法开始？这个接法好在哪里，还是你会在别处切分？",
}


def excerpt(source: Chart, start: int, end: int, times, bpms) -> Chart:
    """Slice zero-based inclusive tiles, keeping the incoming speed and rotation state."""
    events = []
    initial_twirl = False
    for action in source.actions:
        kind = action.get("eventType")
        if kind not in TIMING_EVENTS:
            continue
        floor = int(action.get("floor", 0))
        if kind == "Twirl" and 0 <= floor <= start:
            initial_twirl = not initial_twirl
        elif start < floor <= end:
            events.append({**action, "floor": floor - start})
    if initial_twirl:
        pending = next((i for i, action in enumerate(events)
                        if action["eventType"] == "Twirl" and action["floor"] == 1), None)
        if pending is None:
            events.insert(0, {"floor": 1, "eventType": "Twirl"})
        else:
            events.pop(pending)
    chart = Chart(angle_data=source.angle_data[start:end + 1], bpm=bpms[start], actions=events)
    expected = np.asarray(times[start:end + 1]) - times[start]
    actual = np.asarray(simulate_times(chart)[0])
    if not np.allclose(expected, actual, rtol=0, atol=1e-6):
        raise ValueError("Excerpt timing differs from the corpus chart")
    return chart


def diagnostics(chart: Chart) -> dict[str, float]:
    angles = chart.angle_data
    points = np.array(track_points(angles))
    positions = points[:, 0] + 1j * points[:, 1]
    mirror_error = reflection_error(positions)
    # Look for long symmetric cores inside an asymmetric window; this is a
    # selection cue for the reviewer, not a symmetry-completion label.
    trimmed_error = min(
        reflection_error(candidate)
        for trim in (len(positions) // 6, len(positions) // 4)
        for candidate in (positions[trim:], positions[:-trim])
    )
    turns = np.asarray(heading_deltas(angles[:-1]))
    periodicity = max(float(np.mean(np.abs(turns[k:] - turns[:-k]) < 1e-4))
                      for k in range(4, min(17, len(turns) // 2)))
    times, bpms = simulate_times(chart)
    intervals = np.diff(times)
    return {
        "mirror_error": mirror_error, "trimmed_mirror_error": trimmed_error, "repeated_turns": periodicity,
        "heading_variety": float(np.mean(abs(turns) > 1e-4)),
        "interval_cv": float(np.std(intervals) / np.mean(intervals)),
        "bpm_relative_range": float(np.ptp(bpms[1:]) / np.mean(bpms[1:])),
    }


def reflection_error(positions: np.ndarray) -> float:
    """Fit a reflection against the same path traversed backwards."""
    centered = positions - positions.mean()
    reversed_path = centered[::-1]
    anchor = np.sum(centered * reversed_path)
    reflected = (anchor / abs(anchor) if abs(anchor) else 1) * centered.conj()
    scale = max(1.0, float(np.sqrt(np.mean(abs(centered) ** 2))))
    return float(np.sqrt(np.mean(abs(reflected - reversed_path) ** 2)) / scale)


def uncertain_metrics(chart: Chart) -> dict[str, float]:
    # The last heading controls a hit interval but does not draw a visible edge.
    turns = (np.asarray(heading_deltas(chart.angle_data)) + 180) % 360 - 180
    visible = turns[:-1]
    points = np.asarray(track_points(chart.angle_data))
    positions = points[:, 0] + 1j * points[:, 1]
    paired = np.abs((visible - visible[::-1] + 180) % 360 - 180)
    consecutive = np.convolve(abs(visible), np.full(8, 1 / 8), mode="valid")
    periods = []
    for lag in range(4, min(17, len(visible) // 2)):
        equal = np.abs((visible[lag:] - visible[:-lag] + 180) % 360 - 180) < 3
        # Require a meaningful number of matching turns rather than matching long straights.
        active = (abs(visible[lag:]) > 5) | (abs(visible[:-lag]) > 5)
        if np.count_nonzero(active) >= 8:
            periods.append(float(np.mean(equal[active])))
    repeat_fraction = max(periods, default=0.0)
    times, bpms = simulate_times(chart)
    intervals = np.diff(times)
    best_core_error = min(
        reflection_error(candidate)
        for trim in (len(positions) // 6, len(positions) // 4)
        for candidate in (positions[trim:], positions[:-trim])
    )
    mirror_error = reflection_error(positions)
    return {
        "axis_error": mirror_error,
        "axis_turn_agreement": float(np.mean(paired < 5)),
        "core_error": best_core_error,
        "core_gain": mirror_error - best_core_error,
        "repeat_on_turns": repeat_fraction,
        "turn_variety": float(len(np.unique(np.round(visible / 15))) / 24),
        "turn_intensity": float(np.mean(abs(visible)) / 180),
        "interval_cv": float(np.std(intervals) / np.mean(intervals)),
        "bpm_relative_std": float(np.std(bpms[1:]) / np.mean(bpms[1:])),
        "turn_transition": float(np.max(abs(consecutive[8:] - consecutive[:-8])) / 180),
    }


def select_uncertain(pool: list[tuple[Chart, dict]]) -> list[tuple[Chart, dict]]:
    def timing_contrast(info):
        hit, bpm = info["interval_cv"], info["bpm_relative_std"]
        return min(hit if bpm < 0.04 else bpm, 0.6) - min(hit, bpm)

    buckets = (
        ("ambiguous_axis", 20, lambda p: .012 < p["axis_error"] < .20 and .28 <= p["axis_turn_agreement"] < .93,
         lambda p: abs(p["axis_error"] - .06) + .12 * abs(p["axis_turn_agreement"] - .65)),
        ("ambiguous_completion", 20, lambda p: p["core_error"] < .16 and p["core_gain"] > .065,
         lambda p: p["core_error"] - .3 * min(p["core_gain"], .4)),
        ("varied_repeat", 20, lambda p: .51 <= p["repeat_on_turns"] <= .93,
         lambda p: abs(p["repeat_on_turns"] - .76)),
        ("timing_contrast", 10, lambda p: p["interval_cv"] < .07 and p["bpm_relative_std"] > .11,
         lambda p: -timing_contrast(p)),
        ("timing_contrast", 10, lambda p: p["bpm_relative_std"] < .04 and p["interval_cv"] > .13,
         lambda p: -timing_contrast(p)),
        ("phrase_boundary", 20, lambda p: p["turn_transition"] > .20 and p["turn_variety"] > .16,
         lambda p: -p["turn_transition"]),
    )
    axes = ("axis_error", "repeat_on_turns", "turn_variety", "turn_intensity", "interval_cv", "turn_transition")
    selected, used_groups, used_layouts = [], set(), set()
    for label, quota, eligible, priority in buckets:
        # Shortlist one strong example per source, then spread the selections
        # over several shape and timing profiles instead of taking lookalikes.
        shortlist, seen = [], set()
        for chart, info in sorted(pool, key=lambda item: priority(item[1])):
            group = info["source_group"]
            if group in used_groups or group in seen or info["source_layout"] in used_layouts or not eligible(info):
                continue
            if info["turn_intensity"] < .10 or info["turn_variety"] < .12:
                continue
            seen.add(group)
            shortlist.append((chart, info))
            if len(shortlist) >= 4 * quota:
                break
        chosen = []
        for _ in range(quota):
            best = None
            for index, (chart, info) in enumerate(shortlist):
                if info["source_layout"] in used_layouts or info["source_group"] in used_groups:
                    continue
                vector = np.clip([info[axis] for axis in axes], 0, 1)
                gap = min((np.linalg.norm(vector - other) for other in chosen), default=0)
                score = index / max(1, len(shortlist) - 1) - 1.75 * min(gap, .55)
                if best is None or score < best[0]:
                    best = (score, chart, info, vector)
            if best is None:
                raise ValueError(f"Not enough distinct challenging fragments for {label}")
            _, chart, info, vector = best
            used_groups.add(info["source_group"])
            used_layouts.add(info["source_layout"])
            chosen.append(vector)
            selected.append((chart, {**info, "kind": "corpus_excerpt", "selection": label,
                                     "prompt": REVIEW_PROMPTS[label]}))
    return selected


def pick_real(root: Path, rng: random.Random, *, uncertain: bool = False) -> list[tuple[Chart, dict]]:
    paths = sorted(scan_charts(root))
    rng.shuffle(paths)
    pool = []
    groups = set()
    for path in paths:
        group = re.sub(r"^\[[^]]+\]\s*", "", path.stem.partition("__")[0]).casefold().split(" by ", 1)[0]
        if group in groups:
            continue
        try:
            source = load_chart(path)
            times, bpms = simulate_times(source)
            if not 33 <= source.tile_count <= 12000 or source.mid_twirl:
                continue
            if not np.isfinite(times).all() or not np.isfinite(bpms).all() or min(np.diff(times)) <= 0:
                continue
            if any(a.get("eventType") in SPECIAL_EVENTS for a in source.actions):
                continue
            turns = np.round(heading_deltas(source.angle_data[:-1]), 4)
            # A global rotation or reflection should not make a duplicate a new question.
            turns = (turns + 180) % 360 - 180
            mirror = (-turns + 180) % 360 - 180
            layout = hashlib.sha256(min(turns.tobytes(), mirror.tobytes())).hexdigest()
            for size in (33, 49, 65):
                if size > source.tile_count:
                    continue
                divisions = 12 if uncertain else 5
                for start in sorted({round((source.tile_count - size) * i / divisions) for i in range(divisions + 1)}):
                    end = start + size - 1
                    if min(np.diff(times[start:end + 1])) <= 0:
                        continue
                    chart = excerpt(source, start, end, times, bpms)
                    hints = uncertain_metrics(chart) if uncertain else diagnostics(chart)
                    if not uncertain and hints["heading_variety"] < 0.15:
                        continue
                    pool.append((chart, {"source_file": str(path.resolve()), "source_tiles": [start + 1, end + 1],
                                         "source_group": group, "source_layout": layout, **hints}))
            if pool and pool[-1][1]["source_group"] == group:
                groups.add(group)
        except (ValueError, OSError, TypeError, AttributeError, OverflowError):
            continue
    if uncertain:
        return select_uncertain(pool)
    selected, used_groups, used_layouts = [], set(), set()
    for label, metric, eligible in (
        ("mirror_like", lambda p: p["mirror_error"], lambda p: True),
        ("possible_completion", lambda p: p["trimmed_mirror_error"],
         lambda p: p["trimmed_mirror_error"] + 0.02 < p["mirror_error"]),
        ("repeated_sections", lambda p: -p["repeated_turns"], lambda p: True),
        ("constant_bpm", lambda p: p["bpm_relative_range"], lambda p: True),
        ("even_intervals", lambda p: p["interval_cv"], lambda p: True),
    ):
        quota = 20
        for chart, info in sorted(pool, key=lambda item: metric(item[1])):
            if info["source_group"] in used_groups or info["source_layout"] in used_layouts or not eligible(info):
                continue
            selected.append((chart, {**info, "kind": "corpus_excerpt", "selection": label}))
            used_groups.add(info["source_group"])
            used_layouts.add(info["source_layout"])
            quota -= 1
            if quota == 0:
                break
        if quota:
            raise ValueError(f"Not enough distinct supported corpus excerpts for {label}")
    return selected


def preview(chart: Chart, *, review_span: tuple[int, int] | None = None,
            first_floor: int | None = None) -> str:
    points = track_points(chart.angle_data)
    fit, _ = _fit_transform(points, 0, 0, 800, 400, pad=30)
    points = fit(points)
    if review_span is None:
        dots = "".join(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5"><title>第 {i + 1} 格</title></circle>'
            for i, (x, y) in enumerate(points)
        )
        highlight = ""
    else:
        start, end = review_span
        dots = ""
        highlight = f'<path d="{_path(points[start - 1:end])}" stroke="#ad2584" stroke-width="3" fill="none"/>'
    labels = ""
    if first_floor is not None:
        indices = sorted({*range(0, len(points), 8), len(points) - 1})
        labels = "".join(
            f'<text x="{points[i][0] + 5:.2f}" y="{points[i][1] - 6:.2f}">{first_floor + i}</text>'
            for i in indices
        )
        labels = (f'<g fill="#1e3051" stroke="#f7f9fe" stroke-width="3" paint-order="stroke" '
                  f'font-family="sans-serif" font-size="13">{labels}</g>')
    x, y = points[0]
    end_x, end_y = points[-1]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 400">'
            '<rect width="800" height="400" fill="#f7f9fe"/>'
            f'<path d="{_path(points)}" stroke="#395ab4" stroke-width="{1.5 if review_span else 3}" fill="none"/>'
            f'{highlight}'
            f'<g fill="#395ab4">{dots}</g>'
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="#118456"/>'
            f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="6" fill="#d45232"/>{labels}</svg>')


def write_review_chart(chart: Chart, path: Path) -> tuple[Chart, float]:
    payload = json.loads(dump_chart(chart))
    # Preserve source precision: four-decimal rounding can shift timings.
    payload["angleData"] = chart.angle_data
    for action in payload["actions"]:
        if action.get("eventType") == "SetSpeed" and "speedType" not in action:
            # The timing simulator already treats a legacy omitted mode as absolute BPM.
            action["speedType"] = "Bpm"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8-sig")
    problems = validate(path)
    if problems:
        raise ValueError(f"{path.name}: {problems[:5]}")
    decoded = load_chart(path)
    before = np.asarray(simulate_times(chart)[0])
    after = np.asarray(simulate_times(decoded)[0])
    drift = float(np.max(np.abs(before - after)))
    if not np.isfinite(after).all() or np.any(np.diff(after) <= 0) or drift > 1e-6:
        raise ValueError(f"{path.name}: bad round-trip timing, drift={drift}")
    return decoded, drift


def publish_full_downloads(output: Path) -> None:
    """Package full-length downloads and render the requested review scope."""
    manifest_path = output / "review-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    template = Path(__file__).with_name("layout_review.html").read_text(encoding="utf-8")
    whole_review = manifest.get("review_scope") == "whole_chart"
    fragment_review = manifest.get("review_scope") == "uncertain_fragment"
    if (whole_review or fragment_review) and (len(manifest["questions"]) != 100 or
            any(row["kind"] != "corpus_excerpt" for row in manifest["questions"])):
        raise ValueError("This review requires 100 real sources")
    questions = []
    with TemporaryDirectory(prefix="full-charts-", dir=output) as temporary:
        staging = Path(temporary)
        zip_name = "layout-review-charts.zip"
        with ZipFile(staging / zip_name, "w", ZIP_DEFLATED) as archive:
            for row in manifest["questions"]:
                name = row["id"]
                excerpt_path = output / "charts" / f"{name}.adofai"
                excerpt_bytes = excerpt_path.read_bytes()
                if hashlib.sha256(excerpt_bytes).hexdigest() != row["sha256"]:
                    raise ValueError(f"{name}: review excerpt hash changed")
                reviewed = load_chart(excerpt_path)
                full_path = staging / excerpt_path.name
                if row["kind"] == "corpus_excerpt":
                    source = load_chart(row["source_file"])
                    start, end = row["source_tiles"]
                    if source.mid_twirl or source.angle_data[start - 1:end] != reviewed.angle_data:
                        raise ValueError(f"{name}: full chart does not match the review excerpt")
                    before, bpms = simulate_times(source)
                    expected = np.asarray(before[start - 1:end]) - before[start - 1]
                    np.testing.assert_allclose(simulate_times(reviewed)[0], expected, atol=1e-6, rtol=0)
                    # Keep the whole route and timing in an editor file without external assets.
                    chosen = Chart(
                        angle_data=source.angle_data, bpm=bpms[0], settings=reviewed.settings,
                        actions=[action for action in source.actions if action.get("eventType") in TIMING_EVENTS
                                 and 0 < int(action["floor"]) <= source.tile_count],
                    )
                    full, _ = write_review_chart(chosen, full_path)
                    if full.angle_data != source.angle_data:
                        raise ValueError(f"{name}: full chart angles changed during export")
                    after, exported_bpms = simulate_times(full)
                    np.testing.assert_allclose(after, before, atol=1e-6, rtol=0)
                    np.testing.assert_array_equal(exported_bpms, bpms)
                else:
                    full_path.write_bytes(excerpt_bytes)
                    full = reviewed
                    start, end = 1, full.tile_count

                row["full_tiles"] = full.tile_count
                row["full_sha256"] = hashlib.sha256(full_path.read_bytes()).hexdigest()
                if whole_review or fragment_review:
                    (staging / f"{name}.svg").write_text(preview(full, review_span=(start, end)), encoding="utf-8")
                questions.append({"id": name, "tiles": reviewed.tile_count,
                                  "sha256": row["full_sha256"] if whole_review else row["sha256"],
                                  "full_tiles": full.tile_count, "review_span": [start, end]})
                if fragment_review:
                    questions[-1].update(prompt=row["prompt"], full_sha256=row["full_sha256"])
                archive.write(full_path, f"charts/{full_path.name}")

        if whole_review or fragment_review:
            digest = hashlib.sha256(json.dumps(questions).encode()).hexdigest()[:16]
            prefix = "layout-fragment" if fragment_review else "layout-whole"
            manifest["batch"] = f"{prefix}-{digest}"
        payload = json.dumps({"batch": manifest["batch"], "wholeReview": whole_review,
                              "fragmentReview": fragment_review, "questions": questions})
        (staging / "index.html").write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
        (staging / manifest_path.name).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        downloads = output / "full-charts"
        downloads.mkdir(exist_ok=True)
        for path in staging.glob("*.adofai"):
            path.replace(downloads / path.name)
        if whole_review or fragment_review:
            overviews = output / "whole-previews"
            overviews.mkdir(exist_ok=True)
            for path in staging.glob("*.svg"):
                path.replace(overviews / path.name)
        (staging / zip_name).replace(output / zip_name)
        (staging / manifest_path.name).replace(manifest_path)
        (staging / "index.html").replace(output / "index.html")
    print(f"Published {len(questions)} full-chart downloads in {output.resolve()}")


def build(root: Path, output: Path, seed: int, *, uncertain: bool = False) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new review directory: {output}")
    rng = random.Random(seed)
    charts = pick_real(root, rng, uncertain=uncertain)
    rng.shuffle(charts)

    output.mkdir(parents=True, exist_ok=False)
    charts_dir = output / "charts"
    charts_dir.mkdir()
    previews = output / "previews"
    previews.mkdir()
    questions, provenance = [], []
    max_drift = 0.0
    for i, (chart, info) in enumerate(charts, 1):
        name = f"Q{i:03d}"
        chart.settings = default_settings(song=f"Layout Review {name}", bpm=chart.bpm)
        path = charts_dir / f"{name}.adofai"
        decoded, drift = write_review_chart(chart, path)
        max_drift = max(max_drift, drift)
        numbered_from = info["source_tiles"][0] if uncertain else None
        (previews / f"{name}.svg").write_text(preview(decoded, first_floor=numbered_from), encoding="utf-8")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        questions.append({"id": name, "tiles": decoded.tile_count, "sha256": digest})
        provenance.append({"id": name, "sha256": digest, "export_drift_ms": drift, **info})
    batch = hashlib.sha256(json.dumps(questions).encode()).hexdigest()[:16]
    (output / "review-manifest.json").write_text(json.dumps({"seed": seed, "batch": f"layout-review-{batch}",
        "review_scope": "uncertain_fragment" if uncertain else "whole_chart",
        "max_export_drift_ms": max_drift, "questions": provenance}, indent=2, ensure_ascii=False), encoding="utf-8")
    publish_full_downloads(output)
    print(f"Created {len(questions)} reviewed charts: {dict(Counter(row['kind'] for row in provenance))}; "
          f"max export drift {max_drift:.3g} ms; {output.resolve() / 'index.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/good"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--refresh-downloads", action="store_true", help="Update downloads for an existing review batch")
    parser.add_argument("--uncertain-fragments", action="store_true", help="Select difficult-to-explain real fragments")
    args = parser.parse_args()
    if args.refresh_downloads:
        publish_full_downloads(args.out)
    else:
        build(args.root, args.out, args.seed, uncertain=args.uncertain_fragments)
