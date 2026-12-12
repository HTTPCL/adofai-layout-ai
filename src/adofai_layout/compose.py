"""Generate alternative layouts for an existing chart and rank them.

The rhythm is fixed: every candidate keeps the original turn magnitudes, so the
time between hits is identical and no `SetSpeed` is needed. Only the left/right
choice changes, which is exactly the design space a charter works in. The
trained scorer then ranks the candidates, and the ranking is written out with
previews so a human can overrule it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

from .dataset import extract_features
from .generate import build_chart
from .geometry import heading_deltas
from .metrics import compute_metrics
from .model import Chart
from .parser import export_chart, load_chart
from .render import save_ab_svg
from .timing import simulate_times
from .train import score_features, score_logit


def _apply(signs: list[int], magnitudes: list[float]) -> list[float]:
    return [m * s for m, s in zip(magnitudes, signs)]


def _sign_schemes(length: int, seed: int, extra_random: int = 4) -> list[tuple[str, list[int]]]:
    """Named sign sequences plus seeded random ones.

    Structured schemes are the ones a charter would try by hand (alternate,
    paired mirroring, phrase-length blocks); random ones are the baseline that
    shows whether structure actually scores better than chance.
    """
    schemes: list[tuple[str, list[int]]] = []
    schemes.append(("alternate", [1 if i % 2 == 0 else -1 for i in range(length)]))
    for block in (2, 3, 4, 6):
        pattern = [1] * block + [-1] * block
        schemes.append((f"block_{block}x2", [pattern[i % len(pattern)] for i in range(length)]))
    fold = [1, 1, -1, -1, 1, -1, -1, 1]
    schemes.append(("fold8", [fold[i % len(fold)] for i in range(length)]))
    rng = random.Random(seed)
    for index in range(extra_random):
        schemes.append((f"random_{index + 1}", [rng.choice([1, -1]) for _ in range(length)]))
    return schemes


def compose(
    chart_path: str | Path,
    out_dir: str | Path,
    model_path: str | Path,
    *,
    candidates: int = 8,
    seed: int = 7,
    section_tiles: int = 280,
) -> dict[str, Any]:
    source = load_chart(chart_path)
    timestamps, _ = simulate_times(source)
    if len(timestamps) < 3:
        raise ValueError("chart is too short to recompose")
    magnitudes = heading_deltas(source.angle_data)
    if len(magnitudes) != len(timestamps) - 1:
        raise ValueError("turn magnitudes do not match the timing grid")

    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def evaluate(name: str, chart: Chart) -> dict[str, Any]:
        features = extract_features(chart)
        score = score_features(features, model)
        metrics = compute_metrics(chart)
        return {
            "name": name,
            "score": round(score, 4),
            "self_intersections": metrics["self_intersection_count"],
            "symmetry_score": round(float(metrics["symmetry"]["score"]), 4),
            "closure_error": round(float(metrics["closure_error"]), 4),
            "bpm_min": round(float(features["bpm_min"]), 1),
            "bpm_max": round(float(features["bpm_max"]), 1),
            "speed_changes": int(features["speed_change_count"]),
        }

    rows: list[dict[str, Any]] = []
    reference = evaluate("original", source)
    rows.append(reference)

    schemes = _sign_schemes(len(magnitudes), seed, extra_random=max(2, candidates - 5))
    for name, signs in schemes[: max(0, candidates - 1)]:
        deltas = _apply(signs, magnitudes)
        chart, _ = build_chart(
            timestamps,
            source.bpm,
            deltas=deltas,
            song=str(source.settings.get("song", "")),
            author="layout-ai",
            seed=seed,
        )
        actual, _ = simulate_times(chart)
        drift = max(abs(a - b) for a, b in zip(actual, timestamps))
        # Sub-millisecond drift comes from re-deriving the speed curve from turn
        # magnitudes alone; it is far below any judgement window, but it is
        # recorded per candidate instead of being silently accepted.
        if drift > 1.0:
            continue
        rows.append(evaluate(name, chart))
        rows[-1]["preview"] = save_ab_svg(
            chart, str(out / f"{name}.svg"), title="ADOFAI candidate", tiles=section_tiles
        )
        rows[-1]["chart"] = str(export_chart(chart, out / f"{name}.adofai"))
        rows[-1]["timing_drift_ms"] = round(drift, 6)

    reference["preview"] = save_ab_svg(
        source, str(out / "original.svg"), title="ADOFAI original", tiles=section_tiles
    )

    ranked = sorted(rows, key=lambda row: -row["score"])
    for index, row in enumerate(ranked, start=1):
        row["rank"] = index

    best = ranked[0]
    (out / "report.json").write_text(
        json.dumps({"chart": str(Path(chart_path).resolve()), "ranked": ranked}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_page(out / "index.html", ranked, Path(chart_path).name)
    return {
        "chart": str(Path(chart_path).resolve()),
        "candidates": len(ranked),
        "best": {"name": best["name"], "score": best["score"]},
        "original_rank": next(row["rank"] for row in ranked if row["name"] == "original"),
        "original_score": reference["score"],
        "page": str((out / "index.html").resolve()),
        "report": str((out / "report.json").resolve()),
    }


def _write_page(path: Path, rows: list[dict[str, Any]], title: str) -> None:
    cards = []
    for row in rows:
        marker = ' style="border-color:#1f6feb;border-width:2px"' if row["rank"] == 1 else ""
        tag = "原始谱面" if row["name"] == "original" else row["name"]
        cards.append(
            f'<section class="card"{marker}>'
            f'<div class="head"><span class="rank">#{row["rank"]}</span><span class="name">{tag}</span>'
            f'<span class="score">{row["score"]:.3f}</span></div>'
            f'<img src="{Path(row["preview"]).name}" alt="{tag}">'
            f'<div class="meta">自交 {row["self_intersections"]} · 对称 {row["symmetry_score"]:.2f} · '
            f'变速 {row["speed_changes"]} · BPM {row["bpm_min"]:.0f}-{row["bpm_max"]:.0f}</div>'
            f'</section>'
        )
    html = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>候选排版排序</title>
<style>
 body {{ margin:0; background:#f6f7f9; font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif; color:#101828; }}
 header {{ max-width:1240px; margin:0 auto; padding:26px 24px 6px; }}
 h1 {{ font-size:20px; margin:0 0 6px; }}
 p {{ color:#667085; font-size:13px; margin:0; line-height:1.6; }}
 main {{ max-width:1240px; margin:0 auto; padding:14px 24px 40px; display:grid; grid-template-columns:repeat(2,1fr); gap:16px; }}
 .card {{ background:#fff; border:1px solid #e4e7ec; border-radius:14px; padding:12px; }}
 .head {{ display:flex; align-items:center; gap:8px; margin-bottom:8px; font-size:13px; }}
 .rank {{ color:#98a2b3; }}
 .name {{ font-weight:600; }}
 .score {{ margin-left:auto; font-variant-numeric:tabular-nums; color:#1f6feb; font-weight:600; }}
 .card img {{ width:100%; display:block; border-radius:10px; background:#fff; }}
 .meta {{ font-size:12px; color:#667085; margin-top:8px; }}
 @media (max-width:860px) {{ main {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header><h1>同一节奏下的候选排版</h1>
<p>{title} · 每个候选的转角大小与原始谱面完全一致，只改变左右转向，因此每一拍的时间不变。排序来自训练出的评分器，评分器不等于你的审美，可以推翻它。</p></header>
<main>{''.join(cards)}</main></body></html>'''
    path.write_text(html, encoding="utf-8")


def refine(
    chart_path: str | Path,
    out_dir: str | Path,
    model_path: str | Path,
    *,
    phrase: int = 32,
    passes: int = 3,
    min_gain: float = 0.02,
    section_tiles: int = 280,
) -> dict[str, Any]:
    """Greedily mirror phrases while the structural score keeps improving.

    Rhythm is untouched by construction (`flip_ranges` refuses to return a chart
    whose timing moved), so the search only trades one shape for another.
    """
    from .reshape import flip_ranges, phrase_ranges

    source = load_chart(chart_path)
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def score(chart: Chart) -> float:
        # Logit, not probability: a converged model sits at 0.99 and hides real
        # gains (fewer crossings, better symmetry) behind a saturated sigmoid.
        return score_logit(extract_features(chart), model)

    current = source
    current_score = score(source)
    start_score = current_score
    ranges = phrase_ranges(len(source.angle_data), phrase)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    history = [{"pass": 0, "score": round(current_score, 4), "flips": 0}]

    for pass_index in range(1, passes + 1):
        changed = 0
        for start, end in ranges:
            try:
                trial = flip_ranges(current, [(start, end)])
            except ValueError as exc:
                # A range can be physically unflippable (mid-spin tiles, or a
                # chart whose encoding we cannot mirror exactly). Skip it and
                # record why, instead of aborting a whole search over one phrase.
                skipped.append({"range": [start, end], "reason": str(exc)})
                continue
            trial_score = score(trial)
            if trial_score > current_score + min_gain:
                accepted.append(
                    {
                        "pass": pass_index,
                        "range": [start, end],
                        "gain": round(trial_score - current_score, 4),
                        "score": round(trial_score, 4),
                    }
                )
                current = trial
                current_score = trial_score
                changed += 1
        history.append({"pass": pass_index, "score": round(current_score, 4), "flips": changed})
        if changed == 0:
            break

    before_times, _ = simulate_times(source)
    after_times, _ = simulate_times(current)
    drift = max(abs(a - b) for a, b in zip(before_times, after_times))

    # Frame the preview on the first accepted flip, otherwise the change can fall
    # outside the window and the before/after images look identical.
    total = max(1, len(source.angle_data))
    center = 0.55
    if accepted:
        first = accepted[0]["range"]
        center = min(0.85, max(0.15, ((first[0] + first[1]) / 2.0) / total))

    rows = []
    for label, chart in (("original", source), ("refined", current)):
        metrics = compute_metrics(chart)
        rows.append(
            {
                "name": label,
                "score": round(score_features(extract_features(chart), model), 4),
                "self_intersections": metrics["self_intersection_count"],
                "symmetry_score": round(float(metrics["symmetry"]["score"]), 4),
                "closure_error": round(float(metrics["closure_error"]), 4),
                "preview": save_ab_svg(
                    chart,
                    str(out / f"{label}.svg"),
                    title=f"ADOFAI {label}",
                    tiles=section_tiles,
                    center=center,
                ),
            }
        )
    export_chart(current, out / "refined.adofai")
    report = {
        "chart": str(Path(chart_path).resolve()),
        "phrase": phrase,
        "start_score": round(start_score, 4),
        "final_score": round(current_score, 4),
        "gain": round(current_score - start_score, 4),
        "flips": len(accepted),
        "timing_drift_ms": round(drift, 6),
        "history": history,
        "accepted": accepted,
        "skipped_ranges": skipped[:20],
        "skipped_count": len(skipped),
        "before_after": rows,
        "out": str(out.resolve()),
    }
    (out / "refine.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_refine_page(out / "index.html", report, Path(chart_path).name)
    return report


def _write_refine_page(path: Path, report: dict[str, Any], title: str) -> None:
    original, refined = report["before_after"]
    def delta(before: float, after: float, digits: int = 2) -> str:
        diff = after - before
        arrow = "→"
        return f'{before:.{digits}f} {arrow} {after:.{digits}f} <span class="d">{diff:+.{digits}f}</span>'
    cards = f'''<section class="card">
  <h2>原始</h2>
  <img src="original.svg" alt="original">
  <div class="meta">自交 {original["self_intersections"]} · 对称 {original["symmetry_score"]:.2f} · 闭合误差 {original["closure_error"]:.2f} · 分数 {original["score"]:.3f}</div>
</section>
<section class="card highlight">
  <h2>翻转后</h2>
  <img src="refined.svg" alt="refined">
  <div class="meta">自交 {refined["self_intersections"]} · 对称 {refined["symmetry_score"]:.2f} · 闭合误差 {refined["closure_error"]:.2f} · 分数 {refined["score"]:.3f}</div>
</section>'''
    flips = ", ".join(f'{a["range"][0]}–{a["range"][1]}' for a in report["accepted"]) or "无"
    html = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>翻向前后对比</title>
<style>
 body {{ margin:0; background:#f6f7f9; font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif; color:#101828; }}
 header {{ max-width:1240px; margin:0 auto; padding:26px 24px 6px; }}
 h1 {{ font-size:20px; margin:0 0 6px; }}
 p {{ color:#667085; font-size:13px; margin:0; line-height:1.7; }}
 main {{ max-width:1240px; margin:0 auto; padding:14px 24px 36px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
 .card {{ background:#fff; border:1px solid #e4e7ec; border-radius:14px; padding:12px; }}
 .card.highlight {{ border-color:#1f6feb; border-width:2px; }}
 h2 {{ font-size:14px; margin:0 0 8px; color:#344054; }}
 img {{ width:100%; display:block; border-radius:10px; }}
 .meta {{ font-size:12px; color:#667085; margin-top:8px; }}
 .summary {{ grid-column:1/-1; background:#fff; border:1px solid #e4e7ec; border-radius:14px; padding:16px 18px; }}
 .summary table {{ border-collapse:collapse; font-size:13px; }}
 .summary td {{ padding:4px 18px 4px 0; }}
 .d {{ color:#1f6feb; }}
 @media (max-width:860px) {{ main {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header><h1>同一节奏下的方向重排</h1>
<p>{title} · 每处翻转都成对切换 Twirl 状态，因此每一拍仍落在同一毫秒；实测时间漂移 {report["timing_drift_ms"]} ms。翻转区间：{flips}。</p></header>
<main>{cards}
<div class="summary"><table>
<tr><td>结构分</td><td>{delta(report["start_score"], report["final_score"], 3)}</td></tr>
<tr><td>自交</td><td>{delta(original["self_intersections"], refined["self_intersections"], 0)}</td></tr>
<tr><td>对称</td><td>{delta(original["symmetry_score"], refined["symmetry_score"], 2)}</td></tr>
<tr><td>闭合误差</td><td>{delta(original["closure_error"], refined["closure_error"], 2)}</td></tr>
<tr><td>翻转次数</td><td>{report["flips"]}</td></tr>
</table></div>
</main></body></html>'''
    path.write_text(html, encoding="utf-8")
