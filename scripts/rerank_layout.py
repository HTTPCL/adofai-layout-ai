"""Opt-in small-model reranking of reloaded, same-rhythm section layouts."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from statistics import mean

from section_search import MAX_DRIFT_US, edge_span, ring_progress, shared_bounds, snapped

import numpy as np
import torch

from adofai_layout import audit, lane_layout, segment, shape, speedplan, untangle
from adofai_layout.dataset import SHAPE_FEATURES, extract_features_many
from adofai_layout.geometry import heading_deltas
from adofai_layout.loader_check import validate
from adofai_layout.parser import load_chart
from adofai_layout.rhythm import MAX_SECTION_SNAP_MS, read_ticks
from adofai_layout.timing import intervals_ms, simulate_times
from train_small_ranker import FEATURE_NAMES, local_features, score_checkpoint


SYMMETRY_SHARE = 0.10
WORST_MOTIF_WEIGHT = 8.0
MEAN_MOTIF_WEIGHT = 4.0


def motif_breaks(turns, gaps, pieces):
    """Compare turn patterns only in sections with locally repeating hit intervals.

    A motif can span up to four rhythm cycles (e.g. a zigzag or staggered repeat).
    Require at least two complete copies of any proposed turn pattern.
    Never compare across a musical seam; do not prefer a particular turn sign.
    """
    windows = []
    for start, end in pieces:
        width = min(32, end - start)
        if width < 8:
            continue
        starts = sorted({*range(start, end - width + 1, 6), end - width})
        for first in starts:
            last = first + width
            period = next((p for p in range(1, min(8, width // 3) + 1)
                           if all(abs(gaps[i] - gaps[i - p]) <= segment.STEADY_TOLERANCE_MS
                                  for i in range(first + p, last))), None)
            if period is None:
                continue
            count = min(
                sum(abs((turns[i] - turns[i - lag] + 180) % 360 - 180) > 2.0
                    for i in range(first + lag, last)) / (width - lag)
                for lag in range(period, min(4 * period, width // 2) + 1, period)
            )
            windows.append((first + 1, last, count))
    return windows


def rule_penalty(windows):
    if not windows:
        return 0.0
    errors = [fraction for _, _, fraction in windows]
    return WORST_MOTIF_WEIGHT * max(errors) + MEAN_MOTIF_WEIGHT * mean(errors)


def model_terms(checkpoint, values):
    """Score original inputs and the counterfactual with both symmetry fields neutral."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    columns = [FEATURE_NAMES.index(name) for name in ("symmetry_score", "symmetry_order")]
    neutral = values.copy()
    neutral[:, columns] = saved["mean"].numpy()[columns]
    raw, without = np.split(score_checkpoint(checkpoint, np.concatenate((values, neutral))), 2)
    symmetry = SYMMETRY_SHARE * (raw - without)
    # Limit the model to (-1, 1) around the first candidate's adjusted logit,
    # so scale differences between checkpoints cannot swallow the rule penalty.
    adjusted = without + symmetry
    return raw, symmetry, np.tanh(adjusted - adjusted[0])


def evaluate(path, chart, ticks, gaps, pieces, horizontal):
    if chart.tile_count != len(ticks) or chart.mid_twirl or validate(path):
        raise ValueError(f"{path}: expected a loader-valid chart at the shared tile count without midspins")
    drift_us = audit.drift_ms(chart, ticks) * 1000
    if not math.isfinite(drift_us) or drift_us > MAX_DRIFT_US:
        raise ValueError(f"{path}: hit timing does not match the shared ticks")
    points = untangle.placed_points(chart)
    turns = heading_deltas(chart.angle_data)
    _, bpms = simulate_times(chart)
    windows = motif_breaks(turns, gaps, pieces)
    style = shape.orthogonal_summary(chart.angle_data)
    ring = ring_progress(chart, shared_bounds(pieces), len(gaps))
    reasons = []
    if any(action.get("eventType") in {"Pause", "PositionTrack"} for action in chart.actions):
        reasons.append("含 Pause 或 PositionTrack")
    if any(abs(bpms[i] - bpms[i - 1]) > speedplan.SPEED_EPS
           for start, end in pieces for i in range(start + 2, end + 1)):
        reasons.append("乐段内部变速")
    if any(abs(turns[i] + turns[i - 1]) > segment.STEADY_TOLERANCE_MS * .003 * bpms[i + 1] + 1e-6
           for i in segment.motif_continuations(segment.steady_runs(gaps))):
        reasons.append("等间隔段的交替转向断相")
    if untangle.crossing_pairs(chart):
        reasons.append("中心线交叉")
    if (lane_layout.clearance_pairs(points, lane_layout.CORNER_CLEARANCE)
            or lane_layout.clearance_pairs(points, lane_layout.TRACK_CLEARANCE, min_gap=4)
            or lane_layout.tile_overlap_pairs(points)):
        reasons.append("砖面间距不足")
    if style["shallow_arc_triples"] or shape.local_progress(chart.angle_data)["low_progress_spans"]:
        reasons.append("浅弧或局部推进不足")
    if ring["on_ring"] != ring["windows"]:
        reasons.append("外圈推进不足")
    missed = [f"{span['first_edge']}–{span['last_edge']}"
              for span in shape.span_displacements(points, horizontal)
              if not lane_layout.horizontal_landing(span["dx"], span["dy"],
                                                    span["last_edge"] - span["first_edge"] + 1)]
    if missed:
        reasons.append("横向推进不足：" + "、".join(missed))
    return reasons, windows, ring


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=Path, required=True)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--span", type=edge_span, required=True, help="shared model window, FIRST-LAST outgoing edges")
    parser.add_argument("--prefer-horizontal", type=edge_span, action="append", default=[])
    parser.add_argument("--candidate", nargs=2, action="append", required=True, metavar=("LABEL", "CHART"),
                        help="first candidate also anchors the bounded model score")
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    ticks = read_ticks(str(args.ticks))
    working = snapped(ticks)
    gaps = intervals_ms(working)
    if any(gap <= 0 for gap in gaps) or max(abs(a - b) for a, b in zip(ticks, working)) > MAX_SECTION_SNAP_MS:
        gaps = intervals_ms(ticks)
    if any(end > len(gaps) for _, end in (args.span, *args.prefer_horizontal)):
        parser.error("all edge ranges must be inside the chart")
    _, plan = speedplan.plan_sections(gaps, args.bpm)
    labels = [label for label, _ in args.candidate]
    paths = [Path(path) for _, path in args.candidate]
    charts = [load_chart(path) for path in paths]
    records = [evaluate(path, chart, ticks, gaps, plan["pieces"], args.prefer_horizontal)
               for path, chart in zip(paths, charts)]
    fields = extract_features_many(charts)
    values = np.asarray([[row[name] for name in SHAPE_FEATURES] + local_features(chart.angle_data, args.span)
                         for chart, row in zip(charts, fields)], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("non-finite model inputs")
    torch.set_num_threads(1)
    penalties = np.asarray([rule_penalty(windows) for _, windows, _ in records])
    eligible = [i for i, (reasons, _, _) in enumerate(records) if not reasons]
    lines = [f"# {args.ticks.stem}｜规则加入小模型评分后的选版记录", "",
             f"同一批 {len(charts)} 份已保存谱面，模型窗口：出边 {args.span[0] + 1}–{args.span[1]}。",
             "",
             "- **不规则重扣**：在同一乐段内找节奏重复的窗口，比较转向能否随节奏一起重复。允许直线、交替转向和整体镜像。试 1–4 个节奏周期，窗口至少容得下两份图案；没有找到重复节奏的窗口不扣分。",
             "- 扣分 = `8 × 最差窗口的转向不匹配率 + 4 × 所有可测窗口的平均不匹配率`。",
             "- **对称少加分**：将对称性分数和对称阶数同时替换为训练均值，测出两项对原分数的净影响，仅保留其中 10%。",
             "- 总分 = 修正模型分减不规则扣分；修正模型分以首条候选为基准压缩到 `(-1, 1)`。交叉、间距、外圈和指定横向推进不合格的候选不能胜出。", "",
             "沿用当时的候选池。此规则只检测局部重复，长图案和刻意变奏仍可能被计为不匹配。", ""]
    for checkpoint in args.checkpoint:
        raw, symmetry, model = model_terms(checkpoint, values)
        final = model - penalties
        if not np.isfinite(final).all():
            raise ValueError(f"{checkpoint}: non-finite scores")
        raw_winner = max(eligible, key=lambda i: raw[i]) if eligible else None
        adjusted_winner = max(eligible, key=lambda i: model[i]) if eligible else None
        winner = max(eligible, key=lambda i: (final[i], -len(charts[i].twirl_floors()))) if eligible else None
        lines += [f"## {checkpoint.stem}", "",
                  f"[评分权重]({Path(os.path.relpath(checkpoint, args.out.parent)).as_posix()})", "",
                  f"全候选原分第一：**{labels[int(np.argmax(raw))]}**。", ""]
        if winner is not None:
            lines += [f"仅看合格候选：原分第一 **{labels[raw_winner]}** → "
                      f"减弱对称性后 **{labels[adjusted_winner]}** → 再扣不规则分后 **{labels[winner]}**。", ""]
        else:
            lines += ["无合格候选。", ""]
        lines += [
                  "| 候选 | Twirl | 原分 | 对称保留项（模型原量纲） | 修正模型分 | 不规则扣分 | 总分 | 外圈 | 验收 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
        for i, ((reasons, _, ring), chart, path) in enumerate(zip(records, charts, paths)):
            link = Path(os.path.relpath(path, args.out.parent)).as_posix()
            lines.append(f"| [{labels[i]}]({link}) | {len(chart.twirl_floors())} | {raw[i]:+.4f} | {symmetry[i]:+.4f} | "
                         f"{model[i]:+.4f} | {penalties[i]:.4f} | {final[i]:+.4f} | "
                         f"{ring['on_ring']}/{ring['windows']} | {'；'.join(reasons) or '通过'} |")
        lines.append("")
    lines += ["## 扣分落在哪", "", "| 候选 | 可测窗口 | 最差窗口（全谱出边） | 最差不匹配率 | 平均不匹配率 |",
              "|---|---:|---|---:|---:|"]
    for label, (_, windows, _) in zip(labels, records):
        if windows:
            first, last, worst = max(windows, key=lambda row: row[2])
            lines.append(f"| {label} | {len(windows)} | {f'{first}–{last}' if worst else '—'} | {worst:.1%} | "
                         f"{mean(error for _, _, error in windows):.1%} |")
        else:
            lines.append(f"| {label} | 0 | — | — | — |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
