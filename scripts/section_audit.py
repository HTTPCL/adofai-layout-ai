"""Audit the automatic section cuts: missed, extra, and imprecise.

The detector scores every candidate cut and then picks a compatible set. That
leaves three ways to be wrong, and only one of them is visible in the finished
chart:

* **missed** - a candidate inside a section scores as well as the cuts that were
  accepted, so the section is probably two passages drawn at one tempo;
* **extra** - an accepted cut that changed nothing (the two sides got the same
  BPM) and scored below the median accepted cut;
* **shifted** - a stronger candidate sits within a few tiles of the accepted
  cut, so the seam is right but one or two tiles early/late.

    py -3.12 scripts/section_audit.py --ticks data/ticks/first-town.txt --bpm 170 \
        --out output/auto-rhythm-sections/audit-first-town.md
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import segment, speedplan  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402

#: How far a boundary may be nudged before it counts as a different seam.
SHIFT_WINDOW = 6
#: A bpm change smaller than this is not a change the listener can hear.
BPM_TOLERANCE = 0.01


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def audit(gaps: list[float], bpm: float) -> dict:
    pieces, evidence, candidates = segment.detect_sections(gaps, with_candidates=True)
    slots, plan = speedplan.plan_sections(gaps, bpm)
    bpms = plan["bpms"]
    cuts = [start for start, _ in pieces[1:]]
    chosen_scores = [evidence[cut]["score"] for cut in cuts]
    median = statistics.median(chosen_scores) if chosen_scores else 0.0
    low = min(chosen_scores) if chosen_scores else 0.0

    rows = []
    for index, cut in enumerate(cuts):
        before, after = bpms[index], bpms[index + 1]
        changed = abs(after - before) / max(before, after) > BPM_TOLERANCE
        near = [
            (abs(other - cut), other, candidates[other]["score"])
            for other in candidates
            if other != cut and abs(other - cut) <= SHIFT_WINDOW
        ]
        stronger = [(distance, other, score) for distance, other, score in near
                    if score > evidence[cut]["score"] * 1.05]
        stronger.sort(key=lambda item: (-item[2], item[0]))
        verdict = "kept"
        note = ""
        if stronger:
            distance, other, score = stronger[0]
            verdict = "shifted"
            note = f"floor {other + 1} scores {score:.2f} vs {evidence[cut]['score']:.2f} ({distance} tiles away)"
        elif not changed and evidence[cut]["score"] < median:
            verdict = "extra"
            note = f"same BPM on both sides, score {evidence[cut]['score']:.2f} < median {median:.2f}"
        rows.append(
            {
                "floor": cut + 1,
                "piece": index,
                "bpm_before": round(before, 2),
                "bpm_after": round(after, 2),
                "changed": changed,
                "score": round(evidence[cut]["score"], 3),
                "density": round(evidence[cut]["density"], 3),
                "pattern": round(evidence[cut]["pattern"], 3),
                "silence": round(evidence[cut]["silence"], 3),
                "verdict": verdict,
                "note": note,
            }
        )

    # Candidates the planner rejected although they scored at least as well as
    # the weakest accepted cut: the section they fall in is a merge candidate.
    missed = []
    bounds = [cut for cut in cuts]
    for cut, row in sorted(candidates.items(), key=lambda item: -item[1]["score"]):
        if cut in evidence or row["score"] < low:
            continue
        index = sum(1 for boundary in bounds if boundary < cut)
        start, end = pieces[index]
        if cut - start < segment.STEADY_MIN_GAPS or end - cut < segment.STEADY_MIN_GAPS:
            continue
        missed.append(
            {
                "floor": cut + 1,
                "section": [start + 1, end],
                "score": round(row["score"], 3),
                "density": round(row["density"], 3),
                "pattern": round(row["pattern"], 3),
            }
        )

    merged = []
    for index, row in enumerate(rows):
        if row["verdict"] != "extra":
            continue
        left, right = pieces[index], pieces[index + 1]
        merged.append(
            {
                "floor": row["floor"],
                "left": [left[0] + 1, left[1]],
                "right": [right[0] + 1, right[1]],
                "bpm": row["bpm_before"],
                "tiles": (left[1] - left[0]) + (right[1] - right[0]),
            }
        )
    return {
        "pieces": pieces,
        "rows": rows,
        "missed": missed[:12],
        "merged": merged,
        "median": round(median, 3),
        "low": round(low, 3),
        "changed": sum(1 for row in rows if row["changed"]),
    }


def write_markdown(name: str, result: dict, tiles: int) -> str:
    rows = result["rows"]
    counts = {key: sum(1 for row in rows if row["verdict"] == key) for key in ("kept", "extra", "shifted")}
    lines = [
        f"# 自动分段验收 — {name}",
        "",
        f"- 砖数 **{tiles}**，段数 **{len(result['pieces'])}**，内部段界 **{len(rows)}**",
        f"- 其中真正换了 BPM 的 **{result['changed']}** 个；"
        f"kept {counts['kept']} / extra {counts['extra']} / shifted {counts['shifted']}",
        f"- 入选边界分数中位数 {result['median']}，最低 {result['low']}",
        "",
        "## 段界逐条",
        "",
        "| 砖号 | 前→后 BPM | 变速 | 证据(密度/音型/静音) | 分数 | 判定 | 说明 |",
        "|---:|---|---:|---|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['floor']} | {row['bpm_before']:g}→{row['bpm_after']:g} | "
            f"{'是' if row['changed'] else '否'} | "
            f"{row['density']:.2f}/{row['pattern']:.2f}/{row['silence']:.2f} | "
            f"{row['score']:.2f} | {row['verdict']} | {row['note']} |"
        )
    lines += ["", "## 该切没切（段内候选 ≥ 最弱入选边界）", ""]
    if result["missed"]:
        lines += [
            "| 候选砖号 | 所在段 | 分数 | 密度 | 音型 |",
            "|---:|---|---:|---:|---:|",
        ]
        for row in result["missed"]:
            lines.append(
                f"| {row['floor']} | {row['section'][0]}–{row['section'][1]} | "
                f"{row['score']:.2f} | {row['density']:.2f} | {row['pattern']:.2f} |"
            )
    else:
        lines.append("无。")
    lines += ["", "## 可合并的段（段界未变速且分数偏低）", ""]
    if result["merged"]:
        lines += ["| 段界 | 左段 | 右段 | BPM | 合并后砖数 |", "|---:|---|---|---:|---:|"]
        for row in result["merged"]:
            lines.append(
                f"| {row['floor']} | {row['left'][0]}–{row['left'][1]} | "
                f"{row['right'][0]}–{row['right'][1]} | {row['bpm']:g} | {row['tiles']} |"
            )
    else:
        lines.append("无。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", action="append", required=True)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--out", default=None, help="markdown path; one chart only")
    args = parser.parse_args()

    for path in args.ticks:
        ticks = read_ticks(path)
        gaps = [b - a for a, b in zip(snapped(ticks), snapped(ticks)[1:])]
        bpm = args.bpm or infer_grid(ticks)["bpm"]
        result = audit(gaps, bpm)
        name = Path(path).stem
        rows = result["rows"]
        extra = sum(1 for row in rows if row["verdict"] == "extra")
        shifted = sum(1 for row in rows if row["verdict"] == "shifted")
        print(
            f"{name}: {len(result['pieces'])} sections, {len(rows)} seams, "
            f"{result['changed']} changed BPM, extra {extra}, shifted {shifted}, "
            f"missed {len(result['missed'])}"
        )
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(write_markdown(name, result, len(gaps) + 1), encoding="utf-8")
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
