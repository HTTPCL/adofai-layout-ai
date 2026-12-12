"""Render the model's per-phrase reasoning next to what it actually cost.

The round reports say "the model differed on 14 of 24 phrases"; that is a count,
not an audit. This page puts one row per phrase: the rhythm it was looking at,
the tempo section it sits in, every candidate it could see, the rule's pick, the
model's pick, the sentence it wrote, and the measured result of that one
decision (same prefix, rule afterwards).

    py -3.12 scripts/think_log.py --chart first-town \
        --model output/seat/round-1875-model.json \
        --rule output/seat/round-1875-final.json \
        --decisions output/seat/decisions-1875-v2.json \
        --probe output/seat/probe-1875/probe.json \
        --ticks data/ticks/first-town.txt --bpm 170 \
        --out output/rhythm-sections-v2/think-first-town.html
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import speedplan  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def rhythm(gaps: list[float], start: int, count: int) -> dict:
    window = [gap for gap in gaps[start : start + count] if gap > 0]
    if not window:
        return {"median": 0.0, "cv": 0.0, "nps": 0.0}
    median = statistics.median(window)
    mean = statistics.fmean(window)
    spread = statistics.pstdev(window) if len(window) > 1 else 0.0
    return {
        "median": round(median, 1),
        "cv": round(spread / mean, 2) if mean else 0.0,
        "nps": round(1000.0 / median, 2) if median else 0.0,
    }


def load_rows(path: Path | None) -> dict[int, dict]:
    if not path or not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else [data]
    out = {}
    for row in rows:
        for entry in row.get("log", []):
            out[int(entry["phrase"])] = entry
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chart", default="first-town")
    parser.add_argument("--model", required=True)
    parser.add_argument("--rule", default=None)
    parser.add_argument("--decisions", default=None)
    parser.add_argument("--probe", default=None)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    gaps = [b - a for a, b in zip(snapped(ticks), snapped(ticks)[1:])]
    # The archived model runs predate automatic segmentation.
    _, plan = speedplan.plan_sections(gaps, args.bpm, segmentation="legacy", one_direction=True)
    pieces = plan["pieces"]
    bpms = plan["bpms"]
    limits = plan["tempo_constraints"]["sections"]

    model = load_rows(Path(args.model))
    rule = load_rows(Path(args.rule)) if args.rule else {}
    probe = {}
    if args.probe and Path(args.probe).exists():
        for row in json.loads(Path(args.probe).read_text(encoding="utf-8")):
            if int(row.get("phrase", -1)) >= 0:
                probe[int(row["phrase"])] = row

    def sections_for(start: int, count: int) -> list[tuple[int, float, dict]]:
        hit = []
        for index, (s_start, s_end) in enumerate(pieces):
            if s_start < start + count and s_end > start:
                hit.append((index, bpms[index], limits[index]))
        return hit

    rows_html = []
    for phrase in sorted(model):
        entry = model[phrase]
        start = int(entry.get("start", 0))
        count = int(entry.get("tiles", 0))
        rhythm_row = rhythm(gaps, start, count)
        mine = sections_for(start, count)
        band = " / ".join(f"段{index + 1}·{bpm:.0f} BPM" for index, bpm, _ in mine) or "—"
        section_note = ""
        if mine:
            tight = [(index, item) for index, _, item in mine if item["verdict"] != "reachable"]
            if tight:
                index, item = tight[0]
                section_note = (
                    f"段{index + 1} 受限：floor {item['binding_floor']} · "
                    f"{item['binding_gap_ms']:g} ms → {item['verdict']}"
                )

        candidates = entry.get("routes", [])
        model_choice = entry.get("choice", -1)
        rule_choice = rule.get(phrase, {}).get("choice", -1)
        best_total = min((route.get("far", 0) + route.get("short", 0) + route.get("tiny", 0)) for route in candidates) if candidates else 0

        cells = []
        for index, route in enumerate(candidates):
            total = route.get("far", 0) + route.get("short", 0) + route.get("tiny", 0)
            preview = route.get("preview") or {}
            next_progress = preview.get("next_progress")
            marks = []
            if index == model_choice:
                marks.append("m")
            if index == rule_choice:
                marks.append("r")
            klass = "cand"
            if index == model_choice:
                klass += " model"
            if index == rule_choice:
                klass += " rule"
            cells.append(
                f'<td class="{klass}">'
                f'<span class="idx">{"".join(marks) or index}</span> '
                f'<span class="p">{route.get("progress", 0):+.0f}</span> '
                f'<span class="rad">{route.get("radius", 0):.0f}</span> '
                f'<span class="far">{route.get("far", 0)}/{total}</span> '
                f'<span class="tw">{route.get("twirls", 0)}</span> '
                f'<span class="np">{"–" if next_progress is None else f"{next_progress:+.0f}"}</span>'
                f"</td>"
            )

        probe_row = probe.get(phrase)
        if probe_row:
            verdict = (
                "好" if probe_row["d_total"] < 0 and probe_row["d_far"] <= 0
                else ("差" if probe_row["d_total"] > 0 or probe_row["d_far"] > 0 else "平")
            )
            probe_html = (
                f'<span class="v {verdict}">{verdict}</span> '
                f'Δfar {probe_row["d_far"]:+d} · Δtotal {probe_row["d_total"]:+d} · '
                f'ΔTwirl {probe_row["d_twirls"]:+d} · Δrmax {probe_row["d_rmax"]:+.0f}'
            )
        else:
            probe_html = "同样选择，无单独实测" if model_choice == rule_choice else "未做单点实测"

        rows_html.append(
            f'<section class="phrase">'
            f'<header><b>句 {phrase:02d}</b> 砖 {start + 1}–{start + count} · '
            f'{count} 砖 · {band}</header>'
            f'<p class="rhythm">节奏 中位 {rhythm_row["median"]:g} ms · '
            f'{rhythm_row["nps"]:g} 音符/秒 · CV {rhythm_row["cv"]:g}'
            + (f' · <span class="warn">{section_note}</span>' if section_note else "")
            + "</p>"
            f'<table class="cands"><thead><tr><th>m=模型 r=规则</th>'
            + "".join(f"<th>#{i}</th>" for i in range(len(candidates)))
            + '</tr></thead><tbody><tr><th>推进 / 半径 / far·total / Twirl / 下一句推进</th>'
            + "".join(cells)
            + "</tr></tbody></table>"
            f'<p class="said"><span class="label">模型想的</span>{entry.get("reason", "—")}</p>'
            f'<p class="said"><span class="label">实测这一改</span>{probe_html}</p>'
            f"</section>"
        )

    moved = sum(1 for phrase in model if model[phrase].get("choice") != rule.get(phrase, {}).get("choice"))
    better = sum(
        1 for phrase, row in probe.items()
        if row["d_total"] < 0 and row["d_far"] <= 0
    )
    worse = sum(
        1 for phrase, row in probe.items()
        if row["d_total"] > 0 or row["d_far"] > 0
    )

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>{args.chart} · 思考留档</title>
<style>
 body {{ margin:0; background:#0b0c10; color:#e6e9ef; font-family:"Segoe UI","Microsoft YaHei",sans-serif; }}
 .wrap {{ max-width:1180px; margin:0 auto; padding:32px 24px 64px; }}
 h1 {{ font-size:22px; margin:0 0 6px; }}
 .lede {{ color:#98a2b3; font-size:13px; line-height:1.8; margin:0 0 20px; }}
 .stats {{ display:flex; gap:26px; flex-wrap:wrap; margin:0 0 26px; }}
 .stat {{ background:#11131a; border:1px solid #1e222b; border-radius:10px; padding:10px 16px; }}
 .stat b {{ display:block; font-size:20px; }}
 .stat span {{ color:#7d8797; font-size:12px; }}
 .phrase {{ background:#11131a; border:1px solid #1e222b; border-radius:12px; padding:14px 16px; margin-bottom:12px; }}
 .phrase header {{ font-size:13px; color:#c8d2e0; }}
 .phrase header b {{ color:#e6e9ef; margin-right:6px; }}
 .rhythm {{ color:#6b7585; font-size:12px; margin:6px 0 10px; }}
 .warn {{ color:#f0a35e; }}
 table.cands {{ width:100%; border-collapse:collapse; font-size:12px; margin-bottom:10px; }}
 table.cands th {{ color:#6b7585; font-weight:500; text-align:left; padding:4px 6px; }}
 table.cands td {{ padding:5px 6px; border-top:1px solid #171a22; color:#98a2b3; }}
 td.cand.model {{ background:#1a2340; color:#cfe0ff; }}
 td.cand.rule {{ box-shadow:inset 0 -2px 0 #3ddc84; }}
 .idx {{ display:inline-block; min-width:14px; color:#e6e9ef; font-weight:600; }}
 .p {{ color:#7aa2ff; }} .rad {{ color:#98a2b3; }} .far {{ color:#f0a35e; }}
 .tw {{ color:#c084fc; }} .np {{ color:#3ddc84; }}
 .said {{ font-size:12.5px; line-height:1.75; color:#b6c0cf; margin:4px 0 0; }}
 .said .label {{ display:inline-block; min-width:74px; color:#5c6577; font-size:11.5px; }}
 .v {{ font-weight:600; margin-right:4px; }}
 .v.好 {{ color:#3ddc84; }} .v.差 {{ color:#ff6b6b; }} .v.平 {{ color:#98a2b3; }}
 footer {{ color:#5c6577; font-size:12px; margin-top:26px; line-height:1.8; }}
</style></head><body><div class="wrap">
<h1>{args.chart} · 模型在哪句想什么，以及那次改动值不值</h1>
<p class="lede">每句一行：它看到的节奏、它所在的定速段、它面前的候选（<b>推进</b> / 半径 / far·total /
Twirl / 下一句能推进多少）、规则选哪条、模型选哪条、模型写的理由，以及<em>同前缀、只改这一句、之后交给规则</em>的实测结果。
“好/差”只看总交叉与 far：好 = 两都不增且至少一项下降。</p>
<div class="stats">
 <div class="stat"><b>{len(model)}</b><span>句</span></div>
 <div class="stat"><b>{moved}</b><span>模型与规则不同</span></div>
 <div class="stat"><b>{better}</b><span>实测更好</span></div>
 <div class="stat"><b>{worse}</b><span>实测更差</span></div>
</div>
{''.join(rows_html)}
<footer>候选列格式：#序号 推进 / 半径 / far·total / Twirl / 下一句推进。m = 模型选择，r = 规则选择。
段号来自本轮 <b>rhythm-sections</b> 分段（与上一轮 96 砖搜索窗口不同），因此一句可能跨多段。
留档文件：{Path(args.model).name}{'、' + Path(args.decisions).name if args.decisions else ''}；
实测：{Path(args.probe).name if args.probe else '无'}。</footer>
</div></body></html>"""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} · {len(model)} phrases · moved {moved} · better {better} worse {worse}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
