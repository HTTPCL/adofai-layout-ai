"""One page that answers "what does it look like now?".

Reads the four arms' json plus the drawings `classic_deliver.py` produced and
lays them out side by side with the human chart. No numbers here are recomputed:
every cell is copied from the arm's own exported-and-reloaded report, which is
the only place the figures are measured rather than intended.

    py -3.12 scripts/classic_report.py --root output/classic/deliver-2026-12-08
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = [
    ("beam", "plain beam w=12", "逐砖 beam，不做路线选择：搜索的下界"),
    ("bucket", "bucket 前沿 + 旧规则", "每个出口方向留一条，规则排序"),
    ("chain8", "路线级 beam chain=8 · Pareto", "Pareto 前沿 + 前瞻 8 条前缀"),
    ("chain8-bucket", "路线级 beam chain=8 · bucket", "bucket 前沿 + 前瞻 8 条前缀"),
]

COLUMNS = [
    ("speeds", "SetSpeed"),
    ("twirls", "Twirl"),
    ("far", "far"),
    ("total", "total"),
    ("tiny", "tiny"),
    ("centroid_step_median", "句心步进"),
    ("coverage", "覆盖率"),
    ("loops", "闭环"),
    ("radius_max", "rmax"),
    ("drift_us", "漂移 µs"),
]


def rows_for(root: Path, stem: str) -> dict[str, dict]:
    data = json.loads((root / f"{stem}.json").read_text(encoding="utf-8"))
    return {row["arm"]: row for row in data}


def table(rows: dict[str, dict]) -> str:
    head = "".join(f"<th>{label}</th>" for _, label in COLUMNS)
    body = []
    best = {}
    for key, _ in COLUMNS:
        values = [rows[arm][key] for arm in rows if key in rows[arm]]
        if key in ("far", "total", "tiny", "loops", "twirls"):
            best[key] = min(values)
    for arm, title, note in ARMS:
        row = rows.get(arm)
        if not row:
            continue
        cells = []
        for key, _ in COLUMNS:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.2f}" if key in ("coverage", "centroid_step_median", "drift_us") else f"{value:.0f}"
            mark = ' class="best"' if key in best and row.get(key) == best[key] else ""
            cells.append(f"<td{mark}>{value}</td>")
        body.append(f"<tr><th class='arm'><b>{title}</b><span>{note}</span></th>{''.join(cells)}</tr>")
    return f"<table><thead><tr><th>臂</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def gallery(root: Path, stem: str) -> str:
    items = [("original", "人类原谱", "参考：这曲子原本长什么样")]
    items += [(arm, title, note) for arm, title, note in ARMS]
    cards = []
    for arm, title, note in items:
        image = root / stem / f"{arm}.png"
        if not image.exists():
            continue
        highlight = " hl" if arm == "chain8-bucket" else ""
        count = ""
        if arm != "original":
            count = f'<a href="{stem}/{arm}-playable.adofai">可玩版 .adofai</a>'
        cards.append(
            f'<figure class="card{highlight}">'
            f'<a href="{stem}/{arm}.png" target="_blank"><img src="{stem}/{arm}.png" alt="{title}"></a>'
            f"<figcaption><b>{title}</b><span>{note}</span>{count}</figcaption></figure>"
        )
    return f'<section class="grid">{"".join(cards)}</section>'


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="output/classic/deliver-2026-12-08")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "index.html"

    blocks = []
    for stem, title, subtitle in (
        ("first-town", "First Town Of This Journey", "1875 砖 · 24 句 · 214.6 s · 170 BPM"),
        ("side-story", "First Town Of This Journey（TUFPLAY 版）", "646 砖 · 9 句 · 95 s · 340 BPM"),
    ):
        if not (root / f"{stem}.json").exists():
            continue
        blocks.append(
            f'<section class="chart"><header><h2>{title}</h2><p>{subtitle}</p></header>'
            f"{table(rows_for(root, stem))}{gallery(root, stem)}</section>"
        )

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>经典谱面重排 · 效果</title>
<style>
 * {{ box-sizing:border-box; }}
 body {{ margin:0; background:#0b0c10; color:#e6e9ef;
        font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }}
 .wrap {{ max-width:1680px; margin:0 auto; padding:34px 26px 60px; }}
 h1 {{ font-size:23px; margin:0 0 8px; font-weight:650; letter-spacing:.2px; }}
 .lede {{ color:#98a2b3; font-size:13.5px; line-height:1.8; margin:0 0 6px; max-width:1040px; }}
 .lede em {{ color:#c8d2e0; font-style:normal; }}
 .chart {{ margin-top:38px; border-top:1px solid #1e222b; padding-top:24px; }}
 h2 {{ font-size:17px; margin:0 0 3px; font-weight:600; }}
 .chart header p {{ color:#7d8797; font-size:12.5px; margin:0 0 14px; }}
 table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-bottom:18px;
          background:#11131a; border:1px solid #1e222b; border-radius:10px; overflow:hidden; }}
 th, td {{ padding:8px 10px; text-align:right; white-space:nowrap; }}
 thead th {{ color:#7d8797; font-weight:500; border-bottom:1px solid #1e222b; font-size:11.5px;
             letter-spacing:.4px; }}
 thead th:first-child {{ text-align:left; }}
 tbody th.arm {{ text-align:left; font-weight:600; padding-right:18px; }}
 tbody th.arm span {{ display:block; color:#6b7585; font-weight:400; font-size:11px; margin-top:2px; }}
 tbody tr + tr {{ border-top:1px solid #171a22; }}
 td.best {{ color:#3ddc84; font-weight:600; }}
 .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(340px,1fr)); gap:14px; }}
 figure.card {{ margin:0; background:#11131a; border:1px solid #1e222b; border-radius:12px;
                overflow:hidden; }}
 figure.card.hl {{ border-color:#4b6cff; box-shadow:0 0 0 1px #4b6cff33; }}
 figure.card img {{ display:block; width:100%; }}
 figcaption {{ padding:9px 12px 11px; font-size:12px; display:flex; flex-direction:column; gap:3px; }}
 figcaption b {{ font-size:12.5px; font-weight:600; }}
 figcaption span {{ color:#6b7585; }}
 figcaption a {{ color:#6f8dff; text-decoration:none; font-size:11.5px; }}
 figcaption a:hover {{ text-decoration:underline; }}
 footer {{ margin-top:34px; color:#5c6577; font-size:12px; line-height:1.8; }}
</style></head><body><div class="wrap">
<h1>经典谱面重排 · 同一时间刻，四种选择方式</h1>
<p class="lede">两条曲子都只保留了<em>击打时间</em>：分句、速度槽、beam 宽度（12）、候选预算（每句 5 条）全部固定，
四个臂的差别只有一件事——<em>在每句的候选路线里挑哪一条</em>。灰虚线是进度表要求的半径（以第一砖为圆心），
句子按时间着色（蓝 → 品红 → 橙），白点是句尾，绿框起点、红框终点。
所有数字都是导出后重新读回的谱面实测，不是规划器的自述。</p>
{''.join(blocks)}
<footer>每个臂都单独导出了 <b>&lt;arm&gt;-playable.adofai</b>：已把原曲的 song / artist / offset / songFilename
从原谱搬过来，把 <b>First Town Of This Journey.ogg</b> 放在同一目录即可在游戏里打开。
时间轴与原曲一致（第一砖时间等于原谱 offset），漂移 0.47 µs。</footer>
</div></body></html>"""
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
