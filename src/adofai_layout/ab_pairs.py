"""Build a local A/B preference page for personal calibration."""

from __future__ import annotations

import html
import json
import random
from pathlib import Path
from typing import Any

from .dataset import load_manifest
from .parser import load_chart
from .render import save_ab_svg


def _pair_key(entry: dict[str, Any]) -> str:
    return str(entry.get("sha256") or entry.get("path"))


def build_ab_page(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    pairs: int = 40,
    seed: int = 7,
    tiles: int = 280,
) -> dict[str, Any]:
    entries = [e for e in load_manifest(manifest_path) if Path(e["path"]).exists()]
    unique: dict[str, dict[str, Any]] = {}
    for entry in entries:
        unique.setdefault(_pair_key(entry), entry)
    pool = list(unique.values())
    if len(pool) < 2:
        raise ValueError("need at least two distinct charts for A/B pairs")

    rng = random.Random(seed)
    rng.shuffle(pool)
    pair_specs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _ in range(pairs):
        left, right = rng.sample(pool, 2)
        pair_specs.append((left, right))

    out = Path(output_dir)
    preview_dir = out / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    cache: dict[str, str] = {}

    def preview_for(entry: dict[str, Any]) -> str:
        key = _pair_key(entry)
        if key in cache:
            return cache[key]
        chart = load_chart(entry["path"])
        name = key[:12] + ".svg"
        save_ab_svg(chart, str(preview_dir / name), title="ADOFAI layout", tiles=tiles)
        cache[key] = f"previews/{name}"
        return cache[key]

    payload_pairs: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(pair_specs):
        payload_pairs.append(
            {
                "id": index,
                "left": {
                    "key": _pair_key(left),
                    "path": left["path"],
                    "preview": preview_for(left),
                },
                "right": {
                    "key": _pair_key(right),
                    "path": right["path"],
                    "preview": preview_for(right),
                },
            }
        )

    (out / "pairs.json").write_text(
        json.dumps(payload_pairs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    page = _render_page(payload_pairs)
    (out / "index.html").write_text(page, encoding="utf-8")
    return {
        "page": str((out / "index.html").resolve()),
        "pairs_json": str((out / "pairs.json").resolve()),
        "pairs": len(payload_pairs),
        "charts": len(cache),
    }


def _render_page(
    pairs: list[dict[str, Any]], *, batch: str = "adofai-ab-v1", same_chart: bool = False
) -> str:
    data = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
    batch_json = json.dumps(batch).replace("<", "\\u003c")
    description = (
        "两张图来自同一份谱面，节奏相同；上方是改动附近，下方是整谱走线。"
        if same_chart else "两张图分别显示谱面的一段走线，不显示分数、曲名和谱师。"
    )
    download_name = "ranker_choices.json" if same_chart else "ab_choices.json"
    instructions = f"完成后导出 <code>{download_name}</code>，然后把文件交给我。"
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ADOFAI 审美校准</title>
<style>
  :root {{ --bg:#f6f7f9; --card:#ffffff; --ink:#101828; --muted:#667085; --line:#e4e7ec; --blue:#1f6feb; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink); font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif; }}
  header {{ max-width:1200px; margin:0 auto; padding:28px 24px 8px; }}
  h1 {{ font-size:22px; margin:0 0 6px; }}
  p {{ color:var(--muted); font-size:13px; line-height:1.6; margin:0; }}
  main {{ max-width:1200px; margin:0 auto; padding:16px 24px 40px; }}
  .progress {{ font-size:13px; color:var(--muted); margin:8px 0 16px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:12px; }}
  .card h2 {{ font-size:14px; margin:0 0 8px; color:var(--muted); font-weight:500; }}
  .card img {{ width:100%; display:block; border-radius:10px; background:#fff; }}
  .actions {{ display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin-top:18px; }}
  button {{ border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:10px; padding:12px 10px; font-size:14px; cursor:pointer; }}
  button:hover {{ border-color:var(--blue); color:var(--blue); }}
  button.primary {{ background:var(--blue); color:#fff; border-color:var(--blue); }}
  .done {{ display:none; background:var(--card); border:1px solid var(--line); border-radius:14px; padding:24px; }}
  .done h2 {{ margin:0 0 8px; font-size:18px; }}
  code {{ background:#eef2f6; padding:2px 6px; border-radius:6px; }}
  .savebar {{ position:fixed; right:18px; bottom:18px; display:flex; gap:8px; align-items:center; }}
  .savebar button {{ box-shadow:0 6px 18px rgba(16,24,40,.12); }}
  .hint {{ font-size:12px; color:var(--muted); margin-top:10px; }}
  @media (max-width:800px) {{ .grid {{ grid-template-columns:1fr; }} .actions {{ grid-template-columns:1fr 1fr; }} .savebar {{ position:static; margin-top:16px; }} }}
</style>
</head>
<body>
<header>
  <h1>ADOFAI 审美校准</h1>
  <p>{description} 选你更喜欢的那一张，不需要解释原因。共 {len(pairs)} 对，选择会自动保存在本机，可以分多次做完。</p>
</header>
<main>
  <div class="progress" id="progress"></div>
  <div id="quiz">
    <div class="grid">
      <section class="card"><h2>A</h2><img id="left" alt="left chart"></section>
      <section class="card"><h2>B</h2><img id="right" alt="right chart"></section>
    </div>
    <div class="actions">
      <button class="primary" onclick="choose('A')">左边更好</button>
      <button class="primary" onclick="choose('B')">右边更好</button>
      <button onclick="choose('tie')">差不多</button>
      <button onclick="choose('skip')">跳过</button>
    </div>
    <div class="hint">键盘：A / ← 选左，B / → 选右，T 差不多，S 跳过，Backspace 退回上一对。</div>
  </div>
  <div class="done" id="done">
    <h2>完成了</h2>
    <p>{instructions}</p>
    <div class="actions">
      <button class="primary" onclick="downloadChoices()">导出选择</button>
      <button onclick="restart()">重新开始</button>
    </div>
  </div>
</main>
<div class="savebar">
  <button onclick="downloadChoices()">导出当前进度</button>
</div>
<script>
const PAIRS = {data};
const STORE = {batch_json};
let index = 0;
let choices = [];

function save() {{
  try {{
    localStorage.setItem(STORE, JSON.stringify({{ index, choices }}));
  }} catch (err) {{ /* storage may be blocked; export still works */ }}
}}

function load() {{
  try {{
    const raw = localStorage.getItem(STORE);
    if (!raw) return;
    const state = JSON.parse(raw);
    if (Array.isArray(state.choices)) choices = state.choices;
    if (Number.isInteger(state.index) && state.index >= 0 && state.index <= PAIRS.length) index = state.index;
  }} catch (err) {{ /* ignore corrupt state */ }}
}}

function render() {{
  if (index >= PAIRS.length) {{
    document.getElementById('quiz').style.display = 'none';
    document.getElementById('done').style.display = 'block';
    document.getElementById('progress').textContent = `已完成 ${{choices.length}} / ${{PAIRS.length}} 对`;
    return;
  }}
  const pair = PAIRS[index];
  document.getElementById('progress').textContent = `第 ${{index + 1}} / ${{PAIRS.length}} 对`;
  document.getElementById('left').src = pair.left.preview;
  document.getElementById('right').src = pair.right.preview;
  document.getElementById('quiz').style.display = 'block';
  document.getElementById('done').style.display = 'none';
}}

function choose(winner) {{
  if (index >= PAIRS.length) return;
  const pair = PAIRS[index];
  choices = choices.filter(item => item.pair !== index);
  choices.push({{ pair: index, winner, left: pair.left.key, right: pair.right.key }});
  index += 1;
  save();
  render();
}}

function back() {{
  if (index === 0) return;
  index -= 1;
  choices = choices.filter(item => item.pair !== index);
  save();
  render();
}}

function downloadChoices() {{
  const blob = new Blob([JSON.stringify({{ batch: STORE, choices }}, null, 2)], {{ type: 'application/json' }});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = '{download_name}';
  a.click();
  URL.revokeObjectURL(url);
}}

function restart() {{
  index = 0;
  choices = [];
  save();
  render();
}}

document.addEventListener('keydown', (event) => {{
  const key = event.key.toLowerCase();
  if (key === 'a' || key === 'arrowleft') choose('A');
  else if (key === 'b' || key === 'arrowright') choose('B');
  else if (key === 't') choose('tie');
  else if (key === 's') choose('skip');
  else if (key === 'backspace') {{ event.preventDefault(); back(); }}
}});

load();
render();
</script>
</body>
</html>'''
