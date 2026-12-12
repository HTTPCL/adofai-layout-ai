"""Deliver the section-search result as a playable chart and a per-phrase drawing.

The comparison a player can actually judge: the unchanged arm, the arm the
search chose, and the human chart, all drawn with the same phrase colouring and
the same radius rings, plus the exported-file numbers.

    py -3.12 scripts/classic_round2.py
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adofai_layout import audit, segment, shape, untangle  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402
from classic_deliver import draw, playable  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def metrics(path: Path, ticks: list[float], bounds) -> dict:
    chart = load_chart(path)
    profile = untangle.crossing_profile(chart)
    drawing = shape.summary(chart.angle_data, bounds)
    return {
        "tiles": len(chart.angle_data),
        "speeds": len(chart.speed_actions()),
        "twirls": len(chart.twirl_floors()),
        "far": profile["far"],
        "total": profile["total"],
        "tiny": profile["tiny"],
        "drift_us": round(audit.drift_ms(chart, ticks) * 1e3, 3),
        "loader": validate(path) or "ok",
        "step": round(drawing.get("centroid_step_median", 0.0), 2),
        "coverage": round(drawing.get("coverage", 0.0), 3),
        "loops": int(drawing.get("loops", 0)),
        "radius_max": round(drawing.get("radius_max", 0.0), 1),
    }


JOBS = [
    {
        "stem": "first-town",
        "title": "First Town Of This Journey (1875 tiles)",
        "deliver_as": "first-town-{twirls}.adofai",
        "source": "data/classic/First Town Of This Journey.adofai",
        "ticks": "data/ticks/first-town.txt",
        "search": "output/section-search/first-town",
        "bpm": 170.0,
        "arms": [
            ("baseline", "unchanged chain", "cand-baseline-baseline.adofai"),
            ("chosen", "section search: 4 straight runs", "cand-0-2-4-6-pin-681.adofai"),
        ],
    },
    {
        "stem": "side-story",
        "title": "First Town - TUFPLAY ver. (646 tiles)",
        "deliver_as": "first-town-tufplay-{twirls}.adofai",
        "source": "data/classic/TUFPLAY_VER.adofai",
        "ticks": "data/ticks/side-story.txt",
        "search": "output/section-search/side-story",
        "bpm": 340.0,
        "arms": [
            ("baseline", "unchanged chain (no section qualifies)", "cand-baseline-baseline.adofai"),
        ],
    },
]


def publish(cards, out: Path) -> list[Path]:
    """Put the one chart per song where a player can find it, and retire the rest.

    The drawing page is a record of the comparison; it is not the deliverable.
    `output/deliver/` holds exactly one chart per song, named with its Twirl
    count, plus a manifest. Anything else in there belonged to the previous run
    and is removed, so "which file do I open" has one answer.
    """
    deliver = Path("output/deliver")
    deliver.mkdir(parents=True, exist_ok=True)
    for old in deliver.glob("*.adofai"):
        old.unlink()
    manifest = ["# Final charts", "",
                "One file per song. The name carries the Twirl count; the page under",
                "`output/classic/` is the comparison, not the chart.", "",
                "| song | file | tiles | chart BPM | SetSpeed | Twirl | far/total/tiny | drift us | source |",
                "|---|---|---:|---:|---:|---:|---|---:|---|"]
    written = []
    for card in cards:
        job = card["job"]
        chosen = next((row for row in card["rows"] if row["key"] == "chosen"), card["rows"][0])
        name = job.get("deliver_as", "{twirls}.adofai").format(twirls=chosen["twirls"])
        target = deliver / name
        shutil.copy2(out / chosen["file"], target)
        written.append(target)
        manifest.append(
            f"| {job['title']} | `{name}` | {chosen['tiles']} | {job['bpm']:g} | "
            f"{chosen['speeds']} | {chosen['twirls']} | "
            f"{chosen['far']}/{chosen['total']}/{chosen['tiny']} | "
            f"{chosen['drift_us']} | `{job['source']}` |"
        )
    manifest += ["", "Rebuild with:", "",
                 "```bash",
                 "py -3.12 scripts/classic_round2.py",
                 "```", ""]
    (deliver / "MANIFEST.md").write_text("\n".join(manifest), encoding="utf-8")
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="output/classic/section-search-2026-12-08")
    args = parser.parse_args()
    out = Path(args.out)
    # The previous delivery page and its images are superseded by this run. The
    # reports stay reproducible from the search summaries; the bulk does not.
    for old in out.parent.glob("section-search-*"):
        if old.resolve() != out.resolve():
            shutil.rmtree(old)
    out.mkdir(parents=True, exist_ok=True)

    cards = []
    for job in JOBS:
        ticks = read_ticks(job["ticks"])
        working = snapped(ticks)
        gaps = [b - a for a, b in zip(working, working[1:])]
        bounds = segment.phrase_bounds(gaps)
        source = Path(job["source"])
        folder = out / job["stem"]
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for key, label, name in job["arms"]:
            chart_path = Path(job["search"]) / name
            play = folder / f"{key}-playable.adofai"
            playable(chart_path, source, play)
            row = metrics(play, ticks, bounds)
            draw(play, bounds, folder / f"{key}.png", f"{job['stem']} / {label}")
            row.update({"key": key, "arm": label, "png": f"{job['stem']}/{key}.png",
                        "file": str(play.relative_to(out)).replace("\\", "/")})
            rows.append(row)
        original = folder / "original.png"
        draw(source, None, original, f"{job['stem']} / human (no phrase colouring)", rings=True)
        cards.append({"job": job, "rows": rows, "original": f"{job['stem']}/original.png"})

    lines = [
        "<!doctype html><meta charset='utf-8'>",
        "<title>Section search - classic charts</title>",
        "<style>",
        "body{background:#0f1218;color:#d7dce6;font:14px/1.55 -apple-system,Segoe UI,sans-serif;margin:0;padding:32px}",
        "h1{font-size:20px;font-weight:600;margin:0 0 6px}",
        "h2{font-size:15px;font-weight:600;margin:34px 0 10px;color:#e8edf6}",
        "p.note{color:#8b95a7;margin:0 0 18px;max-width:900px}",
        "table{border-collapse:collapse;margin:8px 0 18px;font-size:13px}",
        "th,td{border-bottom:1px solid #232936;padding:6px 12px;text-align:right}",
        "th:first-child,td:first-child{text-align:left}",
        "th{color:#8b95a7;font-weight:500}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:14px}",
        "figure{margin:0;background:#151a23;border:1px solid #232936;border-radius:10px;padding:10px}",
        "figure img{width:100%;display:block;border-radius:6px}",
        "figcaption{color:#8b95a7;font-size:12px;margin-top:8px}",
        "code{color:#9ecbff}",
        "</style>",
        "<h1>Section plan search - classic charts</h1>",
        "<p class='note'>Every number is read back from the exported file. "
        "The search was given ticks and the song BPM only: it found the sections, "
        "proposed the plans, and the whole chart chose. Phrase colouring and the "
        "dashed radius rings are the same for every arm.</p>",
    ]
    for card in cards:
        job = card["job"]
        lines.append(f"<h2>{html.escape(job['title'])}</h2>")
        lines.append("<table><tr><th>arm</th><th>SetSpeed</th><th>Twirl</th>"
                     "<th>far / total / tiny</th><th>step</th><th>coverage</th>"
                     "<th>loops</th><th>r<sub>max</sub></th><th>drift us</th><th>loader</th></tr>")
        for row in card["rows"]:
            lines.append(
                f"<tr><td>{html.escape(row['arm'])}</td><td>{row['speeds']}</td>"
                f"<td>{row['twirls']}</td><td>{row['far']} / {row['total']} / {row['tiny']}</td>"
                f"<td>{row['step']}</td><td>{row['coverage']}</td><td>{row['loops']}</td>"
                f"<td>{row['radius_max']}</td><td>{row['drift_us']}</td>"
                f"<td>{html.escape(str(row['loader']))}</td></tr>"
            )
        lines.append("</table>")
        lines.append("<div class='grid'>")
        lines.append(f"<figure><img src='{card['original']}'><figcaption>human chart</figcaption></figure>")
        for row in card["rows"]:
            lines.append(
                f"<figure><img src='{row['png']}'><figcaption>{html.escape(row['arm'])} - "
                f"{row['twirls']} Twirls, {row['far']}/{row['total']}/{row['tiny']} - "
                f"<code>{row['file']}</code></figcaption></figure>"
            )
        lines.append("</div>")

    (out / "index.html").write_text("\n".join(lines), encoding="utf-8")
    for path in publish(cards, out):
        print("final", path)
    for card in cards:
        for row in card["rows"]:
            print(card["job"]["stem"], row["arm"], row["speeds"], row["twirls"],
                  f"{row['far']}/{row['total']}/{row['tiny']}", row["drift_us"], row["loader"])
    print("page", out / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
