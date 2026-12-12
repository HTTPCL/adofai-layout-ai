"""Make a route-round arm playable and its drawing readable.

Two gaps between `seat_routes_round.py` and "open it in the game":

* the arms write `angleData` and events, but `Chart.settings` comes from the
  template, so the exported file has no song, no offset and no artist. The
  original chart is the only place those live, and its timeline is the one the
  ticks were extracted from, so copying them over keeps the music aligned.
* `plot_path.py` draws one continuous blue thread. That answers "does it coil",
  but not "did it choose where to be", which is a per-phrase question. The
  drawing here colours each phrase and overlays the radius schedule the phrase
  is supposed to sit on, both read from the reloaded file and never from the
  planner's intent.

Usage:
    py -3.12 scripts/classic_deliver.py \
        --arm output/classic/deliver-2026-12-08/first-town/chain8-bucket.adofai \
        --source "data/classic/First Town Of This Journey.adofai" \
        --ticks data/ticks/first-town.txt \
        --out output/classic/deliver-2026-12-08/first-town/chain8-bucket
"""

from __future__ import annotations

import argparse
import colorsys
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from adofai_layout import segment, seat_routes  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402
from plot_path import path_points  # noqa: E402

#: Song metadata worth carrying over. Everything here is about the track, not
#: about the layout, which is exactly the part the arms cannot invent.
SONG_FIELDS = (
    "song",
    "songFilename",
    "artist",
    "artistPermission",
    "specialArtistType",
    "author",
    "levelDesc",
    "levelTags",
    "previewImage",
    "previewIcon",
    "difficulty",
    "separateCountdownTime",
)

BACKDROP = "#0d0d12"


def playable(arm_path: Path, source_path: Path, out_path: Path) -> dict:
    chart = load_chart(arm_path)
    source = load_chart(source_path)
    copied = {}
    for key in SONG_FIELDS:
        value = source.settings.get(key)
        if value in ("", None):
            continue
        # Old charts store this as the string "Enabled"/"Disabled"; v15 settings
        # parse it as a JSON boolean and throw on the string.
        if key == "separateCountdownTime" and not isinstance(value, bool):
            value = str(value).strip().lower() in ("true", "enabled", "1")
        chart.settings[key] = value
        copied[key] = str(value)[:40]
    if "offset" in source.settings:
        chart.settings["offset"] = source.settings["offset"]
        copied["offset"] = source.settings["offset"]
    export_chart(chart, out_path)
    return {"out": str(out_path), "copied": copied}


def phrase_bounds(ticks_path: Path) -> tuple[list[tuple[int, int]], int]:
    """Same segmentation the arms used: snapped ticks -> gaps -> phrase DP."""
    ticks = read_ticks(str(ticks_path))
    step = infer_grid(ticks)["grid_ms"]
    working = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        working.append(working[-1] + round((b - a) / step) * step)
    gaps = [b - a for a, b in zip(working, working[1:])]
    return segment.phrase_bounds(gaps), len(working)


def _phrase_colour(index: int, count: int) -> tuple[float, float, float]:
    """Blue -> magenta -> orange along the chart, so time order and phrase seams
    are both legible without a legend."""
    hue = (196.0 + 168.0 * (index / max(1, count - 1))) / 360.0
    return colorsys.hls_to_rgb(hue, 0.62, 0.80)


def draw(
    chart_path: Path,
    bounds: list[tuple[int, int]] | None,
    out_png: Path,
    title: str,
    rings: bool = True,
    size: float = 7.0,
    dpi: int = 170,
) -> dict:
    chart = load_chart(chart_path)
    points = path_points(chart)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    span = max(span_x, span_y, 1.0)
    fig_w = size
    fig_h = size * (span_y / span) if span_y > 0 else size
    fig_h = max(fig_h, size * 0.5)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor(BACKDROP)
    ax.set_facecolor(BACKDROP)

    if rings:
        total = len(points)
        for share in (0.1, 0.3, 0.5, 0.7, 0.9):
            radius = seat_routes.radius_target(int(total * share), total)
            ax.add_patch(
                Circle((0, 0), radius, fill=False, ec="#2b303b", lw=0.7, ls=(0, (3, 6)), zorder=1)
            )
            ax.text(radius, 0, f"r{radius:.0f}", color="#3d4553", fontsize=6,
                    ha="left", va="bottom", zorder=1)

    if bounds:
        for index, (start, end) in enumerate(bounds):
            chunk = points[max(0, start):min(end, len(points))]
            if len(chunk) < 2:
                continue
            colour = _phrase_colour(index, len(bounds))
            ax.plot([p[0] for p in chunk], [p[1] for p in chunk], color=colour,
                    lw=1.1, solid_capstyle="round", zorder=3)
            ax.plot(chunk[0][0], chunk[0][1], "o", color=colour, ms=2.6, zorder=4)
            ax.plot(chunk[-1][0], chunk[-1][1], "o", color="#f6f7f9", ms=2.2, zorder=4)
    else:
        ax.plot(xs, ys, color="#7aa2ff", lw=1.0, solid_capstyle="round", zorder=3)

    ax.add_patch(Rectangle((points[0][0] - 2.4, points[0][1] - 2.4), 4.8, 4.8,
                           color="#3ddc84", zorder=5))
    ax.add_patch(Rectangle((points[-1][0] - 2.4, points[-1][1] - 2.4), 4.8, 4.8,
                           color="#ff5c5c", zorder=5))

    pad = span * 0.05
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, color="#98a2b3", fontsize=8, loc="left", pad=6,
                 fontfamily="DejaVu Sans")
    fig.tight_layout(pad=0.4)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, facecolor=BACKDROP)
    plt.close(fig)
    return {
        "png": str(out_png),
        "tiles": len(chart.angle_data),
        "span": [round(span_x, 1), round(span_y, 1)],
        "phrases": len(bounds) if bounds else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--out", required=True, help="output prefix, without extension")
    parser.add_argument("--no-rings", action="store_true")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    arm = Path(args.arm)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    info = playable(arm, Path(args.source), out.with_name(out.name + "-playable.adofai"))
    bounds, tiles = phrase_bounds(Path(args.ticks))
    title = args.title or f"{arm.parent.name} / {arm.stem}  ({tiles} tiles, {len(bounds)} phrases)"
    drawing = draw(arm, bounds, out.with_name(out.name + ".png"), title, rings=not args.no_rings)
    print(json.dumps({"playable": info, "drawing": drawing}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
