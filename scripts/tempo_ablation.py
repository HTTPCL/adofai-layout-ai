"""Compare tempo plans without running geometry.

The point of this table is to see which lever moves the drawing *before* paying
for a beam search: the BPM choice decides how many tiles must bend more than 90
degrees, and no amount of route selection can undo that.

    py -3.12 scripts/tempo_ablation.py --ticks data/ticks/first-town.txt --bpm 170
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import statistics

from adofai_layout import segment, speedplan  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def stats(slots) -> dict:
    bends = [abs(180.0 - slot.rotation) for slot in slots]
    return {
        "tiles": len(slots),
        "pauses": sum(1 for slot in slots if slot.assist == "pause"),
        "straight": round(sum(1 for slot in slots if abs(slot.rotation - 180.0) < 1e-7) / len(slots), 2),
        "bend>90": sum(1 for bend in bends if bend > 90.0),
        "bend>150": sum(1 for bend in bends if bend > 150.0),
        "bend_median": round(sorted(bends)[len(bends) // 2], 1),
    }


def slow_cuts(gaps, *, factor: float = 2.0, window: int = 6) -> set[int]:
    """Seams around runs of notes that are much longer than their neighbours.

    A single long note is usually a held note, not a new tempo; a *run* of them
    is a different passage. The cut goes before the run and after it, so the run
    can be a hold-only section while the notes either side keep their tempo.
    """
    slow = [False] * len(gaps)
    for index, gap in enumerate(gaps):
        low, high = max(0, index - window), min(len(gaps), index + window + 1)
        neighbours = [value for position, value in enumerate(gaps[low:high], low) if position != index]
        if neighbours and gap > factor * statistics.median(neighbours):
            slow[index] = True
    cuts: set[int] = set()
    index = 0
    while index < len(gaps):
        if not slow[index]:
            index += 1
            continue
        end = index
        while end < len(gaps) and slow[end]:
            end += 1
        if end - index >= 2:
            cuts.add(index)
            cuts.add(end)
        index = end
    return cuts


def run(gaps, bpm, *, split: bool, pause_beats: float, cuts=None) -> dict:
    original = segment.section_bounds
    if cuts is not None:
        edges = sorted(set([0, len(gaps), *cuts]))
        pieces = list(zip(edges, edges[1:]))
        segment.section_bounds = lambda values, split=True, _p=pieces: _p
    try:
        slots, plan = speedplan.plan_sections(
            gaps, bpm, split=split, pause_min_beats=pause_beats, segmentation="legacy", one_direction=True,
        )
    finally:
        segment.section_bounds = original
    events = speedplan.speed_events(slots, bpm)
    multipliers = [multiplier for _, multiplier in events]
    ups = sum(1 for a, b in zip(multipliers, multipliers[1:]) if b > a)
    downs = sum(1 for a, b in zip(multipliers, multipliers[1:]) if b < a)
    return {
        "arm": "",
        "segments": plan["segments"],
        "changes": plan["speed_changes"],
        "bpms": len(set(round(b, 2) for b in plan["bpms"])),
        "ups": ups,
        "downs": downs,
        **stats(slots),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, required=True)
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    gaps = [b - a for a, b in zip(snapped(ticks), snapped(ticks)[1:])]
    bpm = args.bpm
    base = segment.section_bounds(gaps)

    arms = [
        ("A split, pause3 (control)", dict(split=True, pause_beats=3.0)),
        ("B1 split, pause2", dict(split=True, pause_beats=2.0)),
        ("B2 split, pause1.5", dict(split=True, pause_beats=1.5)),
        ("B3 isolate slow, pause3", dict(split=True, pause_beats=3.0, cuts=slow_cuts(gaps))),
        ("B4 isolate slow, pause2", dict(split=True, pause_beats=2.0, cuts=slow_cuts(gaps))),
        ("C no split, pause3", dict(split=False, pause_beats=3.0)),
    ]
    print(f"# {Path(args.ticks).stem}: {len(gaps)} gaps, {len(base)} sections, base {bpm:g} BPM")
    header = f"{'arm':28s} {'segs':>5s} {'chg':>4s} {'bpms':>5s} {'up':>3s} {'down':>4s} {'pause':>6s} {'straight':>9s} {'bend>90':>8s} {'bend>150':>9s} {'med':>6s}"
    print(header)
    for name, kwargs in arms:
        row = run(gaps, bpm, **kwargs)
        print(
            f"{name:28s} {row['segments']:5d} {row['changes']:4d} {row['bpms']:5d} "
            f"{row['ups']:3d} {row['downs']:4d} {row['pauses']:6d} {row['straight']:9.2f} "
            f"{row['bend>90']:8d} {row['bend>150']:9d} {row['bend_median']:6.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
