"""Remove the crossings a player can see, and leave the ones they cannot.

A chart can cross itself in two very different ways:

* **Local curls.** A run of sixteenth notes turns four times in a row; the track
  loops back over its own last two tiles and closes a little triangle. Every
  human chart has these - the reference opening in `examples/` has six of them
  in thirty-seven tiles, all of them one to three tiles wide - and they read as
  decoration, not as a mistake.
* **Long-range crossings.** The track returns to a region it left a hundred
  tiles ago and cuts across it. That is what makes a layout look tangled, and it
  is what a player actually notices.

`geometry.self_intersections` reports both kinds and the metric layer sums them
into one number, so a generator that minimises that number ends up trading the
harmless curls for nothing. This module splits the count by how far apart the
two segments are, and repairs only the far ones.

The repair is `reshape.flip_ranges`: mirroring the arc between the two crossing
segments. That operation is timing-exact (it re-anchors `Twirl` at both ends so
every tile keeps its rotation), so untangling cannot move a single beat - which
matters, because the angles are the only thing standing between the tick list
and the music.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from .geometry import self_intersections, track_points
from .model import Chart
from .reshape import flip_ranges

#: Segments closer than this many tiles apart are allowed to cross: that is a
#: curl inside one gesture, not a layout that doubles back. Four is not a guess -
#: the reference opening the player supplied (`examples/reference-opening.adofai`)
#: crosses itself six times in thirty-seven tiles and never once more than three
#: tiles apart, so three is exactly the width of a curl a human leaves in.
DEFAULT_MIN_GAP = 4

#: Where "short" ends and "far" begins. Separate from DEFAULT_MIN_GAP on purpose:
#: the repair fixes everything it can reach, but a statistic that calls a
#: seven-tile loop "far" would score a chart differently from how it plays.
FAR_MIN_GAP = 8


def placed_points(chart: Chart) -> list[tuple[float, float]]:
    """Track positions *as the player sees them*, including PositionTrack jumps.

    `geometry.track_points` reads angleData alone, so a chart that offsets the
    track after a pause measures as if the offset were not there. Every number
    this project quoted for a chart carrying `pause_jump` was therefore computed
    on geometry that does not exist on screen. The offset semantics match the
    game: `justThisTile` shifts one floor, otherwise every floor from there on.
    """
    points = track_points(chart.angle_data)
    count = len(points)
    offsets = [[0.0, 0.0] for _ in range(count)]
    for action in chart.actions:
        if action.get("eventType") != "PositionTrack":
            continue
        floor = int(action.get("floor", 0))
        dx, dy = action.get("positionOffset", [0.0, 0.0])
        if action.get("justThisTile"):
            if 0 <= floor < count:
                offsets[floor][0] += dx
                offsets[floor][1] += dy
        else:
            for index in range(max(0, floor), count):
                offsets[index][0] += dx
                offsets[index][1] += dy
    return [
        (x + offsets[index][0], y + offsets[index][1]) for index, (x, y) in enumerate(points)
    ]


def crossing_pairs(
    chart: Chart, *, fast: bool = True, apply_jumps: bool = True
) -> list[tuple[int, int]]:
    """Every (i, j) pair of segments that crosses, with i < j."""
    points = placed_points(chart) if apply_jumps else track_points(chart.angle_data)
    if len(points) < 4:
        return []
    if fast:
        try:
            import numpy as np

            from .geometry_fast import _hits, _pair_mask
        except Exception:  # pragma: no cover - numpy is a hard dependency
            fast = False
        else:
            count = len(points) - 1
            mask = _pair_mask(count)
            flags = _hits(points)
            rows, cols = np.nonzero(mask)
            return [(int(a), int(b)) for a, b in zip(rows[flags], cols[flags])]
    return [(int(hit["i"]), int(hit["j"])) for hit in self_intersections(points)]


def split_crossings(
    chart: Chart, min_gap: int = FAR_MIN_GAP
) -> tuple[int, int]:
    """(local curls, far crossings), using the same band the profile reports."""
    pairs = crossing_pairs(chart)
    far = sum(1 for i, j in pairs if j - i >= min_gap)
    return len(pairs) - far, far


def crossing_profile(chart: Chart) -> dict[str, int]:
    """Crossings bucketed by how far apart the two segments are.

    `tiny` is the width of a curl inside one gesture, `short` is a loop that
    closes over the next two bars, `far` is the track coming back to a region it
    had already left - the only bucket that reads as "tangled" when playing.
    """
    return profile_pairs(crossing_pairs(chart))


def profile_pairs(pairs: Sequence[tuple[int, int]]) -> dict[str, int]:
    """Bucket an already measured set of crossing pairs."""
    gaps = [j - i for i, j in pairs]
    return {
        "total": len(gaps),
        "tiny": sum(1 for gap in gaps if gap < DEFAULT_MIN_GAP),
        "short": sum(1 for gap in gaps if DEFAULT_MIN_GAP <= gap < FAR_MIN_GAP),
        "far": sum(1 for gap in gaps if gap >= FAR_MIN_GAP),
        "widest": max(gaps, default=0),
    }


def tilt_flags(chart: Chart) -> list[bool]:
    """One flag per segment: is its heading off the 90 degree axes?

    Read straight off `angleData`, because the heading of a segment *is* its
    angle. Summing rotations instead was wrong for every tile that carries a
    `Twirl` or a rotation above a half turn - the number the rhythm needs and
    the turn the track makes are different quantities on exactly those tiles -
    and a 45 degree parity proxy cannot see a 30 degree chart at all.
    """
    angles = chart.angle_data
    flags: list[bool] = []
    for index, heading in enumerate(angles[:-1]):
        if index in chart.mid_twirl:
            flags.append(False)
            continue
        off = heading % 90.0
        flags.append(min(off, 90.0 - off) > 1e-6)
    return flags


def tilt_tiles(chart: Chart) -> int:
    return sum(tilt_flags(chart))


def longest_tilt_run(chart: Chart) -> int:
    """Longest stretch of consecutive off-axis segments.

    This, not the count, is the question a player asks: a chart may leave the
    axes for a gesture, but not for a section. `grid.realign` only promises the
    run, and only for the angle set it was given - a bend of 45 degrees is the
    right repair for a 45-family chart and no repair at all for a 30-family one.
    """
    best = run = 0
    for flag in tilt_flags(chart):
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def objective(
    chart: Chart,
    *,
    min_gap: int = DEFAULT_MIN_GAP,
    w_long: float = 6.0,
    w_local: float = 1.0,
    w_tilt: float = 0.05,
    w_twirl: float = 0.01,
) -> float:
    local, far = split_crossings(chart, min_gap)
    twirls = sum(1 for action in chart.actions if action.get("eventType") == "Twirl")
    return w_long * far + w_local * local + w_tilt * tilt_tiles(chart) + w_twirl * twirls


def candidate_spans(i: int, j: int, total: int) -> tuple[tuple[int, int], ...]:
    """Ranges to try for a crossing between segments `i` and `j`.

    The arc between the two is the obvious candidate; the others shift its
    boundary by a tile or two, which matters when the crossing sits on the seam
    of a repeated motif.
    """
    return (
        (i + 1, j),
        (i, j + 1),
        (i + 1, j + 1),
        (i - 1, j + 1),
        (i + 2, j - 1),
        (i - 3, j + 3),
        (0, j + 1),
        (i + 1, total),
    )


def untangle(
    chart: Chart,
    *,
    min_gap: int = DEFAULT_MIN_GAP,
    passes: int = 24,
    budget: int = 400,
    w_long: float = 6.0,
    w_local: float = 1.0,
    w_tilt: float = 0.05,
    w_twirl: float = 0.01,
    protected_runs: Sequence[tuple[int, int]] = (),
) -> tuple[Chart, dict[str, Any]]:
    """Mirror arcs until no long-range crossing is left (or the budget runs out)."""
    if chart.mid_twirl:
        return chart.clone(), {"skipped": "mid-spin tiles", "edits": []}

    best = chart
    score = objective(best, min_gap=min_gap, w_long=w_long, w_local=w_local, w_tilt=w_tilt, w_twirl=w_twirl)
    edits: list[dict[str, Any]] = []
    evaluations = 0
    total = len(best.angle_data) - 1

    for pass_index in range(passes):
        pairs = [(i, j) for i, j in crossing_pairs(best) if j - i >= min_gap]
        if not pairs:
            break
        pairs.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
        improved = False
        for i, j in pairs:
            if evaluations >= budget:
                break
            best_trial = None
            best_value = score
            for span in candidate_spans(i, j, total):
                if span[1] - span[0] < 2:
                    continue
                if any(start < edge < end for start, end in protected_runs for edge in span):
                    continue
                try:
                    trial = flip_ranges(best, [span])
                except ValueError:
                    continue
                evaluations += 1
                value = objective(
                    trial, min_gap=min_gap, w_long=w_long, w_local=w_local, w_tilt=w_tilt, w_twirl=w_twirl
                )
                if value < best_value - 1e-9:
                    best_trial, best_value = trial, value
            if best_trial is not None:
                edits.append(
                    {"pass": pass_index, "gap": j - i, "from": round(score, 3), "to": round(best_value, 3)}
                )
                best, score = best_trial, best_value
                improved = True
                break
        if not improved:
            break

    local, far = split_crossings(best, min_gap)
    local0, far0 = split_crossings(chart, min_gap)
    return best, {
        "min_gap": min_gap,
        "evaluations": evaluations,
        "before": {"local": local0, "long": far0},
        "after": {"local": local, "long": far},
        "objective": round(score, 3),
        "edits": edits,
    }


def report(before: Chart, after: Chart, info: dict[str, Any]) -> str:
    lines = [
        f"self-crossings: {info['before']['local']} local + {info['before']['long']} wide"
        f"  ->  {info['after']['local']} local + {info['after']['long']} wide",
        f"tilted tiles: {tilt_tiles(before)} -> {tilt_tiles(after)}",
        f"evaluations: {info['evaluations']}, edits: {len(info['edits'])}",
    ]
    return "\n".join(lines)


__all__ = [
    "DEFAULT_MIN_GAP",
    "crossing_pairs",
    "crossing_profile",
    "longest_tilt_run",
    "placed_points",
    "split_crossings",
    "tilt_flags",
    "tilt_tiles",
    "objective",
    "untangle",
    "report",
]
