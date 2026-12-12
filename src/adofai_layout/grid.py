"""Turn gaps into exact (rotation, pause, speed) decompositions.

A gap of `T` ms at a base tempo `b` is satisfied by any triple whose sum matches:

    rotation * 1000 / (3 * b_eff)  +  pause_beats * 60000 / b =  T

with `b_eff = b * multiplier` for that segment. Rotation is the expensive
quantity to get wrong: it decides both the timing and the shape, so the planner
starts from the rotations the game can actually draw (multiples of 45 up to 300
degrees) and pays for the remainder with the cheapest of the two remaining
levers.

Two rules keep the result readable instead of technically-correct-but-ugly:

* **A pause holds a silence, nothing else.** A 2-beat gap at 340 BPM is a
  half note, not a silence; representing it as `180 degrees + 1 beat of pause`
  puts a hold on a note that is being played. Pauses are only allowed once the
  hold itself is long enough to read as one.
* **The track has to stay on the grid.** Heading accumulates as the sum of
  rotations, so an odd number of 45-family turns leaves every following tile at
  45 degrees to the axes - forever, because nothing later in the chart can know
  it should bend back. The planner tracks `heading mod 90` and prefers the
  candidate that puts it back to zero; where the rhythm leaves no choice, a
  deliberate 45 degree bend is inserted at the cheapest tile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Iterable, Sequence

#: Rotations the game can draw with angleData alone. 360 is not in the set: a
#: full turn is indistinguishable from no turn after the angle difference is
#: normalised, so it cannot be encoded.
DEFAULT_ROTATIONS = (45.0, 90.0, 135.0, 180.0, 225.0, 270.0)

EXACT_TOLERANCE_MS = 0.02


@dataclass(frozen=True)
class Slot:
    """How one gap is spent."""

    rotation: float
    pause: float = 0.0  # beats
    multiplier: float = 1.0  # relative to the chart's base tempo
    assist: str = "exact"  # exact | speed | pause

    @property
    def odd_parity(self) -> bool:
        """True when this rotation moves the heading off the 90 degree grid."""
        return abs(self.rotation % 90.0) > 1e-9


def _cost(slot: Slot, shape_bias: float = 0.0) -> float:
    if slot.assist == "exact":
        return 0.0
    # A rotation far from 180 degrees bends the track hard (180 - r), and a run
    # of hard bends in one direction coils into itself. When a rotation is not
    # exact anyway, prefer the gentler one.
    bias = shape_bias * abs(180.0 - slot.rotation) / 45.0
    if slot.assist == "speed":
        # Doubling the tempo on a tile is audible; a 10% nudge is not.
        return 1.0 + 1.5 * abs(math.log2(slot.multiplier)) + bias
    return 2.0 + 0.02 * slot.pause + bias


def candidates(
    gap: float,
    bpm: float,
    rotations: Sequence[float] = DEFAULT_ROTATIONS,
    *,
    pause_min_beats: float = 3.0,
    speed_range: tuple[float, float] = (0.2, 40.0),
    shape_bias: float = 4.0,
) -> list[Slot]:
    """Every way this gap can be spent, ordered by cost."""
    out: list[Slot] = []
    if gap <= 0.0:
        # Two notes on the same millisecond: no rotation fits a zero-length
        # tile, and every ratio below would divide by it.
        return out
    for rotation in rotations:
        base = rotation * 1000.0 / (3.0 * bpm)
        if abs(base - gap) <= EXACT_TOLERANCE_MS:
            out.append(Slot(rotation, 0.0, 1.0, "exact"))
            continue
        if base < gap:
            pause = (gap - base) * bpm / 60000.0
            if pause >= pause_min_beats:
                out.append(Slot(rotation, pause, 1.0, "pause"))
        multiplier = base / gap
        if speed_range[0] <= multiplier <= speed_range[1] and abs(multiplier - 1.0) > 1e-9:
            out.append(Slot(rotation, 0.0, multiplier, "speed"))
    out.sort(key=lambda slot: _cost(slot, shape_bias))
    return out


def _break_runs(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    bpm: float,
    rotations: Sequence[float],
    max_straight: int,
    speed_range: tuple[float, float],
) -> list[Slot]:
    """Copy of `slots` with no run of more than `max_straight` straight tiles."""
    out = list(slots)
    run = 0
    for index, slot in enumerate(out):
        if abs(slot.rotation - 180.0) > 1e-9:
            run = 0
            continue
        run += 1
        if run <= max_straight:
            continue
        gap = gaps[index]
        if gap <= 0.0:
            continue
        alternatives = []
        for rotation in rotations:
            if abs(rotation - 180.0) <= 1e-9:
                continue
            multiplier = rotation * 1000.0 / (3.0 * bpm * gap)
            if speed_range[0] - 1e-9 <= multiplier <= speed_range[1] + 1e-9:
                alternatives.append(Slot(rotation, 0.0, multiplier, "speed"))
        if not alternatives:
            continue
        alternatives.sort(key=lambda item: abs(item.rotation - 90.0))
        out[index] = alternatives[0]
        run = 0
    return out


def _cap_straight_runs(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    bpm: float,
    rotations: Sequence[float],
    max_straight: int,
    speed_range: tuple[float, float],
    target_share: float = 0.55,
) -> list[Slot]:
    """Keep straight tiles under `target_share` of the chart, not just under a run.

    Capping run length alone still lets a chart be 94% straight - a staircase
    with a turn every sixteen tiles, which crosses nothing and looks like one
    long line. But breaking runs in a chart that is already varied is pure loss:
    on the 646-tile chart it turned 82 speed changes into 307 and 7 crossings
    into 42. So the share is checked first, and the run limit is only lowered
    when the chart as a whole is too straight.
    """
    count = max(len(slots), 1)
    straight = sum(1 for slot in slots if abs(slot.rotation - 180.0) <= 1e-9)
    if straight / count <= target_share:
        return list(slots)
    best = list(slots)
    for attempt in (32, 16, 8, 4, 2):
        candidate = _break_runs(slots, gaps, bpm, rotations, attempt, speed_range)
        best = candidate
        if sum(1 for slot in candidate if abs(slot.rotation - 180.0) <= 1e-9) / count <= target_share:
            break
    return best


def plan(
    gaps: Sequence[float],
    bpm: float,
    rotations: Sequence[float] = DEFAULT_ROTATIONS,
    *,
    pause_min_beats: float = 3.0,
    speed_range: tuple[float, float] = (0.2, 40.0),
    shape_bias: float = 4.0,
    speed_change_cost: float = 1.0,
    speed_penalty: float = 0.25,
    straight_cost: float = 0.90,
    max_straight: int = 32,
    off_grid_cost: float = 0.08,
) -> list[Slot]:
    """Spend every gap exactly, with the fewest speed changes that allow it.

    A tile's rotation is fixed by the gap before it, but the *speed* is not: a
    3-unit gap is a 45 degree turn at 2x or a 90 degree turn at 1x, same wall
    clock. Choosing that per tile is what produced 886 SetSpeed events with a
    median spacing of one tile on the classic chart - a multiplier flapping
    between 0.2x and 24x every other tile, which is unplayable and buries the
    speed icon inside the geometry.

    Per tile there are at most three legal multipliers (one per rotation), so
    the cheapest sequence of regimes is a shortest-path problem with a tiny
    state space: (multiplier, is-the-heading-off-the-90-grid). Dynamic
    programming over those gives the minimum number of changes outright instead
    of the greedy guess it replaces.
    """
    count = len(gaps)
    if count == 0:
        return []
    beat_ms = 60000.0 / bpm
    longest = max(rotations) * 1000.0 / (3.0 * bpm)

    def options(gap: float) -> list[tuple[float, Slot]]:
        if gap <= 0.0:
            return [(1.0, Slot(min(rotations), 0.0, 1.0, "exact"))]
        if gap - longest >= pause_min_beats * beat_ms:
            # A silence, not slow motion: hold on the longest rotation at 1x.
            return [(1.0, Slot(max(rotations), (gap - longest) / beat_ms, 1.0, "pause"))]
        out: list[tuple[float, Slot]] = []
        for rotation in rotations:
            multiplier = rotation * 1000.0 / (3.0 * bpm * gap)
            if speed_range[0] - 1e-9 <= multiplier <= speed_range[1] + 1e-9:
                # "exact" means the gap needed no tempo help at all; a derived
                # multiplier equal to 1 already fits, anything else is a speed
                # change however exactly it lands.
                tag = "exact" if abs(multiplier - 1.0) <= 1e-9 else "speed"
                out.append((multiplier, Slot(rotation, 0.0, multiplier, tag)))
        if not out:
            rotation = min(rotations)
            out.append((1.0, Slot(rotation, 0.0, rotation * 1000.0 / (3.0 * bpm) / gap, "speed")))
        return out

    # costs[i][k] = cheapest way to reach option k of tile i; `back` rebuilds it.
    per_tile = [options(gap) for gap in gaps]
    costs: list[list[float]] = []
    back: list[list[int]] = []
    back_off: list[list[bool]] = []
    for index, choices in enumerate(per_tile):
        row: list[float] = []
        links: list[int] = []
        for multiplier, slot in choices:
            state_cost = speed_penalty * abs(math.log(multiplier))
            # A gap can be spent on a sharp corner at high speed or a straight
            # run at low speed for the same wall clock. Nothing about timing
            # prefers either, but a chart made of 45 degree corners curls into a
            # ball - so straightness is priced in.
            state_cost += straight_cost * abs(180.0 - slot.rotation) / 135.0
            if index == 0:
                row.append(state_cost + off_grid_cost * slot.odd_parity)
                links.append(-1)
                continue
            best_cost = float("inf")
            best_prev = -1
            for previous, (previous_multiplier, previous_slot) in enumerate(per_tile[index - 1]):
                change = 0.0
                if abs(math.log(multiplier / previous_multiplier)) > 1e-9:
                    change = speed_change_cost
                was_off = back_off[index - 1][previous]
                now_off = was_off != slot.odd_parity
                total = costs[index - 1][previous] + change + state_cost
                if now_off:
                    total += off_grid_cost
                if total < best_cost:
                    best_cost = total
                    best_prev = previous
            row.append(best_cost)
            links.append(best_prev)
        costs.append(row)
        back.append(links)
        if index == 0:
            back_off.append([bool(slot.odd_parity) for _multiplier, slot in choices])
        else:
            back_off.append(
                [
                    back_off[index - 1][links[k]] != choices[k][1].odd_parity
                    for k in range(len(choices))
                ]
            )

    # Walk back from the cheapest ending.
    cursor = min(range(len(costs[-1])), key=lambda k: costs[-1][k])
    slots: list[Slot] = []
    for index in range(count - 1, -1, -1):
        slots.append(per_tile[index][cursor][1])
        cursor = back[index][cursor]
        if cursor < 0:
            break
    slots.reverse()

    # Tile 0 has no previous state to compare against, so its parity bookkeeping
    # starts here; a chart that opens off the grid is fixed by `realign` later.
    return _cap_straight_runs(slots, gaps, bpm, rotations, max_straight, speed_range)


def _heading_offsets(slots: Sequence[Slot]) -> list[bool]:
    """`off[i]` is True when the heading after tile i+1 is off the 90 grid."""
    out: list[bool] = []
    off = False
    for slot in slots:
        off = off != slot.odd_parity
        out.append(off)
    return out


def realign(
    gaps: Sequence[float],
    slots: list[Slot],
    bpm: float,
    rotations: Sequence[float] = DEFAULT_ROTATIONS,
    *,
    max_tilt_tiles: int = 12,
    speed_limit: float = 1.3,
) -> tuple[list[Slot], dict]:
    """Insert a 45 degree bend wherever the track would stay tilted too long.

    The bend costs a little tempo on one tile (multiplier within `speed_limit`)
    and nothing in timing: the gap keeps its exact length. Without this, one
    stray 16th note tilts every tile after it and the chart never comes back.
    """
    work = list(slots)
    corrections: list[dict] = []
    scanned_from = 0
    while True:
        flags = _heading_offsets(work)
        run_start = None
        target = None
        for index in range(scanned_from, len(flags)):
            if flags[index]:
                if run_start is None:
                    run_start = index
            else:
                if run_start is not None:
                    if index - run_start >= max_tilt_tiles:
                        target = (run_start, index)
                        break
                    run_start = None
        if target is None:
            if run_start is not None and len(flags) - run_start >= max_tilt_tiles:
                target = (run_start, len(flags))
            else:
                break
        start, end = target
        applied = _bend(work, gaps, bpm, rotations, start, end, speed_limit)
        if applied is None:
            scanned_from = end
            if scanned_from >= len(flags):
                break
            continue
        index, old, new = applied
        work[index] = new
        corrections.append(
            {
                "tile": index + 1,
                "run": [start + 1, end],
                "from": old.rotation,
                "to": new.rotation,
                "multiplier": round(new.multiplier, 5),
            }
        )
        scanned_from = 0
    flags = _heading_offsets(work)
    longest = _longest_run(flags)
    report = {
        "bends": len(corrections),
        "corrections": corrections,
        "tilted_tiles": sum(1 for f in flags if f),
        "longest_tilt_run": longest,
        "ends_on_grid": not flags[-1] if flags else True,
    }
    return work, report


def _longest_run(flags: Sequence[bool]) -> int:
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _bend(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    bpm: float,
    rotations: Sequence[float],
    start: int,
    end: int,
    speed_limit: float,
) -> tuple[int, Slot, Slot] | None:
    """Cheapest tile in `[start, end)` that can absorb an extra 45 degrees."""
    best: tuple[float, int, Slot] | None = None
    for index in range(start, min(end, len(slots))):
        slot = slots[index]
        gap = gaps[index]
        if gap <= 0.0:
            # Two notes on one millisecond: no rotation spans zero time, and the
            # ratio below would divide by it.
            continue
        for delta in (-45.0, 45.0):
            rotation = slot.rotation + delta
            if not (45.0 <= rotation <= 300.0):
                continue
            if rotation not in rotations:
                continue
            base = rotation * 1000.0 / (3.0 * bpm)
            if slot.pause > 0.0:
                # A long silence can absorb the bend for free: the planet simply
                # turns while it is already standing still.
                #
                # The hold is measured in beats *at this tile's tempo*, and a
                # segmented plan sets that tempo per phrase, so `bpm` alone is
                # only right for a phrase sitting at the chart's base tempo.
                # With the base tempo it would write a hold that is off by the
                # phrase scale - and every later tile after it with it.
                tempo = bpm * slot.multiplier
                hold_base = rotation * 1000.0 / (3.0 * tempo)
                pause = (gap - hold_base) * tempo / 60000.0
                if pause < 0.0:
                    continue
                cost = abs(pause - slot.pause) * 0.01
                trial = Slot(rotation, pause, slot.multiplier, "pause")
            else:
                multiplier = base / gap
                if multiplier <= 0 or abs(math.log2(multiplier / slot.multiplier)) > math.log2(speed_limit):
                    continue
                cost = 1.0 + abs(math.log2(multiplier))
                trial = Slot(rotation, 0.0, multiplier, "speed")
            if best is None or cost < best[0]:
                best = (cost, index, trial)
    if best is None:
        return None
    return best[1], slots[best[1]], best[2]


def assist_summary(slots: Sequence[Slot]) -> dict:
    pauses = [s for s in slots if s.pause > 0.0]
    speeds = [s for s in slots if s.assist == "speed"]
    return {
        "exact_tiles": sum(1 for s in slots if s.assist == "exact"),
        "pause_tiles": len(pauses),
        "pause_beats": round(sum(s.pause for s in pauses), 3),
        "shortest_pause_beats": round(min((s.pause for s in pauses), default=0.0), 3),
        "speed_tiles": len(speeds),
        "speed_max": round(max((s.multiplier for s in speeds), default=1.0), 4),
        "speed_min": round(min((s.multiplier for s in speeds), default=1.0), 4),
        "rotation_histogram": _histogram(slots),
    }


def _histogram(slots: Iterable[Slot]) -> dict[str, int]:
    out: dict[str, int] = {}
    for slot in slots:
        key = f"{slot.rotation:.3f}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: float(kv[0])))


def tempo_candidates(grid_ms: float) -> list[float]:
    """BPMs that explain the same tick grid, coarsest tempo first.

    A grid of 11.03 ms is both 340 BPM at 16ths and 170 BPM at 32nds. They fit
    the timestamps equally well, but they are not equally chartable: at 340 a
    half note needs a 360 degree tile, which the format cannot express, so every
    one of them becomes a pause on a note that is actually being held.
    """
    unit = 60000.0 / grid_ms  # bpm * subdivision
    out: list[float] = []
    for subdivision in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
        bpm = unit / subdivision
        if 60.0 <= bpm <= 300.0:
            out.append(round(bpm, 3))
    return sorted(out)


def plan_cost(slots: Sequence[Slot], *, pause_weight: float = 3.0) -> float:
    """One number to compare candidate tempos: pauses are the worst outcome."""
    cost = 0.0
    for slot in slots:
        if slot.assist == "pause":
            cost += pause_weight * (1.0 + 0.05 * slot.pause)
        elif slot.assist == "speed":
            cost += 0.5 + 0.6 * abs(math.log2(slot.multiplier))
    return cost


def choose_tempo(
    gaps: Sequence[float],
    grid_ms: float,
    rotations: Sequence[float] = DEFAULT_ROTATIONS,
    *,
    pause_min_beats: float = 3.0,
) -> tuple[float, list[Slot], dict]:
    """Pick the tempo whose chart needs the least help, preferring slower ones."""
    scored: list[tuple[float, float, list[Slot]]] = []
    for bpm in tempo_candidates(grid_ms):
        slots = plan(
            gaps,
            bpm,
            rotations,
            pause_min_beats=pause_min_beats,
        )
        scored.append((plan_cost(slots), bpm, slots))
    scored.sort(key=lambda row: (round(row[0], 2), row[1]))
    cost, bpm, slots = scored[0]
    detail = {
        "chosen": bpm,
        "candidates": [
            {"bpm": row[1], "cost": round(row[0], 2), "pauses": sum(1 for s in row[2] if s.pause > 0)}
            for row in sorted(scored, key=lambda r: r[1])
        ],
    }
    return bpm, slots, detail
