"""Choose a speed per phrase, then let the angles follow from it.

The per-tile planner had it backwards. It picked the cheapest rotation for each
gap and paid the difference in tempo, so on a chart whose notes sit on a 1/24
beat grid it produced 307 speed changes in 646 tiles - and raising the reward for
straight tiles made it worse, because a straight tile at a short gap needs a
higher multiplier than a turn does.

A human chart works the other way round: pick a speed for the phrase so that the
phrase's *main* note value lands on a round angle, and let the occasional odd gap
be a turn. 47% of the reference chart is straight on 64 speed changes, which is
only possible if the speeds were chosen for the phrases rather than per tile.

So this module:

1. Cuts the chart into phrases (silences, rhythm changes, length).
2. For each phrase, proposes candidate speeds *from its own gaps*: for whatever
   note value dominates, the tempo that maps it to 180 degrees (straight), and
   the one that maps it to 90.
3. Scores each phrase/speed pair by how many of its gaps that speed can spend on
   an allowed angle, how close it lands to the target share of straight tiles,
   and how many holds it needs.
4. Dynamic programming over phrases with an explicit price per speed change, so
   the number of `SetSpeed` events is a decision, not a side effect.

Only the slots come out; timing is still enforced downstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .grid import EXACT_TOLERANCE_MS, Slot

#: Angles the planner will use. Straight (180) is the one that matters most.
ANGLES: tuple[float, ...] = (45.0, 90.0, 135.0, 180.0, 225.0, 270.0)

#: The largest play rotation a normal (non-pause) tile may carry. Above this the
#: tile is spinning so fast that the pattern stops being readable, so the tempo
#: is capped instead. This is the number that makes a long gap a tempo ceiling:
#: `bpm <= 300 * 1000 / (3 * gap)`.
MAX_PLAY_ROTATION = 300.0


@dataclass
class Segment:
    start: int
    end: int
    gaps: list[float]
    candidates: list[tuple[float, list[Slot], dict]] = field(default_factory=list)


def _spend(
    gap: float, bpm: float, pause_min_beats: float, angles: Sequence[float] = ANGLES
) -> tuple[Slot, bool]:
    """Best way to spend `gap` at this tempo. Second value is "was it exact?"."""
    best: Slot | None = None
    best_error = float("inf")
    for angle in angles:
        duration = angle * 1000.0 / (3.0 * bpm)
        error = abs(duration - gap)
        if error < best_error:
            best_error = error
            best = Slot(angle, 0.0, 1.0, "exact")
    assert best is not None
    if best_error <= EXACT_TOLERANCE_MS:
        return best, True

    # Nothing lands exactly. A gap shorter than the shortest turn means the
    # tempo is wrong for this phrase; a gap longer than a straight tile is a
    # held note and belongs in a pause, not in a tempo change.
    shortest = min(angles) * 1000.0 / (3.0 * bpm)
    if gap < shortest:
        multiplier = shortest / gap
        return Slot(min(angles), 0.0, multiplier, "speed"), False
    straight = 180.0 * 1000.0 / (3.0 * bpm)
    if gap >= straight:
        hold = (gap - straight) * bpm / 60000.0
        if hold >= pause_min_beats:
            return Slot(180.0, hold, 1.0, "pause"), False
        return Slot(180.0, 0.0, straight / gap, "speed"), False
    # Between two angles: take the nearer one and bend the tempo by the remainder.
    angle = best.rotation
    duration = angle * 1000.0 / (3.0 * bpm)
    return Slot(angle, 0.0, duration / gap, "speed"), False


def _candidate_bpms(gaps: Sequence[float], base_bpm: float) -> list[float]:
    """Tempi that make this phrase's own note values land on straight or 90.

    `bpm = angle * 1000 / (3 * gap)` is the whole idea: a gap of 88.2 ms becomes
    180 degrees at 680 BPM and 90 degrees at 340. Only values that recur are
    worth proposing - a one-off gap can be handled by a turn.
    """
    counts: dict[int, int] = {}
    #: The bucket key is a microsecond so that float noise does not split one
    #: note value into several; the *tempo* is derived from a real gap of that
    #: bucket. Deriving it from the rounded key instead put a 0.4 us error on
    #: 540 of 645 tiles - each one small, all of them adding up to 0.17 ms of
    #: drift by the end of the chart.
    representative: dict[int, float] = {}
    for gap in gaps:
        if gap <= 0:
            continue
        key = round(gap * 1000.0)  # microsecond bucket
        counts[key] = counts.get(key, 0) + 1
        representative.setdefault(key, gap)
    ranked = sorted(counts.items(), key=lambda item: -item[1])[:6]
    # The fastest note in the phrase matters as much as the commonest one: at a
    # tempo where 88 ms is straight, a 14.7 ms gap is under 45 degrees and can
    # only be spent by nudging the tempo again - which is how a 23-change plan
    # turned into 739 SetSpeed events. Proposing a tempo where the short notes
    # are turns removes the need.
    fastest = sorted(counts)[:2]
    out: list[float] = [base_bpm]
    for key, _count in ranked:
        gap = representative[key]
        for angle in (180.0, 90.0):
            bpm = angle * 1000.0 / (3.0 * gap)
            if 20.0 <= bpm <= 4000.0:
                out.append(bpm)
    for key in fastest:
        gap = representative[key]
        for angle in (45.0, 90.0):
            bpm = angle * 1000.0 / (3.0 * gap)
            if 20.0 <= bpm <= 4000.0:
                out.append(bpm)
    # Keep the list short and distinct: near-identical tempi only add transitions.
    unique: list[float] = []
    for bpm in sorted(out):
        if not unique or bpm / unique[-1] > 1.02:
            unique.append(bpm)
    return unique


#: Two tempo targets closer than this are the same tempo. `build_with_pause`
#: writes a `SetSpeed` only when they are not, so this is the single rule the
#: planner and the builder share.
SPEED_EPS = 1e-9


def targets(slots: Sequence[Slot], bpm: float) -> list[float]:
    """The effective tempo each tile plays at."""
    return [float(bpm) * slot.multiplier for slot in slots]


def speed_events(slots: Sequence[Slot], bpm: float) -> list[tuple[int, float]]:
    """(floor index, bpmMultiplier) for every `SetSpeed` the file will carry.

    One rule, priced by the planner and written by the builder. When the two
    disagree the plan is costed in one currency and billed in another: one tile
    nudged and nudged back is two events in the file, while the old cost called
    it a single phrase change - and 130 of this chart's 147 events are exactly
    that shape.
    """
    out: list[tuple[int, float]] = []
    current = float(bpm)
    for index, slot in enumerate(slots):
        target = float(bpm) * slot.multiplier
        if abs(target - current) > SPEED_EPS:
            out.append((index, target / current))
            current = target
    return out


def count_speed_events(slots: Sequence[Slot], bpm: float) -> int:
    return len(speed_events(slots, bpm))


def _rhythm_cut(
    gaps: Sequence[float], start: int, end: int, ratio: float, window: int
) -> int | None:
    """The tile inside a phrase where the note value changes most.

    A phrase boundary is not the only place a tempo may change: a run of
    sixteenths followed by a run of quarters is a different gesture even when
    nothing holds, and one tempo cannot serve both without nudging every tile in
    the second half. The strongest such seam is offered as one extra switch
    point, never more - every extra point has to pay for itself in events.
    """
    best = None
    best_score = math.log(max(ratio, 1.0 + 1e-9))
    for cut in range(start + window, end - window + 1):
        before = sorted(gaps[cut - window : cut])
        after = sorted(gaps[cut : cut + window])
        if not before or not after:
            continue
        median_before = before[len(before) // 2]
        median_after = after[len(after) // 2]
        if median_before <= 0 or median_after <= 0:
            continue
        score = abs(math.log(median_after / median_before))
        if score > best_score:
            best_score = score
            best = cut
    return best


def tempo_pieces(
    gaps: Sequence[float],
    bounds: Sequence[tuple[int, int]],
    *,
    split: bool = False,
    ratio: float = 1.35,
    window: int = 4,
) -> list[tuple[int, int]]:
    """Cut the chart into the pieces the tempo DP decides on."""
    if not split:
        return [tuple(pair) for pair in bounds]
    out: list[tuple[int, int]] = []
    for start, end in bounds:
        cut = _rhythm_cut(gaps, start, end, ratio, window)
        if cut is None:
            out.append((start, end))
        else:
            out.extend(((start, cut), (cut, end)))
    return out


def plan_sections(
    gaps: Sequence[float],
    base_bpm: float,
    *,
    angles: Sequence[float] = ANGLES,
    pause_min_beats: float = 3.0,
    split: bool = True,
    pricing: str = "events",
    one_direction: bool = False,
    segmentation: str = "auto",
    change_cost: float | None = None,
    extra_cuts: Sequence[int] = (),
    skip_cuts: Sequence[int] = (),
) -> tuple[list[Slot], dict]:
    """Choose one effective BPM per rhythmic section, with exact rotations.

    Grid angles are preferred, but an off-grid note gets its exact angle at
    the section BPM. Neither a note nor a geometry repair may change that BPM.
    Adjacent sections can change tempo in either direction. The former
    chart-wide monotone constraint is kept as an experimental control.
    """
    from . import segment

    if not math.isfinite(base_bpm) or base_bpm <= 0 or not angles:
        raise ValueError("rhythmic sections require a positive BPM and at least one preferred rotation")
    if any(not math.isfinite(gap) or gap <= 0 for gap in gaps):
        raise ValueError("rhythmic sections require strictly increasing timestamps")
    if pricing not in {"events", "tempo"}:
        raise ValueError(f"unknown speed pricing: {pricing}")
    if change_cost is None:
        change_cost = 3.0 if pricing == "events" else 6.0
    if segmentation == "auto":
        pieces, boundaries = segment.detect_sections(gaps, split=split)
    elif segmentation == "legacy":
        pieces, boundaries = segment.section_bounds(gaps, split=split), {}
    else:
        raise ValueError(f"unknown segmentation: {segmentation}")
    if extra_cuts or skip_cuts:
        # Manual seam edits for the acceptance experiment. A cut is a gap index
        # (floor - 1); skipping one merges the pieces either side of it.
        edges = {start for start, _ in pieces} | {end for _, end in pieces}
        edges |= {int(cut) for cut in extra_cuts}
        edges -= {int(cut) for cut in skip_cuts}
        ordered = sorted(edges)
        pieces = list(zip(ordered, ordered[1:]))
    steady_runs = segment.steady_runs(gaps)
    steady_indices = {index for start, end in steady_runs for index in range(start, end)}
    # Only a gap with local evidence of a silence may use a hold. In a uniformly
    # slow passage a large gap is still a played note, not a pause.
    silence = []
    for index in range(len(gaps)):
        _, cues = segment.boundary_strength(gaps, index + 1)
        silence.append(index not in steady_indices and cues["silence"] > 0.0)

    candidates: list[list[tuple[float, list[Slot], float]]] = []
    tempo_choices = [set(_candidate_bpms(gaps[start:end], base_bpm)) for start, end in pieces]
    # A common conservative tempo makes the constant-speed path available to
    # the DP even across several incompatible note-value sections.
    common = {base_bpm}
    if gaps:
        longest = max(gaps)
        common.update((60000.0 / longest, 100000.0 / longest))
    for piece_index, (start, end) in enumerate(pieces):
        piece = gaps[start:end]
        steady = max(piece) - min(piece) <= segment.STEADY_TOLERANCE_MS
        longest = max(piece)
        # A boundary permits a change without requiring one. Offer adjacent
        # sections a common candidate so a rounded note value cannot force it.
        shared = tempo_choices[max(0, piece_index - 1) : piece_index + 2]
        tempos = sorted(set.union(*shared) | common | {60000.0 / longest, 100000.0 / longest})
        row = []
        for bpm in tempos:
            multiplier = bpm / base_bpm
            slots = []
            cost = 0.0
            for index, gap in enumerate(piece, start):
                rotation = gap * 3.0 * bpm / 1000.0
                hold = (rotation - 180.0) / 180.0
                if silence[index] and hold >= pause_min_beats and hold > 0.0:
                    slots.append(Slot(180.0, hold, multiplier, "pause"))
                    cost += 0.5
                    continue
                if rotation > MAX_PLAY_ROTATION + 1e-9 or rotation < 1e-6:
                    break
                error = min(abs(rotation - angle) for angle in angles)
                # Keep fractional corners gentle when the rhythm permits it;
                # the exact angle is never rounded to the grid for playback.
                bend = abs(180.0 - rotation)
                cost += 0.25 * min(error / 45.0, 1.0) + 0.55 * bend / 180.0
                cost += 0.75 * max(0.0, (bend - 90.0) / 90.0)
                slots.append(Slot(rotation, 0.0, multiplier))
            if len(slots) == len(piece):
                if not steady:
                    share = sum(abs(slot.rotation - 180.0) < 1e-7 for slot in slots) / len(slots)
                    cost += 0.12 * max(0.0, abs(share - 0.5) - 0.12) * len(slots)
                row.append((bpm, slots, cost))
        if not row:
            raise ValueError(f"no constant BPM can encode gaps {start + 1}–{end} exactly")
        candidates.append(row)

    # Select every section's BPM jointly before handing the slots to geometry.
    def solve(direction: int, monotone: bool = True):
        costs = [0.0]
        previous_bpms = [base_bpm]
        back: list[list[int]] = []
        reach: list[list[float]] = []
        for row in candidates:
            links: list[int] = []
            totals: list[float] = []
            for bpm, _, cost in row:
                transitions = []
                for previous_cost, prior in zip(costs, previous_bpms):
                    if monotone and direction * (bpm - prior) < 0.0:
                        transitions.append(math.inf)
                        continue
                    jump = abs(math.log2(bpm / prior)) if abs(bpm - prior) > SPEED_EPS else 0.0
                    transitions.append(previous_cost + (change_cost + 7.0 * jump if jump else 0.0))
                best = min(range(len(transitions)), key=transitions.__getitem__)
                links.append(best)
                totals.append(cost + transitions[best])
            back.append(links)
            costs = totals
            previous_bpms = [bpm for bpm, _, _ in row]
            # What this search can still reach at this section, i.e. "how far can
            # only speeding up (or only slowing down) get here".
            reach.append([bpm for bpm, total in zip(previous_bpms, totals) if math.isfinite(total)])

        cursor = min(range(len(costs)), key=costs.__getitem__)
        score = costs[cursor]
        selected = []
        for row, links in reversed(list(zip(candidates, back))):
            selected.append(row[cursor])
            cursor = links[cursor]
        return score, selected[::-1], reach

    up = solve(1)
    down = solve(-1)
    if one_direction:
        direction = 1 if up[0] <= down[0] else -1
        score, selected, reach = up if direction > 0 else down
    else:
        direction = 0
        score, selected, reach = solve(direction, monotone=False)
    if not math.isfinite(score):
        raise ValueError("no single-direction tempo plan can encode these rhythm sections")
    slots = [slot for _, section, _ in selected for slot in section]
    events = speed_events(slots, base_bpm)
    speed_directions = {"up" if ratio > 1.0 else "down" for _, ratio in events}
    speed_direction = "mixed" if len(speed_directions) > 1 else next(iter(speed_directions), "steady")
    return slots, {
        "mode": "rhythm-sections",
        "segments": len(pieces),
        "pieces": [list(pair) for pair in pieces],
        "segmentation": segmentation,
        "boundaries": [{"floor": cut + 1, **evidence} for cut, evidence in boundaries.items()],
        "bpms": [bpm for bpm, _, _ in selected],
        "steady_runs": [list(pair) for pair in steady_runs],
        "motif_runs": [
            [start, end] for start, end in steady_runs
            if any(abs(slot.rotation - 180.0) > 1e-9 for slot in slots[start:end])
        ],
        "speed_changes": len(events),
        "speed_changes_after_realign": len(events),
        "speed_direction": speed_direction,
        "one_direction": one_direction,
        "tempo_constraints": tempo_constraints(
            gaps, pieces, candidates, selected, silence, steady_runs, reach, direction,
            reach_up=up[2], reach_down=down[2], pause_min_beats=pause_min_beats,
        ),
    }


def _encode_failures(
    gaps: Sequence[float],
    start: int,
    end: int,
    bpm: float,
    silence: Sequence[bool],
    pause_min_beats: float,
) -> list[tuple[int, float, float, str]]:
    """Every tile in [start, end) this tempo cannot play, with the reason.

    A gap is expressible in three ways: an exact rotation up to
    `MAX_PLAY_ROTATION`, a hold of at least `pause_min_beats` (which is how a
    long silence survives a fast section), or - not here - a per-tile speed
    nudge. The gap between "over the rotation limit" and "long enough for a
    hold" is a hole: at 340 BPM a 352.9 ms gap is a 360 degree spin and a 1-beat
    hold, so it is neither, and that hole is what pins whole sections.
    """
    failures = []
    for index in range(start, min(end, len(gaps))):
        gap = gaps[index]
        rotation = gap * 3.0 * bpm / 1000.0
        hold = (rotation - 180.0) / 180.0
        if index < len(silence) and silence[index] and hold >= pause_min_beats:
            continue
        if rotation > MAX_PLAY_ROTATION + 1e-9:
            failures.append((index + 1, round(gap, 3), round(rotation, 1), "over-rotation"))
        elif rotation < 1e-6:
            failures.append((index + 1, round(gap, 3), round(rotation, 3), "too-short"))
    return failures


def _feasible_intervals(
    gaps: Sequence[float],
    start: int,
    end: int,
    silence: Sequence[bool],
    pause_min_beats: float,
    *,
    lo: float = 1.0,
    hi: float = 6000.0,
) -> list[list[float]]:
    """The exact tempo ranges this section can be encoded at.

    Per gap the allowed set is `(0, c]` for the ordinary branch plus
    `[p, inf)` once a hold of `pause_min_beats` fits - so the set is a union of
    two ranges with a hole between them, and a section's set is the
    intersection of those unions. That hole is not academic: at 340 BPM a
    352.941 ms gap is a 360 degree spin (over the 300 limit) and a one-beat hold
    (under the three-beat minimum), so 340 is infeasible while both 283 and 680
    are - which is why "the candidate is missing" and "the rules forbid it" are
    different diagnoses.
    """
    runs: list[tuple[float, float]] = [(0.0, math.inf)]
    for index in range(start, min(end, len(gaps))):
        gap = gaps[index]
        ceiling = MAX_PLAY_ROTATION * 1000.0 / (3.0 * gap)
        allowed: list[tuple[float, float]] = [(0.0, ceiling)]
        if index < len(silence) and silence[index]:
            hold_from = (180.0 + 180.0 * pause_min_beats) * 1000.0 / (3.0 * gap)
            if hold_from > ceiling:
                allowed.append((hold_from, math.inf))
        merged: list[tuple[float, float]] = []
        for a_lo, a_hi in runs:
            for b_lo, b_hi in allowed:
                low, high = max(a_lo, b_lo), min(a_hi, b_hi)
                if low <= high:
                    merged.append((low, high))
        runs = merged
        if not runs:
            break
    out = []
    for low, high in runs:
        low = max(low, lo)
        high = min(high, hi)
        if low <= high:
            out.append([round(low, 3), round(high, 3)])
    return out


def tempo_constraints(
    gaps: Sequence[float],
    pieces: Sequence[Sequence[int]],
    candidates: Sequence[Sequence[tuple[float, list[Slot], float]]],
    selected: Sequence[tuple[float, list[Slot], float]],
    silence: Sequence[bool],
    steady_runs: Sequence[Sequence[int]],
    reach: Sequence[Sequence[float]],
    direction: int,
    *,
    reach_up: Sequence[Sequence[float]] | None = None,
    reach_down: Sequence[Sequence[float]] | None = None,
    pause_min_beats: float = 3.0,
    target_angle: float = 90.0,
) -> dict:
    """Why each section landed on its BPM, and which single gap decided it.

    The planner's own choice is not evidence of feasibility: it picked 85 BPM for
    a 32-tile run of 44 ms gaps, where every tile turns 167 degrees, because the
    one-direction rule inherited 85 from the slow sections either side. This
    report separates the two questions the plan keeps confusing:

    * `ceiling` - the exact BPM at which the tightest *playable* gap in the
      section would need more than `MAX_PLAY_ROTATION`. Above it that single gap
      has no ordinary encoding, whatever else the section wants.
    * `reach` - the BPMs the one-direction search could actually still reach here.
      A section whose window is wide but whose reach is one value is not blocked
      by geometry, it is blocked by what came before.

    `target` is the BPM that would put the section's median gap on `target_angle`
    degrees of play rotation (90 degrees of bend). It is a probe, not a rule.
    """
    steady = {index for start, end in steady_runs for index in range(start, end)}
    rows = []
    for index, ((start, end), (bpm, slots, _), row) in enumerate(zip(pieces, selected, candidates)):
        piece = gaps[start:end]
        if not piece:
            continue
        ceilings = sorted(
            (MAX_PLAY_ROTATION * 1000.0 / (3.0 * gap), floor)
            for floor, gap in enumerate(piece, start + 1)
        )
        ceiling, floor = ceilings[0]
        tight_gap = gaps[floor - 1]
        bends = [abs(180.0 - slot.rotation) for slot in slots]
        median = sorted(piece)[len(piece) // 2]
        # A silent gap can escape the ceiling by becoming a hold, but only once
        # the hold is long enough: rotation 720 = 3 beats past straight.
        escape = None
        if floor - 1 < len(silence) and silence[floor - 1]:
            escape = (180.0 + 180.0 * pause_min_beats) * 1000.0 / (3.0 * tight_gap)
        natural = min(row, key=lambda item: item[2])[0] if row else bpm
        if abs(bpm - natural) <= 0.01 * max(natural, 1e-9):
            reason = "own cheapest"
        elif direction == 0:
            reason = "trade-off with neighboring sections and speed-change cost"
        elif bpm < natural:
            reason = "held down by the one-direction run"
        else:
            reason = "raised to keep one direction"
        if bpm > ceiling + 1e-6:
            reason += "; encoded through a hold" if escape else "; above the play ceiling"
        target = target_angle * 1000.0 / (3.0 * median)
        candidate_high = max(b for b, _, _ in row) if row else 0.0
        up_reach = sorted(reach_up[index]) if reach_up and reach_up[index] else []
        down_reach = sorted(reach_down[index]) if reach_down and reach_down[index] else []
        intervals = _feasible_intervals(gaps, start, end, silence, pause_min_beats)
        failures = _encode_failures(gaps, start, end, target, silence, pause_min_beats)
        sampled = any(abs(candidate - target) <= 0.02 * target for candidate, _, _ in row)
        # Three different reasons a section can miss its target tempo, and the
        # plan may only blame the strictest one that applies:
        #   geometry      - the section's own gaps cannot encode this tempo at
        #                   all (over-rotation, or in the hold hole)
        #   sampling      - geometry allows it, the candidate generator never
        #                   proposed a tempo that high
        #   one-direction - a candidate exists but the single-direction search
        #                   cannot reach it from the earlier sections
        if failures:
            verdict = "geometry"
        elif not sampled:
            verdict = "sampling"
        elif not any(abs(bpm - target) <= 0.02 * target for bpm in reach[index]):
            verdict = "one-direction"
        else:
            verdict = "reachable"
        rows.append(
            {
                "index": index,
                "tiles": [start + 1, end],
                "bpm": round(bpm, 4),
                "ceiling_bpm": round(ceiling, 4),
                "binding_floor": floor,
                "binding_gap_ms": round(tight_gap, 3),
                "rotation_at_ceiling": MAX_PLAY_ROTATION,
                "pause_escape_bpm": round(escape, 1) if escape else None,
                "reach_bpm": [round(min(reach[index]), 3), round(max(reach[index]), 3)] if reach[index] else None,
                "reach_up_bpm": [round(min(up_reach), 3), round(max(up_reach), 3)] if up_reach else None,
                "reach_down_bpm": [round(min(down_reach), 3), round(max(down_reach), 3)] if down_reach else None,
                "candidate_range": [round(min(b for b, _, _ in row), 3), round(candidate_high, 3)] if row else None,
                "candidate_count": len(row),
                "feasible_intervals": intervals,
                "target_feasible": not failures,
                "target_failures": failures[:4],
                "target_90_bpm": round(target, 3),
                "median_gap_ms": round(median, 3),
                "steady": start in steady,
                "large_bends": sum(1 for bend in bends if bend > 90.0),
                "max_bend": round(max(bends), 1),
                "straight_share": round(sum(1 for slot in selected[index][1] if abs(slot.rotation - 180.0) < 1e-7) / len(piece), 2),
                "verdict": verdict,
                "reason": reason,
            }
        )
    return {
        "max_rotation": MAX_PLAY_ROTATION,
        "pause_min_beats": pause_min_beats,
        "direction": "up" if direction > 0 else "down" if direction < 0 else "section-boundaries",
        "target_angle": target_angle,
        "sections": rows,
    }


def plan_segmented(
    gaps: Sequence[float],
    base_bpm: float,
    bounds: Sequence[tuple[int, int]],
    *,
    pause_min_beats: float = 3.0,
    pricing: str = "events",
    event_cost: float = 1.0,
    change_cost: float = 6.0,
    nudge_cost: float = 0.8,
    infeasible_cost: float = 2.0,
    target_straight: float = 0.5,
    band: float = 0.12,
    band_cost: float = 1.2,
    pause_cost: float = 0.5,
    speed_range: tuple[float, float] = (0.2, 40.0),
    angles: Sequence[float] = ANGLES,
    realign_tiles: int = 12,
    realign_speed_limit: float = 1.3,
    split_rhythm: bool = False,
    split_ratio: float = 1.35,
    split_window: int = 4,
) -> tuple[list[Slot], dict]:
    """Slots for the whole chart, with one tempo per piece.

    `angles` is the rotation set the piece tempi may aim at. The defaults are
    the ones the game can draw from a 90 degree grid; widening it (30/150, say)
    makes more pieces land exact, at the cost of a track that no longer runs on
    the axes.

    The DP prices what the file will actually contain: one `SetSpeed` per change
    in the effective tempo sequence, counted from the chart's base tempo, so a
    tile nudged and nudged back costs two - which is what it costs to play. The
    state a piece hands to the next one is its *last* tile's tempo, not its
    nominal one, because a piece whose tail was nudged leaves the chart somewhere
    else.

    `split_rhythm` adds one switch point per phrase at the seam where the note
    value changes most, so a piece is no longer forced to serve two gestures with
    one tempo.

    A piece tempo is chosen so its commonest gap lands on a round angle, which
    leaves every 45-family tile flipping the heading off the axes - and nothing
    later in the piece knows it should flip back. `grid.realign` repairs a run
    longer than `realign_tiles` by bending one tile by an extra 45 degrees and
    letting the tempo absorb it; on the 1875-tile chart that is five tiles and
    five bends.
    """
    pieces = tempo_pieces(
        gaps, bounds, split=split_rhythm, ratio=split_ratio, window=split_window
    )
    segments: list[Segment] = []
    for start, end in pieces:
        segment = Segment(start=start, end=end, gaps=list(gaps[start:end]))
        for bpm in _candidate_bpms(segment.gaps, base_bpm):
            slots: list[Slot] = []
            exact = 0
            straight = 0
            nudged = 0
            pauses = 0
            scale = bpm / base_bpm
            for gap in segment.gaps:
                slot, ok = _spend(gap, bpm, pause_min_beats, angles)
                # The piece tempo is a chart-level SetSpeed, so every slot in the
                # piece carries it, times whatever local nudge it needed.
                slot = Slot(slot.rotation, slot.pause, slot.multiplier * scale, slot.assist)
                if abs(slot.multiplier - scale) > 1e-9:
                    # `speed_range` is a *relative* band, the same one `grid`
                    # uses; comparing it against an absolute tempo marked every
                    # nudged tile infeasible on a 170 BPM chart.
                    if not (speed_range[0] <= slot.multiplier <= speed_range[1]):
                        ok = False
                    nudged += 1
                if slot.pause > 0:
                    pauses += 1
                if ok:
                    exact += 1
                if abs(slot.rotation - 180.0) <= 1e-9:
                    straight += 1
                slots.append(slot)
            temps = targets(slots, base_bpm)
            inside = sum(
                1 for a, b in zip(temps, temps[1:]) if abs(a - b) > SPEED_EPS
            )
            length = max(len(segment.gaps), 1)
            share = straight / length
            if pricing == "events":
                switch_cost = event_cost * inside
            else:
                # The old rule: a nudged tile is a soft penalty, and the DP pays
                # once per *nominal* tempo change. Kept so the two pricings can
                # be compared on the same candidate set.
                switch_cost = nudge_cost * nudged
            cost = (
                switch_cost
                + infeasible_cost * (length - exact)
                + band_cost * max(0.0, abs(share - target_straight) - band) * length
                + pause_cost * pauses
            )
            segment.candidates.append(
                (
                    bpm,
                    slots,
                    {
                        "bpm": round(bpm, 3),
                        "exact": exact,
                        "straight": straight,
                        "length": length,
                        "speed_tiles": nudged,
                        "events": inside,
                        "first_bpm": temps[0] if temps else bpm,
                        "last_bpm": temps[-1] if temps else bpm,
                        "pauses": pauses,
                        "cost": round(cost, 3),
                    },
                )
            )
        if not segment.candidates:  # pragma: no cover - base bpm always present
            fallback = [_spend(gap, base_bpm, pause_min_beats, angles)[0] for gap in segment.gaps]
            temps = targets(fallback, base_bpm)
            segment.candidates.append(
                (
                    base_bpm,
                    fallback,
                    {
                        "first_bpm": temps[0] if temps else base_bpm,
                        "last_bpm": temps[-1] if temps else base_bpm,
                        "events": 0,
                        "cost": 0.0,
                    },
                )
            )
        segments.append(segment)

    # DP over pieces: state is which candidate this piece uses, and the only
    # thing a piece hands on is the tempo its last tile plays at.
    costs: list[list[float]] = []
    back: list[list[int]] = []
    for index, segment in enumerate(segments):
        row: list[float] = []
        links: list[int] = []
        for bpm, _slots, detail in segment.candidates:
            local = detail.get("cost", 0.0)
            if index == 0:
                opening = 0.0 if abs(detail.get("first_bpm", bpm) - base_bpm) <= SPEED_EPS else event_cost
                row.append(opening + local)
                links.append(-1)
                continue
            best = float("inf")
            best_prev = -1
            for previous, (previous_bpm, _p, previous_detail) in enumerate(segments[index - 1].candidates):
                if pricing == "events":
                    changed = (
                        0.0
                        if abs(previous_detail.get("last_bpm", 0.0) - detail.get("first_bpm", bpm)) <= SPEED_EPS
                        else event_cost
                    )
                else:
                    changed = 0.0 if abs(math.log(bpm / previous_bpm)) < 1e-6 else change_cost
                total = costs[index - 1][previous] + changed + local
                if total < best:
                    best = total
                    best_prev = previous
            row.append(best)
            links.append(best_prev)
        costs.append(row)
        back.append(links)

    cursor = min(range(len(costs[-1])), key=lambda k: costs[-1][k])
    chosen: list[tuple[float, list[Slot], dict]] = []
    for index in range(len(segments) - 1, -1, -1):
        chosen.append(segments[index].candidates[cursor])
        cursor = back[index][cursor]
        if cursor < 0:
            break
    chosen.reverse()

    slots: list[Slot] = []
    for _bpm, piece, _detail in chosen:
        slots.extend(piece)

    planned = count_speed_events(slots, base_bpm)
    realign: dict = {"bends": 0, "corrections": [], "tilted_tiles": 0, "longest_tilt_run": 0}
    if realign_tiles:
        from . import grid as _grid

        slots, realign = _grid.realign(
            gaps,
            slots,
            base_bpm,
            angles,
            max_tilt_tiles=realign_tiles,
            speed_limit=realign_speed_limit,
        )
    report = {
        "segments": len(segments),
        "pieces": [list(piece) for piece in pieces],
        "angles": [float(a) for a in angles],
        "realign": realign,
        #: What the plan says the file will contain, and what it contains after
        #: `realign` bent five tiles: the difference is what the repair costs.
        "speed_changes": planned,
        "speed_changes_after_realign": count_speed_events(slots, base_bpm),
        "bpms": [round(candidate[0], 2) for candidate in chosen],
        "straight_tiles": sum(1 for slot in slots if abs(slot.rotation - 180.0) <= 1e-9),
        "tiles": len(slots),
        "per_segment": [candidate[2] for candidate in chosen],
    }
    return slots, report


__all__ = [
    "ANGLES",
    "MAX_PLAY_ROTATION",
    "SPEED_EPS",
    "count_speed_events",
    "plan_segmented",
    "plan_sections",
    "speed_events",
    "targets",
    "tempo_constraints",
    "tempo_pieces",
]
