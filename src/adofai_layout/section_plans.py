"""Section plans: a whole section spent on one figure, proposed from rhythm alone.

The previous round found the four 32-tile fast runs by hand and typed their tile
numbers into a command line. That is not a search, and it does not survive a
different chart. This module reads the same evidence the tempo planner already
uses - the gaps inside an accepted section - and proposes:

* ``straight`` - one section-level BPM that makes every tile a half turn, i.e.
  180 degrees of play rotation. The tempo is derived from the gap, never chosen
  per tile: a plan that needs a different multiplier for each tile is a per-tile
  speed change wearing a section plan's clothes, and it is rejected here.
* ``repeat4`` - the section's own tempo with a fixed ``++--`` side sequence. Two
  turns one way, two the other: a figure that advances instead of coiling. Each
  side change costs one Twirl, so the plan is priced, not free.
* ``orthogonal`` - one tempo maps a mixed rhythm to straight and right-angle
  steps, without replacing ordinary notes with pauses.

A plan is a *candidate*, not a decision. The search decides, and a plan that the
beam cannot honour is rejected with the tile it died on rather than silently
falling back to the arrangement it was supposed to replace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .geometry import axis_error
from .grid import Slot
from .speedplan import MAX_PLAY_ROTATION, _candidate_bpms

__all__ = [
    "Plan",
    "apply_plans",
    "audit_sections",
    "propose",
    "timing_error_us",
]

#: A section has to be long enough for an arrangement to read as one.
MIN_TILES = 16
#: Tempo range the planner is allowed to write (`plan_sections` candidate range).
MIN_BPM = 20.0
MAX_BPM = 4000.0
#: Half-turn tolerance. The timing check is exact by construction; this is the
#: geometric one: a "straight" run whose tiles sit 3 degrees off the half turn is
#: a slow curve, and calling it straight would hide that.
STRAIGHT_TOLERANCE = 1e-6
SQUARE_ROTATIONS = (90.0, 180.0, 270.0)


@dataclass(frozen=True)
class Plan:
    """One section's arrangement, with the evidence that proposed it."""

    kind: str  # straight | repeat4 | orthogonal | mixed
    start: int  # tile index, 0-based, inclusive
    end: int  # exclusive
    label: str
    multiplier: float = 1.0
    sides: tuple[int, ...] = ()
    evidence: dict = field(default_factory=dict, compare=False)
    rotations: tuple[float, ...] = ()

    @property
    def tiles(self) -> int:
        return self.end - self.start

    def apply(self, slots: Sequence[Slot]) -> list[Slot]:
        out = list(slots)
        if self.kind == "straight":
            for index in range(self.start, self.end):
                out[index] = Slot(180.0, 0.0, self.multiplier, "exact")
        elif self.kind == "repeat4":
            # Only the sides change; the tempo and the rotation stay exactly as
            # the tempo planner wrote them.
            for index in range(self.start, self.end):
                slot = out[index]
                out[index] = Slot(slot.rotation, slot.pause, slot.multiplier, slot.assist)
        elif self.kind in {"orthogonal", "mixed"}:
            out[self.start:self.end] = [Slot(r, 0.0, self.multiplier, "exact") for r in self.rotations]
        else:
            raise ValueError(f"unknown plan kind: {self.kind}")
        return out

    def side_rules(self) -> dict[int, int]:
        if not self.sides:
            return {}
        return {
            index: self.sides[(index - self.start) % len(self.sides)]
            for index in range(self.start, self.end)
        }


def _uniform(values: Sequence[float], tolerance: float = 1e-6) -> bool:
    first = values[0]
    return all(abs(value - first) <= tolerance for value in values)


def timing_error_us(
    slots: Sequence[Slot], gaps: Sequence[float], base_bpm: float, start: int, end: int
) -> float:
    """Worst tile timing error of a span, in microseconds.

    `t = rotation * 1000 / (3 * bpm)` and `bpm = base * multiplier`, so a tile is
    exact only when the rotation it was given and the tempo it was given agree
    with the gap before it. This is the check that keeps a section plan from
    becoming a run of per-tile `SetSpeed`s that happen to average out.
    """
    worst = 0.0
    for index in range(start, end):
        slot = slots[index]
        seconds = slot.rotation * 1000.0 / (3.0 * base_bpm * slot.multiplier)
        worst = max(worst, abs(seconds - gaps[index]) * 1e3)
    return worst


def _mixed_plan(gaps: Sequence[float], current: Sequence[float], base_bpm: float,
                start: int, section: int) -> Plan | None:
    """Offer one partial fit only if it creates substantially more square moves."""
    def opportunities(rotations: Sequence[float]) -> tuple[int, int]:
        straight = sum(abs(r - 180.0) <= STRAIGHT_TOLERANCE for r in rotations)
        square = sum(axis_error(r) <= STRAIGHT_TOLERANCE and r >= 90.0 - STRAIGHT_TOLERANCE
                     for r in rotations)
        return straight, square

    old_straight, old_square = opportunities(current)
    options = []
    for bpm in _candidate_bpms(gaps, base_bpm):
        if not MIN_BPM <= bpm <= MAX_BPM:
            continue
        rotations = tuple(gap * 3.0 * bpm / 1000.0 for gap in gaps)
        if min(rotations) < 1e-6 or max(rotations) > MAX_PLAY_ROTATION + 1e-9:
            continue
        straight, square = opportunities(rotations)
        if straight < old_straight or square < old_square:
            continue
        gain = (straight - old_straight) + (square - old_square)
        if gain >= max(4, len(gaps) * 0.15):
            options.append((gain, straight, square, bpm, rotations))
    if not options:
        return None
    _, straight, square, bpm, rotations = max(options)
    end = start + len(gaps)
    return Plan(
        kind="mixed", start=start, end=end, label=f"{start + 1}-{end}:mixed",
        multiplier=bpm / base_bpm, rotations=rotations,
        evidence={"section": section, "tiles": len(gaps), "bpm": round(bpm, 3),
                  "straight_gain": straight - old_straight, "square_gain": square - old_square,
                  "why": "whole-section tempo offers more straight or square moves"},
    )


def propose(
    gaps: Sequence[float],
    slots: Sequence[Slot],
    pieces: Sequence[Sequence[int]],
    base_bpm: float,
    *,
    min_tiles: int = MIN_TILES,
    orthogonal: bool = False,
    mixed: bool = False,
) -> list[Plan]:
    """Plans the rhythm supports, in section order. No tile numbers are assumed."""
    plans: list[Plan] = []
    for index, (start, end) in enumerate(pieces):
        tiles = end - start
        if tiles < min_tiles:
            continue
        span_gaps = list(gaps[start:end])
        span_rotations = [slots[i].rotation for i in range(start, end)]
        has_pause = any(slots[i].assist == "pause" for i in range(start, end))
        uniform_gap = _uniform(span_gaps)
        uniform_rotation = _uniform(span_rotations)

        if uniform_gap and not has_pause:
            gap = span_gaps[0]
            bpm = 60000.0 / gap
            multiplier = bpm / base_bpm
            rotations = [value * 3.0 * bpm / 1000.0 for value in span_gaps]
            deviation = max(abs(value - 180.0) for value in rotations)
            already = abs(span_rotations[0] - 180.0) <= 1e-6
            if (
                not already
                and deviation <= STRAIGHT_TOLERANCE
                and MIN_BPM <= bpm <= MAX_BPM
            ):
                plans.append(
                    Plan(
                        kind="straight",
                        start=start,
                        end=end,
                        label=f"{start + 1}-{end}:straight",
                        multiplier=multiplier,
                        evidence={
                            "section": index,
                            "tiles": tiles,
                            "gap_ms": round(gap, 3),
                            "bpm": round(bpm, 1),
                            "multiplier": round(multiplier, 4),
                            "rotation_now": round(span_rotations[0], 3),
                            "set_speeds": 2,
                            "why": "one gap, so one tempo makes every tile a half turn",
                        },
                    )
                )

        if orthogonal and not uniform_gap and not has_pause:
            # Any exact one-tempo fit must spend the shortest gap on one of
            # these rotations. Enumerating those three speeds is sufficient.
            fastest = min(span_gaps)
            for angle in SQUARE_ROTATIONS:
                bpm = angle * 1000.0 / (3.0 * fastest)
                if not MIN_BPM <= bpm <= MAX_BPM:
                    continue
                rotations = tuple(gap * 3.0 * bpm / 1000.0 for gap in span_gaps)
                if any(
                    r > MAX_PLAY_ROTATION or min(abs(r - a) for a in SQUARE_ROTATIONS) > STRAIGHT_TOLERANCE
                    for r in rotations
                ):
                    continue
                if not all(abs(a - b) <= STRAIGHT_TOLERANCE for a, b in zip(rotations, span_rotations)):
                    plans.append(Plan(
                        kind="orthogonal", start=start, end=end,
                        label=f"{start + 1}-{end}:orthogonal", multiplier=bpm / base_bpm,
                        rotations=rotations,
                        evidence={"section": index, "tiles": tiles, "bpm": round(bpm, 3),
                                  "why": "one tempo maps the mixed gaps to straight and square corners"},
                    ))
                break  # a mixed rhythm admits at most one fit to {90, 180, 270}
            else:
                if mixed:
                    plan = _mixed_plan(span_gaps, span_rotations, base_bpm, start, index)
                    if plan is not None:
                        plans.append(plan)

        if not orthogonal and uniform_rotation and abs(span_rotations[0] - 90.0) <= 1e-6:
            plans.append(
                Plan(
                    kind="repeat4",
                    start=start,
                    end=end,
                    label=f"{start + 1}-{end}:repeat4",
                    multiplier=1.0,
                    sides=(1, 1, -1, -1),
                    evidence={
                        "section": index,
                        "tiles": tiles,
                        "rotation_now": 90.0,
                        "twirls_per_4": 2,
                        "why": "every tile is a quarter turn; ++-- advances where ---- coils",
                    },
                )
            )
    return plans


def audit_sections(
    gaps: Sequence[float],
    slots: Sequence[Slot],
    pieces: Sequence[Sequence[int]],
    base_bpm: float,
    *,
    min_tiles: int = MIN_TILES,
    plans: Sequence[Plan] | None = None,
) -> list[dict]:
    """Every section, with the reason it did or did not get a plan.

    "No proposal" is a result, and it has to be explainable: on the 646-tile
    chart the only uniform sections are runs of 11 ms notes, where a half turn
    would need 5440 BPM - outside the planner's range, and already near straight.
    """
    rows: list[dict] = []
    proposed = {} if plans is None else {plan.start: plan.kind for plan in reversed(plans)}
    for index, (start, end) in enumerate(pieces):
        tiles = end - start
        span_gaps = list(gaps[start:end])
        span_rotations = [slots[i].rotation for i in range(start, end)]
        row = {
            "section": index,
            "tiles": [start + 1, end],
            "count": tiles,
            "gap_ms": round(span_gaps[0], 3),
            "rotation_now": round(span_rotations[0], 2),
            "unique_gaps": len({round(value, 4) for value in span_gaps}),
            "unique_rotations": len({round(value, 4) for value in span_rotations}),
        }
        has_pause = any(slots[i].assist == "pause" for i in range(start, end))
        if tiles < min_tiles:
            row["verdict"] = f"short ({tiles} < {min_tiles})"
        elif has_pause:
            row["verdict"] = "holds a Pause; a plan would drop it"
        elif proposed.get(start) == "orthogonal":
            row["verdict"] = "mixed gaps fit one orthogonal tempo"
        elif proposed.get(start) == "mixed":
            row["verdict"] = "whole-section tempo offers more square moves"
        elif row["unique_gaps"] == 1:
            bpm = 60000.0 / span_gaps[0]
            if abs(span_rotations[0] - 180.0) <= 1e-6:
                row["verdict"] = "already a half turn"
            elif bpm > MAX_BPM or bpm < MIN_BPM:
                row["verdict"] = f"half turn needs {bpm:.0f} BPM, outside range"
            else:
                row["verdict"] = "straight"
            row["straight_bpm"] = round(bpm, 1)
        elif row["unique_rotations"] == 1 and abs(span_rotations[0] - 90.0) <= 1e-6:
            row["verdict"] = "repeat4"
        else:
            row["verdict"] = "mixed gaps; no new straight or orthogonal plan"
        rows.append(row)
    return rows


def apply_plans(
    plans: Sequence[Plan],
    slots: Sequence[Slot],
    alternate_at: frozenset[int],
    *,
    count: int | None = None,
) -> tuple[list[Slot], dict[int, int], frozenset[int]]:
    """Slots, required sides and the motif phases a plan overrides.

    The side rules are absolute (+1 / -1), which is what the skeleton's beam can
    filter on. Removing the span from `alternate_at` matters: that set asks for a
    sign flip on every tile, and a plan that wants two turns one way cannot also
    honour it.
    """
    out = list(slots)
    sides: dict[int, int] = {}
    covered: set[int] = set()
    for plan in plans:
        if plan.start < 0 or plan.end > (count or len(out)):
            raise ValueError(f"plan {plan.label} is outside the chart")
        if covered & set(range(plan.start, plan.end)):
            raise ValueError(f"plan {plan.label} overlaps another plan")
        covered |= set(range(plan.start, plan.end))
        out = plan.apply(out)
        sides.update(plan.side_rules())
    if count is not None and len(out) != count:
        raise ValueError("plan application changed the tile count")
    return out, sides, frozenset(index for index in alternate_at if index not in covered)
