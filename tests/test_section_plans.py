"""Section plans have to come from the rhythm, not from a typed tile number."""

from __future__ import annotations

import math

from adofai_layout import section_plans
from adofai_layout.grid import Slot

BPM = 170.0
GAPS = [705.882] * 8 + [44.118] * 32 + [705.882] * 8
PIECES = [(0, 8), (8, 40), (40, 48)]
#: The tempo planner's own answer for this block: ordinary notes at 85 BPM,
#: the fast run at 680, i.e. a quarter turn per tile.
SLOTS = (
    [Slot(180.0, 0.0, 0.5, "exact")] * 8
    + [Slot(90.0, 0.0, 4.0, "exact")] * 32
    + [Slot(180.0, 0.0, 0.5, "exact")] * 8
)


def test_uniform_fast_run_becomes_one_straight_plan() -> None:
    plans = section_plans.propose(GAPS, SLOTS, PIECES, BPM)
    straight = [plan for plan in plans if plan.kind == "straight"]
    assert len(straight) == 1
    plan = straight[0]
    assert (plan.start, plan.end) == (8, 40)
    # 180 degrees at 44.118 ms is 1360 BPM, i.e. a multiplier of 8 at 170.
    assert abs(plan.evidence["bpm"] - 1360.0) < 0.1
    assert abs(plan.multiplier - 8.0) < 1e-3

    applied = plan.apply(SLOTS)
    # One section tempo: every tile shares the multiplier, so the export writes
    # one SetSpeed at the seam instead of 32 nudges.
    multipliers = {round(applied[index].multiplier, 9) for index in range(8, 40)}
    assert multipliers == {round(plan.multiplier, 9)}
    assert all(abs(applied[index].rotation - 180.0) < 1e-9 for index in range(8, 40))
    error = section_plans.timing_error_us(applied, GAPS, BPM, 8, 40)
    assert error < 1e-6, error


def test_a_nearly_uniform_run_is_not_a_straight_plan() -> None:
    # One tile 0.5 ms off would need its own tempo. Accepting it turns a section
    # plan into 32 per-tile speed changes, which is the thing this refuses.
    gaps = list(GAPS)
    gaps[8 + 5] += 0.5
    plans = section_plans.propose(gaps, SLOTS, PIECES, BPM)
    assert not [plan for plan in plans if plan.kind == "straight"]


def test_repeat4_sides_and_motif_override() -> None:
    plans = section_plans.propose(GAPS, SLOTS, PIECES, BPM)
    repeat = [plan for plan in plans if plan.kind == "repeat4"]
    assert repeat, "a uniform quarter-turn section should offer a repeated figure"
    plan = repeat[0]
    assert plan.sides == (1, 1, -1, -1)

    # Every tile in the section inherits the pattern; the motif's per-tile sign
    # flip is switched off inside it, or the two would contradict each other.
    alternate = frozenset(range(plan.start, plan.end))
    applied, sides, remaining = section_plans.apply_plans(
        [plan], SLOTS, alternate, count=len(SLOTS)
    )
    assert set(sides) == set(range(plan.start, plan.end))
    assert sides[plan.start] == 1 and sides[plan.start + 2] == -1
    assert remaining == frozenset()
    # The tempo is untouched: a repeated figure is an arrangement, not a speed.
    assert [slot.multiplier for slot in applied] == [slot.multiplier for slot in SLOTS]


def test_plans_never_overlap() -> None:
    plans = section_plans.propose(GAPS, SLOTS, PIECES, BPM)
    straight = [plan for plan in plans if plan.kind == "straight"][0]
    try:
        section_plans.apply_plans([straight, straight], SLOTS, frozenset(), count=len(SLOTS))
    except ValueError as error:
        assert "overlaps" in str(error)
    else:  # pragma: no cover - the guard is the point
        raise AssertionError("overlapping plans were accepted")


def test_timing_error_catches_a_wrong_multiplier() -> None:
    plan = [item for item in section_plans.propose(GAPS, SLOTS, PIECES, BPM) if item.kind == "straight"][0]
    applied = plan.apply(SLOTS)
    # One tile left at the section's old tempo: 24 ms of drift, not a rounding
    # difference, and the check has to see it.
    applied[plan.start + 3] = Slot(180.0, 0.0, 4.0, "exact")
    error = section_plans.timing_error_us(applied, GAPS, BPM, plan.start, plan.end)
    assert error > 1.0
    assert not math.isnan(error)
