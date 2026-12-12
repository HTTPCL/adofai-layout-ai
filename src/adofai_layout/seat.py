"""Decide where each phrase goes before any tile is drawn.

The beam in `skeleton` chooses a side per tile and prices only what it can see
from the current point. That is enough to avoid a crossing but not enough to
compose a chart: nothing in it says "this phrase belongs in the north-east, on
the outer ring, and hands the next one an eastward heading". On the 1875-tile
chart the result was a path whose phrase centroids moved 2.3 units per phrase
(human: 15.5) inside a fixed radius band - it circled because it had nowhere to
go, not because it chose to.

This module adds the missing layer, and only that layer:

1. Ask the phrase what it *can* do: draw it with a few side patterns and read off
   the landings that are actually reachable. An 80-tile phrase that turns a full
   circle can only come back near where it started; offering it a spot twelve
   units away is a wish, not a plan.
2. Turn a few of those landings into **plans** - a blueprint of per-tile turns
   plus the displacement they add up to, a main direction, a handover heading,
   and whether closing on itself is allowed.
3. Try each plan by running the *same* beam over the phrase, then keep the best
   one the beam could actually follow. Failures come back with a reason:
   "left the plan on 31 tiles", "cut back across the chart twice", "needed 14
   Twirls".

The beam is untouched except for one cost term: deviating from the blueprint.
So the three arms (`beam` = no plan, `rule` = plans from `propose_rule`,
`model` = the same proposals ordered by a learned ranker) differ in one thing
only - who decides where to go.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import segment
from .grid import Slot
from .skeleton import (
    Occupancy,
    SkeletonOptions,
    _State,
    _close_phrase,
    _commit,
    _grow_phrase,
    _rotate_vector,
    _wrapped_gap,
)

__all__ = [
    "Canvas",
    "Plan",
    "Trial",
    "layout_with_plans",
    "propose_rule",
    "radius_schedule",
    "reachable_landings",
]


@dataclass(frozen=True)
class Plan:
    """A blueprint for one phrase: per-tile turns, and where they add up to.

    `turns[i]` is the signed heading change the plan makes on tile `i` of the
    phrase, so the blueprint is relative and every beam state can follow its own
    copy. The absolute fields exist for the report - they are what the first beam
    state would see - never for scoring.
    """

    turns: tuple[float, ...]
    offset: tuple[float, float]
    heading: float
    exit: float
    anchor: tuple[float, float]
    closed: bool = False
    pattern: str = ""
    #: Tiles where the drawing deliberately drops the free side. Stored as
    #: positions, not as turns, so each beam branch can interpret them against
    #: its own parity - a blueprint that names absolute turns is only free to
    #: follow from the one branch it was measured on.
    flips: tuple[int, ...] = ()
    #: Twirls this blueprint costs from the parity the chart is in right now.
    twirls: int = 0

    @property
    def net_turn(self) -> float:
        return sum(self.turns)

    def describe(self) -> str:
        return (
            f"anchor=({self.anchor[0]:.0f},{self.anchor[1]:.0f}) "
            f"heading={self.heading % 360.0:.0f} exit={self.exit % 360.0:.0f} "
            f"turns={self.net_turn:+.0f} closed={int(self.closed)} pattern={self.pattern}"
        )


@dataclass
class Trial:
    plan: Plan
    cost: float
    deviation: int
    landing: float
    exit_error: float
    tiles: int
    far: int
    tiny: int
    twirls: int
    states: list[_State] = field(default_factory=list)
    feasible: bool = False
    reasons: list[str] = field(default_factory=list)


class Canvas:
    """Used cells, so a proposal can tell fresh ground from ground already painted."""

    def __init__(self, cell: float = 3.0) -> None:
        self.cell = cell
        self.used: set[tuple[int, int]] = set()

    @classmethod
    def from_occupancy(cls, occupancy: Occupancy) -> "Canvas":
        canvas = cls(cell=occupancy.cell)
        cells = set()
        for entries in occupancy.buckets.values():
            for _index, box in entries:
                cells.add(
                    (
                        int(math.floor((box[0] + box[2]) * 0.5 / canvas.cell)),
                        int(math.floor((box[1] + box[3]) * 0.5 / canvas.cell)),
                    )
                )
        canvas.used = cells
        return canvas

    def density(self, point: tuple[float, float], radius: float = 3.0) -> int:
        cx = int(math.floor(point[0] / self.cell))
        cy = int(math.floor(point[1] / self.cell))
        span = max(1, int(math.ceil(radius / self.cell)))
        reach = (radius / self.cell) ** 2
        total = 0
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                if dx * dx + dy * dy > reach:
                    continue
                if (cx + dx, cy + dy) in self.used:
                    total += 1
        return total


def radius_schedule(start: int, count: int, total: int) -> float:
    """Outward as the chart goes on, ending around the human charts' 4.2 sqrt(N).

    A fixed target radius is a cage: once the band is full the only free move is
    a loop, which is why the old beam closed on itself 33 times. The human chart
    walks outward instead - radius 0 to 191 over 1920 tiles - so the schedule
    rises with progress and every phrase gets fresh ground ahead of it.
    """
    end = 4.2 * math.sqrt(max(total, 1))
    share = min(1.0, max(0.0, start / max(count, 1)))
    return 8.0 + (end - 8.0) * share


#: Side patterns used to ask "where *can* this phrase end?". They are not the
#: layout - they are the envelope the layout has to live inside.
_REACH_PATTERNS: tuple[str, ...] = (
    "+",
    "-",
    "+-",
    "-+",
    "++--",
    "--++",
    "+++---",
    "++++----",
)


def _pattern_twirls(
    pattern: str, parity: int, slots: Sequence[Slot], start: int, end: int
) -> int:
    """Twirls this drawing would need from the parity the chart is already in.

    A pattern that ignores parity can cost a Twirl per tile: on rotation 270 a
    left-hand side only exists by spinning the other way round. The first
    version of this module proposed plans with no idea of that, and the beam then
    had to spend 349 Twirls on 646 tiles to stay anywhere near them.
    """
    count = 0
    for offset, index in enumerate(range(start, end)):
        rotation = slots[index].rotation
        if abs(180.0 - rotation) <= 1e-9:
            continue
        sign = 1 if pattern[offset % len(pattern)] == "+" else -1
        want = 1 if (sign > 0) == (rotation <= 180.0 + 1e-9) else -1
        if want != parity:
            count += 1
            parity = want
    return count


def reachable_landings(
    state: _State,
    magnitudes: Sequence[float],
    start: int,
    end: int,
    slots: Sequence[Slot] | None = None,
) -> list[dict[str, object]]:
    """Blueprints this phrase can draw, each priced in the currency of Twirls.

    A fixed side pattern is the wrong vocabulary: whether the left-hand side is
    free depends on the parity the phrase inherits, and a pattern that ignores
    it needs a Twirl on every tile where the rhythm spins the long way. Building
    the blueprint *from* the parity instead makes the free drawing the default,
    and each extra blueprint is just one deliberate parity flip - so a proposal
    costs 0, 1 or 2 Twirls instead of thirty, and the beam is not asked to pay
    for the planner's ignorance.
    """
    length = end - start
    slots = slots or ()
    # One flip changes which way the phrase bends for the rest of its length, so
    # the flip position *is* the shape control: early flip = a hook, late flip =
    # a long arc then a turn. Two flips give an S. Everything costs at most two
    # Twirls, which is the point - the planner argues about geometry, not about
    # paying for its own blind spots.
    # The free side always turns the same way, so following it for a whole
    # phrase is a spiral: 96 tiles came out at +1800 degrees, which is five
    # turns, and the drawing closes on itself because it has to. Direction has
    # to be *spent*, so the flip grid is dense enough to cancel the accumulation
    # (about one flip per 40 to 60 degrees of drift) and pairs of flips are
    # offered as well.
    spots = sorted({max(1, length * k // 10) for k in range(1, 10)})
    flip_sets: list[tuple[int, ...]] = [()]
    flip_sets += [(spot,) for spot in spots]
    flip_sets += [(a, b) for index, a in enumerate(spots) for b in spots[index + 1 :]]
    flip_sets += [(spots[0], spots[len(spots) // 2], spots[-1])]
    out: list[dict[str, object]] = []
    seen: list[tuple[float, float]] = []
    for flips in flip_sets:
        x, y, heading, parity = state.x, state.y, state.heading, state.parity
        turns: list[float] = []
        trace: list[tuple[float, float]] = []
        twirls = 0
        for offset in range(length):
            index = start + offset
            rotation = slots[index].rotation if slots else abs(180.0 - magnitudes[index])
            x += math.cos(math.radians(heading))
            y += math.sin(math.radians(heading))
            trace.append((x, y))
            if offset in flips:
                parity = -parity
                twirls += 1
            sign = 1 if (rotation <= 180.0 + 1e-9) == (parity > 0) else -1
            if abs(180.0 - rotation) <= 1e-9:
                sign = 1
            turn = sign * magnitudes[index]
            heading += turn
            turns.append(turn)
        anchor = (x, y)
        if any(math.dist(anchor, other) < 3.0 for other in seen):
            continue
        seen.append(anchor)
        out.append(
            {
                "anchor": anchor,
                "exit": heading,
                "offset": (x - state.x, y - state.y),
                "turns": tuple(turns),
                "pattern": ("flip" + str(list(flips))) if flips else "free",
                "twirls": twirls,
                "flips": flips,
                "trace": trace,
            }
        )
    return out


def propose_rule(
    state: _State,
    canvas: Canvas,
    start: int,
    end: int,
    count: int,
    magnitudes: Sequence[float],
    *,
    slots: Sequence[Slot] | None = None,
    keep: int = 6,
    options_turn_cap: float = 480.0,
) -> list[Plan]:
    """A few drawings this phrase can actually make, preferred for fresh ground.

    The first version walked eight compass directions and placed anchors at fixed
    distances; on an 80-tile phrase that closes a circle those anchors were
    unreachable, and 34 of 40 trials missed by 12 to 60 units - the beam was
    being blamed for not reaching a place no drawing could reach. The envelope
    comes first; the argument about which landing is worth having comes after.
    """
    landings = reachable_landings(state, magnitudes, start, end, slots)
    target_radius = radius_schedule(start, count, count)
    scored: list[tuple[float, Plan]] = []
    seen: list[tuple[float, float]] = []
    for item in landings:
        anchor = item["anchor"]  # type: ignore[assignment]
        if any(math.dist(anchor, other) < 4.0 for other in seen):
            continue
        seen.append(anchor)
        turns = item["turns"]  # type: ignore[assignment]
        chord = math.atan2(anchor[1] - state.y, anchor[0] - state.x)
        distance = math.dist(anchor, (state.x, state.y))
        exit_heading = float(item["exit"])  # type: ignore[arg-type]
        # A blueprint that hands over a heading pointing back at the chart just
        # written is worth less than one that opens new ground.
        back = abs(_wrapped_gap(exit_heading, math.degrees(chord))) / 90.0
        fresh = -canvas.density(anchor, 3.0)
        progress = -abs(math.hypot(*anchor) - target_radius) / max(target_radius, 1.0)
        # Looking only at the landing spot let a blueprint run straight through
        # the middle of the chart and still score well; the trial then rejected
        # it for crossings after paying for the beam run. Price the drawing, not
        # just its destination: how much already-painted ground it walks over.
        trace = item["trace"]  # type: ignore[assignment]
        stride = max(1, len(trace) // 24)
        sample = trace[::stride]
        overlap = sum(canvas.density(point, 1.5) for point in sample) / max(1, len(sample))
        net_turn = abs(sum(turns))
        # A phrase that turns most of a circle is a loop, not a gesture. The
        # human chart's phrases sit near 180 degrees of net turn; 900 and above
        # is a spiral and it cannot be read.
        if net_turn > options_turn_cap:
            continue
        closed = distance < 6.0 and net_turn >= 270.0
        score = (
            1.4 * fresh
            + 1.0 * progress
            - 0.5 * back
            - 0.6 * abs(net_turn - 180.0) / 180.0
            - 0.12 * float(item.get("twirls", 0))
            - 0.9 * overlap
            + (0.3 if closed else 0.0)
        )
        scored.append(
            (
                score,
                Plan(
                    turns=turns,  # type: ignore[arg-type]
                    offset=item["offset"],  # type: ignore[arg-type]
                    heading=math.degrees(chord) if distance > 1e-6 else state.heading,
                    exit=exit_heading,
                    anchor=anchor,
                    closed=closed,
                    pattern=str(item["pattern"]),
                    twirls=int(item.get("twirls", 0)),
                    flips=item["flips"],  # type: ignore[arg-type]
                ),
            )
        )
    scored.sort(key=lambda pair: -pair[0])
    return [plan for _score, plan in scored[:keep]]


def _plan_states(
    beams: Sequence[_State],
    plan: Plan,
    start: int,
    end: int,
    count: int,
    magnitudes: Sequence[float],
    slots: Sequence[Slot],
    options: SkeletonOptions,
    target: float,
) -> Trial:
    grew = _grow_phrase(beams, start, end, count, magnitudes, slots, options, plan)
    if not grew:
        return Trial(plan, math.inf, 0, math.inf, 180.0, 0, 0, 0, [], False, ["beam empty"])
    closed = _close_phrase(grew, options, target, plan)
    best = closed[0]
    ox, oy = _rotate_vector(plan.offset, best.origin_heading - beams[0].heading)
    want = (best.origin[0] + ox, best.origin[1] + oy)
    return Trial(
        plan=plan,
        cost=best.cost - beams[0].cost,
        deviation=best.dev - beams[0].dev,
        landing=math.dist((best.x, best.y), want),
        exit_error=abs(_wrapped_gap(best.heading, plan.exit)),
        tiles=end - start,
        far=best.far - beams[0].far,
        tiny=best.tiny - beams[0].tiny,
        twirls=best.twirls - beams[0].twirls,
        states=closed,
    )


def layout_with_plans(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    *,
    ranker: Callable[[list[Plan], dict[str, object]], list[Plan]] | None = None,
    options: SkeletonOptions | None = None,
    bounds: Sequence[tuple[int, int]] | None = None,
    candidates: int = 6,
    trials: int = 3,
    far_limit: int = 2,
    twirl_limit: int = 12,
    landing_share: float = 0.12,
    exit_tolerance: float = 180.0,
) -> tuple[list[int], dict[str, object]]:
    """Plan each phrase, try the plans with the same beam, keep what fits.

    `ranker` decides the *order* proposals are tried in; it never invents a plan,
    so a bad ranker can only waste beam runs, not corrupt the chart. A plan the
    beam cannot follow is dropped with its reason, not silently accepted.
    """
    options = options or SkeletonOptions()
    count = len(slots)
    magnitudes = [abs(180.0 - slot.rotation) for slot in slots]
    if bounds is None:
        bounds = segment.phrase_bounds(gaps)
    target_radius = options.target_spread * math.sqrt(max(count, 1))

    beams: list[_State] = [
        _State(0.0, 0.0, 0.0, 0.0, [], 1, 0, 0, 0, 0, Occupancy(), Occupancy())
    ]
    log: list[dict[str, object]] = []

    for phrase_index, (start, end) in enumerate(bounds):
        state = beams[0]
        canvas = Canvas.from_occupancy(state.occupancy)
        proposals = propose_rule(state, canvas, start, end, count, magnitudes, slots=slots)
        context = {
            "start": float(start),
            "tiles": float(end - start),
            "count": float(count),
            "entry": state.heading % 360.0,
            "radius": math.hypot(state.x, state.y),
            "position": (state.x, state.y),
            "canvas": canvas,
            "straight": sum(
                1 for index in range(start, end) if abs(180.0 - slots[index].rotation) <= 1e-9
            )
            / max(1, end - start),
        }
        if ranker is not None:
            proposals = ranker(proposals, context)

        tried: list[Trial] = []
        chosen: Trial | None = None
        for plan in proposals[:candidates]:
            trial = _plan_states(
                beams, plan, start, end, count, magnitudes, slots, options, target_radius
            )
            trial.reasons = []
            tolerance = max(4.0, landing_share * trial.tiles)
            if trial.landing > tolerance:
                trial.reasons.append(
                    f"landed {trial.landing:.0f} away from the planned spot ({tolerance:.0f} allowed)"
                )
            if trial.exit_error > exit_tolerance:
                trial.reasons.append(f"handed over {trial.exit_error:.0f} deg off the plan")
            if trial.far > far_limit:
                trial.reasons.append(f"cut back across the chart {trial.far} times")
            budget = max(twirl_limit, int(0.25 * trial.tiles))
            if trial.twirls > budget:
                trial.reasons.append(f"needed {trial.twirls} Twirls (budget {budget})")
            trial.feasible = not trial.reasons
            tried.append(trial)
            if trial.feasible and (chosen is None or trial.cost < chosen.cost):
                # Measured, not assumed: among the plans the beam can follow,
                # the cheaper drawing wins. Taking the first feasible one made
                # the rule and the ranker produce byte-identical charts on the
                # 646-tile chart, which is not an experiment at all.
                chosen = trial
            if len(tried) >= trials and chosen is not None:
                break
        if chosen is None:
            # Nothing fitted. Forcing the least-bad plan is how a planner makes a
            # chart worse than no planner: an 80-tile blueprint that crosses the
            # chart cannot be repaired by the beam tile by tile. Hand the phrase
            # back to the beam and say so in the log.
            plan_none: list[_State] = _commit(
                _close_phrase(
                    _grow_phrase(beams, start, end, count, magnitudes, slots, options, None),
                    options,
                    target_radius,
                    None,
                )
            )
            log.append(
                {
                    "phrase": phrase_index,
                    "start": start,
                    "tiles": end - start,
                    "entry": round(state.heading % 360.0, 1),
                    "proposed": [
                        {
                            "plan": item.plan.describe(),
                            "deviation": item.deviation,
                            "far": item.far,
                            "tiny": item.tiny,
                            "twirls": item.twirls,
                            "plan_twirls": item.plan.twirls,
                            "feasible": item.feasible,
                            "reasons": item.reasons,
                        }
                        for item in tried
                    ],
                    "chosen": -1,
                }
            )
            beams = plan_none
            continue
        beams = _commit(chosen.states)
        log.append(
            {
                "phrase": phrase_index,
                "start": start,
                "tiles": end - start,
                "entry": round(state.heading % 360.0, 1),
                "proposed": [
                    {
                        "plan": item.plan.describe(),
                        "deviation": item.deviation,
                        "far": item.far,
                        "tiny": item.tiny,
                        "twirls": item.twirls,
                        "plan_twirls": item.plan.twirls,
                        "feasible": item.feasible,
                        "reasons": item.reasons,
                    }
                    for item in tried
                ],
                "chosen": tried.index(chosen),
            }
        )

    if not beams:
        return [1] * count, {"mode": "plan", "phrases": len(bounds), "twirls": 0, "log": log}
    best = min(beams, key=lambda item: item.cost)
    return best.signs, {
        "mode": "plan",
        "phrases": len(bounds),
        "cost": round(best.cost, 2),
        "twirls": best.twirls,
        "far": best.far,
        "short": best.short,
        "tiny": best.tiny,
        "near": best.near,
        "log": log,
    }
