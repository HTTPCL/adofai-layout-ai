"""Routes, not blueprints: ask the beam what it can actually draw, then choose.

The previous seating layer proposed a plan first and asked the beam to fit it.
That is the wrong order. Half the proposals could not be followed at all (86 of
96 trials failed), most because reaching the place would have cost thirty
Twirls - a plan the beam could not pay for. The beam already produces several
distinct drawings per phrase; the useful question is *which of the drawings it
can make do we want*, not *can it hit a spot we picked*.

So this module:

1. Runs the same per-tile beam over one phrase, at exactly the width the plain
   beam gets. No extra search is bought here; only the choice is different.
2. Keeps the routes that are genuinely different, and it keeps them by *what
   they trade off*, not by which way they happen to point: cheapest drawing,
   furthest advance, freshest ground, fewest crossings, largest radius, a route
   that holds the current radius, and one representative per handover direction.
   Annihilating the dominated ones is a Pareto rule with one gate - two routes
   can only dominate each other if they hand over within 30 degrees of one
   another, because a different handover is a different decision, not a worse
   copy of the same one.
3. For each kept route, runs the *next* phrase with the same beam to learn what
   that route actually leaves for it: how clean the next drawing can be, how far
   it can advance, how much fresh ground it still has, how many ways out remain.
   The program measures this; the model is not asked to imagine it.
4. Lets a policy (rule or model) pick one, with a backup; the pick is validated
   against the measurement, and a rejected pick falls back to the backup and
   then to the plain beam.

Every route here is drawable by construction, because it *is* a beam outcome.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import segment
from .geometry import axis_error
from .grid import Slot
from .shape import OPENING_EDGES
from .skeleton import (
    Occupancy,
    SkeletonOptions,
    StrokeTarget,
    _State,
    _close_phrase,
    _commit,
    _grow_phrase,
    stroke_error,
    stroke_targets,
)

__all__ = [
    "Chain",
    "Route",
    "chain_key",
    "choose_rule",
    "choose_rule_preview",
    "layout_with_chain_beam",
    "layout_with_routes",
    "path_hash",
    "preview_phrase",
    "radius_target",
    "route_identity",
    "routes_for_phrase",
]


#: Rule weights, in one place so a sweep can move them without editing the rule.
#: The radius term is the one that decides whether the chart walks outward at all:
#: on the 1875-tile chart a deficit weight of 1.1 in front of a 1.6 progress term
#: left the drawing at radius 101 (the old rule reached 150), and the phrases then
#: stacked on top of each other - 6 wide crossings instead of none.
#: The old symmetric pull's strength (`0.04` was its value in units of cost per
#: unit of radius). It is what makes a long chart walk outward; the normalized
#: form weakens it fivefold and the drawing then stays inside its own schedule.
LEGACY_RADIUS_WEIGHT = 0.04
RADIUS_DEFICIT_WEIGHT = 1.0
RADIUS_EXCESS_WEIGHT = 1.6
#: Moving inward. The schedule is a floor, not a target to hit exactly: a phrase
#: that shrinks the chart puts the next ones on top of ground already drawn, and
#: that - not a missed milestone - is what produced 34 wide crossings when the
#: symmetric term was applied to a frontier with real radius spread.
RADIUS_SHRINK_WEIGHT = 2.0
#: "legacy" = the old symmetric pull to the schedule, kept because it is what
#: makes the long chart walk outward; "normalized" = deficit/excess/shrink.
#: Which one a chart wants is measured, not assumed.
PREVIEW_RADIUS_MODE = "normalized"
PROGRESS_WEIGHT = 1.6
FRESH_WEIGHT = 1.2
#: Of every preview field, only one varies enough across candidates to choose
#: between them: on the 1875-tile chart `next_progress` spans 20 tiles between
#: the best and worst route, while `next_fresh` spans 0.04, `next_best_total`
#: 0.17 and `next_best_twirls` 0.8. Terms with no spread do not rank; they only
#: break ties in an arbitrary direction, and switching them on moved that chart
#: from 0 wide crossings to 12. They stay available, off by default.
NEXT_PROGRESS_WEIGHT = 0.8
NEXT_FRESH_WEIGHT = 0.0
NEXT_TINY_WEIGHT = 0.0
NEXT_TOTAL_WEIGHT = 0.0
NEXT_TWIRL_WEIGHT = 0.0
#: Restrict to routes that spend no wide crossing *and* leave the next phrase
#: able to do the same, when at least one such route exists.
PREVIEW_CLEAN_FILTER = True


@dataclass
class Route:
    """One drawing the beam can make for a phrase, with its measurement."""

    signs: tuple[int, ...]
    points: tuple[tuple[float, float], ...]
    end: tuple[float, float]
    start: tuple[float, float]
    exit: float
    net_turn: float
    far: int
    short: int
    tiny: int
    twirls: int
    progress: float  # displacement along the entry heading, in tiles
    fresh: float  # share of the route that enters unused cells
    returns: bool  # comes back to its own start after a long turn
    radius_end: float
    radius_start: float
    cost: float  # beam cost this phrase paid, relative to the cheapest branch
    landing_error: float  # distance from the radius the phrase was aiming at
    state: _State
    #: What the next phrase can still do from here, measured by running it.
    preview: dict[str, float] = field(default_factory=dict)

    @property
    def crossings(self) -> int:
        return self.far + self.short + self.tiny

    def summary(self) -> dict[str, object]:
        return {
            "end": [round(self.end[0], 1), round(self.end[1], 1)],
            "radius": round(self.radius_end, 1),
            "radius_start": round(self.radius_start, 1),
            "exit": round(self.exit % 360.0, 0),
            "turn": round(self.net_turn, 0),
            "progress": round(self.progress, 1),
            "fresh": round(self.fresh, 2),
            "returns": self.returns,
            "far": self.far,
            "short": self.short,
            "tiny": self.tiny,
            "twirls": self.twirls,
            "cost": round(self.cost, 2),
            "error": round(self.landing_error, 1),
            "preview": {key: round(value, 2) for key, value in self.preview.items()},
        }


def path_hash(points: Sequence[tuple[float, float]]) -> str:
    """A stable fingerprint of the drawn polyline.

    Landing plus handover is not an identity: two routes can end within a unit of
    each other, hand over at the same heading, and still have gone round opposite
    sides of the chart. A replay that accepts the old signature therefore does not
    prove the model saw the same trajectory - it only proves it saw the same exit.
    """
    payload = ";".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return hashlib.sha1(payload.encode("ascii")).hexdigest()[:12]


def route_identity(route: Route, samples: int = 6) -> dict[str, object]:
    """Everything needed to prove two candidate lists describe the same drawings."""
    points = route.points
    step = max(1, len(points) // max(1, samples))
    sampled = points[::step]
    if points and sampled[-1] != points[-1]:
        sampled = (*sampled, points[-1])
    return {
        "end": [round(route.end[0], 1), round(route.end[1], 1)],
        "exit": round(route.exit % 360.0, 0),
        "progress": round(route.progress, 1),
        "fresh": round(route.fresh, 2),
        "far": route.far,
        "short": route.short,
        "tiny": route.tiny,
        "twirls": route.twirls,
        "path_hash": path_hash(points),
        "samples": [[round(x, 1), round(y, 1)] for x, y in sampled],
        "signs": path_hash([(float(sign), 0.0) for sign in route.signs]),
    }


def route_set_identity(routes: Sequence[Route]) -> list[dict[str, object]]:
    return [route_identity(route) for route in routes]


def radius_target(start: int, count: int) -> float:
    """Where a phrase at `start` of `count` tiles should sit, on the human scale."""
    end = 4.2 * math.sqrt(max(count, 1))
    share = min(1.0, max(0.0, start / max(count, 1)))
    return 8.0 + (end - 8.0) * share


def _canvas_cells(occupancy: Occupancy, cell: float = 3.0) -> set[tuple[int, int]]:
    cells = set()
    for entries in occupancy.buckets.values():
        for _index, box in entries:
            cells.add(
                (
                    int(math.floor((box[0] + box[2]) * 0.5 / cell)),
                    int(math.floor((box[1] + box[3]) * 0.5 / cell)),
                )
            )
    return cells


def occupancy_summary(occupancy: Occupancy) -> dict[str, object]:
    """Coarse picture of what is already drawn: where it sits and how much there is.

    The model cannot see the canvas, so it is given the one thing it needs from
    it - the rectangle the drawn chart occupies and how many segments fill it.
    Without that, "hand over east into open space" is an assertion the model has
    no way to check.
    """
    xs: list[float] = []
    ys: list[float] = []
    segments = 0
    seen: set[int] = set()
    for entries in occupancy.buckets.values():
        for index, box in entries:
            if index not in seen:
                seen.add(index)
                segments += 1
            xs.extend((box[0], box[2]))
            ys.extend((box[1], box[3]))
    if not xs:
        return {"bbox": [0.0, 0.0, 0.0, 0.0], "segments": 0}
    return {
        "bbox": [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)],
        "segments": segments,
    }


def _polyline(
    state: _State, magnitudes: Sequence[float], start: int, end: int
) -> list[tuple[float, float]]:
    x, y = state.origin
    heading = state.origin_heading
    points = [(x, y)]
    for index in range(start, end):
        x += math.cos(math.radians(heading))
        y += math.sin(math.radians(heading))
        points.append((x, y))
        heading += state.signs[index] * magnitudes[index]
    return points


def _clone(state: _State) -> _State:
    """A branch the beam may mutate without touching the one that produced it.

    `_grow_phrase` and `_close_phrase` both write into the states they are given
    - they reset `local`, add to `cost`. A preview that shares a state with the
    route it is previewing would silently reprice that route.
    """
    return _State(
        state.cost,
        state.x,
        state.y,
        state.heading,
        list(state.signs),
        state.parity,
        state.run,
        state.far,
        state.near,
        state.twirls,
        state.occupancy.copy(),
        Occupancy(),
        state.short,
        state.tiny,
        state.dev,
        state.origin,
        state.origin_heading,
        state.axis_cost,
        state.recent_points,
        state.horizontal_origin,
        state.horizontal_cost,
    )


def _committed_clone(state: _State) -> _State:
    """Clone with this phrase's own segments folded into the canvas."""
    out = _clone(state)
    merged = out.occupancy.copy()
    for key, value in out.local.buckets.items():
        merged.buckets.setdefault(key, []).extend(value)
    out.occupancy = merged
    out.local = Occupancy()
    return out


def preview_phrase(
    state: _State,
    next_start: int,
    next_end: int,
    count: int,
    magnitudes: Sequence[float],
    slots: Sequence[Slot],
    options: SkeletonOptions,
) -> dict[str, float]:
    """Run the next phrase from this route's handover and report what it can do.

    This is the piece the previous round was missing. The model used to be told
    the next phrase's *entry heading in the rule's own chain* - information that
    only exists after the rule has already chosen, and that changes the moment
    any earlier choice differs. Instrumenting the preview means the model gets a
    fact instead: from this spot, facing this way, the next phrase can be drawn
    with this many crossings and this much advance.
    """
    if next_end <= next_start:
        return {}
    start_state = _committed_clone(state)
    target = options.target_spread * math.sqrt(max(count, 1))
    states = _close_phrase(
        _grow_phrase(
            [start_state], next_start, next_end, count, magnitudes, slots, options, None
        ),
        options,
        target,
        None,
    )
    if not states:
        return {}
    used = _canvas_cells(start_state.occupancy)
    cell = 3.0
    heading = math.radians(state.heading)
    hx, hy = math.cos(heading), math.sin(heading)
    best = min(states, key=lambda item: item.cost)
    points = _polyline(best, magnitudes, next_start, next_end)
    fresh_cells = set()
    for x, y in points:
        key = (int(math.floor(x / cell)), int(math.floor(y / cell)))
        if key not in used:
            fresh_cells.add(key)
    length = max(1, next_end - next_start)
    far = best.far - state.far
    tiny = best.tiny - state.tiny
    short = best.short - state.short
    exits = {int(round((item.heading % 360.0) / 45.0)) % 8 for item in states}
    dx = best.x - state.x
    dy = best.y - state.y
    return {
        "next_best_far": far,
        "next_best_tiny": tiny,
        "next_best_total": far + short + tiny,
        "next_best_twirls": best.twirls - state.twirls,
        "next_progress": dx * hx + dy * hy,
        "next_progress_share": (dx * hx + dy * hy) / length,
        "next_fresh": len(fresh_cells) / max(1, len(points)),
        "next_exit_options": len(exits),
        "next_radius": math.hypot(best.x, best.y),
        "next_cost": round(best.cost - state.cost, 2),
    }


def _route_from_state(
    state: _State,
    base: _State,
    start: int,
    end: int,
    magnitudes: Sequence[float],
    used: set[tuple[int, int]],
    target: float,
    cell: float = 3.0,
) -> Route:
    points = _polyline(state, magnitudes, start, end)
    dx = state.x - state.origin[0]
    dy = state.y - state.origin[1]
    entry = math.radians(base.heading)
    ex, ey = math.cos(entry), math.sin(entry)
    fresh_cells = set()
    for x, y in points:
        key = (int(math.floor(x / cell)), int(math.floor(y / cell)))
        if key not in used:
            fresh_cells.add(key)
    length = max(1, end - start)
    signs = state.signs[start:end]
    net_turn = sum(signs[i] * magnitudes[start + i] for i in range(length))
    radius_end = math.hypot(state.x, state.y)
    return Route(
        signs=tuple(signs),
        points=tuple(points),
        end=(state.x, state.y),
        start=state.origin,
        exit=state.heading,
        net_turn=float(net_turn),
        far=state.far - base.far,
        short=state.short - base.short,
        tiny=state.tiny - base.tiny,
        twirls=state.twirls - base.twirls,
        progress=(dx * ex + dy * ey),
        fresh=len(fresh_cells) / max(1, len(points)),
        returns=math.dist((state.x, state.y), state.origin) < 3.5 and length >= 24,
        radius_end=radius_end,
        radius_start=math.hypot(*state.origin),
        cost=state.cost - base.cost,
        landing_error=abs(radius_end - target),
        state=state,
    )


def _exit_gap(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _dominates(winner: Route, loser: Route) -> bool:
    """Strictly better on at least one axis, no worse on all the others.

    Two routes that hand over more than 30 degrees apart are not comparable:
    an early bend to the north and an early bend to the east are different
    compositions, and dropping one for the other because it happens to advance
    half a tile further is how a frontier collapses into five copies of the same
    drawing - which is exactly what the previous round measured.
    """
    if _exit_gap(winner.exit, loser.exit) > 30.0:
        return False
    better = False
    for mine, theirs, tolerance, higher_is_better in (
        (winner.landing_error, loser.landing_error, 0.5, False),
        (winner.progress, loser.progress, 0.5, True),
        (winner.fresh, loser.fresh, 0.02, True),
        (winner.crossings, loser.crossings, 0, False),
        (winner.twirls, loser.twirls, 0, False),
    ):
        if higher_is_better:
            if mine < theirs - tolerance:
                return False
            if mine > theirs + tolerance:
                better = True
        else:
            if mine > theirs + tolerance:
                return False
            if mine < theirs - tolerance:
                better = True
    return better


def _frontier_pick(
    routes: list[Route], keep: int, entry_radius: float
) -> list[Route]:
    """Keep the drawings that trade off against each other, not the cheap copies.

    Category coverage rather than a global sort: the frontier is asked to hold
    one route per *reason to want one*, so a phrase can offer "advance further
    but pay two Twirls" against "stay in the ring but hand over cleanly".
    """
    if not routes:
        return []

    survivors = [
        route
        for route in routes
        if not any(_dominates(other, route) for other in routes if other is not route)
    ]
    routes = survivors or list(routes)

    # Cheapest spelling first: the plain beam's own answer, so `index 0` always
    # means "what the beam would have done".
    ordered = sorted(routes, key=lambda route: route.cost)
    picks: list[Route] = []
    seen: set[int] = set()

    def take(route: Route) -> None:
        key = id(route)
        if key in seen or len(picks) >= keep:
            return
        # Two entries that land within four units and hand over alike are the
        # same drawing, however they were selected.
        for other in picks:
            if math.dist(route.end, other.end) < 4.0 and _exit_gap(route.exit, other.exit) < 30.0:
                return
        seen.add(key)
        picks.append(route)

    # Order matters because the budget cuts the tail. "Cheapest" alone is not
    # enough: every other category is drawn to impress - furthest, freshest,
    # widest - and each of those spends Twirls. With the cheap one sixth in line
    # it fell off a five-route frontier, and the 1875-tile chart then cost 306
    # Twirls where the same crossings could be had for 292.
    take(ordered[0])  # cheapest
    take(min(routes, key=lambda route: (route.twirls, route.cost)))  # thriftiest
    take(max(routes, key=lambda route: route.progress))  # furthest
    take(min(routes, key=lambda route: (route.crossings, route.twirls)))  # cleanest
    take(max(routes, key=lambda route: route.radius_end))  # widest
    take(max(routes, key=lambda route: route.fresh))  # freshest
    # A route that holds the current radius. Short charts need this: their
    # schedule is shallow, so "always further out" is not a plan, and without an
    # explicit option the rule reads a hold as a failure to advance.
    take(min(routes, key=lambda route: abs(route.radius_end - entry_radius)))
    buckets: dict[int, list[Route]] = {}
    for route in ordered:
        buckets.setdefault(int(round((route.exit % 360.0) / 45.0)) % 8, []).append(route)
    for group in buckets.values():
        take(min(group, key=lambda route: route.cost))
    for route in ordered:
        take(route)
    return picks


def routes_for_phrase(
    beams: Sequence[_State],
    start: int,
    end: int,
    count: int,
    magnitudes: Sequence[float],
    slots: Sequence[Slot],
    options: SkeletonOptions,
    *,
    next_bounds: tuple[int, int] | None = None,
    width: int = 12,
    keep: int = 5,
    frontier: str = "pareto",
    targets: dict[int, StrokeTarget] | None = None,
) -> list[Route]:
    """Draw the phrase several ways with the same beam; keep the distinct ones."""
    wide = SkeletonOptions(**{**options.__dict__, "beam": width})
    target = wide.target_spread * math.sqrt(max(count, 1))
    states = _close_phrase(
        _grow_phrase(beams, start, end, count, magnitudes, slots, wide, targets=targets),
        wide,
        target,
        None,
    )
    if not states:
        return []
    base = beams[0]
    used = _canvas_cells(base.occupancy)
    schedule = radius_target(start, count)

    if frontier == "bucket":
        # The previous policy, kept so the two candidate sets can be compared on
        # the same beam width rather than confounded with it.
        buckets: dict[tuple, list[_State]] = {}
        handoff = targets.get(end) if targets else None
        for state in states:
            key = _handoff_bucket(state, options.diverse_handoffs)
            buckets.setdefault(key, []).append(state)

        def route_key(state: _State) -> tuple:
            if options.diverse_handoffs or options.horizontal_spans:
                return (state.far, stroke_error(handoff, state.heading), state.cost)
            return (state.cost,)

        ordered = [min(group, key=route_key) for group in buckets.values()]
        ordered.sort(key=route_key)
        routes = [
            _route_from_state(state, base, start, end, magnitudes, used, schedule)
            for state in ordered
        ]
        out: list[Route] = []
        for route in routes:
            duplicate = False
            for other in out:
                if (options.diverse_handoffs
                        and _handoff_bucket(route.state, True) != _handoff_bucket(other.state, True)):
                    continue
                if (
                    math.dist(route.end, other.end) < 4.0
                    and _exit_gap(route.exit, other.exit) < 30.0
                ):
                    duplicate = True
                    break
            if not duplicate:
                out.append(route)
            if len(out) >= keep:
                break
    else:
        routes = [
            _route_from_state(state, base, start, end, magnitudes, used, schedule)
            for state in states
        ]
        routes = _frontier_pick(routes, keep, math.hypot(*base.origin))

    if next_bounds is not None:
        for route in routes:
            route.preview = preview_phrase(
                route.state,
                next_bounds[0],
                next_bounds[1],
                count,
                magnitudes,
                slots,
                wide,
            )
    return routes


def _geometric_score(
    route: Route, context: dict[str, object], *, radius_mode: str = "legacy"
) -> float:
    length = max(1.0, float(context.get("tiles", 1)))
    target = float(context.get("radius_target", 0.0))
    alignment = route.progress / length
    if radius_mode == "normalized":
        # Not reaching the ring is a real cost; being past it is not, as long as
        # the chart is still inside the playfield. A symmetric term pulled the
        # outer ring back in on the short chart and cost it more crossings than
        # the plain beam had.
        span = max(target, 1.0)
        deficit = max(0.0, target - route.radius_end) / span
        excess = max(0.0, route.radius_end - 1.4 * target) / span
        entry_radius = float(context.get("radius", 0.0))
        shrink = max(0.0, entry_radius - route.radius_end) / span
        radius_term = (
            RADIUS_DEFICIT_WEIGHT * deficit
            + RADIUS_EXCESS_WEIGHT * excess
            + RADIUS_SHRINK_WEIGHT * shrink
        )
    else:
        radius_term = LEGACY_RADIUS_WEIGHT * abs(route.radius_end - target)
    return (
        PROGRESS_WEIGHT * alignment
        + FRESH_WEIGHT * route.fresh
        - 0.9 * (1.0 if route.returns else 0.0)
        - 0.55 * route.far
        - 0.30 * route.short
        - 0.18 * route.tiny
        - 0.05 * route.twirls
        - radius_term
    )


def choose_rule(routes: Sequence[Route], context: dict[str, object]) -> tuple[int, int, str]:
    """The previous rule, unchanged: advance, stay fresh, keep the handover open.

    Kept verbatim so a comparison against it measures the candidate set and not
    the scoring. `choose_rule_preview` is the one that reads the next phrase.
    """
    if not routes:
        return -1, -1, "no routes"
    next_free = context.get("next_direction")
    scored = [_geometric_score(route, context, radius_mode="legacy") for route in routes]
    for index, route in enumerate(routes):
        if next_free is not None:
            off = _exit_gap(route.exit, float(next_free))
            scored[index] += 0.8 * math.cos(math.radians(off))
    best = max(range(len(routes)), key=lambda index: scored[index])
    order = sorted(range(len(routes)), key=lambda index: -scored[index])
    runner_up = order[1] if len(order) > 1 else -1
    reason = (
        f"advances {routes[best].progress:.0f} along its entry, "
        f"fresh {routes[best].fresh:.0%}, exit {routes[best].exit % 360:.0f}"
    )
    return best, runner_up, reason


def choose_rule_preview(
    routes: Sequence[Route], context: dict[str, object]
) -> tuple[int, int, str]:
    """Pick in layers: geometry first, then what the route leaves for next.

    Order matters. Excluding a route because it crosses the chart, then because
    the phrase after it cannot be drawn cleanly, and only then arguing about a
    Twirl or two keeps the cheap-but-ugly option from winning on price. A single
    weighted sum lets a route buy a wide crossing with two saved Twirls, which is
    the wrong trade at every scale.
    """
    if not routes:
        return -1, -1, "no routes"
    far_limit = int(context.get("far_limit", 2))
    usable = [
        index
        for index, route in enumerate(routes)
        if route.far <= far_limit and not route.returns
    ]
    if not usable:
        usable = [index for index, route in enumerate(routes) if route.far <= far_limit]
    if not usable:
        usable = list(range(len(routes)))

    # The budget is zero crossings, so a route that spends one is only worth
    # considering when every option does. Restricting to the zero set first is
    # what keeps one saved Twirl from buying a cut-back across the chart; on the
    # 1875-tile chart the weighted sum spent 34 of them that way.
    clean = [
        index
        for index in usable
        if routes[index].far == 0
        and float(routes[index].preview.get("next_best_far", 0.0)) <= 0
    ]
    if clean and PREVIEW_CLEAN_FILTER:
        usable = clean
    else:
        clean_next = [
            index
            for index in usable
            if float(routes[index].preview.get("next_best_far", 0.0)) <= far_limit
        ]
        if clean_next:
            usable = clean_next
    pool = usable

    length = max(1.0, float(context.get("tiles", 1)))
    scored: dict[int, float] = {}
    for index in pool:
        route = routes[index]
        metrics = route.preview
        score = _geometric_score(route, context, radius_mode=PREVIEW_RADIUS_MODE)
        if metrics:
            score += NEXT_PROGRESS_WEIGHT * min(
                1.0, abs(metrics.get("next_progress_share", 0.0))
            )
            score += NEXT_FRESH_WEIGHT * float(metrics.get("next_fresh", 0.0))
            score -= NEXT_TINY_WEIGHT * min(
                1.0, float(metrics.get("next_best_tiny", 0.0)) / 4.0
            )
            score -= NEXT_TWIRL_WEIGHT * float(metrics.get("next_best_twirls", 0.0))
            score -= NEXT_TOTAL_WEIGHT * float(metrics.get("next_best_total", 0.0))
        scored[index] = score
    order = sorted(pool, key=lambda index: -scored[index])
    best = order[0]
    runner_up = order[1] if len(order) > 1 else -1
    chosen = routes[best]
    detail = ""
    if chosen.preview:
        detail = (
            f"; next can advance {chosen.preview.get('next_progress', 0.0):.0f} "
            f"with {int(chosen.preview.get('next_best_total', 0))} crossings"
        )
    reason = (
        f"r{chosen.radius_end:.0f} (target {float(context.get('radius_target', 0.0)):.0f}), "
        f"advances {chosen.progress:.0f}/{length:.0f}, fresh {chosen.fresh:.0%}, "
        f"exit {chosen.exit % 360:.0f}{detail}"
    )
    return best, runner_up, reason


def layout_with_routes(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    *,
    policy: Callable[[list[Route], dict[str, object]], tuple[int, int, str]],
    options: SkeletonOptions | None = None,
    bounds: Sequence[tuple[int, int]] | None = None,
    width: int = 12,
    keep: int = 5,
    far_limit: int = 2,
    frontier: str = "pareto",
    preview: bool = True,
) -> tuple[list[int], dict[str, object]]:
    """Chain phrases, letting `policy` pick among routes the beam can draw."""
    options = options or SkeletonOptions()
    wide = SkeletonOptions(**{**options.__dict__, "beam": width})
    count = len(slots)
    magnitudes = [abs(180.0 - slot.rotation) for slot in slots]
    if bounds is None:
        bounds = segment.phrase_bounds(gaps)
    beams: list[_State] = [
        _State(0.0, 0.0, 0.0, 0.0, [], 1, 0, 0, 0, 0, Occupancy(), Occupancy())
    ]
    log: list[dict[str, object]] = []

    for phrase_index, (start, end) in enumerate(bounds):
        follow = bounds[phrase_index + 1] if phrase_index + 1 < len(bounds) else None
        routes = routes_for_phrase(
            beams,
            start,
            end,
            count,
            magnitudes,
            slots,
            wide,
            next_bounds=follow if preview else None,
            width=width,
            keep=keep,
            frontier=frontier,
        )
        state = beams[0]
        target = radius_target(start, count)
        context = {
            "phrase": phrase_index,
            "start": start,
            "tiles": end - start,
            "entry": state.heading % 360.0,
            "position": (state.x, state.y),
            "radius": math.hypot(state.x, state.y),
            "radius_target": target,
            "far_limit": far_limit,
            "occupied": occupancy_summary(state.occupancy),
        }
        choice, backup, reason = policy(routes, context)
        if choice < 0 or choice >= len(routes):
            choice = 0 if routes else -1
        picked = None
        rejected: list[str] = []
        for index in dict.fromkeys((choice, backup)):
            if not 0 <= index < len(routes):
                continue
            candidate = routes[index]
            if candidate.far > far_limit:
                rejected.append(f"route {index} cuts back across the chart {candidate.far} times")
                continue
            picked = candidate
            if index != choice:
                reason = "primary route rejected; used backup"
            choice = index
            break
        cheapest = (
            min(range(len(routes)), key=lambda index: routes[index].cost) if routes else -1
        )
        entry = {
            "phrase": phrase_index,
            "start": start,
            "tiles": end - start,
            "entry": round(context["entry"], 0),
            "entry_radius": round(float(context["radius"]), 1),
            "radius_target": round(target, 1),
            "routes": [route.summary() for route in routes],
            "cheapest": cheapest,
            "rejected": rejected,
        }
        if picked is None:
            # Nothing usable: let the beam draw this phrase on its own.
            beams = _commit(
                _close_phrase(
                    _grow_phrase(beams, start, end, count, magnitudes, slots, wide, None),
                    wide,
                    wide.target_spread * math.sqrt(max(count, 1)),
                    None,
                )
            )
            entry.update(
                {"choice": -1, "reason": "no usable route; beam drew it"}
            )
            log.append(entry)
            continue
        entry.update({"choice": choice, "backup": backup, "reason": reason})
        log.append(entry)
        beams = _commit([picked.state])

    best = min(beams, key=lambda item: item.cost)
    return best.signs, {
        "mode": "routes",
        "frontier": frontier,
        "preview": preview,
        "phrases": len(bounds),
        "twirls": best.twirls,
        "far": best.far,
        "short": best.short,
        "tiny": best.tiny,
        "log": log,
    }


@dataclass
class Chain:
    """A partially built chart: one committed state plus what it has spent so far.

    The difference from `layout_with_routes` is what a decision *is*. There, a
    phrase picks one route and every later phrase must live with it, so a single
    early choice rewrites the remaining 23 candidate sets. Here a phrase keeps
    several prefixes, and only the end of the chart decides - which is what "was
    that a good place to go" actually requires.
    """

    state: _State
    log: list[dict]
    radius: list[float]  # radius at each phrase end
    exits: list[float]  # handover heading at each phrase end
    returns: int
    outward: float  # total radius gained, never counted negative
    tiles: int
    opening_axis_cost: float = 0.0
    missed_ring_windows: int = 0
    opening_off_axis: int = 0


#: A chain below this fraction of the schedule has given up the outward walk, and
#: no amount of saved crossings buys that back. Without the gate the layered key
#: reads `crossings` before `radius`, so on the 646-tile chart the winning chain
#: sat at radius 55 against a 107 schedule - 10 crossings instead of 15, in a
#: fifth of the space.
CHAIN_RADIUS_FLOOR = 0.80
#: Where Twirls sit in the layered key. "late" is the stated priority order
#: (crossings, tiny, radius, outward, then Twirls); "budget" moves them up next to
#: crossings, because a chart that saves three curls by spending twenty-five
#: Twirls is not obviously better and the late position cannot say so.
CHAIN_TWIRL_POSITION = "budget"


def chain_key(chain: Chain, count: int, *, orthogonal: bool = False) -> tuple:
    """Layered, not summed. Each entry is only consulted when the one before ties.

    The single float score is what made the last round's weight surface a knife
    edge: 0.03, 0.04 and 0.05 for the radius term produced far 6, 0 and 35 on the
    same chart. A chain that pays one wide crossing must not be able to buy it
    back with a better radius or fewer Twirls, and a tuple says so; a weighted sum
    only says the exchange rate is finite.
    """
    radius = chain.radius[-1]
    target = radius_target(chain.tiles, count)
    span = max(target, 1.0)
    crossings = chain.state.far + chain.state.short + chain.state.tiny
    gates = (
        1 if chain.state.far > 0 else 0,  # hard: no wide cut-back at all
        chain.returns,  # hard: no phrase that closes on its own start
        1 if radius < CHAIN_RADIUS_FLOOR * target else 0,  # hard: stay on the ring
    )
    tail = (
        round(abs(radius - target) / span, 2),  # how far off the ring
        -round(chain.outward / max(1, chain.tiles), 3),  # outward per tile
        round(chain.state.cost, 2),
    )
    if CHAIN_TWIRL_POSITION == "gate":
        # Twirls before crossings: a Twirl budget is a stylistic bound, not a
        # tie-break, once a chart is already spending more of them than the
        # hand-written reference does.
        return gates + (chain.state.twirls,) + (
            crossings,
            chain.state.far,
            chain.state.tiny,
        ) + tail
    head = gates + (
        crossings,  # total crossings, cumulative
        chain.state.far,  # among equal totals, prefer the wide ones gone
        chain.state.tiny,
    )
    if orthogonal:
        # An opening that leans off-axis sets the wrong frame for everything
        # after it. Preserve square openings as prefixes compete at later seams.
        return gates + (round(chain.opening_axis_cost, 5),) + head[len(gates):] + (
            round(chain.state.axis_cost, 5), chain.state.twirls,
        ) + tail
    if CHAIN_TWIRL_POSITION == "budget":
        return head + (chain.state.twirls,) + tail
    return head + (
        round(abs(radius - target) / span, 2),  # how far off the ring
        -round(chain.outward / max(1, chain.tiles), 3),  # outward per tile
        chain.state.twirls,
        round(chain.state.cost, 2),
    )


def _handoff_bucket(state: _State, diverse: bool) -> tuple:
    if diverse:
        # Parity changes the cost of the next turn. A finer heading bin keeps
        # near-axis and off-axis landings from crowding each other out.
        return (int(round((state.heading % 360.0) / 15.0)) % 24, state.parity)
    return (int(round((state.heading % 360.0) / 45.0)) % 8,)


def _chain_bucket(chain: Chain, diverse: bool = False) -> tuple:
    """Where a prefix sits and which way it faces - the two things a chain is for."""
    radius = math.hypot(chain.state.x, chain.state.y)
    return (int(radius // 20.0),) + _handoff_bucket(chain.state, diverse)


def layout_with_chain_beam(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    *,
    options: SkeletonOptions | None = None,
    bounds: Sequence[tuple[int, int]] | None = None,
    width: int = 12,
    keep: int = 5,
    chain: int = 4,
    frontier: str = "pareto",
    preview: bool = False,
) -> tuple[list[int], dict[str, object]]:
    """Keep several prefixes alive instead of committing to the first good phrase.

    Each phrase expands every surviving prefix into its routes, prunes by
    `chain_key`, and keeps the best chain per (radius band, handover) so the
    survivors are different drawings rather than the same one four times.
    """
    options = options or SkeletonOptions()
    wide = SkeletonOptions(**{**options.__dict__, "beam": width})
    count = len(slots)
    magnitudes = [abs(180.0 - slot.rotation) for slot in slots]
    if bounds is None:
        bounds = segment.phrase_bounds(gaps)

    root = _State(0.0, 0.0, 0.0, 0.0, [], 1, 0, 0, 0, 0, Occupancy(), Occupancy())
    beams = [Chain(root, [], [0.0], [], 0, 0.0, 0)]
    history: list[dict[str, object]] = []
    targets = (stroke_targets(magnitudes, square_runs=bool(options.local_progress_weight),
                              horizontal_spans=options.horizontal_spans)
               if options.stroke_lookahead or options.horizontal_spans else {})

    def key_for(candidate: Chain) -> tuple:
        key = chain_key(candidate, count, orthogonal=options.orthogonal)
        target = targets.get(candidate.tiles)
        # An off-axis opening is permanent once pruned. Protect it before
        # radius and return preferences, since the next window can recover.
        if options.keep_ring_windows:
            key = key[:1] + (candidate.opening_off_axis,) + key[1:]
        gates = 4 if options.keep_ring_windows else 3
        seam = (candidate.missed_ring_windows,) if options.keep_ring_windows else ()
        if target is not None:
            seam += (round(stroke_error(target, candidate.state.heading), 5),)
        if options.horizontal_spans:
            seam += (candidate.state.far + candidate.state.short + candidate.state.tiny,
                     round(candidate.state.horizontal_cost, 5))
        return key[:gates] + seam + key[gates:]

    for phrase_index, (start, end) in enumerate(bounds):
        follow = bounds[phrase_index + 1] if phrase_index + 1 < len(bounds) else None
        expansions: list[Chain] = []
        for prefix in beams:
            entry_radius = math.hypot(prefix.state.x, prefix.state.y)
            entry_heading = prefix.state.heading % 360.0
            routes = routes_for_phrase(
                [_clone(prefix.state)],
                start,
                end,
                count,
                magnitudes,
                slots,
                wide,
                next_bounds=follow if preview else None,
                width=width,
                keep=keep,
                frontier=frontier,
                targets=targets,
            )
            target = radius_target(start, count)
            for route_index, route in enumerate(routes):
                state = _commit([route.state])[0]
                radius = math.hypot(state.x, state.y)
                opening_off_axis = prefix.opening_off_axis
                if options.keep_ring_windows and start < OPENING_EDGES:
                    heading = entry_heading
                    for index in range(start, min(end, OPENING_EDGES)):
                        opening_off_axis += axis_error(heading) > 0.01
                        heading += state.signs[index] * magnitudes[index]
                entry = {
                    "phrase": phrase_index,
                    "start": start,
                    "tiles": end - start,
                    "entry": round(entry_heading, 0),
                    "entry_radius": round(entry_radius, 1),
                    "radius_target": round(target, 1),
                    "routes": [item.summary() for item in routes],
                    "choice": route_index,
                    "chosen": {
                        "end": [round(route.end[0], 1), round(route.end[1], 1)],
                        "radius": round(radius, 1),
                        "exit": round(route.exit % 360.0, 0),
                        "progress": round(route.progress, 1),
                        "far": route.far,
                        "tiny": route.tiny,
                        "twirls": route.twirls,
                    },
                    "cumulative": {
                        "far": state.far,
                        "short": state.short,
                        "tiny": state.tiny,
                        "twirls": state.twirls,
                        "cost": round(state.cost, 2),
                    },
                }
                chain_value = Chain(
                    state=state,
                    log=prefix.log + [entry],
                    radius=prefix.radius + [radius],
                    exits=prefix.exits + [route.exit % 360.0],
                    returns=prefix.returns + (1 if route.returns else 0),
                    outward=prefix.outward + max(0.0, radius - entry_radius),
                    tiles=prefix.tiles + (end - start),
                    opening_axis_cost=state.axis_cost if start == 0 else prefix.opening_axis_cost,
                    # Match the last vertex counted by shape.phrase_table.
                    missed_ring_windows=prefix.missed_ring_windows + (
                        math.hypot(*route.points[-2]) < CHAIN_RADIUS_FLOOR * target
                    ),
                    opening_off_axis=opening_off_axis,
                )
                #: Where this prefix sits in the phrase's own ranking. The final
                #: report reads it back to say "the chosen route was the 3rd best
                #: by the oracle's own order", which is the only way to separate
                #: "no good route existed" from "the search threw it away".
                entry["key"] = [round(float(value), 3) for value in key_for(chain_value)]
                expansions.append(chain_value)

        if not expansions:
            if options.orthogonal:
                return [], {"mode": "chain", "died_at": start + 1, "history": history}
            break
        buckets: dict[tuple, Chain] = {}
        for candidate in expansions:
            key = _chain_bucket(candidate, options.diverse_handoffs)
            incumbent = buckets.get(key)
            if incumbent is None or key_for(candidate) < key_for(incumbent):
                buckets[key] = candidate
        ordered = sorted(buckets.values(), key=key_for)
        beams = ordered[:chain]
        all_keys = sorted(
            [list(entry["key"]) for entry in (candidate.log[-1] for candidate in expansions)]
        )
        kept_keys = {
            tuple(round(float(value), 3) for value in key_for(candidate))
            for candidate in beams
        }
        history.append(
            {
                "phrase": phrase_index,
                "expansions": len(expansions),
                "buckets": len(buckets),
                "kept": len(beams),
                "best_key": list(key_for(beams[0])) if beams else [],
                "keys": all_keys,
                "discarded_better": sum(
                    1
                    for key in all_keys
                    if tuple(key) < tuple(round(float(v), 3) for v in key_for(beams[0]))
                    and tuple(key) not in kept_keys
                )
                if beams
                else 0,
            }
        )

    if not beams:
        return [1] * count, {"mode": "chain", "phrases": len(bounds), "log": [], "history": []}
    best = min(beams, key=key_for)
    key = key_for(best)
    return best.state.signs, {
        "mode": "chain",
        "chain": chain,
        "frontier": frontier,
        "preview": preview,
        "phrases": len(bounds),
        "twirls": best.state.twirls,
        "far": best.state.far,
        "short": best.state.short,
        "tiny": best.state.tiny,
        "returns": best.returns,
        "radius_trace": [round(value, 1) for value in best.radius],
        "key": list(key),
        "log": best.log,
        "history": history,
    }
