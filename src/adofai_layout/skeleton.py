"""Lay out a whole chart by phrases instead of one tile at a time.

The per-tile builder decides each tile from the last two: it can see whether the
*next* step crosses something, but nothing tells it that it is about to spend
four hundred tiles inside a box it already filled. That is why the 646-tile
chart lands at 17 crossings while the 1875-tile one reaches 426 - the failure is
not the angles, it is that no decision ever looks at the whole canvas.

This module keeps the rhythm exactly as `grid.plan` produced it and changes only
how the left/right choices are made:

1. **Cut the chart into phrases** at silences, at places where the rhythm changes
   character, and whenever a phrase grows past `max_phrase` tiles.
2. **Draw each phrase several ways**, using the bend patterns already in the
   builder plus a couple of outward-biased ones.
3. **Place the survivors one at a time**, scoring each against everything already
   committed through a spatial hash: crossings, near misses, how far the drawing
   has drifted from a target radius, and whether it is turning into one long
   straight line.
4. **Beam search** over phrases, so a phrase that paints itself into a corner can
   be undone by keeping a few alternatives alive instead of committing to one.

Only the signs come out - geometric sides, not Twirl states. They go straight
back into `build_with_pause`, which draws each tile at the side asked for and
derives the `Twirl` parity that makes the required rotation possible, so the
preview drawn here and the chart that gets exported are the same polyline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from . import segment
from .geometry import _segment_intersection, axis_error, shallow_turn
from .grid import Slot
from .shape import LOCAL_PROGRESS_SPANS
from .untangle import FAR_MIN_GAP

#: Bend patterns tried inside a phrase. The first block is what the per-tile
#: builder already uses (`side_pattern`); the rest lean outward, because the
#: dominant failure at length is coiling back into the region just drawn.
PATTERNS: tuple[str, ...] = (
    "+",
    "+-",
    "++--",
    "+++---",
    "+++++---",
    "++++++++---",
    "+--",
    "++---",
)

Segment = tuple[float, float, float, float]


def _segments(points: Sequence[tuple[float, float]], start: int) -> list[tuple[int, Segment]]:
    out: list[tuple[int, Segment]] = []
    for offset, (a, b) in enumerate(zip(points, points[1:])):
        out.append((start + offset, (a[0], a[1], b[0], b[1])))
    return out


def _cross(a: Segment, b: Segment) -> bool:
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = orient((a[0], a[1]), (a[2], a[3]), (b[0], b[1]))
    d2 = orient((a[0], a[1]), (a[2], a[3]), (b[2], b[3]))
    d3 = orient((b[0], b[1]), (b[2], b[3]), (a[0], a[1]))
    d4 = orient((b[0], b[1]), (b[2], b[3]), (a[2], a[3]))
    if ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0)):
        return True
    return False


def _point_segment_distance(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length = dx * dx + dy * dy
    if length <= 0.0:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / length))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


class Occupancy:
    """Spatial hash of committed segments, so a new phrase only looks nearby."""

    def __init__(self, cell: float = 3.0) -> None:
        self.cell = cell
        self.buckets: dict[tuple[int, int], list[tuple[int, Segment]]] = {}

    def _keys(self, segment: Segment):
        x0, y0, x1, y1 = segment
        c = self.cell
        for cx in range(int(math.floor(min(x0, x1) / c)), int(math.floor(max(x0, x1) / c)) + 1):
            for cy in range(int(math.floor(min(y0, y1) / c)), int(math.floor(max(y0, y1) / c)) + 1):
                yield (cx, cy)

    def add(self, index: int, segment: Segment) -> None:
        for key in self._keys(segment):
            self.buckets.setdefault(key, []).append((index, segment))

    def near(self, segment: Segment) -> list[tuple[int, Segment]]:
        seen: dict[int, Segment] = {}
        for key in self._keys(segment):
            for index, other in self.buckets.get(key, ()):
                seen[index] = other
        return list(seen.items())

    def copy(self) -> "Occupancy":
        out = Occupancy(self.cell)
        out.buckets = {key: list(value) for key, value in self.buckets.items()}
        return out


@dataclass
class Placement:
    signs: list[int]
    points: list[tuple[float, float]]
    cost: float
    detail: dict[str, float] = field(default_factory=dict)


def phrase_bounds(slots: Sequence[Slot], gaps: Sequence[float], max_phrase: int = 96) -> list[tuple[int, int]]:
    """Cut into phrases. The evidence is in the ticks, not in the tempo plan.

    This wrapper exists only so older callers keep working; the decision lives in
    `segment`, which never looks at a `Slot`. Deriving the phrases from
    `slot.pause` made the tempo planner the author of the layout's structure: on
    the 1875-tile chart 29 pauses produced 26 phrases of one to three tiles.
    """
    del slots, max_phrase  # the cut is a fact about the rhythm, not about angles
    return segment.phrase_bounds(gaps)


def _draw(
    magnitudes: Sequence[float], start: int, end: int, pattern: str, flip: bool
) -> list[tuple[float, float]]:
    """Polyline of one phrase in its own frame, starting at the origin, heading 0.

    Draw, then turn. ADOFAI reads a move's rotation off the angle of the tile it
    arrives on, so a tile's bend shows up on the vertex *after* its segment.
    Turning first - which this function used to do - made the preview one tile
    ahead of what `build_with_pause` exports, so every phrase was placed against
    a shape nobody would ever play.
    """
    points = [(0.0, 0.0)]
    heading = 0.0
    x = y = 0.0
    for offset, index in enumerate(range(start, end)):
        x += math.cos(math.radians(heading))
        y += math.sin(math.radians(heading))
        points.append((x, y))
        sign = 1 if pattern[offset % len(pattern)] == "+" else -1
        heading += (-sign if flip else sign) * magnitudes[index]
    return points


def _twirl_transitions(
    slots: Sequence[Slot], start: int, chosen: Sequence[int], parity: int
) -> tuple[int, int]:
    """Twirls this side sequence needs, and the parity it leaves behind.

    A rotation above a half turn spins the planet the long way, which bends the
    track the other way; so for a given side the parity is not a choice but a
    consequence. Two neighbouring tiles that disagree cost one `Twirl` each.
    """
    count = 0
    for offset, sign in enumerate(chosen):
        rotation = slots[start + offset].rotation
        if abs(180.0 - rotation) <= 1e-9:
            continue  # a straight tile is the same either way round
        want = 1 if (sign > 0) == (rotation <= 180.0 + 1e-9) else -1
        if want != parity:
            count += 1
            parity = want
    return count, parity


def _rotate(points: Sequence[tuple[float, float]], degrees: float) -> list[tuple[float, float]]:
    rad = math.radians(degrees)
    cos, sin = math.cos(rad), math.sin(rad)
    return [(x * cos - y * sin, x * sin + y * cos) for x, y in points]


def _translate(points: Sequence[tuple[float, float]], dx: float, dy: float):
    return [(x + dx, y + dy) for x, y in points]


@dataclass
class SkeletonOptions:
    #: "pattern" draws each phrase with `PATTERNS`; "beam" chooses the side tile
    #: by tile and carries the Twirl parity as state. Beam is the default: on the
    #: 1875-tile chart it spends 294 Twirls where the patterns needed 863, and
    #: the eight shapes were the ceiling, not the search.
    mode: str = "beam"
    max_phrase: int = 96
    #: In "pattern" mode this is how many phrase drawings survive per phrase; in
    #: "beam" mode it is how many partial drawings survive per tile. Twelve is the
    #: measured knee: on the 1875-tile chart width 6 spends 353 Twirls and 38 wide
    #: crossings, width 12 spends 324 and 3, and width 20 buys nothing further.
    beam: int = 12
    target_spread: float = 1.6
    far_weight: float = 8.0
    near_weight: float = 1.2
    near_distance: float = 0.8
    radius_weight: float = 0.04
    run_weight: float = 0.35
    max_run: int = 28
    #: Price of one `Twirl`. Forced by the pair (rotation, side), so a phrase
    #: whose sides disagree with the rhythm's handedness pays for every switch.
    #: Higher values buy fewer Twirls and more small curls - the frontier, not a
    #: constant: 0.05 leaves 388 Twirls and 3 curls, 2.0 leaves 238 and 90.
    twirl_weight: float = 0.5
    #: A curl four to seven tiles wide reads as a loop that closes on the next
    #: bar; under four it reads as decoration inside one gesture. Neither is a
    #: wide crossing, and neither is free.
    short_weight: float = 2.0
    tiny_weight: float = 0.5
    #: One plan per phrase (see `seat`), or None for the plan-free beam. A plan
    #: says where the phrase should end up, which way it should travel, and what
    #: heading it should hand to the next one; the beam then pays for leaving
    #: that intent, tile by tile for the heading and once at the end for the
    #: landing spot and the exit.
    plans: list[object] | None = None
    #: Follow the plan's drawing tile by tile. Off by default: a fixed drawing
    #: cannot dodge a crossing, so the plan names a landing and a handover and
    #: the beam finds its own way there.
    use_blueprint: bool = False
    heading_weight: float = 0.05
    anchor_weight: float = 0.25
    exit_weight: float = 0.4
    #: At these gap indices continue an equal-interval zigzag. The phase
    #: follows each prefix, including across search-window boundaries.
    alternate_at: frozenset[int] = frozenset()
    #: phrase start -> arrangement (`+`, `+-`, `++--`, ...). Tiles inside that
    #: phrase must take the pattern's side; if the parity makes every branch
    #: illegal the constraint is dropped for that tile rather than killing the
    #: prefix, and the caller sees it in the fallback count.
    forced_patterns: dict[int, str] = field(default_factory=dict)
    #: tile index -> side. Used to pin a landed prefix while later tiles are
    #: searched again; the prefix is reproduced exactly instead of being
    #: re-optimised into something that no longer matches the chart it came from.
    forced_signs: dict[int, int] = field(default_factory=dict)
    #: Reject a branch whose parity cannot produce the side a rule asks for,
    #: instead of dropping the rule and drawing something else. A section plan
    #: that cannot be honoured must die and say so; silently drawing the old
    #: arrangement and then overwriting its signs afterwards is how a "plan"
    #: ends up not being the thing that was measured.
    strict_sides: bool = False
    #: Favor square headings and do not build arcs out of successive shallow turns.
    orthogonal: bool = False
    stroke_lookahead: bool = False
    diverse_handoffs: bool = False
    keep_ring_windows: bool = False
    local_progress_weight: float = 0.0
    #: Zero-based, half-open edge ranges where net horizontal advance is preferred.
    horizontal_spans: tuple[tuple[int, int], ...] = ()
    horizontal_weight: float = 2.0


def _score(
    occupancy: Occupancy,
    placed: Sequence[tuple[int, Segment]],
    points: Sequence[tuple[float, float]],
    magnitudes: Sequence[float],
    start_index: int,
    total: int,
    options: SkeletonOptions,
) -> tuple[float, dict[str, float]]:
    far = 0
    near = 0
    # The phrase has to be judged against itself as well as against the chart so
    # far: a long coiling phrase crosses its own tail first, and looking only at
    # committed segments let every such tangle score as clean. Adding the whole
    # phrase changes only the candidate's cost - `gap < FAR_MIN_GAP` drops the
    # self-pair and the neighbours.
    scratch = Occupancy()
    scratch.buckets = {key: list(value) for key, value in occupancy.buckets.items()}
    for index, segment in placed:
        scratch.add(index, segment)
    for index, segment in placed:
        for other_index, other in scratch.near(segment):
            if other_index >= index:
                continue  # each pair once, and never a segment against itself
            gap = abs(index - other_index)
            if gap < FAR_MIN_GAP:
                continue
            if _cross(segment, other):
                far += 1
                continue
            distance = min(
                _point_segment_distance((segment[0], segment[1]), (other[0], other[1]), (other[2], other[3])),
                _point_segment_distance((other[0], other[1]), (segment[0], segment[1]), (segment[2], segment[3])),
            )
            if distance < options.near_distance:
                near += 1

    # Radius is checked on the whole drawing so far: too small a radius is the
    # coil this module exists to prevent, too large is a chart that wanders off.
    end_x, end_y = points[-1]
    radius = math.hypot(end_x, end_y)
    target = options.target_spread * math.sqrt(max(total, 1))
    radius_cost = abs(radius - target) * options.radius_weight

    # One enormous straight run scores beautifully on crossings and looks dead.
    # A straight tile is one whose rotation is 180: `magnitude` zero.
    run = 0
    longest = 0
    for offset, index in enumerate(range(start_index, start_index + len(points) - 1)):
        if magnitudes[index] <= 1e-9:
            run += 1
            longest = max(longest, run)
        else:
            run = 0

    cost = (
        options.far_weight * far
        + options.near_weight * near
        + radius_cost
        + options.run_weight * max(0, longest - options.max_run)
    )
    return cost, {"far": far, "near": near, "radius": radius, "run": longest}


def layout(
    slots: Sequence[Slot],
    gaps: Sequence[float],
    *,
    options: SkeletonOptions | None = None,
    bounds: Sequence[tuple[int, int]] | None = None,
) -> tuple[list[int], dict[str, object]]:
    """Return a sign per tile, chosen by placing phrase-sized pieces."""
    options = options or SkeletonOptions()
    count = len(slots)
    magnitudes = [abs(180.0 - slot.rotation) for slot in slots]
    if bounds is None:
        bounds = phrase_bounds(slots, gaps, options.max_phrase)
    if options.mode == "beam":
        return _layout_beam(slots, magnitudes, bounds, options)
    if options.orthogonal:
        raise ValueError("orthogonal layout requires the per-tile beam")

    occupancy = Occupancy()
    # Each beam entry: (cost, x, y, heading, signs, occupancy, Twirl parity, rows)
    beams: list[
        tuple[float, float, float, float, list[int], Occupancy, int, list[dict]]
    ] = [(0.0, 0.0, 0.0, 0.0, [], Occupancy(), 1, [])]

    for phrase_index, (start, end) in enumerate(bounds):
        candidates = []
        for pattern in PATTERNS:
            for flip in (False, True):
                candidates.append((pattern, flip, _draw(magnitudes, start, end, pattern, flip)))
        scored = []
        for pattern, flip, local in candidates:
            # Signed bends this drawing actually makes, one per tile.
            chosen = [
                (1 if pattern[(index - start) % len(pattern)] == "+" else -1) * (-1 if flip else 1)
                for index in range(start, end)
            ]
            for cost_so_far, x, y, heading, signs, occ, parity, report in beams:
                rotated = _rotate(local, heading)
                points = _translate(rotated, x, y)
                segments = _segments(points, start)
                cost, detail = _score(occ, segments, points, magnitudes, start, count, options)
                twirls, parity_after = _twirl_transitions(slots, start, chosen, parity)
                total = cost_so_far + cost + options.twirl_weight * twirls
                scored.append(
                    (total, points, segments, signs, occ, heading, parity_after, detail,
                     pattern, flip, chosen, twirls)
                )
        if not scored:
            break
        scored.sort(key=lambda item: item[0])

        new_beams = []
        for (total, points, segments, signs, occ, heading, parity_after, detail,
             pattern, flip, chosen, twirls) in scored[: options.beam]:
            updated = occ.copy()
            for index, segment in segments:
                updated.add(index, segment)
            end_x, end_y = points[-1]
            last_heading = heading
            for offset in range(start, end):
                last_heading += chosen[offset - start] * magnitudes[offset]
            new_beams.append(
                (
                    total,
                    end_x,
                    end_y,
                    last_heading,
                    signs + chosen,
                    updated,
                    parity_after,
                    report
                    + [
                        {
                            "phrase": phrase_index,
                            "tiles": end - start,
                            "pattern": pattern,
                            "twirls": twirls,
                            "cost": round(detail["far"] * options.far_weight + detail["near"], 2),
                            **{k: round(v, 2) for k, v in detail.items()},
                        }
                    ],
                )
            )
        beams = new_beams

    best = min(beams, key=lambda item: item[0])
    total_twirls = sum(row.get("twirls", 0) for row in best[7])
    return best[4], {
        "mode": "pattern",
        "phrases": len(bounds),
        "cost": round(best[0], 2),
        "twirls": total_twirls,
        "trace": best[7],
    }


def _sign_for(parity: int, rotation: float) -> int:
    """The side a tile has to take to keep the planet on `parity`.

    A rotation below a half turn turns the track the way the planet spins; above
    it, the other way. So for a fixed parity there is exactly one side that is
    free and one that costs a `Twirl` - which is what makes the side a *choice*
    and the parity a *consequence*, per tile.
    """
    return 1 if (rotation <= 180.0 + 1e-9) == (parity > 0) else -1


def _pair_cost(
    segment: Segment,
    index: int,
    hashes: Sequence[Occupancy],
    options: SkeletonOptions,
) -> tuple[int, int, int, int]:
    """(wide crossings, short curls, tiny curls, near misses) for one candidate.

    Counting only the wide crossings made a coil *inside* one gesture free, and
    a beam optimising that number will happily trade a hundred small loops for
    no wide one: on the 1875-tile chart it reached `far 1` with three times the
    total crossings of the phrase planner. Small curls are cheap, not free -
    the reference opening has six of them in thirty-seven tiles - so they are
    priced at a fraction of a wide crossing rather than at zero.
    """
    far = short = tiny = near = 0
    seen: dict[int, Segment] = {}
    for occupancy in hashes:
        for other_index, other in occupancy.near(segment):
            seen[other_index] = other
    ax, ay, bx, by = segment
    for other_index, other in seen.items():
        if other_index >= index:
            continue  # each pair once, never against itself
        gap = index - other_index
        if gap < 2:
            continue
        if options.stroke_lookahead:
            # The sign-only orientation test treats roundoff at shared square
            # corners as crossings and misses overlaps without a shared endpoint.
            cx, cy, dx, dy = other
            eps = 1e-9
            crosses = False
            if (max(ax, bx) + eps >= min(cx, dx) and max(cx, dx) + eps >= min(ax, bx)
                    and max(ay, by) + eps >= min(cy, dy) and max(cy, dy) + eps >= min(ay, by)):
                a, b, c, d = (ax, ay), (bx, by), (cx, cy), (dx, dy)
                crosses = (
                    math.dist(a, c) > eps and math.dist(a, d) > eps
                    and math.dist(b, c) > eps and math.dist(b, d) > eps
                    and _segment_intersection(a, b, c, d, eps) is not None
                )
        else:
            crosses = _cross(segment, other)
        if crosses:
            if gap >= FAR_MIN_GAP:
                far += 1
            elif gap >= 4:
                short += 1
            else:
                tiny += 1
            continue
        if gap < FAR_MIN_GAP:
            continue
        distance = min(
            _point_segment_distance((ax, ay), (other[0], other[1]), (other[2], other[3])),
            _point_segment_distance((other[0], other[1]), (ax, ay), (bx, by)),
        )
        if distance < options.near_distance:
            near += 1
    return far, short, tiny, near


@dataclass
class _State:
    cost: float
    x: float
    y: float
    heading: float
    signs: list[int]
    parity: int
    run: int
    far: int
    near: int
    twirls: int
    occupancy: Occupancy  # everything already committed
    local: Occupancy  # this phrase's own segments
    short: int = 0
    tiny: int = 0
    #: Tiles where the beam had to leave the phrase's plan.
    dev: int = 0
    #: Where this drawing stood, and which way it faced, when the phrase began.
    #: A plan's displacement is a vector in the world frame only for the heading
    #: it was measured at; every other branch has to rotate it.
    origin: tuple[float, float] = (0.0, 0.0)
    origin_heading: float = 0.0
    axis_cost: float = 0.0
    recent_points: tuple[tuple[float, float], ...] = ()
    horizontal_origin: tuple[float, float] = (0.0, 0.0)
    horizontal_cost: float = 0.0


def _rotate_vector(vector: tuple[float, float], degrees: float) -> tuple[float, float]:
    rad = math.radians(degrees)
    cos, sin = math.cos(rad), math.sin(rad)
    return (vector[0] * cos - vector[1] * sin, vector[0] * sin + vector[1] * cos)


def _wrapped_gap(a: float, b: float) -> float:
    """Smallest signed rotation from `b` to `a`, in (-180, 180]."""
    delta = math.fmod(a - b, 360.0)
    if delta > 180.0:
        delta -= 360.0
    elif delta < -180.0:
        delta += 360.0
    return delta


StrokeTarget = tuple[int, tuple[float, ...], float]


def stroke_targets(
    magnitudes: Sequence[float], *, square_runs: bool = False,
    horizontal_spans: Sequence[tuple[int, int]] = (),
) -> dict[int, StrokeTarget]:
    """For each short approach, find headings that preserve its next grid run.

    Keys are the index of the edge yet to be drawn. Offsets are optimistic:
    the actual search still checks parity, motif phase, geometry and pinned sides.
    """
    count = len(magnitudes)
    targets: dict[int, StrokeTarget] = {}

    def on_grid(i: int) -> bool:
        return magnitudes[i] <= 1e-6 or (square_runs and abs(magnitudes[i] - 90.0) <= 1e-6)

    index = 0
    while index < count:
        if not on_grid(index):
            index += 1
            continue
        start = index
        while index < count and on_grid(index):
            index += 1
        # Include the entry edge and exclude the final heading without an edge.
        length = min(count - start, index - start + 1)
        if length < 4:
            continue
        offsets = (0.0,)
        targets[start] = (length, offsets, 90.0)
        # A long grid figure inherits its phase from the entire approach, not
        # just the last few turns. Work backwards modulo 90, stopping before
        # dense/unquantised rhythms make the optimistic offset set too large.
        reach = 128 if square_runs and length >= 8 else 3
        for edge in range(start - 1, max(-1, start - reach - 1), -1):
            turn = magnitudes[edge]
            if not square_runs and turn <= 1e-6:
                break
            digits = 6 if square_runs else 8
            offsets = tuple(sorted({round((offset + sign * turn) % 90.0, digits)
                                    % (90.0 if square_runs else 360.0)
                                    for offset in offsets for sign in (-1, 1)}))
            if square_runs and len(offsets) > 256:
                break
            if square_runs:
                targets.setdefault(edge, (length, offsets, 90.0))
            else:
                targets[edge] = (length, offsets, 90.0)
    for start, end in reversed(horizontal_spans):
        # A straight line cannot reorient itself once drawn. Aim for either
        # horizontal heading before it starts, distinguishing 90 from 180.
        if any(turn > 1e-6 for turn in magnitudes[start:end - 1]):
            continue
        offsets = (0.0,)
        for edge in range(start, max(-1, start - 129), -1):
            if edge != start:
                turn = magnitudes[edge]
                offsets = tuple(sorted({round((offset + sign * turn) % 180.0, 6) % 180.0
                                        for offset in offsets for sign in (-1, 1)}))
                if len(offsets) > 256:
                    break
            targets[edge] = (end - start, offsets, 180.0)
    return targets


def stroke_error(target: StrokeTarget | None, heading: float) -> float:
    if target is None:
        return 0.0
    length, offsets, period = target
    return min(8, length) * min(abs(math.remainder(heading + offset, period)) for offset in offsets) / 45.0


def _grow_phrase(
    beams: Sequence[_State],
    start: int,
    end: int,
    count: int,
    magnitudes: Sequence[float],
    slots: Sequence[Slot],
    options: SkeletonOptions,
    plan: object | None = None,
    *,
    targets: dict[int, StrokeTarget] | None = None,
) -> list[_State]:
    """Run the per-tile beam over one phrase, honouring `plan` if given."""
    for state in beams:
        state.local = Occupancy()
    blueprint = options.use_blueprint and plan is not None and getattr(plan, "flips", None) is not None
    flips = tuple(getattr(plan, "flips", ())) if blueprint else ()
    offset = (
        getattr(plan, "offset", None) if plan is not None and not blueprint else None
    )
    reference_heading = beams[0].heading if beams else 0.0
    if targets is None:
        targets = (stroke_targets(magnitudes, square_runs=bool(options.local_progress_weight),
                                  horizontal_spans=options.horizontal_spans)
                   if options.stroke_lookahead or options.horizontal_spans else {})
    horizontal_starts = {edge: left for left, right in options.horizontal_spans
                         for edge in range(max(start, left), min(end, right))}

    for index in range(start, end):
        magnitude = magnitudes[index]
        rotation = slots[index].rotation
        following = index + 1
        third_shallow = options.orthogonal and index >= 2 and all(
            shallow_turn(magnitudes[i]) for i in range(index - 2, index + 1)
        )
        expanded = []
        for state in beams:
            # The move this tile makes heads where earlier turns pointed it;
            # this tile decides where the *next* one goes.
            ex = state.x + math.cos(math.radians(state.heading))
            ey = state.y + math.sin(math.radians(state.heading))
            horizontal_origin = state.horizontal_origin
            horizontal_delta = 0.0
            if index in horizontal_starts:
                if index == horizontal_starts[index]:
                    horizontal_origin = (state.x, state.y)
                ox, oy = horizontal_origin
                horizontal_delta = (1 - abs(ex - ox) + abs(state.x - ox)
                                    + abs(ey - oy) - abs(state.y - oy))
            local_cost = 0.0
            if options.local_progress_weight:
                for span in LOCAL_PROGRESS_SPANS:
                    if len(state.recent_points) >= span - 1:
                        px, py = state.recent_points[-(span - 1)]
                        progress = math.hypot(ex - px, ey - py) / span
                        local_cost += max(0.0, 0.55 - progress) ** 2
            run = state.run + 1 if magnitude <= 1e-9 else 0
            branches = (
                ((state.parity, 0), (-state.parity, 1))
                if magnitude > 1e-9
                else ((state.parity, 0),)
            )
            forced = options.forced_patterns.get(start)
            allowed = branches
            if forced and magnitude > 1e-9:
                wanted = 1 if forced[(index - start) % len(forced)] == "+" else -1
                kept = tuple(
                    (parity_after, twirl)
                    for parity_after, twirl in branches
                    if _sign_for(parity_after, rotation) == wanted
                )
                if kept:
                    allowed = kept
                elif options.strict_sides:
                    continue
            pinned = options.forced_signs.get(index)
            if pinned is not None and magnitude > 1e-9:
                kept = tuple(
                    (parity_after, twirl)
                    for parity_after, twirl in allowed
                    if _sign_for(parity_after, rotation) == pinned
                )
                if kept:
                    allowed = kept
                elif options.strict_sides:
                    # This prefix cannot turn the way the section plan asks at
                    # this tile. Kill the branch; the caller counts the death as
                    # a rejection, which is the honest outcome.
                    continue
            for parity_after, twirl in allowed:
                sign = _sign_for(parity_after, rotation) if magnitude > 1e-9 else 1
                if index in options.alternate_at:
                    expected = -state.signs[-1]
                    if magnitude <= 1e-9:
                        sign = expected  # Keep phase through a near-straight tile.
                    elif sign != expected:
                        continue
                if third_shallow and state.signs[-2] == state.signs[-1] == sign:
                    continue
                heading = state.heading + sign * magnitude
                far = short = tiny = near = 0
                axis_cost = state.axis_cost
                if following < count:
                    if options.orthogonal:
                        # Price the edge the turn controls. Straight tails then
                        # pay for every slanted edge, including across windows.
                        weight = 3.0 if magnitudes[following] <= 1e-6 else 1.0
                        axis_cost += weight * axis_error(heading) / 45.0
                    nx = ex + math.cos(math.radians(heading))
                    ny = ey + math.sin(math.radians(heading))
                    far, short, tiny, near = _pair_cost(
                        (ex, ey, nx, ny),
                        following,
                        (state.occupancy, state.local),
                        options,
                    )
                total = (
                    state.cost
                    + options.far_weight * far
                    + options.short_weight * short
                    + options.tiny_weight * tiny
                    + options.near_weight * near
                    + options.twirl_weight * twirl
                    + options.run_weight * max(0, run - options.max_run)
                    + 1.5 * (axis_cost - state.axis_cost)
                    + options.local_progress_weight * local_cost
                    + options.horizontal_weight * horizontal_delta
                )
                if offset is not None:
                    # The landing, in this branch's frame. Paid as a potential,
                    # per tile: a step that shortens the distance costs less.
                    # Charging it only at the end ranks six finished drawings but
                    # never steers one, so the beam went wherever it was going
                    # and the trials missed by 18 to 40 units.
                    turn = state.origin_heading - reference_heading
                    ox, oy = _rotate_vector(offset, turn)
                    own = (state.origin[0] + ox, state.origin[1] + oy)
                    total += options.anchor_weight * (
                        math.dist((ex, ey), own) - math.dist((state.x, state.y), own)
                    )
                deviation = state.dev
                if blueprint:
                    # The plan is "stay on the free side, except drop it here and
                    # here". Interpreted against this branch's own parity, so
                    # following it costs no Twirls; interpreted as absolute turns
                    # it cost 349 of them on 646 tiles, which was a property of
                    # the encoding and not of the drawing.
                    expected = _sign_for(state.parity, rotation) if magnitude > 1e-9 else 0
                    if (index - start) in flips:
                        expected = -expected
                    off = 0.0 if expected == sign else (magnitude / 45.0)
                    total += options.heading_weight * off
                    if off > 1e-9:
                        deviation += 1
                expanded.append(
                    (total, state, ex, ey, heading, sign, parity_after, run,
                     far, short, tiny, near, twirl, deviation, axis_cost,
                     horizontal_origin, state.horizontal_cost + horizontal_delta)
                )

        if not expanded:
            break
        # Keep the cheapest, but not six drawings that all leave in the same
        # direction: the next phrase inherits the heading, so two states with
        # the same exit heading are the same decision twice.
        target = targets.get(following)
        if target:
            if options.local_progress_weight or target[2] == 180.0:
                # An exact grid entrance must survive even next to a cheaper
                # landing a few degrees off. Every edge of the run inherits it.
                expanded.sort(key=lambda item: (
                    item[8], stroke_error(target, item[4]) > 1e-6, item[0] + stroke_error(target, item[4]),
                ))
            else:
                expanded.sort(key=lambda item: item[0] + stroke_error(target, item[4]))
        else:
            expanded.sort(key=lambda item: item[0])
        heads: set[int] = set()
        kept = []
        for entry in expanded:
            key = int(round((entry[4] % 360.0) / 45.0)) % 8
            if key in heads:
                continue
            heads.add(key)
            kept.append(entry)
            if len(kept) >= options.beam:
                break
        if len(kept) < options.beam:
            taken = {id(entry) for entry in kept}
            for entry in expanded:
                if len(kept) >= options.beam:
                    break
                if id(entry) not in taken:
                    kept.append(entry)

        nxt = []
        for (total, state, ex, ey, heading, sign, parity_after, run,
             far, short, tiny, near, twirl, deviation, axis_cost, horizontal_origin, horizontal_cost) in kept:
            local = state.local.copy()
            local.add(index, (state.x, state.y, ex, ey))
            origin = (state.x, state.y) if index == start else state.origin
            origin_heading = state.heading if index == start else state.origin_heading
            nxt.append(
                _State(
                    total, ex, ey, heading, state.signs + [sign], parity_after,
                    run, state.far + far, state.near + near, state.twirls + twirl,
                    state.occupancy, local, state.short + short, state.tiny + tiny,
                    deviation, origin, origin_heading, axis_cost,
                    (state.recent_points + ((state.x, state.y),))[-(LOCAL_PROGRESS_SPANS[-1] - 1):]
                    if options.local_progress_weight else (),
                    horizontal_origin, horizontal_cost,
                )
            )
        beams = nxt
    # A prefix that could not fill the phrase cannot be turned into a route: the
    # route reads one sign per tile. Returning it short used to surface as an
    # IndexError far from the cause; a plan that dies here is a rejection.
    return [state for state in beams if len(state.signs) >= end]


def _close_phrase(
    beams: Sequence[_State],
    options: SkeletonOptions,
    target: float,
    plan: object | None = None,
) -> list[_State]:
    """Price the landing, then keep the best few. Does not commit to the canvas."""
    for state in beams:
        radius = math.hypot(state.x, state.y)
        state.cost += abs(radius - target) * options.radius_weight
        if plan is not None:
            # The landing was already paid for as a potential while the phrase
            # was drawn, so only the handover heading is settled here.
            state.cost += (
                options.exit_weight * abs(_wrapped_gap(state.heading, plan.exit)) / 45.0
            )
    beams = sorted(beams, key=lambda state: state.cost)
    return beams[: options.beam]


def _commit(states: Sequence[_State]) -> list[_State]:
    """Merge each surviving phrase drawing into its own occupancy."""
    for state in states:
        merged = state.occupancy.copy()
        for key, value in state.local.buckets.items():
            merged.buckets.setdefault(key, []).extend(value)
        state.occupancy = merged
        state.local = Occupancy()
    return list(states)


def _layout_beam(
    slots: Sequence[Slot],
    magnitudes: Sequence[float],
    bounds: Sequence[tuple[int, int]],
    options: SkeletonOptions,
) -> tuple[list[int], dict[str, object]]:
    """Choose the side tile by tile, carrying a handful of drawings forward.

    The phrase patterns are eight fixed shapes per phrase. Their ceiling is the
    shape, not the search: with the rhythm fixed, a phrase whose 45-family turns
    all happen to disagree with the parity it inherited needs a `Twirl` at every
    one of them, and no pattern can avoid that because the pattern does not know
    the parity. A beam does - it carries the parity as state, and at each tile
    it offers exactly two futures: keep the parity (the free side) or spend one
    `Twirl` and take the other.

    Scoring is on the segment the choice actually moves. ADOFAI reads a move's
    rotation off the tile it arrives on, so a tile's bend lands on the vertex
    after its own segment, and the segment a left/right choice decides is the
    *next* one. Each candidate is measured against the chart already drawn and
    against the phrase's own tail, so a coil inside one phrase is priced the
    same as one that reaches back a hundred tiles.
    """
    count = len(slots)
    target = options.target_spread * math.sqrt(max(count, 1))
    occupancy = Occupancy()
    beams: list[_State] = [_State(0.0, 0.0, 0.0, 0.0, [], 1, 0, 0, 0, 0, occupancy, Occupancy())]
    trace: list[dict[str, float]] = []
    twirls_before = 0

    for phrase_index, (start, end) in enumerate(bounds):
        plan = options.plans[phrase_index] if options.plans else None
        beams = _grow_phrase(beams, start, end, count, magnitudes, slots, options, plan)
        if not beams:
            break
        beams = _close_phrase(beams, options, target, plan)
        beams = _commit(beams)

        best = beams[0]
        trace.append(
            {
                "phrase": phrase_index,
                "tiles": end - start,
                "twirls": best.twirls - twirls_before,
                "far": best.far,
                "short": best.short,
                "tiny": best.tiny,
                "near": best.near,
                "heading": round(best.heading % 360.0, 2),
                "cost": round(best.cost, 2),
            }
        )
        twirls_before = best.twirls

    if not beams:
        if options.orthogonal:
            raise ValueError("no orthogonal beam route fits the current rhythm and side constraints")
        return [1] * count, {"mode": "beam", "phrases": len(bounds), "twirls": 0}
    best = min(beams, key=lambda state: state.cost)
    return best.signs, {
        "mode": "beam",
        "phrases": len(bounds),
        "cost": round(best.cost, 2),
        "twirls": best.twirls,
        "far": best.far,
        "short": best.short,
        "tiny": best.tiny,
        "near": best.near,
        "trace": trace,
    }


__all__ = [
    "Occupancy",
    "PATTERNS",
    "SkeletonOptions",
    "layout",
    "phrase_bounds",
]
