"""Build complete, clearance-checked section routes before seating them.

Each template begins facing east in its own coordinate frame. A section's
tempo, sides and footprint are immutable during placement. The next template
is rotated and translated from the previous one's actual exit, never snapped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .geometry import shallow_turn
from .grid import Slot
from .seat_routes import CHAIN_RADIUS_FLOOR, radius_target
from .segment import motif_continuations, steady_runs
from .speedplan import MAX_PLAY_ROTATION, _candidate_bpms

CORNER_CLEARANCE = .29
TRACK_CLEARANCE = .42
TILE_INSET = .08
TILE_HALF_WIDTH = .21


def horizontal_landing(dx: float, dy: float, length: int) -> bool:
    return abs(dx) >= max(length * .28, abs(dy) * 1.2)


@dataclass(frozen=True)
class SectionRoute:
    bpm: float
    signs: tuple[int, ...]
    points: np.ndarray
    exit_quarter: int
    cost: float
    entry_parity: int = 0  # zero means the section is entirely straight
    exit_parity: int = 0
    internal_twirls: int = 0


def _point_distance_sq(point, a, b):
    vector = b - a
    length_sq = np.sum(vector * vector, axis=-1)
    projection = np.sum((point - a) * vector, axis=-1)
    fraction = np.clip(projection / np.maximum(length_sq, 1e-12), 0, 1)
    delta = point - a - fraction[..., None] * vector
    return np.sum(delta * delta, axis=-1)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _too_close(a, b, c, d, clearance):
    # Test proper intersections as well as the four endpoint projections;
    # endpoint distances alone miss an intersection in the middle of a tile.
    ab, cd = b - a, d - c
    x, y = _cross(ab, c - a), _cross(ab, d - a)
    u, v = _cross(cd, a - c), _cross(cd, b - c)
    crossing = (x * y < -1e-14) & (u * v < -1e-14)
    distance = np.minimum.reduce([
        _point_distance_sq(a, c, d), _point_distance_sq(b, c, d),
        _point_distance_sq(c, a, b), _point_distance_sq(d, a, b),
    ])
    return crossing | (distance < clearance ** 2 - 1e-9)


def _strip_overlaps(a, b, c, d):
    """Separating-axis test for the inset rectangular tile-face proxy."""
    first, second = b - a, d - c
    first_length = np.linalg.norm(first, axis=-1)
    second_length = np.linalg.norm(second, axis=-1)
    u = first / np.maximum(first_length[..., None], 1e-12)
    v = second / np.maximum(second_length[..., None], 1e-12)
    p = np.stack((-u[..., 1], u[..., 0]), axis=-1)
    q = np.stack((-v[..., 1], v[..., 0]), axis=-1)
    half_length = .5 - TILE_INSET
    delta = (c + d - a - b) * .5
    overlap = (first_length > 1e-9) & (second_length > 1e-9)
    for axis in (u, p, v, q):
        dot = lambda vector: np.sum(axis * vector, axis=-1)
        reach = (half_length * (first_length * abs(dot(u)) + second_length * abs(dot(v)))
                 + TILE_HALF_WIDTH * (abs(dot(p)) + abs(dot(q))))
        overlap &= abs(dot(delta)) < reach - 1e-9
    return overlap


def tile_overlap_pairs(points):
    """Nonconsecutive edges whose inset tile strips overlap by positive area."""
    points = np.asarray(points, dtype=float)
    nearby = np.asarray(clearance_pairs(points, 2 * TILE_HALF_WIDTH + 1e-7))
    if not nearby.size:
        return []
    first, second = nearby.T
    overlaps = _strip_overlaps(points[first], points[first + 1], points[second], points[second + 1])
    return [tuple(map(int, pair)) for pair in nearby[overlaps]]


def clearance_pairs(points, clearance: float, *, min_gap: int = 2) -> list[tuple[int, int]]:
    """Centerline-tube clearance proxy, including shared endpoints and foldbacks."""
    points = np.asarray(points, dtype=float)
    pairs = []
    for index in range(min_gap, len(points) - 1):
        start, end = points[index:index + 2]
        count = index - min_gap + 1
        a, b = points[:count], points[1:count + 1]
        nearby = np.flatnonzero(
            ((np.maximum(a, b) >= np.minimum(start, end) - clearance)
             & (np.minimum(a, b) <= np.maximum(start, end) + clearance)).all(axis=-1)
        )
        hits = _too_close(start, end, a[nearby], b[nearby], clearance)
        pairs.extend((int(other), index) for other in nearby[hits])
    return pairs


def section_routes(gaps, base_bpm, *, alternate_at=frozenset(), clearance=CORNER_CLEARANCE, width=80,
                   extra_bpms=(), long_clearance=TRACK_CLEARANCE, require_16_advance=False,
                   twirl_weight=None) -> list[SectionRoute]:
    """Search exact side sequences with a hard square exit and local clearance."""
    gaps = np.asarray(gaps, dtype=float)
    count = len(gaps)
    if not count:
        return []
    tempos = sorted({*(_candidate_bpms(list(gaps), base_bpm)), *extra_bpms})
    unique = []
    for bpm in tempos:
        if not unique or bpm > unique[-1] * (1 + 1e-7):
            unique.append(bpm)
    routes = []
    # Fixed-point headings are used only for finding legal tail phases. The
    # returned turn signs and tempo encode the original unrounded intervals.
    step = 10000
    full_turn = 360 * step
    quarter = 90 * step
    for bpm in unique:
        rotations = gaps * (0.003 * bpm)
        if rotations.min() <= 1e-6 or rotations.max() > MAX_PLAY_ROTATION + 1e-7:
            continue
        bends = np.abs(180 - rotations)
        discrete = np.rint(bends * step).astype(int)
        if np.max(np.abs(discrete - bends * step)) > 0.002:
            # This bounded solver does not enumerate non-lattice tempi.
            continue
        tail = [[set(), set()] for _ in range(count + 1)]
        tail[-1] = [set(range(0, full_turn, quarter)), set(range(0, full_turn, quarter))]
        for index in range(count - 1, -1, -1):
            for previous in (0, 1):
                sides = (1 - previous,) if index in alternate_at else (0, 1)
                tail[index][previous] = {
                    (heading - (2 * side - 1) * discrete[index]) % full_turn
                    for side in sides for heading in tail[index + 1][side]
                }
            if max(map(len, tail[index])) > 2048:
                break
        if 0 not in tail[0][1]:
            continue

        points = np.zeros((1, 1, 2))
        headings = np.zeros(1, dtype=int)
        costs = np.zeros(1)
        hand = np.ones(1, dtype=int)
        parity = np.full(1, 1 if twirl_weight is None else 0, dtype=int)
        signs = np.zeros((1, 0), dtype=int)
        for index, bend in enumerate(discrete):
            theta = headings * math.tau / full_turn
            a = points[:, -1]
            b = a + np.column_stack((np.cos(theta), np.sin(theta)))
            keep = np.ones(len(a), dtype=bool)
            if index >= 2:
                separation = np.full(index - 1, long_clearance)
                separation[-2:] = clearance  # the same corner gesture
                keep &= ~_too_close(a[:, None], b[:, None], points[:, :-2], points[:, 1:-1], separation).any(axis=1)
                # With the default distant-edge clearance, a face overlap can
                # only be in the last two nonconsecutive edges.
                first = index - 3 if long_clearance >= 2 * TILE_HALF_WIDTH else 0
                first = max(0, first)
                keep &= ~_strip_overlaps(a[:, None], b[:, None],
                                         points[:, first:-2], points[:, first + 1:-1]).any(axis=1)
            if index >= 7:
                # A legal route still has to leave the space it just used.
                keep &= np.linalg.norm(b - points[:, -8], axis=1) >= 1.6 - 1e-8
            if require_16_advance and index >= 15:
                keep &= np.linalg.norm(b - points[:, -16], axis=1) >= 4 - 1e-9
            parents = np.repeat(np.flatnonzero(keep), 2)
            sides = np.tile([-1, 1], len(parents) // 2)
            legal = np.ones(len(parents), dtype=bool)
            if index in alternate_at:
                legal &= sides == -hand[parents]
            elif not bend:
                legal &= sides == hand[parents]
            if index >= 2 and all(0 < value < quarter for value in discrete[index - 2:index + 1]):
                legal &= ~((sides == signs[parents, -1]) & (sides == signs[parents, -2]))
            exits = (headings[parents] + sides * bend) % full_turn
            legal &= np.fromiter((h in tail[index + 1][int(side > 0)] for h, side in zip(exits, sides)), bool, len(sides))
            parents, sides, exits = parents[legal], sides[legal], exits[legal]
            if not len(parents):
                break
            new_parity = sides * (1 if rotations[index] <= 180 else -1) if bend else parity[parents]
            dx = b[parents, 0] - a[parents, 0]
            axis_gap = np.minimum(headings[parents] % quarter, -headings[parents] % quarter) / step
            # Section order is driven by progress along its lane. Axis and
            # encoding costs choose among already feasible partial shapes.
            switched = new_parity != parity[parents]
            if twirl_weight is not None:
                switched &= parity[parents] != 0  # price the entry switch at placement
            new_cost = costs[parents] + (1 - dx) + axis_gap / 45 + (
                .12 if twirl_weight is None else twirl_weight
            ) * switched
            if index >= 7:
                new_cost += np.maximum(0, 3.8 - (b[parents, 0] - points[parents, -8, 0])) * .25
            order = np.argsort(new_cost, kind="stable")
            used = set()
            selected = []
            for k in order:
                x, y = b[parents[k]]
                key = (exits[k], new_parity[k], sides[k], round(x * 2), round(y * 2))
                if key not in used:
                    used.add(key)
                    selected.append(k)
                    if len(selected) >= width:
                        break
            parents = parents[selected]
            points = np.concatenate((points[parents], b[parents, None]), axis=1)
            headings, costs = exits[selected], new_cost[selected]
            hand, parity = sides[selected], new_parity[selected]
            signs = np.column_stack((signs[parents], hand))
        else:
            exits_used = {}
            for index in np.argsort(costs, kind="stable"):
                exit_quarter = int(headings[index] // quarter)
                if exits_used.get(exit_quarter, 0) >= 3:
                    continue
                path = points[index]
                if path[-1, 0] < min(count * .25, 6) or abs(path[-1, 1]) > path[-1, 0] + 1e-8:
                    continue
                # Do not pass numerical lattice error across a real seam.
                turns = signs[index] * bends
                exact_exit = float(np.sum(turns))
                if abs(math.remainder(exact_exit, 90)) > 1e-7:
                    continue
                exits_used[exit_quarter] = exits_used.get(exit_quarter, 0) + 1
                headings_exact = np.radians(np.r_[0, np.cumsum(turns[:-1])])
                offsets = np.column_stack((np.cos(headings_exact), np.sin(headings_exact)))
                path = np.vstack((np.zeros((1, 2)), np.cumsum(offsets, axis=0)))
                active = bends > 1e-9
                required = signs[index, active] * np.where(rotations[active] > 180 + 1e-9, -1, 1)
                routes.append(SectionRoute(
                    float(bpm), tuple(map(int, signs[index])), path, exit_quarter, float(costs[index]),
                    int(required[0]) if len(required) else 0, int(required[-1]) if len(required) else 0,
                    int(np.count_nonzero(required[1:] != required[:-1])),
                ))
    return sorted(routes, key=lambda route: route.cost)


def route_slots(route: SectionRoute, gaps, base_bpm) -> list[Slot]:
    return [Slot(gap * (0.003 * route.bpm), multiplier=route.bpm / base_bpm) for gap in gaps]


@dataclass(frozen=True)
class _Landing:
    points: np.ndarray
    quarter: int
    cost: float
    routes: tuple[SectionRoute, ...] = ()
    turns: tuple[float, ...] = ()
    parity: int = 0
    twirls: int = 0


def _fits(prefix, part, clearance, long_clearance, require_16_advance):
    """Check the full seam and the occupied part of the canvas."""
    margin = max(long_clearance, 2 * TILE_HALF_WIDTH)
    low, high = part.min(axis=0) - margin, part.max(axis=0) + margin
    a, b = prefix[:-1], prefix[1:]
    nearby = np.flatnonzero(((np.maximum(a, b) >= low) & (np.minimum(a, b) <= high)).all(axis=-1))
    if len(nearby):
        a, b = a[nearby], b[nearby]
        left, right = part[:-1, None], part[1:, None]
        box = ((np.maximum(a, b) >= np.minimum(left, right) - margin)
               & (np.minimum(a, b) <= np.maximum(left, right) + margin)).all(axis=-1)
        box[0, nearby == len(prefix) - 2] = False  # joined, consecutive edges
        new, old = np.nonzero(box)
        gap = len(prefix) - 1 + new - nearby[old]
        separation = np.where(gap < 4, clearance, long_clearance)
        if _too_close(part[new], part[new + 1], a[old], b[old], separation).any():
            return False
        local = separation < 2 * TILE_HALF_WIDTH
        if _strip_overlaps(part[new[local]], part[new[local] + 1], a[old[local]], b[old[local]]).any():
            return False
    spans = [(8, 1.6 - 1e-8)]
    if require_16_advance:
        spans.append((16, 4 - 1e-9))
    for span, minimum in spans:
        seam = np.vstack((prefix[-span:-1], part[:span]))
        if (np.linalg.norm(seam[span:] - seam[:-span], axis=1) < minimum).any():
            return False
    return True


def lay_sections(gaps: Sequence[float], base_bpm: float, pieces: Sequence[Sequence[int]], *,
                 width: int = 120, chain: int = 42, clearance: float = CORNER_CLEARANCE,
                 long_clearance: float = TRACK_CLEARANCE, require_16_advance: bool = False,
                 horizontal_spans: Sequence[tuple[int, int]] = (),
                 preferred_bpms: Sequence[float] = (), twirl_weight: float | None = None,
                 ) -> tuple[list[Slot], list[int], dict]:
    """Seat immutable routes around the outside; report the first unseatable section."""
    count = len(gaps)
    if width < 1 or chain < 1 or not 0 < clearance <= long_clearance < 1:
        raise ValueError("expected positive search widths and 0 < clearance <= long clearance < 1")
    if (not count or not pieces or pieces[0][0] != 0 or pieces[-1][1] != count
            or any(start >= end for start, end in pieces)
            or any(left[1] != right[0] for left, right in zip(pieces, pieces[1:]))):
        raise ValueError("sections must partition the hit intervals")
    if any(not 0 <= start < end <= count for start, end in horizontal_spans):
        raise ValueError("horizontal spans must be within the hit intervals")
    if preferred_bpms and len(preferred_bpms) != len(pieces):
        raise ValueError("expected one preferred BPM per section")
    if twirl_weight is not None and (not math.isfinite(twirl_weight) or twirl_weight < 0):
        raise ValueError("twirl weight must be finite and nonnegative")
    fronts = [_Landing(np.zeros((1, 2)), 0, 0.0)]
    rotations = np.array([[[1, 0], [0, 1]], [[0, 1], [-1, 0]],
                          [[-1, 0], [0, -1]], [[0, -1], [1, 0]]])
    protected = motif_continuations(steady_runs(gaps))
    if any(start in protected for start, _ in pieces):
        raise ValueError("a section boundary splits a steady motif")
    for section, (start, end) in enumerate(pieces):
        sub = gaps[start:end]
        alternate = frozenset(i - start for i in protected if start < i < end)
        # A small family of exact tempos beyond the common-gap proposals lets
        # a mixed rhythm close its heading phase without needing a seam edit.
        extras = [base_bpm * ratio for ratio in (6/5, 8/5, 5/3, 8/3, 16/5, 10/3)]
        if len(sub) <= 24 and max(sub) > min(sub) * 1.01:
            # Short mixed connectors need a right-angle exit even when their
            # most frequent intervals only suggest straight-through tempi.
            extras.extend(base_bpm * ratio for ratio in (3, 5, 6))
        if preferred_bpms:
            extras.append(preferred_bpms[section])
        routes = section_routes(sub, base_bpm, width=width, clearance=clearance, long_clearance=long_clearance,
                                 alternate_at=alternate, extra_bpms=extras, require_16_advance=require_16_advance,
                                 twirl_weight=twirl_weight)
        if not routes:
            return [], [], {"first_unseated": start + 1, "last_edge": end, "reason": "no clear square-exit template"}
        bends = {route.bpm: np.abs(180 - np.asarray(sub) * .003 * route.bpm) for route in routes}
        uniform = max(sub) - min(sub) < 1e-7
        alternatives = {}
        # A coarse route guide leaves space for the return leg. It never
        # changes the heading or takes precedence over a clear landing.
        edge_share = (start + end) / (2 * count)
        preferred_direction = (0 if edge_share < .23 else 1 if edge_share < .30 else
                               2 if edge_share < .58 else 3 if edge_share < .69 else 0)
        templates = [(route, tuple(float(sign * bend) for sign, bend in zip(route.signs, bends[route.bpm])))
                     for route in routes]
        for prefix in fronts:
            for route, turns in templates:
                seam = prefix.turns + turns[:2]
                if any(all(shallow_turn(abs(turn)) and turn * sign > 0 for turn in seam[i:i + 3])
                       for i in range(len(seam) - 2) for sign in (-1, 1)):
                    continue
                part = route.points @ rotations[prefix.quarter] + prefix.points[-1]
                direction_cost = 0.0
                direction_ok = True
                for left, right in horizontal_spans:
                    if start >= right or end <= left:
                        continue
                    origin = prefix.points[left] if left < start else part[left - start]
                    dx, dy = part[min(end, right) - start] - origin
                    if end >= right and not horizontal_landing(dx, dy, right - left):
                        direction_ok = False
                        break
                    old_dx, old_dy = part[0] - origin if left < start else (0.0, 0.0)
                    direction_cost += abs(dy) - abs(dx) - abs(old_dy) + abs(old_dx)
                if not direction_ok:
                    continue
                if not _fits(prefix.points, part, clearance, long_clearance, require_16_advance):
                    continue
                quarter = (prefix.quarter + route.exit_quarter) % 4
                displacement = part[-1] - part[0]
                projected = float(displacement @ rotations[preferred_direction, 0])
                ring_miss = sum(max(0.0, CHAIN_RADIUS_FLOOR * radius_target(i, count)
                                    - np.linalg.norm(part[min(i + 95, end - 1) - start]))
                                for i in range(start, end, 96))
                radial_change = float(np.linalg.norm(part[-1]) - np.linalg.norm(part[0]))
                cost = (prefix.cost + route.cost + .45 * (end - start - projected) + .55 * direction_cost
                        + .95 * ring_miss - .13 * radial_change)
                if uniform and end - start >= 24:
                    cost += .85 * (end - start - abs(displacement[0]))
                if prefix.routes:
                    cost += 2 * abs(math.log2(route.bpm / prefix.routes[-1].bpm))
                x, y = part[-1]
                entry_switch = bool(prefix.parity and route.entry_parity and prefix.parity != route.entry_parity)
                parity = route.exit_parity or prefix.parity
                twirls = prefix.twirls + route.internal_twirls + entry_switch
                key = (quarter, round(x / 5), round(y / 5), route.signs[-1])
                if twirl_weight is not None:
                    cost += twirl_weight * entry_switch
                    key += (parity,)
                incumbent = alternatives.get(key)
                if incumbent is None or cost < incumbent.cost:
                    alternatives[key] = _Landing(np.vstack((prefix.points, part[1:])), quarter, cost,
                                                 prefix.routes + (route,), (prefix.turns + turns)[-2:], parity, twirls)
        fronts = sorted(alternatives.values(), key=lambda state: state.cost)[:chain]
        if not fronts:
            return [], [], {"first_unseated": start + 1, "last_edge": end, "reason": "no clear compatible landing"}
    best = fronts[0]
    slots = [slot for (start, end), route in zip(pieces, best.routes)
             for slot in route_slots(route, gaps[start:end], base_bpm)]
    return slots, [sign for route in best.routes for sign in route.signs], {
        "bpms": [route.bpm for route in best.routes],
        "exit_quarters": [route.exit_quarter for route in best.routes],
        "parity_switches_after_first_bend": best.twirls,
    }
