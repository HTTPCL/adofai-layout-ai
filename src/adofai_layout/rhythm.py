"""Turn a list of hit timestamps into an importable chart.

The input is what an onset detector or a video editor produces: absolute times
(milliseconds) of the moments that must be played. Nothing about direction is
given, so the job splits in two:

1. **Rhythm is fixed.** ADOFAI relates a tile's duration to its rotation:

       dt_ms = rotation_deg * 1000 / (3 * bpm)

   so every gap dictates the rotation of its tile. At 170 BPM this is the
   familiar table: an eighth note is 90 degrees, a sixteenth 45, a quarter 180.

2. **Direction is free.** `rotation = 180 - (angle[i] - angle[i-1])`, and a
   `Twirl` flips the sign convention. A left turn and a right turn of the same
   size therefore take the same time once Twirl parity is compensated, which is
   exactly what `reshape.flip_ranges` does. That is why the direction search can
   run here without touching the rhythm.

Two mechanisms exist for the leftover time, and they are not interchangeable:

* **Pause Tiles** (`Pause`, `duration` in beats, one beat = the time of a 180
  degree tile) freeze the planet on a floor. They never change rotation, so the
  angle stays free. This is what a musical silence should use.
* **SetSpeed** changes the effective BPM. It is the only way to make a tile
  *shorter* than the base tempo allows (a dense run of 32nd notes), and it must
  be used sparingly or the speed curve becomes unplayable.

`build_from_ticks` uses only angles and speed (no pauses): exact, but it forces
extreme tempos on long silences. `build_with_pause` keeps the tempo fixed and
fills the excess with pauses, then picks each direction by measuring how far the
new segment stays from the ones already placed.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from . import grid, segment, speedplan
from .geometry import heading_deltas, track_points


def _skeleton():
    """Imported late: `skeleton` imports `untangle`, which imports this module."""
    from . import skeleton

    return skeleton
from .grid import DEFAULT_ROTATIONS
from .model import Chart
from .settings import default_settings
from .timing import simulate_times

# Rotation has a cliff at 360 degrees: the timing model normalises
# `fmod(rotation, 360)` and a value a hair under 360 rounds to 0, silently
# turning a 1.4 second tile into a zero-length one. Keep every target well below.
ROTATION_LIMIT = 300.0
MAX_SECTION_SNAP_MS = 0.0005


def read_ticks(path: str | Path) -> list[float]:
    """Read one number per line (milliseconds), preserving order."""
    text = Path(path).read_text(encoding="utf-8-sig")
    ticks: list[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        ticks.append(float(line))
    if len(ticks) < 2:
        raise ValueError("need at least two timestamps")
    for a, b in zip(ticks, ticks[1:]):
        if b <= a:
            raise ValueError("timestamps must be strictly increasing")
    return ticks


def infer_grid(
    ticks: list[float],
    *,
    min_bpm: float = 60.0,
    max_bpm: float = 400.0,
    subdivisions: tuple[int, ...] = (4, 8, 16, 32),
) -> dict[str, Any]:
    """Pick the tempo whose subdivision grid explains the gaps best.

    Scored by the mean squared distance from each gap to the nearest grid line,
    so a wrong tempo cannot win by using a fine enough grid. Ties go to the
    coarser subdivision.
    """
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    candidates: list[dict[str, Any]] = []
    bpm = min_bpm
    while bpm <= max_bpm + 1e-9:
        for div in subdivisions:
            grid = 60000.0 / (bpm * div)
            if grid < 4.0:
                continue
            error = sum((gap / grid - round(gap / grid)) ** 2 for gap in gaps) / len(gaps)
            candidates.append(
                {"bpm": bpm, "subdivision": div, "grid_ms": grid, "mean_sq_error": error}
            )
        bpm += 0.5
    candidates.sort(key=lambda row: (row["mean_sq_error"], row["subdivision"], row["bpm"]))
    top = candidates[0]
    top["gaps"] = len(gaps)
    top["alternatives"] = [
        {
            "bpm": row["bpm"],
            "subdivision": row["subdivision"],
            "mean_sq_error": round(row["mean_sq_error"], 9),
        }
        for row in candidates[:5]
    ]
    return top


def _norm(degrees: float) -> float:
    """Wrap into [0, 360) without ever returning 360.0.

    `(-1e-16) % 360.0` evaluates to exactly 360.0 in IEEE doubles, and a 360
    degree heading is out of the format's domain: the game treats it as a full
    spin and the tile timing falls apart. Snap that edge case to zero.
    """
    value = degrees % 360.0
    if value >= 360.0 or 360.0 - value < 1e-9:
        return 0.0
    return value


def _signed_delta(rotation: float) -> float:
    """Heading change that produces `rotation`, in (-180, 180]."""
    delta = 180.0 - rotation
    if delta <= -180.0:
        delta += 360.0
    elif delta > 180.0:
        delta -= 360.0
    return delta


def build_from_ticks(
    ticks: list[float],
    bpm: float,
    *,
    rotation_limit: float = ROTATION_LIMIT,
    start_angle: float = 0.0,
    song: str = "",
    author: str = "ADOFAI Layout AI",
    song_file: str = "",
) -> tuple[Chart, dict[str, Any]]:
    """Exact chart using only angles and SetSpeed, no pauses.

    Each tile rotates by the angle its gap implies; anything above the limit is
    divided by a power of two so it stays representable. Long silences therefore
    drag the effective BPM down hard, which is the honest cost of skipping
    pauses.
    """
    if len(ticks) < 2:
        raise ValueError("need at least two timestamps")
    origin = ticks[0]
    times = [t - origin for t in ticks]
    gaps = [b - a for a, b in zip(times, times[1:])]

    angles = [_norm(float(start_angle))]
    actions: list[dict[str, Any]] = []
    current_bpm = float(bpm)
    rotations: list[float] = []
    multipliers: list[float] = []
    divisors: list[int] = []

    for index, gap in enumerate(gaps):
        rotation = gap * 3.0 * bpm / 1000.0
        divisor = 1
        while rotation / divisor > rotation_limit:
            divisor *= 2
        effective = rotation / divisor

        if divisor > 1:
            target_bpm = bpm / divisor
            ratio = target_bpm / current_bpm
            actions.append(
                {
                    "floor": index + 1,
                    "eventType": "SetSpeed",
                    "speedType": "Multiplier",
                    "bpmMultiplier": ratio,
                }
            )
            multipliers.append(ratio)
            current_bpm = target_bpm
        elif current_bpm != bpm:
            ratio = bpm / current_bpm
            actions.append(
                {
                    "floor": index + 1,
                    "eventType": "SetSpeed",
                    "speedType": "Multiplier",
                    "bpmMultiplier": ratio,
                }
            )
            multipliers.append(ratio)
            current_bpm = bpm

        if effective <= 0.05:
            raise ValueError(f"gap {gap:.3f} ms is too short to represent at {bpm} BPM")
        angles.append(_norm(angles[-1] + _signed_delta(effective)))
        rotations.append(effective)
        divisors.append(divisor)

    chart = Chart(
        angle_data=angles,
        bpm=float(bpm),
        settings=default_settings(
            bpm=float(bpm),
            offset=round(origin, 3),
            song=song,
            author=author,
            songFilename=song_file,
        ),
        actions=actions,
        decorations=[],
    )
    actual, bpms = simulate_times(chart)
    drift = max(abs(a - b) for a, b in zip(actual, times))
    if drift > 1e-6:
        raise ValueError(f"reconstruction drifted by {drift:.6f} ms")

    histogram: dict[str, int] = {}
    for rotation in rotations:
        key = f"{rotation:.3f}"
        histogram[key] = histogram.get(key, 0) + 1

    report = {
        "mode": "speed",
        "tiles": len(angles),
        "segments": len(gaps),
        "bpm": float(bpm),
        "offset_ms": round(origin, 3),
        "duration_s": round(times[-1] / 1000.0, 3),
        "timing_drift_ms": drift,
        "speed_events": len(actions),
        "speed_divisors": sorted({d for d in divisors if d > 1}),
        "effective_bpm_min": round(min(bpms), 2),
        "effective_bpm_max": round(max(bpms), 2),
        "max_multiplier": round(max(multipliers, default=1.0), 4),
        "min_multiplier": round(min(multipliers, default=1.0), 4),
        "rotation_histogram": dict(sorted(histogram.items(), key=lambda kv: float(kv[0]))),
        "tiny_rotation_tiles": sum(1 for rotation in rotations if rotation < 15.0),
    }
    return chart, report


def dist_point_segment(
    point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 < 1e-12:
        return math.hypot(point[0] - ax, point[1] - ay)
    t = max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / length2))
    return math.hypot(point[0] - (ax + t * dx), point[1] - (ay + t * dy))


def segment_distance(p, q, a, b) -> float:
    """Shortest distance between two line segments (endpoint-to-segment)."""
    return min(
        dist_point_segment(p, a, b),
        dist_point_segment(q, a, b),
        dist_point_segment(a, p, q),
        dist_point_segment(b, p, q),
    )


def _free_slots(
    gaps: Sequence[float], bpm: float, pause_min_beats: float = 3.0
) -> list[grid.Slot]:
    """Spend every gap on its exact angle, bending nothing else.

    `rotation = gap * 3 * bpm / 1000` is whatever it is - 37.4 degrees, 122.9
    degrees - and the game draws it. Only a gap longer than a straight tile has
    no angle left to give: that is a held note, so the remainder becomes a
    `Pause`, and only a hold too short to read as a silence falls back to tempo.
    """
    beat_ms = 60000.0 / bpm
    straight_ms = 180.0 * 1000.0 / (3.0 * bpm)
    out: list[grid.Slot] = []
    for gap in gaps:
        if gap <= 0.0:
            out.append(grid.Slot(180.0, 0.0, 1.0, "exact"))
            continue
        rotation = gap * 3.0 * bpm / 1000.0
        if rotation <= 180.0 + 1e-9:
            out.append(grid.Slot(rotation, 0.0, 1.0, "exact"))
            continue
        hold = (gap - straight_ms) / beat_ms
        # Angle first, tempo never: a gap longer than a straight tile is a held
        # note, and a hold is what `Pause` draws. The 3-beat floor that applies
        # on the grid does not apply here - it exists to stop a short hold being
        # used as a timing crutch, and there is no crutch left to reach for.
        out.append(grid.Slot(180.0, hold, 1.0, "pause"))
    return out


def _sign_of(value: float) -> int:
    return 1 if value >= 0 else -1


def _required_parity(rotation: float, sign: int) -> int:
    """Twirl parity a tile needs so the game draws `sign` at this rotation.

    `rotation` is how far the planet spins; the bend the player sees is the
    short way round, `180 - rotation`. A rotation *above* 180 therefore turns
    the track the other way: the same left/right gesture needs the opposite
    Twirl parity from a rotation below it. `+1` means "no Twirl in effect".

    This is the whole distinction between a geometric side and a Twirl state.
    The generator used to treat one `sign` as both, which inverted every bend
    on a tile faster than a half turn and put Twirls on straight tiles that do
    not need one.
    """
    long_way = rotation > 180.0 + 1e-9
    return 1 if (sign > 0) == (not long_way) else -1


def build_with_pause(
    ticks: list[float],
    bpm: float = 340.0,
    *,
    rotations: tuple[float, ...] = DEFAULT_ROTATIONS,
    start_angle: float = 0.0,
    song: str = "",
    author: str = "ADOFAI Layout AI",
    clearance_cap: float = 3.0,
    song_file: str = "",
    pause_min_beats: float = 3.0,
    max_tilt_tiles: int = 12,
    side_pattern: str = "++++++---",
    shape_bias: float = 4.0,
    twirl_switch_cost: float = 0.2,
    speed_limit: float = 1.3,
    pause_jump: float = 4.0,
    signs: Sequence[int] | None = None,
    straight_cost: float = 0.20,
    speed_change_cost: float = 1.0,
    free_angles: bool = False,
    skeleton: bool = False,
    segmented: bool = False,
    split_rhythm: bool = True,
    speed_pricing: str = "events",
    orthogonal: bool = False,
    presets: Sequence[grid.Slot] | None = None,
    max_drift_ms: float = 1e-3,
) -> tuple[Chart, dict[str, Any]]:
    """Fixed tempo, priced assists, and a direction chosen to stay clear.

    Each gap is spent on one of three levers: an exact rotation, a tempo nudge
    (`SetSpeed`), or a hold (`Pause`). The planner in `grid` decides which, and
    refuses a pause that is too short to read as a silence - a held note is not
    a silence, and a 90 ms hold is a stutter. Extra 45 degree bends are then
    inserted wherever the track would otherwise stay tilted off the axes.

    Direction is a separate state, and `Twirl` is a third one. A sign is the
    geometric side the track bends to; `Twirl` only decides whether the planet
    spins the long way round to spend the rotation the rhythm demands. Which
    parity a tile needs is fixed by the pair (rotation, sign), so the exporter
    can never treat a side as a Twirl state - doing that inverted every bend
    above a half turn and spent Twirls on straight tiles.
    """
    if len(ticks) < 2:
        raise ValueError("need at least two timestamps")
    origin = ticks[0]
    times = [t - origin for t in ticks]
    gaps = [b - a for a, b in zip(times, times[1:])]

    allowed = tuple(sorted(set(rotations)))
    segment_report: dict[str, Any] | None = None
    alternate_at: frozenset[int] = frozenset()
    if presets is not None:
        slots = list(presets)
        tilt = {"tiles": 0, "edits": []}
    elif segmented:
        slots, segment_report = speedplan.plan_sections(
            gaps, bpm, angles=allowed, pause_min_beats=pause_min_beats,
            split=split_rhythm, pricing=speed_pricing,
        )
        alternate_at = segment.motif_continuations(segment_report["motif_runs"])
        tilt = {"tiles": 0, "edits": []}
    elif free_angles:
        # An angle is free; a speed change is not. Any gap can be spent on the
        # exact angle it implies - `rotation = gap * 3 * bpm / 1000` - including
        # fractional ones, so no tile needs its tempo bent to fit. What is left
        # over is a genuine silence, which is what `Pause` is for.
        slots = _free_slots(gaps, bpm, pause_min_beats)
        tilt = {"tiles": 0, "edits": []}
    else:
        slots = grid.plan(
            gaps,
            bpm,
            allowed,
            pause_min_beats=pause_min_beats,
            shape_bias=shape_bias,
            straight_cost=straight_cost,
            speed_change_cost=speed_change_cost,
        )
        slots, tilt = grid.realign(
            gaps, slots, bpm, allowed, max_tilt_tiles=max_tilt_tiles, speed_limit=speed_limit
        )

    if skeleton and signs is None:
        # Only the left/right choices come from the phrase planner; every
        # rotation, pause and speed change above still stands. It runs here, not
        # inside the grid branch, because a segmented tempo plan needs sides too.
        planner = _skeleton()
        options = planner.SkeletonOptions(alternate_at=alternate_at, orthogonal=orthogonal)
        bounds = segment.section_windows(segment_report["pieces"], options.max_phrase) if segment_report else None
        signs, skeleton_report = planner.layout(
            slots, gaps, options=options, bounds=bounds,
        )
    else:
        skeleton_report = None

    heading = float(start_angle)
    x = y = 0.0
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    picked_sign: list[int] = []
    twirl_floors: list[int] = []
    parity = 1  # +1 means "no Twirl in effect"

    if signs is not None:
        # Mirroring a layout changes nothing a player can see. The opening tile
        # has no earlier floor, so the parity it needs has to be "no Twirl";
        # when the rhythm and the chosen side disagree about that, mirroring
        # every sign gets the same shape for free instead of a Twirl on floor 1.
        signs = list(signs)
        if signs and _required_parity(slots[0].rotation, _sign_of(signs[0])) != 1:
            signs = [-s for s in signs]

    for index, slot in enumerate(slots):
        magnitude = abs(180.0 - slot.rotation)
        # Draw, then turn. ADOFAI reads a move's rotation off the angle of the
        # tile it arrives on, so a tile's bend lands on the vertex *after* its
        # own segment. Turning first - what this loop used to do - put the
        # preview one tile ahead of the exported chart, so every clearance
        # decision was made about a segment the game would draw elsewhere.
        ex = x + math.cos(math.radians(heading))
        ey = y + math.sin(math.radians(heading))
        segments.append(((x, y), (ex, ey)))
        x, y = ex, ey

        if signs is not None:
            # A policy (learned or scripted) already chose the side; keep the
            # rest of the machinery - pauses, tempo nudges, tilt repair - which
            # is what makes the result loadable and rhythm-exact.
            sign = _sign_of(signs[index])
            if index in alternate_at:
                sign = -picked_sign[-1]
            if magnitude > 1e-9 and _required_parity(slot.rotation, sign) != parity:
                twirl_floors.append(index)
                parity = -parity
            picked_sign.append(sign)
            heading += sign * magnitude
            continue

        best = None
        # Both sides are always available; the one that disagrees with the
        # rotation's handedness simply costs a Twirl.
        for sign in (1, -1):
            if index in alternate_at and sign == picked_sign[-1]:
                continue
            # What this choice decides is where the *next* move goes, and that
            # move starts where this one ended.
            next_heading = heading + sign * magnitude
            nx = x + math.cos(math.radians(next_heading))
            ny = y + math.sin(math.radians(next_heading))
            clearance = clearance_cap
            # Skip the segment just placed: it ends at (x, y), so its distance to
            # the candidate is zero by construction and would flatten every score
            # to zero. Only the ones before it say anything about crossing.
            for a, b in segments[:-1]:
                if min(a[0], b[0]) - 1.0 > max(x, nx) or max(a[0], b[0]) + 1.0 < min(x, nx):
                    continue
                if min(a[1], b[1]) - 1.0 > max(y, ny) or max(a[1], b[1]) + 1.0 < min(y, ny):
                    continue
                clearance = min(clearance, segment_distance((x, y), (nx, ny), a, b))
            flip = (
                1
                if magnitude > 1e-9 and _required_parity(slot.rotation, sign) != parity
                else 0
            )
            # Crossing is a constraint, not a preference. Clearance is bucketed
            # so that a hair of extra room cannot buy a Twirl; when the tile is
            # straight (180 degrees) the direction is irrelevant and the run is
            # simply extended.
            safe = 1 if clearance >= 0.5 else 0
            # A Twirl has to buy this much clearance before it is worth emitting;
            # a straight tile never needs one.
            penalty = 0.0 if magnitude <= 1e-9 else twirl_switch_cost * flip
            # A repeating bend pattern keeps the path coiled around itself in a
            # readable way; clearance overrides it, but only by a real margin.
            wanted = 1 if side_pattern[index % len(side_pattern)] == "+" else -1
            # The pattern outranks clearance by a hair: clearance differences of
            # a thousandth of a unit were flipping half the chart, and each flip
            # is a Twirl. Crossing (the `safe` flag) still comes first.
            # With free angles the track has no grid to fall back on: a run of
            # equal turns closes into a circle and crosses itself tens of
            # thousands of times, so geometry outranks the bend pattern here.
            if free_angles:
                key = (safe, round(clearance - penalty, 3), wanted == sign, -flip, slot.rotation)
            else:
                key = (safe, wanted == sign, round(clearance - penalty, 3), -flip, slot.rotation)
            if best is None or key > best[0]:
                best = (key, sign, flip)
        _, sign, flip = best  # type: ignore[misc]
        if flip:
            twirl_floors.append(index)
            parity = -parity
        picked_sign.append(sign)
        heading += sign * magnitude

    # Angles follow from the chosen side: the bend at a tile *is* `sign *
    # magnitude`, and `Twirl` is what lets the game play the required rotation
    # (the long way round) without bending the track the other way. Writing
    # `180 - sign * rotation` instead made one number carry both jobs, so every
    # tile faster than a half turn bent against the side the planner chose.
    angles = [_norm(float(start_angle))]
    for slot, sign in zip(slots, picked_sign):
        angles.append(_norm(angles[-1] + sign * abs(180.0 - slot.rotation)))

    actions: list[dict[str, Any]] = []
    # One rule for "how many SetSpeed events": the planner prices it here too.
    tempo_changes = {index: ratio for index, ratio in speedplan.speed_events(slots, bpm)}
    for index, slot in enumerate(slots):
        if index in tempo_changes:
            actions.append(
                {
                    "floor": index + 1,
                    "eventType": "SetSpeed",
                    "speedType": "Multiplier",
                    "bpmMultiplier": tempo_changes[index],
                }
            )
        if slot.pause > 1e-9:
            # The pause sits on the tile the planet departs *from*: floors are
            # 1-based (`angleData[0]` is floor 1), so covering gap `g` needs
            # floor `g + 1`. Writing `g` anchored every silence one tile early.
            actions.append(
                {"floor": index + 1, "eventType": "Pause", "duration": round(slot.pause, 9)}
            )
    for index in twirl_floors:
        actions.append({"floor": index + 1, "eventType": "Twirl"})

    chart = Chart(
        angle_data=angles,
        bpm=float(bpm),
        settings=default_settings(
            bpm=float(bpm),
            offset=round(origin, 3),
            song=song,
            author=author,
            songFilename=song_file,
        ),
        actions=actions,
        decorations=[],
    )
    after, bpms = simulate_times(chart)
    drift = max(abs(a - b) for a, b in zip(after, times))
    segment_error = max(
        (abs((after[i + 1] - after[i]) - gaps[i]) for i in range(len(gaps))), default=0.0
    )
    if drift > max_drift_ms or segment_error > max_drift_ms:
        raise ValueError(
            f"build drifted by {drift:.6f} ms (worst segment {segment_error:.6f} ms)"
        )

    chart, jump_info = insert_pause_jumps(chart, magnitude=pause_jump)

    pauses = [slot.pause for slot in slots if slot.pause > 1e-9]
    report = {
        "mode": "rhythm-sections" if segment_report else "grid",
        "tiles": len(angles),
        "segments": len(gaps),
        "signs": list(picked_sign),
        "bpm": float(bpm),
        "offset_ms": round(origin, 3),
        "duration_s": round(times[-1] / 1000.0, 3),
        "timing_drift_ms": drift,
        "max_segment_error_ms": segment_error,
        "pause_tiles": len(pauses),
        "pause_beats_total": round(sum(pauses), 3),
        "pause_jumps": jump_info,
        "segments": segment_report,
        "max_pause_beats": round(max(pauses, default=0.0), 3),
        "shortest_pause_beats": round(min(pauses, default=0.0), 3),
        "speed_events": sum(1 for a in actions if a["eventType"] == "SetSpeed"),
        "twirls": len(twirl_floors),
        "flips": len(twirl_floors),
        "effective_bpm_min": round(min(bpms), 2),
        "effective_bpm_max": round(max(bpms), 2),
        "rotation_histogram": {
            f"{value:.3f}": sum(1 for slot in slots if abs(slot.rotation - value) < 1e-6)
            for value in sorted({slot.rotation for slot in slots})
        },
        "tilt": tilt,
        "skeleton": skeleton_report,
    }
    return chart, report


def insert_pause_jumps(
    chart: Chart, *, magnitude: float = 4.0, clearance_tiles: int = 24
) -> tuple[Chart, list[dict[str, Any]]]:
    """Offset the track on the floor after every Pause, so the hold reads.

    A pause freezes the planet in place: without a break, the track simply
    continues from the same tile and the player has to remember which side they
    arrived from. The reference opening solves it with a `PositionTrack` of four
    tiles on the floor right after each `Pause` - four jumps in thirty-seven
    tiles. The offset is a pure translation of everything that follows, so it
    cannot change a single duration.

    The direction is perpendicular to the heading at the hold, on whichever side
    has more room; shifting along the track would just stretch the straight it
    was already drawing.
    """
    out = chart.clone()
    if magnitude <= 0.0 or len(out.angle_data) < 4:
        return out, []

    floors = sorted(
        {
            int(action.get("floor", 0))
            for action in out.actions
            if action.get("eventType") == "Pause"
        }
    )
    if not floors:
        return out, []

    points = track_points(out.angle_data)
    count = len(points)
    existing = {
        int(action.get("floor", 0))
        for action in out.actions
        if action.get("eventType") == "PositionTrack"
    }
    applied: list[dict[str, Any]] = []
    for floor in floors:
        target = floor + 1  # the first tile the planet reaches after the hold
        if target < 2 or target > count or target in existing:
            continue
        heading = math.radians(out.angle_data[min(target - 1, len(out.angle_data) - 1)])
        best: tuple[float, tuple[float, float]] | None = None
        for sign in (1.0, -1.0):
            dx = -math.sin(heading) * sign * magnitude
            dy = math.cos(heading) * sign * magnitude
            tail = [
                (points[j][0] + dx, points[j][1] + dy)
                for j in range(target - 1, min(count, target - 1 + clearance_tiles))
            ]
            head = points[: max(0, target - 2)]
            if not head:
                clearance = magnitude
            else:
                clearance = min(
                    min(math.dist(p, q) for q in head) for p in tail
                )
            if best is None or clearance > best[0]:
                best = (clearance, (dx, dy))
        assert best is not None
        dx, dy = best[1]
        out.actions.append(
            {
                "floor": target,
                "eventType": "PositionTrack",
                "positionOffset": [round(dx, 4), round(dy, 4)],
                "relativeTo": [0, "ThisTile"],
                "justThisTile": False,
                "editorOnly": False,
            }
        )
        applied.append({"floor": target, "offset": [round(dx, 3), round(dy, 3)], "clearance": round(best[0], 3)})
    return out, applied


def repair_tilt(
    chart: Chart,
    gaps: list[float],
    bpm: float,
    *,
    max_tilt_tiles: int = 12,
    speed_limit: float = 1.35,
) -> tuple[Chart, dict[str, Any]]:
    """Re-align the tail after a refinement pass has re-tilted it.

    Flipping a phrase mirrors its bends, which is the only lever the shape
    refinement has - and it leaves everything after that phrase 45 degrees off
    the axes. The fix is geometric rather than musical: shift every following
    angle by 45 degrees, which turns the tile at the seam by an extra 45 and
    leaves the rest of the tail's shape untouched, then pay for the extra
    rotation with one tempo nudge on that single tile.
    """
    work = chart.clone()
    fixes: list[dict[str, Any]] = []
    used = {int(a.get("floor", 0)) for a in work.actions if a.get("eventType") in {"SetSpeed", "Pause"}}

    for _ in range(6):
        flags: list[bool] = []
        heading = 0.0
        for index in range(1, len(work.angle_data)):
            rotation = (180.0 - (work.angle_data[index - 1] - work.angle_data[index])) % 360.0
            if index in work.mid_twirl:
                rotation = 180.0
            heading = (heading + rotation) % 360.0
            flags.append(abs(heading % 90.0) > 1e-6)
        run_start = None
        target = None
        for index, flag in enumerate(flags):
            if flag and run_start is None:
                run_start = index
            elif not flag and run_start is not None:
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
        applied = False
        for index in range(start, min(end, len(work.angle_data) - 1)):
            if (index + 1) in used or (index + 2) in used:
                continue
            gap = gaps[index]
            rotation = gap * 3.0 * bpm / 1000.0
            for delta in (45.0, -45.0):
                new_rotation = rotation + delta
                if not (45.0 <= new_rotation <= 300.0):
                    continue
                multiplier = new_rotation / rotation
                if not (1.0 / speed_limit <= multiplier <= speed_limit):
                    continue
                for j in range(index + 1, len(work.angle_data)):
                    work.angle_data[j] = _norm(work.angle_data[j] - delta)
                work.actions.append(
                    {"floor": index + 1, "eventType": "SetSpeed", "speedType": "Multiplier",
                     "bpmMultiplier": multiplier}
                )
                work.actions.append(
                    {"floor": index + 2, "eventType": "SetSpeed", "speedType": "Multiplier",
                     "bpmMultiplier": 1.0 / multiplier}
                )
                used.update({index + 1, index + 2})
                fixes.append(
                    {"tile": index + 1, "delta": delta, "multiplier": round(multiplier, 4),
                     "run": [start + 1, end]}
                )
                applied = True
                break
            if applied:
                break
        if not applied:
            break
    return work, {"repairs": len(fixes), "detail": fixes}


def chart_from_ticks(
    ticks_path: str | Path,
    out_dir: str | Path,
    *,
    bpm: float | None = None,
    rotations: tuple[float, ...] = DEFAULT_ROTATIONS,
    snap: bool = True,
    pause_min_beats: float = 3.0,
    max_tilt_tiles: int = 12,
    min_spread: float = 0.0,
    side_pattern: str = "++++++---",
    shape_bias: float = 4.0,
    twirl_switch_cost: float = 0.2,
    pipeline: str = "segmented",
    split_rhythm: bool = True,
    speed_pricing: str = "events",
    orthogonal: bool = False,
    free_angles: bool = False,
    refine_phrase: int = 8,
    refine_passes: int = 3,
    untangle_passes: int = 0,
    untangle_min_gap: int = 4,
    untangle_budget: int = 400,
    model_path: str | Path = "models/taste_ensemble.json",
    song: str = "",
    song_file: str = "",
    section_tiles: int = 300,
) -> dict[str, Any]:
    """End-to-end: timestamps in, importable chart plus previews out.

    `pipeline="segmented"` locks one tempo per sustained rhythm section and
    lets the per-tile beam draw it without interrupting steady patterns.

    `pipeline="grid"` is the previous path, kept for comparison.
    """
    import json

    from . import calibrate
    from .dataset import extract_features
    from .metrics import compute_metrics
    from .parser import dump_chart, export_chart, parse_chart_text
    from .render import save_ab_svg
    from .reshape import flip_ranges, phrase_ranges
    from .train import score_features, score_logit

    ticks = read_ticks(ticks_path)
    grid = infer_grid(ticks)
    if bpm is None:
        bpm = grid["bpm"]

    segmented = pipeline == "segmented"
    if orthogonal and not segmented:
        raise ValueError("orthogonal layout requires the segmented pipeline")
    working = list(ticks)
    snapped_to_grid = False
    snap_shift = 0.0
    if snap:
        snapped = [working[0]]
        for a, b in zip(working, working[1:]):
            snapped.append(snapped[-1] + round((b - a) / grid["grid_ms"]) * grid["grid_ms"])
        snap_shift = max(abs(a - b) for a, b in zip(working, snapped))
        # Preserve the original timing on off-grid songs. Snapping is only a
        # numerical cleanup in section mode, not a quantization of the music.
        if not segmented or (
            snap_shift <= MAX_SECTION_SNAP_MS and all(b > a for a, b in zip(snapped, snapped[1:]))
        ):
            working = snapped
            snapped_to_grid = True
        else:
            snap_shift = 0.0

    model = json.loads(Path(model_path).read_text(encoding="utf-8"))

    def evaluate(chart: Chart) -> tuple[float, dict[str, Any]]:
        metrics = compute_metrics(chart, details=False)
        score = score_features(extract_features(chart), model)
        return score, metrics

    def evaluate_logit(chart: Chart) -> float:
        return score_logit(extract_features(chart), model)

    if not song_file:
        # A chart plays only what `songFilename` points at. If the folder holds
        # exactly one audio file, name it so the level is audible on open.
        audio = sorted(
            p.name
            for p in Path(out_dir).glob("*")
            if p.suffix.lower() in {".ogg", ".mp3", ".wav", ".m4a", ".flac"}
        )
        if len(audio) == 1:
            song_file = audio[0]

    faithful, faithful_report = build_from_ticks(working, bpm, song=song, song_file=song_file)
    faithful_score, faithful_metrics = evaluate(faithful)

    pattern_rows: list[dict[str, Any]] = []
    if side_pattern == "auto" and not segmented:
        targets = calibrate.load_targets()

        def _try(pattern: str):
            return build_with_pause(
                working,
                bpm,
                rotations=rotations,
                song=song,
                song_file=song_file,
                pause_min_beats=pause_min_beats,
                max_tilt_tiles=max_tilt_tiles,
                side_pattern=pattern,
            )

        side_pattern, pattern_rows = calibrate.choose_pattern(
            _try,
            lambda built: {
                key: value
                for key, value in calibrate.chart_stats(built).items()
                if key.endswith("_per1000")
            },
            lambda built: (
                score_logit(extract_features(built), model)
                if calibrate.spread(built) >= min_spread
                else -1e9
            ),
            targets,
        )

    if segmented:
        # The beam owns the sides; a taste-model flip pass would mirror whole
        # phrases back and forth underneath it.
        refine_phrase = 0
    chart, report = build_with_pause(
        working,
        bpm,
        rotations=rotations,
        song=song,
        song_file=song_file,
        pause_min_beats=pause_min_beats,
        max_tilt_tiles=max_tilt_tiles,
        side_pattern=side_pattern,
        shape_bias=shape_bias,
        twirl_switch_cost=twirl_switch_cost,
        segmented=segmented,
        skeleton=segmented,
        split_rhythm=split_rhythm,
        speed_pricing=speed_pricing,
        orthogonal=orthogonal,
        free_angles=free_angles,
    )
    start_score, start_metrics = evaluate(chart)
    current_logit = evaluate_logit(chart)

    reference, _ = simulate_times(chart)
    applied: list[dict[str, Any]] = []
    if refine_phrase:
        current = chart
        for pass_index in range(1, refine_passes + 1):
            changed = 0
            for rng in phrase_ranges(len(current.angle_data), refine_phrase):
                try:
                    trial = flip_ranges(current, [rng])
                except ValueError:
                    continue
                # Flipping a range swaps which way its turns go and can leave the
                # tail 45 degrees off the axes. Rather than veto the flip, let the
                # model pick the shape and put the tail back with `repair_tilt`.
                # Compare logits, not probabilities: at 0.99 a real improvement
                # is invisible on the probability scale.
                trial_logit = evaluate_logit(trial)
                # The order features reward repeated motifs, and a linear model
                # cannot know where repetition turns into a knot: without a
                # floor the search happily coils the whole chart into one tight
                # spiral. `spread` (radius of gyration per sqrt(tile)) is the
                # corpus's own answer to "how compact is still a layout", so the
                # floor is a measured number, not a taste knob.
                cramped = calibrate.spread(trial) < min_spread
                if not cramped and trial_logit > current_logit + 0.02:
                    applied.append(
                        {
                            "pass": pass_index,
                            "range": list(rng),
                            "logit": round(trial_logit, 3),
                            "gain_logit": round(trial_logit - current_logit, 3),
                        }
                    )
                    current, current_logit = trial, trial_logit
                    changed += 1
            if not changed:
                break
        chart = current

    # A one-tile realignment would break the section's speed lock.
    if not segmented and not free_angles:
        chart, _ = repair_tilt(
            chart,
            [b - a for a, b in zip(working, working[1:])],
            bpm,
            max_tilt_tiles=max_tilt_tiles,
        )

    # Mirror arcs that cross distant track, with steady patterns protected.
    untangle_info: dict[str, Any] = {"skipped": "disabled"}
    if untangle_passes > 0:
        from . import shape, untangle as untangle_mod

        trial, untangle_info = untangle_mod.untangle(
            chart,
            min_gap=untangle_min_gap,
            passes=untangle_passes,
            budget=untangle_budget,
            protected_runs=report["segments"]["motif_runs"] if segmented else (),
        )
        if orthogonal and shape.orthogonal_summary(trial.angle_data)["shallow_arc_triples"]:
            untangle_info = {"skipped": "mirroring would add a shallow arc"}
        else:
            chart = trial

    after, _ = simulate_times(chart)
    drift = max(abs(a - b) for a, b in zip(after, reference))
    final_score, final_metrics = evaluate(chart)

    from .untangle import split_crossings

    local_cross, long_cross = split_crossings(chart, untangle_min_gap)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    orthogonal_stats = {}
    if segmented:
        from . import shape
        from .audit import drift_ms
        from .loader_check import validate

        # Validate the exact serialized chart before replacing an existing one.
        text = dump_chart(chart)
        problems = validate(text)
        if problems:
            raise ValueError(f"exported chart failed loader validation: {', '.join(problems)}")
        reloaded, _ = parse_chart_text(text, source=str(out / "chart.adofai"))
        if orthogonal:
            orthogonal_stats = shape.orthogonal_summary(reloaded.angle_data)
            if orthogonal_stats["shallow_arc_triples"]:
                raise ValueError("exported orthogonal chart contains a shallow arc")
        drift = drift_ms(reloaded, ticks)
        if len(reloaded.angle_data) != len(ticks) or drift > 0.001:
            raise ValueError(f"exported chart does not match the original ticks (drift {drift:.6f} ms)")
        _, effective_bpms = simulate_times(reloaded)
        deltas = [b - a for a, b in zip(effective_bpms, effective_bpms[1:])]
        for start, end in report["segments"]["pieces"]:
            if any(abs(delta) > speedplan.SPEED_EPS for delta in deltas[start + 1 : end]):
                raise ValueError(f"exported chart changed speed inside section {start + 1}–{end}")
        turns = heading_deltas(reloaded.angle_data)
        for start, end in report["segments"]["steady_runs"]:
            for i in range(start + 1, end):
                # Slight timestamp differences require proportionally different
                # bend sizes; compare the motif with that timing slack intact.
                slack = segment.STEADY_TOLERANCE_MS * 3.0 * effective_bpms[i + 1] / 1000.0
                if abs(turns[i - 1] + turns[i]) > slack + 1e-6:
                    raise ValueError(f"exported chart broke the steady pattern at floor {i + 1}")
    export_chart(chart, out / "chart.adofai")
    export_chart(faithful, out / "faithful.adofai")

    center = 0.5
    if applied:
        mid = (applied[0]["range"][0] + applied[0]["range"][1]) / 2.0
        center = min(0.85, max(0.15, mid / max(1, len(chart.angle_data))))
    save_ab_svg(
        chart, str(out / "final.svg"), title="ticks layout", tiles=section_tiles, center=center
    )
    save_ab_svg(
        faithful, str(out / "faithful.svg"), title="rhythm-locked", tiles=section_tiles, center=center
    )

    summary = {
        "ticks": str(Path(ticks_path).resolve()),
        "grid": {k: grid[k] for k in ("bpm", "subdivision", "grid_ms", "mean_sq_error")},
        "bpm": bpm,
        "snapped": snapped_to_grid,
        "max_snap_shift_ms": round(snap_shift, 6),
        "pipeline": pipeline,
        "orthogonal": orthogonal,
        "side_policy": report.get("skeleton", {}).get("mode") if report.get("skeleton") else "greedy",
        "split_rhythm": split_rhythm,
        "rhythm_sections": report["segments"],
        "min_spread": min_spread,
        "spread": round(calibrate.spread(chart), 3),
        "pattern_search": pattern_rows,
        "rotations": list(rotations),
        "final": {
            "tiles": report["tiles"],
            "duration_s": report["duration_s"],
            "timing_drift_ms": round(drift, 9),
            "pauses": report["pause_tiles"],
            "pause_beats_total": report["pause_beats_total"],
            "speed_events": report["speed_events"],
            "build_flips": report["flips"],
            "refine_edits": len(applied),
            "score_before_refine": round(start_score, 4),
            "score": round(final_score, 4),
            "self_intersections": final_metrics["self_intersection_count"],
            "crossings_local": local_cross,
            "crossings_long": long_cross,
            "untangle": untangle_info,
            "symmetry": round(float(final_metrics["symmetry"]["score"]), 4),
            "rotation_histogram": report["rotation_histogram"],
            **orthogonal_stats,
        },
        "faithful": {
            "score": round(faithful_score, 4),
            "speed_events": faithful_report["speed_events"],
            "bpm_min": faithful_report["effective_bpm_min"],
            "bpm_max": faithful_report["effective_bpm_max"],
            "self_intersections": faithful_metrics["self_intersection_count"],
            "symmetry": round(float(faithful_metrics["symmetry"]["score"]), 4),
        },
        "out": str(out.resolve()),
    }
    (out / "report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def row(label: str, data: dict[str, Any]) -> str:
        return (
            f"<tr><td>{label}</td><td>{data['score']:.3f}</td>"
            f"<td>{data['self_intersections']}</td><td>{data['symmetry']:.2f}</td>"
            f"<td>{data.get('speed_events', 0)}</td></tr>"
        )

    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>时间刻 → 谱面</title>
<style>
 body {{ margin:0; background:#f6f7f9; font-family:"Segoe UI","Microsoft YaHei",Arial,sans-serif; color:#101828; }}
 header {{ max-width:1240px; margin:0 auto; padding:26px 24px 6px; }}
 h1 {{ font-size:20px; margin:0 0 6px; }}
 p {{ color:#667085; font-size:13px; margin:0; line-height:1.7; }}
 main {{ max-width:1240px; margin:0 auto; padding:14px 24px 36px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
 .card {{ background:#fff; border:1px solid #e4e7ec; border-radius:14px; padding:12px; }}
 .card.hl {{ border-color:#1f6feb; border-width:2px; }}
 h2 {{ font-size:14px; margin:0 0 8px; color:#344054; }}
 img {{ width:100%; display:block; border-radius:10px; }}
 table {{ grid-column:1/-1; background:#fff; border:1px solid #e4e7ec; border-radius:14px; padding:8px 16px; border-collapse:collapse; font-size:13px; }}
 th,td {{ padding:8px 16px 8px 0; text-align:left; border-bottom:1px solid #f2f4f7; }}
 th {{ color:#667085; font-weight:500; }}
 @media (max-width:860px) {{ main {{ grid-template-columns:1fr; }} }}
</style></head><body>
<header><h1>同一份时间刻，两种排版策略</h1>
<p>{Path(ticks_path).name} · {report['tiles']} 块 · {report['duration_s']} s · 网格 {grid['grid_ms']:.4f} ms（{grid['bpm']:.0f} BPM ÷ {grid['subdivision']}）· 吸附位移 ≤ {snap_shift:.4f} ms</p></header>
<main>
<section class="card"><h2>只改角度：节奏锁死、速度被迫大起大落</h2><img src="faithful.svg" alt="faithful"></section>
<section class="card hl"><h2>暂停节拍 + 方向搜索（最终）</h2><img src="final.svg" alt="final"></section>
<table>
<tr><th>方案</th><th>结构分</th><th>自交</th><th>对称</th><th>变速点</th></tr>
{row("节奏锁死", summary["faithful"])}
{row("暂停+方向", summary["final"])}
</table>
</main></body></html>'''
    (out / "index.html").write_text(page, encoding="utf-8")
    return summary
