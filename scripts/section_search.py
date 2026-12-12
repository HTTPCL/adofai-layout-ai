"""Find section plans from ticks alone, then let the whole chart pick.

The last round proved that changing a section's plan - and letting its neighbour
change with it - takes the 1875-tile chart from 507 Twirls to 375 without adding
a single crossing. But the command still listed the sections by hand:

    --candidates "367-398:straight|1137-1168:straight|1504-1535:straight|701-732:straight@681"

This script removes the hand. It reads the gaps, lets `plan_sections` place the
seams, asks `section_plans.propose` which sections can be a straight run or a
repeated figure, and then searches *plan sets*:

* ``greedy`` - change one section at a time, keep the change if the exported
  chart passes and spends fewer Twirls, sweep again so a section that failed
  alone is retried after its neighbours moved.
* ``pooled`` - keep several plan sets alive and let the whole chart decide, so a
  set that is worse in the middle is not eliminated before a later section can
  rescue it. The unchanged chart is a member of the pool, not a fallback.

How a plan is applied is part of the search, not an afterthought. A straight run
only changes the tempo of its section, so the landed drawing can keep its side
sequence (`keep`, cheap, and exact). Anything that changes the sides - the
repeated figure - has to be drawn by the beam. When keeping the sides leaves
crossings, the plan is retried from a later seam (`pin N`: everything before N
is the landed drawing, everything after is chosen again), starting with the
smallest re-draw and widening. A branch the beam cannot honour is rejected with
the tile it died on; nothing is overwritten afterwards.

Acceptance is read off the exported file: far = 0, total and tiny no worse than
the unchanged chart, drift <= 0.001 ms, loader clean.

    py -3.12 scripts/section_search.py --ticks data/ticks/first-town.txt --bpm 170
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adofai_layout import (  # noqa: E402
    audit,
    section_plans,
    segment,
    seat_routes,
    shape,
    skeleton,
    speedplan,
    untangle,
)
from adofai_layout.geometry import axis_error, heading_deltas  # noqa: E402
from adofai_layout.grid import Slot  # noqa: E402
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import MAX_SECTION_SNAP_MS, build_with_pause, infer_grid, read_ticks  # noqa: E402
from adofai_layout.timing import simulate_times  # noqa: E402
from straight_section import snapped  # noqa: E402

MAX_DRIFT_US = 1.0
#: Same search budget on both policies, so the comparison is like for like.
DEFAULT_BUDGET = 26


def shared_bounds(pieces, size: int = 96) -> list[tuple[int, int]]:
    return segment.section_windows(pieces, size)


def section_tempo(value: str) -> tuple[int, float]:
    try:
        floor_text, bpm_text = value.split(":", 1)
        floor, bpm = int(floor_text), float(bpm_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected FLOOR:BPM") from exc
    if floor < 1 or not section_plans.MIN_BPM <= bpm <= section_plans.MAX_BPM:
        raise argparse.ArgumentTypeError("expected a positive floor and BPM between 20 and 4000")
    return floor, bpm


def edge_span(value: str) -> tuple[int, int]:
    try:
        first, last = map(int, value.split("-", 1))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected FIRST-LAST (one-based outgoing edges)") from exc
    if not 1 <= first <= last:
        raise argparse.ArgumentTypeError("expected 1 <= FIRST <= LAST")
    return first - 1, last


def ring_progress(chart, bounds, count: int) -> dict[str, float]:
    """How often a window ends outside 80% of its radius schedule.

    The same floor `chain_key` uses, computed on the exported file with the
    windows every candidate shares, so two charts are compared on one metric.
    """
    table = shape.phrase_table(chart.angle_data, bounds)
    inside = 0
    worst = 1.0
    for row, (start, _) in zip(table, bounds):
        target = seat_routes.radius_target(start, count)
        ratio = row["radius_end"] / max(target, 1e-6)
        worst = min(worst, ratio)
        if ratio >= seat_routes.CHAIN_RADIUS_FLOOR:
            inside += 1
    return {
        "windows": len(table),
        "on_ring": inside,
        "on_ring_share": round(inside / len(table), 3) if table else 0.0,
        "worst_ratio": round(worst, 3),
    }


@dataclass
class Candidate:
    plans: tuple[int, ...]
    label: str
    row: dict
    signs: list[int] | None
    passed: bool
    reasons: list[str]
    seconds: float
    mode: str = ""
    attempts: list[dict] = field(default_factory=list)


class Search:
    def __init__(self, args) -> None:
        self.args = args
        ticks = read_ticks(args.ticks)
        self.ticks = ticks
        self.working = snapped(ticks)
        if (max(abs(a - b) for a, b in zip(ticks, self.working)) > MAX_SECTION_SNAP_MS
                or any(b <= a for a, b in zip(self.working, self.working[1:]))):
            self.working = ticks
        self.gaps = [b - a for a, b in zip(self.working, self.working[1:])]
        inferred = infer_grid(ticks)
        self.bpm = args.bpm or inferred["bpm"]
        self.slots, self.plan = speedplan.plan_sections(self.gaps, self.bpm)
        self.count = len(self.slots)
        self.horizontal_spans = tuple(sorted(getattr(args, "prefer_horizontal", ())))
        if any(end > self.count for _, end in self.horizontal_spans):
            raise ValueError("--prefer-horizontal ranges must be within the chart's outgoing edges")
        if (not getattr(args, "section_layout", False)
                and any(end > start for (_, end), (start, _) in zip(self.horizontal_spans, self.horizontal_spans[1:]))):
            raise ValueError("overlapping --prefer-horizontal ranges require --section-layout")
        self.bounds = shared_bounds(self.plan["pieces"])
        self.alternate = segment.motif_continuations(self.plan["motif_runs"])
        self.fixed_tempi = dict(getattr(args, "section_bpm", ()))
        if self.fixed_tempi:
            sections = {start + 1: end for start, end in self.plan["pieces"]}
            for floor, bpm in self.fixed_tempi.items():
                if floor not in sections:
                    raise ValueError(f"floor {floor} is not an automatic section start")
                start, end = floor - 1, sections[floor]
                rotations = [gap * bpm * 0.003 for gap in self.gaps[start:end]]
                if (any(slot.pause for slot in self.slots[start:end])
                        or min(rotations) < 1e-6 or max(rotations) > speedplan.MAX_PLAY_ROTATION + 1e-9):
                    raise ValueError(f"floor {floor}: {bpm:g} BPM cannot play the section with the same holds")
                self.slots[start:end] = [Slot(rotation, 0, bpm / self.bpm) for rotation in rotations]
            self.alternate = self.motif_phase(self.slots)
        self.plans = section_plans.propose(
            self.gaps, self.slots, self.plan["pieces"], self.bpm,
            orthogonal=args.orthogonal, mixed=getattr(args, "mixed_tempi", False),
        )
        self.plans = [plan for plan in self.plans if plan.start + 1 not in self.fixed_tempi]
        self.audit = section_plans.audit_sections(
            self.gaps, self.slots, self.plan["pieces"], self.bpm, plans=self.plans
        )
        self.out_dir = Path(args.out_dir) / Path(args.ticks).stem
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[tuple[int, ...], Candidate] = {}
        self.exported: set[Path] = set()
        self.evaluations = 0
        self.chains = 0
        self.baseline: Candidate | None = None

    def motif_phase(self, slots) -> frozenset[int]:
        return segment.motif_continuations([
            (start, end) for start, end in self.plan["steady_runs"]
            if any(abs(slot.rotation - 180.0) > 1e-9 for slot in slots[start:end])
        ])

    # -- plans ------------------------------------------------------------
    def label(self, chosen: tuple[int, ...]) -> str:
        if not chosen:
            return "baseline"
        return " + ".join(self.plans[index].label for index in chosen)

    def section_start(self, tile: int) -> int:
        for start, end in self.plan["pieces"]:
            if start <= tile < end:
                return start
        return tile

    def previous_section_start(self, tile: int) -> int:
        pieces = self.plan["pieces"]
        for index, (start, end) in enumerate(pieces):
            if start <= tile < end:
                return pieces[index - 1][0] if index else 0
        return 0

    def modes(self, picked: list[section_plans.Plan]) -> list[tuple[str, int | None]]:
        """Ways to apply this plan set, before anything has been measured.

        `keep` only changes the tempo of the planned sections, so it can reuse
        the landed side sequence and costs no search. A plan with sides (the
        repeated figure) cannot use it, and is drawn by the beam from its own
        first tile - the smallest re-draw that can honour the pattern.
        """
        has_sides = any(plan.sides for plan in picked)
        ladder: list[tuple[str, int | None]] = []
        if not has_sides:
            ladder.append(("keep", None))
        else:
            for pin in sorted({plan.start - 1 for plan in picked}, reverse=True):
                ladder.append((f"pin {pin + 1}", pin))
        ladder.append(("redraw", 0))
        seen: set[int | None] = set()
        unique = []
        for name, pin in ladder:
            if pin in seen:
                continue
            seen.add(pin)
            unique.append((name, pin))
        return unique

    def follow_up(
        self, row: dict, queued: set[int | None]
    ) -> list[tuple[str, int | None]]:
        """Narrow the re-draw to where the crossings actually are.

        A failing chart says which two segments cross; the later of the earliest
        pair is the segment whose entry has to change. Retrying from that section's first
        tile - then from the section before it - is the smallest scope that can
        address the failure, and it is derived from the file, not from a tile
        number typed into the command.
        """
        focus = row.get("focus")
        if focus is None:
            return []
        out = []
        for pin in (self.section_start(focus), self.previous_section_start(focus)):
            if pin in queued or pin < 0:
                continue
            queued.add(pin)
            out.append((f"pin {pin + 1}", pin))
        return out

    # -- measurement ------------------------------------------------------
    def _chain(self, slots, sides, alternate, pin: int | None):
        options = skeleton.SkeletonOptions(
            orthogonal=self.args.orthogonal,
            stroke_lookahead=self.args.orthogonal and getattr(self.args, "stroke_lookahead", False),
            diverse_handoffs=self.args.orthogonal and getattr(self.args, "diverse_handoffs", False),
            keep_ring_windows=self.args.orthogonal and getattr(self.args, "keep_ring_windows", False),
            local_progress_weight=getattr(self.args, "local_progress_weight", 0.0),
            horizontal_spans=self.horizontal_spans,
            horizontal_weight=getattr(self.args, "horizontal_weight", 2.0),
        )
        if options.orthogonal:
            # Right-angle strokes often pass near parallel strokes. Leave room
            # for them in the route front, but keep real crossings expensive.
            options.near_weight = 0.4
            options.far_weight = 16.0 if options.local_progress_weight else 12.0
            if getattr(self.args, "price_tiny_loops", False):
                options.tiny_weight = 2.0
                options.twirl_weight = 0.8
            if getattr(self.args, "crossing_weight", None) is not None:
                options.tiny_weight = options.short_weight = options.far_weight = self.args.crossing_weight
            if getattr(self.args, "near_weight", None) is not None:
                options.near_weight = self.args.near_weight
        options.alternate_at = alternate
        options.strict_sides = True
        options.forced_signs = dict(sides)
        if pin:
            # The reference sides stay fixed up to the pin. Where a tempo plan
            # changes a slot earlier than the pin, the geometry is re-landed
            # with that new rotation; only the sides, not positions, are held.
            options.forced_signs = {
                index: self.baseline.signs[index] for index in range(pin)
            } | dict(sides)
        self.chains += 1
        signs, _ = seat_routes.layout_with_chain_beam(
            slots,
            self.gaps,
            options=options,
            bounds=self.bounds,
            width=self.args.width,
            keep=self.args.keep,
            chain=self.args.chain,
            frontier="bucket",
            preview=False,
        )
        return signs if len(signs) >= self.count else None

    def _measure(self, slots, signs, name: str, picked=(), alternate=frozenset()) -> dict:
        chart, _ = build_with_pause(
            self.working, self.bpm, presets=slots, signs=signs, pause_jump=4.0
        )
        path = export_chart(chart, self.out_dir / f"{name}.adofai")
        self.exported.add(path)
        reloaded = load_chart(path)
        _, bpms = simulate_times(reloaded)
        turns = heading_deltas(reloaded.angle_data)
        pairs = untangle.crossing_pairs(reloaded)
        profile = untangle.profile_pairs(pairs)
        if profile["far"]:
            bucket = [pair for pair in pairs if pair[1] - pair[0] >= untangle.FAR_MIN_GAP]
        elif profile["short"]:
            bucket = [
                pair
                for pair in pairs
                if untangle.DEFAULT_MIN_GAP <= pair[1] - pair[0] < untangle.FAR_MIN_GAP
            ]
        elif profile["tiny"]:
            bucket = [pair for pair in pairs if pair[1] - pair[0] < untangle.DEFAULT_MIN_GAP]
        else:
            bucket = []
        drawing = shape.summary(reloaded.angle_data, self.bounds)
        ring = ring_progress(reloaded, self.bounds, self.count)
        return {
            "file": str(path.name),
            "tiles": len(reloaded.angle_data),
            "speeds": len(reloaded.speed_actions()),
            "pauses": sum(a.get("eventType") == "Pause" for a in reloaded.actions),
            "plan_entry_headings": {
                plan.label: reloaded.angle_data[plan.start:plan.start + 2] for plan in picked
            },
            "speed_inside_section": [
                i for start, end in self.plan["pieces"] for i in range(start + 2, end + 1)
                if abs(bpms[i] - bpms[i - 1]) > speedplan.SPEED_EPS
            ],
            "broken_steady_phase": [
                i + 1 for i in sorted(alternate)
                if abs(turns[i] + turns[i - 1]) > (
                    segment.STEADY_TOLERANCE_MS * 3.0 * bpms[i + 1] / 1000.0 + 1e-6
                )
            ] if self.args.orthogonal else [],
            "twirls": len(reloaded.twirl_floors()),
            "far": profile["far"],
            "total": profile["total"],
            "tiny": profile["tiny"],
            # The earliest unresolved crossing, not the last one: fixing the
            # front of the tangle is what lets the rest be redrawn cleanly.
            "focus": min((pair[1] for pair in bucket), default=None),
            "drift_us": audit.drift_ms(reloaded, self.ticks) * 1e3,
            "loader": validate(path) or "ok",
            **{key_name: round(value, 2) for key_name, value in drawing.items()},
            **ring,
            **shape.orthogonal_summary(reloaded.angle_data),
            **shape.window_progress(reloaded.angle_data, self.bounds),
            **shape.local_progress(reloaded.angle_data),
            **({"horizontal_spans": shape.span_displacements(untangle.placed_points(reloaded), self.horizontal_spans)}
               if self.horizontal_spans else {}),
        }

    def verdict(self, row: dict) -> list[str]:
        reasons = []
        if row["tiles"] != len(self.ticks):
            reasons.append(f"tile count {row['tiles']} != {len(self.ticks)}")
        if row["speed_inside_section"]:
            reasons.append(f"speed changed within a section at {row['speed_inside_section']}")
        if row["broken_steady_phase"]:
            reasons.append(f"steady pattern broken at {row['broken_steady_phase']}")
        if self.args.orthogonal and row["shallow_arc_triples"]:
            reasons.append(f"shallow arcs {row['shallow_arc_triples']}")
        if (self.args.orthogonal or self.baseline is not None) and row["far"] > 0:
            reasons.append(f"far {row['far']} > 0")
        if row["drift_us"] > MAX_DRIFT_US:
            reasons.append(f"drift {row['drift_us']:.3f} us")
        if row["loader"] != "ok":
            reasons.append(f"loader {row['loader']}")
        if self.baseline is None or self.baseline.signs is None:
            return reasons  # the starting chart sets the crossing and ring reference
        base = self.baseline.row
        if getattr(self.args, "keep_ring_windows", False) and row["off_axis_opening"] > base["off_axis_opening"]:
            reasons.append(f"opening off-axis {row['off_axis_opening']} > {base['off_axis_opening']}")
        if row["total"] > base["total"]:
            reasons.append(f"total {row['total']} > {base['total']}")
        if row["tiny"] > base["tiny"]:
            reasons.append(f"tiny {row['tiny']} > {base['tiny']}")
        if self.args.orthogonal and row["on_ring"] < base["on_ring"]:
            reasons.append(f"ring {row['on_ring']} < {base['on_ring']}")
        if (getattr(self.args, "local_progress_weight", 0.0)
                and row["low_progress_spans"] > base["low_progress_spans"]):
            reasons.append(f"low-progress spans {row['low_progress_spans']} > {base['low_progress_spans']}")
        for trial, original in zip(row.get("horizontal_spans", ()), base.get("horizontal_spans", ())):
            if abs(trial["dx"]) - abs(trial["dy"]) < abs(original["dx"]) - abs(original["dy"]) - 0.01:
                reasons.append(f"lost horizontal advance at {trial['first_edge']}-{trial['last_edge']}")
        return reasons

    def style_key(self, row: dict) -> tuple:
        if not self.args.orthogonal:
            return ()
        return (row["slanted_straight_edges"], row["off_axis"], -row["straight_edges"])

    def rank(self, row: dict) -> tuple:
        opening = (row["off_axis_opening"],) if getattr(self.args, "keep_ring_windows", False) else ()
        spans = row.get("horizontal_spans", ())
        direction = () if not spans else (
            sum(abs(span["dx"]) <= abs(span["dy"]) for span in spans),
            sum((abs(span["dy"]) - abs(span["dx"])) / (span["last_edge"] - span["first_edge"] + 1)
                for span in spans),
        )
        return opening + direction + self.style_key(row) + (row["twirls"], row["total"])

    def evaluate(self, chosen: tuple[int, ...]) -> Candidate:
        key = tuple(sorted(chosen))
        if key in self.cache:
            return self.cache[key]
        started = time.time()
        self.evaluations += 1
        picked = [self.plans[index] for index in key]
        slots, sides, alternate = section_plans.apply_plans(
            picked, self.slots, self.alternate, count=self.count
        )
        if any(plan.kind in {"orthogonal", "mixed"} for plan in picked):
            # A mixed tempo plan has no absolute side pattern of its own. A
            # steady passage within it still carries its phase across windows.
            alternate = self.motif_phase(slots)
        label = self.label(key)
        attempts: list[dict] = []
        best: dict | None = None
        best_mode = ""
        best_signs: list[int] | None = None
        passed = False
        stem = "cand-" + (key and "-".join(str(index) for index in key) or "baseline")
        queue = [("baseline", 0)] if not key else self.modes(picked)
        queued: set[int | None] = {pin for _, pin in queue}
        while queue and len(attempts) < 5:
            mode, pin = queue.pop(0)
            if mode == "keep":
                signs = list(self.baseline.signs)
            else:
                signs = self._chain(slots, sides, alternate, pin)
                if signs is None:
                    attempts.append({"mode": mode, "verdict": "chain died"})
                    continue
            tag = mode.replace(" ", "-")
            row = self._measure(slots, signs, f"{stem}-{tag}", picked, alternate)
            row["mode"] = mode
            row["arm"] = label
            reasons = self.verdict(row)
            attempts.append(
                {
                    "mode": mode,
                    "twirls": row["twirls"],
                    "far": row["far"],
                    "total": row["total"],
                    "tiny": row["tiny"],
                    "focus": row["focus"],
                    "verdict": "pass" if not reasons else ", ".join(reasons),
                }
            )
            crossings = (row["far"], row["total"], row["tiny"])
            if not passed and (best is None or crossings < (best["far"], best["total"], best["tiny"])):
                best, best_mode, best_signs = row, mode, signs
            if not reasons:
                if not passed or self.rank(row) < self.rank(best):
                    best, best_mode, best_signs = row, mode, signs
                passed = True
                # Reusing sides can leave the new straight stroke slanted.
                # Check the same plan with its entry headings re-negotiated.
                if self.args.orthogonal and mode == "keep" and any(
                    any(axis_error(a) > 0.01 for a in row["plan_entry_headings"][plan.label])
                    for plan in picked
                ):
                    continue
                break
            if key:
                queue = self.follow_up(row, queued) + queue
        if best is None:
            row = {
                "arm": label,
                "tiles": 0,
                "died_at": 1,
                "twirls": None,
                "mode": "none",
            }
            candidate = Candidate(
                key, label, row, None, False, ["every mode died"], 0.0, "none", attempts
            )
            print(f"  {label:58s} DEAD in every mode")
        else:
            candidate = Candidate(
                key,
                label,
                best,
                best_signs,
                not self.verdict(best),
                self.verdict(best),
                round(time.time() - started, 2),
                best_mode,
                attempts,
            )
            print(
                f"  {label:58s} {best_mode:8s} speeds {best['speeds']:2d} "
                f"twirl {best['twirls']:4d} far/total/tiny "
                f"{best['far']}/{best['total']}/{best['tiny']} "
                f"{'PASS' if candidate.passed else 'FAIL ' + ', '.join(candidate.reasons)} "
                f"({candidate.seconds}s)"
            )
        self.cache[key] = candidate
        if not key and self.baseline is None:
            self.baseline = candidate
        return candidate

    # -- policies ---------------------------------------------------------
    def run_greedy(self, budget: int) -> list[Candidate]:
        self.baseline = self.evaluate(())
        current = ()
        spent = 0
        improved = True
        trajectory: list[Candidate] = []
        # Reserve early evaluations for proven shapes; try the strongest mixed
        # fits first when the trial has more proposals than full-chart slots.
        order = sorted(range(len(self.plans)), key=lambda i: (
            self.plans[i].kind == "mixed",
            -self.plans[i].evidence.get("square_gain", 0) - self.plans[i].evidence.get("straight_gain", 0),
            i,
        ))
        while improved and spent < budget:
            improved = False
            for plan_index in order:
                if spent >= budget:
                    break
                section = self.plans[plan_index].start
                # One plan per section: a section cannot be straight and ++--
                # at the same time.
                if any(self.plans[i].start == section for i in current):
                    continue
                proposal = tuple(sorted(current + (plan_index,)))
                if proposal in self.cache:
                    continue
                candidate = self.evaluate(proposal)
                trajectory.append(candidate)
                spent += 1
                if not candidate.passed:
                    continue
                incumbent = self.cache[current]
                if not incumbent.passed:
                    better = True
                elif self.args.orthogonal:
                    better = self.rank(candidate.row) < self.rank(incumbent.row)
                else:
                    better = candidate.row["twirls"] < incumbent.row["twirls"]
                if better:
                    current = proposal
                    improved = True
        return trajectory

    def run_pooled(self, budget: int, width: int) -> list[Candidate]:
        self.baseline = self.evaluate(())
        beam: list[tuple[int, ...]] = [()]
        spent = 0
        trajectory: list[Candidate] = []
        by_section: dict[int, list[int]] = {}
        for index, plan in enumerate(self.plans):
            by_section.setdefault(plan.start, []).append(index)

        for section in sorted(by_section):
            expansions: list[tuple[int, ...]] = []
            for prefix in beam:
                expansions.append(prefix)  # keep this section's arrangement
                for plan_index in by_section[section]:
                    expansions.append(tuple(sorted(prefix + (plan_index,))))
            scored: list[tuple[tuple[float, ...], tuple[int, ...]]] = []
            for proposal in expansions:
                if proposal in self.cache:
                    candidate = self.cache[proposal]
                else:
                    if spent >= budget:
                        continue
                    candidate = self.evaluate(proposal)
                    trajectory.append(candidate)
                    spent += 1
                if candidate.row.get("twirls") is None:
                    continue
                row = candidate.row
                # Twirl first, gates after. A set that fails the crossing bar
                # is not dead - a later section can still repair it, which is
                # exactly what happened to 701-732. Ranking on the gate first
                # threw that set away before the section that rescued it.
                scored.append(
                    (
                        self.style_key(row) + (
                            row["twirls"],
                            1 if row["far"] else 0,
                            row["total"],
                            row["tiny"],
                        ),
                        proposal,
                    )
                )
            scored.sort()
            keep = [()] + [item[1] for item in scored if item[1]][:width]
            seen: set[tuple[int, ...]] = set()
            beam = []
            for item in keep:
                if item not in seen:
                    seen.add(item)
                    beam.append(item)
        return trajectory

    # -- output -----------------------------------------------------------
    def report(self, policy_rows: dict[str, list[Candidate]], chosen: Candidate) -> str:
        base = self.baseline.row
        lines = [
            f"# Section plan search - {Path(self.args.ticks).stem}",
            "",
            f"`--ticks {self.args.ticks} --bpm {self.bpm:g}` - "
            f"{len(self.ticks)} tiles, {len(self.plan['pieces'])} automatic sections, "
            f"{self.evaluations} plan sets, {self.chains} chain runs.",
            "",
            "## What the rhythm proposed",
            "",
            "| section | tiles | evidence | now | plan | why |",
            "|---|---:|---|---:|---|---|",
        ]
        for plan in self.plans:
            evidence = plan.evidence
            now = (
                f"{evidence['rotation_now']:g} deg"
                if "rotation_now" in evidence
                else "-"
            )
            if plan.kind == "straight":
                detail = f"{evidence['gap_ms']:g} ms -> {evidence['bpm']:g} BPM"
            elif plan.kind == "orthogonal":
                detail = f"mixed gaps -> {evidence['bpm']:g} BPM"
            elif plan.kind == "mixed":
                detail = (f"{evidence['bpm']:g} BPM, +{evidence['straight_gain']} straight, "
                          f"+{evidence['square_gain']} on the square grid (includes straights)")
            else:
                detail = f"{plan.tiles} tiles, ++--"
            lines.append(
                f"| {evidence['section']} | {plan.tiles} | {detail} | {now} | "
                f"**{plan.kind}** | {evidence['why']} |"
            )
        if not self.plans:
            lines.append("| - | - | - | - | - | no section supports a plan |")

        mixed_without_plan = "mixed gaps; no new straight or orthogonal plan"
        interesting = [row for row in self.audit if row["verdict"] != mixed_without_plan]
        lines += [
            "",
            f"### Sections examined ({len(self.audit)} total, "
            f"{len(self.audit) - len(interesting)} mixed sections had no new plan)",
            "",
            "| tiles | gap | rotation now | verdict |",
            "|---|---:|---:|---|",
        ]
        for row in interesting:
            lines.append(
                f"| {row['tiles'][0]}-{row['tiles'][1]} ({row['count']}) | "
                f"{row['gap_ms']:g} ms | {row['rotation_now']:g} deg | {row['verdict']} |"
            )

        spans = chosen.row.get("horizontal_spans", ())
        if spans:
            lines += ["", "## Horizontal advance in the chosen chart", "",
                      "| outgoing edges | Δx (tiles) | Δy (tiles) |",
                      "|---|---:|---:|"]
            for span in spans:
                lines.append(f"| {span['first_edge']}-{span['last_edge']} | {span['dx']:.2f} | {span['dy']:.2f} |")

        lines += [
            "",
            "## Search policies, same budget",
            "",
            "| policy | plan sets tried | best passing | Twirl | far/total/tiny |",
            "|---|---:|---|---:|---|",
        ]
        for policy, rows in policy_rows.items():
            passing = [row for row in rows if row.passed]
            best = min(passing, key=lambda item: self.rank(item.row)) if passing else None
            if best is None:
                lines.append(f"| {policy} | {len(rows)} | none | - | - |")
            else:
                lines.append(
                    f"| {policy} | {len(rows)} | {best.label} | {best.row['twirls']} | "
                    f"{best.row['far']}/{best.row['total']}/{best.row['tiny']} |"
                )

        lines += [
            "",
            "## Every plan set, and why it was rejected",
            "",
            "| plan set | applied | SetSpeed | Twirl | far/total/tiny | step | ring | drift us | verdict |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        ranking = sorted(
            [row for row in self.cache.values()],
            key=lambda item: (
                1 if item.row.get("twirls") is None else 0,
                self.rank(item.row) if item.row.get("twirls") is not None else (),
            ),
        )
        for candidate in ranking:
            row = candidate.row
            if row.get("twirls") is None:
                lines.append(
                    f"| {candidate.label} | - | - | - | - | - | - | - | "
                    f"FAIL {', '.join(candidate.reasons)} |"
                )
                continue
            verdict = "PASS" if candidate.passed else "FAIL " + ", ".join(candidate.reasons)
            lines.append(
                f"| {candidate.label} | {candidate.mode} | {row['speeds']} | {row['twirls']} | "
                f"{row['far']}/{row['total']}/{row['tiny']} | "
                f"{row['centroid_step_median']} | {row['on_ring']}/{row['windows']} | "
                f"{row['drift_us']:.3f} | {verdict} |"
            )

        lines += [
            "",
            "## Chosen",
            "",
            f"**{chosen.label}** ({chosen.mode}) - {chosen.row['twirls']} Twirls, "
            f"far/total/tiny {chosen.row['far']}/{chosen.row['total']}/{chosen.row['tiny']}, "
            f"load {chosen.row['loader']}, drift {chosen.row['drift_us']:.3f} us.",
            "",
            f"Off-axis edges {base['off_axis']} → {chosen.row['off_axis']}; "
            f"slanted straight edges {base['slanted_straight_edges']} → {chosen.row['slanted_straight_edges']}; "
            f"shallow arc triples {base['shallow_arc_triples']} → {chosen.row['shallow_arc_triples']}.",
            "",
            f"Against the unchanged chart ({base['twirls']} Twirls, "
            f"{base['far']}/{base['total']}/{base['tiny']}): "
            f"{chosen.row['twirls'] - base['twirls']:+d} Twirls, "
            f"{chosen.row['total'] - base['total']:+d} crossings, "
            f"{chosen.row['tiny'] - base['tiny']:+d} micro, "
            f"{chosen.row['speeds'] - base['speeds']:+d} SetSpeed.",
            "",
            "The ring column counts shared 96-tile windows that end at or beyond "
            f"{seat_routes.CHAIN_RADIUS_FLOOR:.0%} of the radius schedule, read off "
            "the exported file.",
            "",
        ]
        return "\n".join(lines)


def run_section_layout(search: Search) -> int:
    from adofai_layout import lane_layout

    args = search.args
    started = time.perf_counter()
    slots, signs, trace = lane_layout.lay_sections(
        search.gaps, search.bpm, search.plan["pieces"], width=args.width, chain=args.chain,
        horizontal_spans=search.horizontal_spans, preferred_bpms=search.plan["bpms"],
        require_16_advance=not args.allow_short_stalls,
        twirl_weight=args.section_twirl_weight,
    )
    if not signs:
        print(f"Edges {trace['first_unseated']}–{trace['last_edge']}: {trace['reason']}", file=sys.stderr)
        return 1
    row = search._measure(slots, signs, "section-layout", alternate=search.motif_phase(slots))
    path = search.out_dir / row["file"]
    points = untangle.placed_points(load_chart(path))
    row["corner_clearance_pairs"] = len(lane_layout.clearance_pairs(points, lane_layout.CORNER_CLEARANCE))
    row["track_clearance_pairs"] = len(lane_layout.clearance_pairs(points, lane_layout.TRACK_CLEARANCE, min_gap=4))
    row["tile_strip_overlap_pairs"] = len(lane_layout.tile_overlap_pairs(points))
    reasons = search.verdict(row)
    if row["total"] or row["corner_clearance_pairs"] or row["track_clearance_pairs"] or row["tile_strip_overlap_pairs"]:
        reasons.append("reloaded geometry failed the clearance check")
    if not args.allow_short_stalls and row["low_progress_spans"]:
        reasons.append("reloaded geometry failed the short advance check")
    if any(not lane_layout.horizontal_landing(span["dx"], span["dy"], span["last_edge"] - span["first_edge"] + 1)
           for span in row.get("horizontal_spans", ())):
        reasons.append("reloaded geometry lost a required horizontal landing")
    if reasons:
        path.unlink()
        print("Section layout rejected: " + "; ".join(reasons), file=sys.stderr)
        return 1
    summary = {"ticks": args.ticks, "bpm": search.bpm, "pieces": search.plan["pieces"],
               "width": args.width, "chain": args.chain, "require_16_advance": not args.allow_short_stalls,
               "section_twirl_weight": args.section_twirl_weight,
               "seconds": round(time.perf_counter() - started, 2), "route": trace, "chosen_row": row}
    (search.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{path}: {row['tiles']} tiles, {row['twirls']} Twirls, {row['drift_us']:.3f} us drift, "
          f"{row['on_ring']}/{row['windows']} ring windows, {row['low_progress_spans']} short stalls")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, default=None, help="song BPM; inferred if omitted")
    parser.add_argument("--policies", choices=("greedy", "pooled", "greedy,pooled", "pooled,greedy"),
                        default="greedy,pooled")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--pool-width", type=int, default=4)
    parser.add_argument("--width", type=int)
    parser.add_argument("--keep", type=int, default=5)
    parser.add_argument("--chain", type=int)
    parser.add_argument("--section-layout", action="store_true",
                        help="build and seat whole sections with hard geometry constraints")
    parser.add_argument("--allow-short-stalls", action="store_true",
                        help="for section layout, keep the 8-edge advance constraint without the stricter 16-edge check")
    parser.add_argument("--section-twirl-weight", type=float,
                        help="price Twirl switches within and between placed sections")
    parser.add_argument("--orthogonal", action=argparse.BooleanOptionalAction, default=True,
                         help="prefer axis-aligned strokes and disable shallow arcs and repeat4 proposals")
    parser.add_argument("--stroke-lookahead", action=argparse.BooleanOptionalAction, default=False,
                        help="look ahead to straight strokes when choosing orthogonal routes")
    parser.add_argument("--mixed-tempi", action=argparse.BooleanOptionalAction, default=None,
                        help="try constant tempi that improve part of a mixed section (defaults to stroke lookahead)")
    parser.add_argument("--diverse-handoffs", action=argparse.BooleanOptionalAction, default=False,
                        help="keep more distinct exit headings and Twirl parities at the same beam width")
    parser.add_argument("--keep-ring-windows", action="store_true",
                        help="protect opening alignment and earlier ring windows during pruning")
    parser.add_argument("--price-tiny-loops", action="store_true",
                        help="experimental beam prices for micro-crossings and Twirls")
    parser.add_argument("--local-progress-weight", type=float, default=0.0,
                        help="penalize short foldbacks and look ahead to straight and square-grid runs")
    parser.add_argument("--section-bpm", type=section_tempo, action="append", default=[],
                        metavar="FLOOR:BPM", help="fix a tempo at an existing automatic section start")
    parser.add_argument("--prefer-horizontal", type=edge_span, action="append", default=[], metavar="FIRST-LAST",
                        help="prefer net horizontal advance over these one-based outgoing edges")
    parser.add_argument("--horizontal-weight", type=float, default=2.0,
                        help="weight of the net horizontal advance preference")
    parser.add_argument("--crossing-weight", type=float, help="override the beam cost of every crossing")
    parser.add_argument("--near-weight", type=float, help="override the beam cost of nearby segments")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="keep every candidate chart; by default only the chosen and finalists stay",
    )
    args = parser.parse_args()
    if args.width is None:
        args.width = 240 if args.section_layout else 12
    if args.chain is None:
        args.chain = 160 if args.section_layout else 8
    if args.width < 1 or args.chain < 1:
        parser.error("--width and --chain must be positive")
    if args.section_layout and (not args.orthogonal or args.section_bpm):
        parser.error("--section-layout requires orthogonal mode and solves the section BPMS jointly")
    if args.allow_short_stalls and not args.section_layout:
        parser.error("--allow-short-stalls requires --section-layout")
    if args.section_twirl_weight is not None and not args.section_layout:
        parser.error("--section-twirl-weight requires --section-layout")
    if not math.isfinite(args.local_progress_weight) or args.local_progress_weight < 0:
        parser.error("--local-progress-weight must be finite and nonnegative")
    if not math.isfinite(args.horizontal_weight) or args.horizontal_weight <= 0:
        parser.error("--horizontal-weight must be finite and positive")
    for flag, value in (("--crossing-weight", args.crossing_weight), ("--near-weight", args.near_weight)):
        if value is not None and (not args.orthogonal or not math.isfinite(value) or value < 0):
            parser.error(f"{flag} requires --orthogonal and a finite nonnegative value")
    if len(dict(args.section_bpm)) != len(args.section_bpm):
        parser.error("duplicate --section-bpm floors")
    if args.local_progress_weight or args.prefer_horizontal:
        if not args.orthogonal:
            parser.error("--local-progress-weight and --prefer-horizontal require --orthogonal")
        args.stroke_lookahead = True
    if args.mixed_tempi is None:
        args.mixed_tempi = args.stroke_lookahead
    args.mixed_tempi = args.orthogonal and args.mixed_tempi
    args.diverse_handoffs = args.orthogonal and args.diverse_handoffs
    args.keep_ring_windows = args.orthogonal and args.keep_ring_windows
    args.price_tiny_loops = args.orthogonal and args.price_tiny_loops
    if args.out_dir is None:
        if args.section_layout:
            args.out_dir = "output/section-layout"
        elif not args.orthogonal:
            args.out_dir = "output/section-search"
        elif (args.stroke_lookahead or args.mixed_tempi or args.diverse_handoffs
              or args.keep_ring_windows or args.price_tiny_loops or args.section_bpm):
            args.out_dir = "output/section-search-straight-handoffs"
        else:
            args.out_dir = "output/section-search-orthogonal"

    try:
        search = Search(args)
        if args.section_layout:
            return run_section_layout(search)
    except ValueError as exc:
        parser.error(str(exc))
    print(
        f"{Path(args.ticks).stem}: {len(search.ticks)} tiles, {len(search.plan['pieces'])} "
        f"sections, {len(search.plans)} plans at {search.bpm:g} BPM"
    )
    for plan in search.plans:
        print(f"  proposed {plan.label:28s} {plan.evidence['why']}")

    started = time.time()
    search.baseline = search.evaluate(())
    if search.baseline.signs is None:
        print("Starting chart failed:", ", ".join(search.baseline.reasons), file=sys.stderr)
        return 1
    results: dict[str, list[Candidate]] = {}
    if "greedy" in args.policies:
        results["greedy"] = search.run_greedy(args.budget)
    if "pooled" in args.policies:
        results["pooled"] = search.run_pooled(args.budget, args.pool_width)

    pool = [candidate for rows in results.values() for candidate in rows]
    pool.append(search.baseline)
    passing = [candidate for candidate in pool if candidate.passed]
    if not passing:
        print("No chart passed; starting chart:", ", ".join(search.baseline.reasons), file=sys.stderr)
        return 1
    chosen = min(passing, key=lambda item: search.rank(item.row))
    finalists = sorted(passing, key=lambda item: search.rank(item.row))[:3]
    summary = {
        "ticks": args.ticks,
        "bpm": search.bpm,
        "tiles": len(search.ticks),
        "sections": len(search.plan["pieces"]),
        "orthogonal": args.orthogonal,
        "stroke_lookahead": args.orthogonal and args.stroke_lookahead,
        "mixed_tempi": args.mixed_tempi,
        "diverse_handoffs": args.diverse_handoffs,
        "keep_ring_windows": args.keep_ring_windows,
        "price_tiny_loops": args.price_tiny_loops,
        "local_progress_weight": args.local_progress_weight,
        "horizontal_weight": args.horizontal_weight,
        "crossing_weight": args.crossing_weight,
        "near_weight": args.near_weight,
        "fixed_section_bpms": search.fixed_tempi,
        "plans": [
            {"label": plan.label, "kind": plan.kind, **plan.evidence}
            for plan in search.plans
        ],
        "evaluations": search.evaluations,
        "chains": search.chains,
        "seconds": round(time.time() - started, 1),
        "baseline": search.baseline.row,
        "chosen": chosen.label,
        "chosen_mode": chosen.mode,
        "chosen_row": chosen.row,
        "finalists": [
            {
                "label": item.label,
                "mode": item.mode,
                "twirls": item.row["twirls"],
                "crossings": [item.row["far"], item.row["total"], item.row["tiny"]],
                "file": item.row["file"],
            }
            for item in finalists
        ],
        "candidates": [
            candidate.row
            | {
                "label": candidate.label,
                "mode": candidate.mode,
                "passed": candidate.passed,
                "reasons": candidate.reasons,
                "attempts": candidate.attempts,
            }
            for candidate in pool
        ],
    }
    if not args.keep_intermediate:
        # A search writes one chart per plan set and per application mode. Those
        # files are how the numbers were measured, not deliverables; keeping 30
        # of them is how "which file is the chart" became a question.
        keep_files = {chosen.row.get("file")} | {item.row.get("file") for item in finalists}
        for path in search.exported:
            if path.name not in keep_files:
                path.unlink()
        for row in summary["candidates"]:
            name = row.get("file")
            if name and not (search.out_dir / name).exists():
                row["file"] = None
    (search.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    report = search.report(results, chosen)
    (search.out_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"\nchosen: {chosen.label} [{chosen.mode}] ({chosen.row.get('twirls')} Twirls)")
    print(
        f"report: {search.out_dir / 'report.md'}  ({search.evaluations} sets, "
        f"{search.chains} chains, {time.time() - started:.0f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
