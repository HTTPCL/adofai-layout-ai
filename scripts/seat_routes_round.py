"""Route frontier arms: plain beam, bucket rule, Pareto rule, preview rule, model.

Everything below holds constant across arms:

* the phrase bounds (`segment.phrase_bounds` on the ticks),
* the slots (`speedplan.plan_segmented`),
* the beam width (`--width`, default 12) - the plain arm gets exactly the same
  width, so a difference is a difference in *choosing*, not in searching,
* the candidate budget (`--keep`, default 5),
* export, reload, loader check and timing drift against the original ticks.

Arms:

    beam      the plain per-tile beam, nothing choosing between drawings
    bucket    the old candidate set (one per handover direction) + old rule
    pareto    the Pareto frontier + old rule
    preview   the Pareto frontier + the rule that reads the next-phrase preview
    model     the same frontier, choices read from a decisions file

Modes:

    collect   run the chain with the preview rule and write every phrase's
              candidates (metrics + preview + signature) for a model to read
    apply     replay a decisions file against those candidates
    all       beam / bucket / pareto / preview in one pass (no model)

Usage:
    py -3.12 scripts/seat_routes_round.py --ticks data/ticks/first-town.txt --bpm 170 \
        --mode collect --candidates output/seat/candidates-1875.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout import (  # noqa: E402
    audit,
    calibrate,
    segment,
    seat_routes,
    shape,
    skeleton,
    speedplan,
    untangle,
)
from adofai_layout.loader_check import validate  # noqa: E402
from adofai_layout.parser import export_chart, load_chart  # noqa: E402
from adofai_layout.rhythm import MAX_SECTION_SNAP_MS, build_with_pause, infer_grid, read_ticks  # noqa: E402


def snap_to(ticks: list[float], step: float) -> list[float]:
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def rhythm_summary(gaps: list[float], start: int, end: int) -> dict[str, float]:
    window = [gap for gap in gaps[start:end] if gap > 0]
    if not window:
        return {"median_ms": 0.0, "cv": 0.0, "notes_per_s": 0.0}
    median = statistics.median(window)
    mean = statistics.fmean(window)
    spread = statistics.pstdev(window) if len(window) > 1 else 0.0
    return {
        "median_ms": round(median, 1),
        "cv": round(spread / mean, 2) if mean else 0.0,
        "notes_per_s": round(1000.0 / median, 2) if median else 0.0,
    }


def signature(routes) -> list[dict]:
    """Full route identity, not just the landing.

    Landing plus handover does not identify a drawing: two routes can end within a
    unit of each other, hand over on the same heading, and have gone round
    opposite sides. The fingerprint is what lets a replay claim "the model saw
    this same trajectory".
    """
    return seat_routes.route_set_identity(routes)


#: name -> (policy, candidate frontier, does it read the next-phrase preview)
RULE_POLICIES = {
    "bucket": (seat_routes.choose_rule, "bucket", False),
    "bucket-preview": (seat_routes.choose_rule_preview, "bucket", True),
    "pareto": (seat_routes.choose_rule, "pareto", False),
    "preview": (seat_routes.choose_rule_preview, "pareto", True),
}

#: name -> (chain width, candidate frontier). `chain1` is the layered rule applied
#: one phrase at a time - the honest "oracle without lookahead" arm.
CHAIN_ARMS = {
    "chain1": (1, "pareto"),
    "chain1-bucket": (1, "bucket"),
    "chain4": (4, "pareto"),
    "chain4-bucket": (4, "bucket"),
    "chain8": (8, "pareto"),
    "chain8-bucket": (8, "bucket"),
}


def policy_from_decisions(decisions: dict[str, object], fallback):
    """Replay a model choice only against the candidate list it actually saw."""

    def _pick(routes, context):
        entry = decisions.get(str(context["phrase"]))
        if not isinstance(entry, dict):
            return fallback(routes, context)
        expected = entry.get("signature")
        actual = context.get("signature")
        if entry.get("tiles") != context["tiles"] or expected is None or expected != actual:
            choice, backup, reason = fallback(routes, context)
            return choice, backup, f"[diverged] rule: {reason}"
        choice = entry.get("choice")
        backup = entry.get("backup", -1)
        if type(choice) is not int or not 0 <= choice < len(routes):
            return fallback(routes, context)
        if type(backup) is not int:
            backup = -1
        return choice, backup, str(entry.get("reason", ""))

    return _pick


def build_row(
    *,
    name: str,
    signs,
    slots,
    bpm,
    working,
    ticks,
    bounds,
    out_dir: Path,
    log,
    started: float,
) -> dict:
    chart, build = build_with_pause(
        working, bpm, presets=slots, signs=signs, pause_jump=4.0
    )
    path = export_chart(chart, out_dir / f"{name}.adofai")
    reloaded = load_chart(path)
    profile = untangle.crossing_profile(reloaded)
    drawing = shape.summary(reloaded.angle_data, bounds)
    kinds = Counter(action.get("eventType") for action in reloaded.actions)
    divergent = [
        row["phrase"]
        for row in log
        if "cheapest" in row
        and row.get("choice", -1) != row["cheapest"]
        and row.get("choice", -1) >= 0
    ]
    return {
        "arm": name,
        "seconds": round(time.time() - started, 1),
        "tiles": len(reloaded.angle_data),
        "speeds": kinds["SetSpeed"],
        "twirls": kinds["Twirl"],
        "pauses": kinds["Pause"],
        "far": profile["far"],
        "total": profile["total"],
        "tiny": profile["tiny"],
        "tilt_run": untangle.longest_tilt_run(reloaded),
        "spread": round(calibrate.spread(reloaded), 2),
        "drift_us": audit.drift_ms(reloaded, ticks) * 1e3,
        "loader": validate(path) or "ok",
        "first_divergence": divergent[0] if divergent else -1,
        "divergences": len(divergent),
        **{key: round(value, 2) for key, value in drawing.items()},
        "log": log,
    }


def run_arm(
    name: str,
    slots,
    gaps,
    bounds,
    bpm,
    working,
    ticks,
    *,
    policy,
    frontier: str,
    out_dir: Path,
    width: int,
    keep: int,
    far_limit: int,
    preview: bool,
    capture: list | None = None,
    options: skeleton.SkeletonOptions | None = None,
) -> dict:
    started = time.time()

    def wrapped(routes, context):
        index = int(context["phrase"])
        start, end = bounds[index]
        nxt = bounds[index + 1] if index + 1 < len(bounds) else None
        context["entry_heading"] = round(context.get("entry", 0.0), 0)
        context["straight_share"] = round(
            sum(1 for i in range(start, end) if abs(180.0 - slots[i].rotation) <= 1e-9)
            / max(1, end - start),
            2,
        )
        context["rhythm"] = rhythm_summary(gaps, start, end)
        context["next_rhythm"] = rhythm_summary(gaps, nxt[0], nxt[1]) if nxt else None
        context["next_tiles"] = (nxt[1] - nxt[0]) if nxt else 0
        context["signature"] = signature(routes)
        choice, backup, reason = policy(routes, context)
        if capture is not None:
            captured = {
                key: value
                for key, value in context.items()
                if key not in ("signature", "far_limit")
            }
            captured["signature"] = signature(routes)
            captured["routes"] = [route.summary() for route in routes]
            captured["rule_choice"] = choice
            captured["rule_backup"] = backup
            captured["rule_reason"] = reason
            capture.append(captured)
        return choice, backup, reason

    signs, report = seat_routes.layout_with_routes(
        slots,
        gaps,
        policy=wrapped,
        options=options,
        bounds=bounds,
        width=width,
        keep=keep,
        far_limit=far_limit,
        frontier=frontier,
        preview=preview,
    )
    return build_row(
        name=name,
        signs=signs,
        slots=slots,
        bpm=bpm,
        working=working,
        ticks=ticks,
        bounds=bounds,
        out_dir=out_dir,
        log=report["log"],
        started=started,
    )


def row_line(row: dict) -> str:
    return (
        f"speed {row['speeds']:4d} twirl {row['twirls']:4d} far {row['far']:3d} "
        f"total {row['total']:4d} tiny {row['tiny']:3d} | "
        f"step {row.get('centroid_step_median', 0):5.1f} eff {row.get('efficiency_median', 0):.2f} "
        f"cov {row.get('coverage', 0):.2f} loop {row.get('loops', 0):2.0f} "
        f"rmax {row.get('radius_max', 0):4.0f} | firstdiv {row.get('first_divergence', -1):2d} "
        f"div {row.get('divergences', 0):2d} | drift {row['drift_us']:.2f}us {row['loader']} "
        f"| {row.get('seconds', 0):5.1f}s"
    )


def probe_decisions(
    slots,
    gaps,
    bounds,
    bpm,
    working,
    ticks,
    *,
    decisions: dict,
    chart: str,
    out_dir: Path,
    width: int,
    keep: int,
    far_limit: int,
    options: skeleton.SkeletonOptions | None = None,
) -> list[dict]:
    """Change exactly one decision and let the rule take over afterwards.

    Replaying a whole chain of frozen decisions cannot work: the first choice
    that differs changes the entry state of every later phrase, so 23 of 24
    decisions were stale before they were used. This mode measures the one
    decision that *is* comparable - same prefix, same candidates, same rule
    after it - and reports what it did to the chart and to the phrase after it.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    captured = []
    base = run_arm(
        "probe-base", slots, gaps, bounds, bpm, working, ticks,
        policy=seat_routes.choose_rule_preview, frontier="pareto",
        out_dir=out_dir, width=width, keep=keep, far_limit=far_limit, preview=True,
        capture=captured, options=options,
    )
    rule_log = base["log"]
    rows = []
    for entry, context in zip(rule_log, captured, strict=True):
        index = int(entry["phrase"])
        decision = decisions.get(str(index))
        if not isinstance(decision, dict):
            continue
        if decision.get("tiles") != context["tiles"] or decision.get("signature") != context["signature"]:
            continue
        model_choice = decision.get("choice")
        if type(model_choice) is not int or model_choice == entry.get("choice"):
            continue
        if not 0 <= model_choice < len(entry["routes"]):
            continue

        def policy(routes, context, target=index, pick=model_choice):
            if int(context["phrase"]) == target and 0 <= pick < len(routes):
                return pick, -1, f"probe: model picked {pick} at phrase {target}"
            return seat_routes.choose_rule_preview(routes, context)

        row = run_arm(
            f"probe-p{index:02d}", slots, gaps, bounds, bpm, working, ticks,
            policy=policy, frontier="pareto", out_dir=out_dir,
            width=width, keep=keep, far_limit=far_limit, preview=True,
            options=options,
        )
        row.update(
            {
                "chart": chart,
                "phrase": index,
                "rule_choice": entry.get("choice"),
                "model_choice": model_choice,
                "reason": decision.get("reason", ""),
                "d_far": row["far"] - base["far"],
                "d_total": row["total"] - base["total"],
                "d_twirls": row["twirls"] - base["twirls"],
                "d_rmax": round(row.get("radius_max", 0.0) - base.get("radius_max", 0.0), 1),
                "next_phrase": next_phrase_outcome(row["log"], index + 1),
            }
        )
        rows.append(row)
        print(
            f"probe p{index:02d}: rule {entry.get('choice')} -> model {model_choice} | "
            f"far {base['far']}->{row['far']} total {base['total']}->{row['total']} "
            f"twirl {base['twirls']}->{row['twirls']} rmax {base.get('radius_max', 0):.0f}->"
            f"{row.get('radius_max', 0):.0f} | {row['reason'][:48]}"
        )
    base["phrase"] = -1
    base["chart"] = chart
    rows.append(base)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def next_phrase_outcome(log: list[dict], phrase: int) -> dict:
    """What the phrase after the changed decision actually got."""
    for entry in log:
        if int(entry.get("phrase", -1)) != phrase:
            continue
        choice = entry.get("choice", -1)
        if not isinstance(choice, int) or choice < 0 or choice >= len(entry.get("routes", [])):
            return {"choice": choice}
        route = entry["routes"][choice]
        return {
            "choice": choice,
            "tiles": entry.get("tiles"),
            "far": route.get("far"),
            "total": route.get("far", 0) + route.get("short", 0) + route.get("tiny", 0),
            "progress": route.get("progress"),
            "radius": route.get("radius"),
            "twirls": route.get("twirls"),
        }
    return {}


def parse_floors(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, high = part.split("-")
            out.extend(range(int(low), int(high) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", action="append", required=True)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument(
        "--mode", default="all", choices=("collect", "apply", "probe", "all")
    )
    parser.add_argument(
        "--policies",
        default="beam,bucket",
        help="beam|bucket|bucket-preview|pareto|preview|chain1|chain1-bucket|chain4|chain4-bucket|model",
    )
    parser.add_argument("--candidates", default=None)
    parser.add_argument("--decisions", default=None)
    parser.add_argument("--out-dir", help="default: output/auto-rhythm-sections (or output/seat-routes in legacy mode)")
    parser.add_argument("--width", type=int, default=12)
    parser.add_argument("--keep", type=int, default=5)
    parser.add_argument("--far-limit", type=int, default=2)
    parser.add_argument(
        "--tempo-plan", choices=("sections", "sections-old-bounds", "sections-monotone", "legacy"), default="sections",
        help="automatic rhythm sections, or one of the previous baselines",
    )
    parser.add_argument("--json", default=None)
    parser.add_argument(
        "--extra-cuts",
        default="",
        help="extra section seams, as tile numbers (floor), comma separated",
    )
    parser.add_argument(
        "--skip-cuts",
        default="",
        help="section seams to merge away, as tile numbers (floor), comma separated",
    )
    parser.add_argument(
        "--alternate",
        default="",
        help="tile ranges forced to alternate sign, e.g. 367-398,701-732",
    )
    parser.add_argument(
        "--force-pattern",
        default="",
        help="section arrangements, e.g. '367-398:+-,701-732:++--'",
    )
    parser.add_argument(
        "--probe-out",
        default=None,
        help="probe mode: directory for per-phrase charts and the summary json",
    )
    args = parser.parse_args()

    locked_sections = args.tempo_plan != "legacy"
    out_dir = Path(args.out_dir or ("output/auto-rhythm-sections" if locked_sections else "output/seat-routes"))
    rows: list[dict] = []
    candidates: dict[str, list] = {}
    decisions: dict[str, dict] = {}
    if args.decisions:
        decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    policies = [name.strip() for name in args.policies.split(",") if name.strip()]

    for ticks_path in args.ticks:
        first_row = len(rows)
        ticks = read_ticks(ticks_path)
        info = infer_grid(ticks)
        bpm = args.bpm or info["bpm"]
        working = snap_to(ticks, info["grid_ms"])
        if locked_sections and (
            max(abs(a - b) for a, b in zip(working, ticks)) > MAX_SECTION_SNAP_MS
            or any(b <= a for a, b in zip(working, working[1:]))
        ):
            working = ticks
        gaps = [b - a for a, b in zip(working, working[1:])]
        options = skeleton.SkeletonOptions(beam=args.width)
        if locked_sections:
            floors = parse_floors(args.extra_cuts)
            skips = parse_floors(args.skip_cuts)
            slots, plan = speedplan.plan_sections(
                gaps, bpm, one_direction=args.tempo_plan == "sections-monotone",
                segmentation="auto" if args.tempo_plan == "sections" else "legacy",
                extra_cuts=[floor - 1 for floor in floors],
                skip_cuts=[floor - 1 for floor in skips],
            )
            forced = frozenset()
            for part in args.alternate.split(","):
                part = part.strip()
                if not part:
                    continue
                if "-" in part:
                    low, high = part.split("-")
                    forced |= frozenset(range(int(low) - 1, int(high)))
            options.alternate_at = segment.motif_continuations(plan["motif_runs"]) | forced
            patterns: dict[int, str] = {}
            for part in args.force_pattern.split(","):
                part = part.strip()
                if not part or ":" not in part:
                    continue
                span, pattern = part.split(":", 1)
                low = int(span.split("-")[0])
                patterns[low - 1] = pattern.strip()
            options.forced_patterns = patterns
            bounds = segment.section_windows(plan["pieces"], options.max_phrase)
        else:
            bounds = segment.phrase_bounds(gaps)
            slots, plan = speedplan.plan_segmented(gaps, bpm, bounds)
        stem = Path(ticks_path).stem
        lengths = [end - start for start, end in bounds]
        print(
            f"# {stem}: {len(working)} tiles, {len(bounds)} phrases "
            f"(median {sorted(lengths)[len(lengths) // 2]}), "
            f"speeds {plan['speed_changes_after_realign']}, "
            f"width {args.width}, keep {args.keep}"
        )

        if "beam" in policies:
            started = time.time()
            signs, report = skeleton.layout(
                slots, gaps, bounds=bounds, options=options,
            )
            row = build_row(
                name="beam",
                signs=signs,
                slots=slots,
                bpm=bpm,
                working=working,
                ticks=ticks,
                bounds=bounds,
                out_dir=out_dir / stem,
                log=[],
                started=started,
            )
            row["chart"] = stem
            rows.append(row)
            print(f"{'beam':8s} " + row_line(row))

        for name in [policy for policy in policies if policy in CHAIN_ARMS]:
            chain_width, frontier = CHAIN_ARMS[name]
            started = time.time()
            signs, report = seat_routes.layout_with_chain_beam(
                slots, gaps,
                options=options,
                bounds=bounds,
                width=args.width,
                keep=args.keep,
                chain=chain_width,
                frontier=frontier,
                preview=False,
            )
            row = build_row(
                name=name, signs=signs, slots=slots, bpm=bpm, working=working, ticks=ticks,
                bounds=bounds, out_dir=out_dir / stem, log=report["log"], started=started,
            )
            row.update(
                {
                    "chart": stem,
                    "chain": chain_width,
                    "beam_far": report.get("far"),
                    "beam_total": (report.get("far", 0) + report.get("short", 0) + report.get("tiny", 0)),
                    "beam_twirls": report.get("twirls"),
                    "oracle_key": report.get("key"),
                    "radius_trace": report.get("radius_trace"),
                    "returns": report.get("returns"),
                    "history": report.get("history"),
                }
            )
            rows.append(row)
            print(f"{name:12s} " + row_line(row))

        for name in [policy for policy in policies if policy in RULE_POLICIES]:
            policy, frontier, reads_preview = RULE_POLICIES[name]
            capture = [] if (args.mode == "collect" and name == "preview") else None
            row = run_arm(
                name,
                slots,
                gaps,
                bounds,
                bpm,
                working,
                ticks,
                policy=policy,
                frontier=frontier,
                out_dir=out_dir / stem,
                width=args.width,
                keep=args.keep,
                far_limit=args.far_limit,
                preview=reads_preview,
                capture=capture,
                options=options,
            )
            row["chart"] = stem
            rows.append(row)
            print(f"{name:8s} " + row_line(row))
            if capture:
                candidates[stem] = capture

        if args.mode == "probe" and decisions:
            probes = probe_decisions(
                slots, gaps, bounds, bpm, working, ticks,
                decisions=decisions, chart=stem, out_dir=Path(args.probe_out or out_dir / "probe"),
                width=args.width, keep=args.keep, far_limit=args.far_limit,
                options=options,
            )
            rows.extend(probes)
        elif "model" in policies and decisions:
            row = run_arm(
                "model",
                slots,
                gaps,
                bounds,
                bpm,
                working,
                ticks,
                policy=policy_from_decisions(decisions, seat_routes.choose_rule_preview),
                frontier="pareto",
                out_dir=out_dir / stem,
                width=args.width,
                keep=args.keep,
                far_limit=args.far_limit,
                preview=True,
                options=options,
            )
            row["chart"] = stem
            rows.append(row)
            print(f"{'model':8s} " + row_line(row))
        elif "model" in policies:
            print("model    skipped: no --decisions")

        for row in rows[first_row:]:
            row["tempo_plan"] = args.tempo_plan
            if locked_sections:
                row["rhythm_sections"] = plan

    if args.candidates and candidates:
        path = Path(args.candidates)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(candidates, ensure_ascii=False, indent=1), encoding="utf-8")
        total = sum(len(items) for items in candidates.values())
        print(f"wrote {total} phrase contexts to {path}")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
