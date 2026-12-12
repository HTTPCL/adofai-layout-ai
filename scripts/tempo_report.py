"""Write the feasibility report the plan asks for, in plain Markdown.

Every row comes from `plan_sections`' own `tempo_constraints`; nothing here is
recomputed, so the report cannot disagree with the file that was exported.

    py -3.12 scripts/tempo_report.py --ticks data/ticks/first-town.txt --bpm 170 \
        --focus 187,367,398,782 --out output/rhythm-sections-v2/first-town-tempo.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adofai_layout import segment, speedplan  # noqa: E402
from adofai_layout.rhythm import infer_grid, read_ticks  # noqa: E402


def snapped(ticks: list[float]) -> list[float]:
    step = infer_grid(ticks)["grid_ms"]
    out = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        out.append(out[-1] + round((b - a) / step) * step)
    return out


def bends(slots) -> tuple[int, int, float]:
    values = sorted(abs(180.0 - slot.rotation) for slot in slots)
    return (
        sum(1 for value in values if value > 90.0),
        sum(1 for value in values if value > 150.0),
        round(values[len(values) // 2], 1),
    )


def fmt_intervals(intervals: list[list[float]]) -> str:
    return " ∪ ".join(f"{low:g}–{high:g}" for low, high in intervals)


def section_high(section: dict) -> float:
    """Highest tempo this section can be encoded at (top of its last interval)."""
    intervals = section.get("feasible_intervals") or []
    return intervals[-1][1] if intervals else 0.0


def section_of(sections: list[dict], floor: int) -> dict | None:
    for section in sections:
        if section["tiles"][0] <= floor <= section["tiles"][1]:
            return section
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--bpm", type=float, required=True)
    parser.add_argument("--focus", default="", help="comma separated tile numbers")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ticks = read_ticks(args.ticks)
    working = snapped(ticks)
    gaps = [b - a for a, b in zip(working, working[1:])]
    base_bpm = args.bpm

    slots, plan = speedplan.plan_sections(gaps, base_bpm, segmentation="legacy", one_direction=True)
    slots_free, plan_free = speedplan.plan_sections(gaps, base_bpm, segmentation="legacy")
    constraints = plan["tempo_constraints"]
    sections = constraints["sections"]
    dense, folded, median = bends(slots)
    dense_free, folded_free, median_free = bends(slots_free)

    stem = Path(args.ticks).stem
    lines = [
        f"# Tempo feasibility — {stem}",
        "",
        f"- tiles: **{len(gaps) + 1}**, sections: **{plan['segments']}**, "
        f"SetSpeed: **{plan['speed_changes']}**, direction: **{constraints['direction']}**",
        f"- play rotation ceiling: **{constraints['max_rotation']:g}°**, "
        f"pause minimum: **{constraints['pause_min_beats']:g} beats**",
        f"- tiles bending >90°: **{dense}** (free-direction plan: {dense_free}), "
        f">150°: **{folded}** (free: {folded_free}), median bend {median}° (free: {median_free}°)",
        "",
        "## Per-section limits",
        "",
        "`ceiling` is the exact tempo at which the section's tightest playable gap "
        "would need more than 300°; `feasible` is the exact set of tempi the section "
        "can be encoded at (a union, because a long gap is either a turn or a hold "
        "and nothing in between); `target` is the tempo that would put the section's "
        "median gap on 90° of bend. `verdict` says why the section is not on it.",
        "",
        "| tiles | BPM | ceiling | feasible BPM | target 90° | binding | bends>90 | verdict |",
        "|---:|---:|---:|---|---:|---|---:|---|",
    ]
    for section in sections:
        lines.append(
            f"| {section['tiles'][0]}–{section['tiles'][1]} | {section['bpm']:g} | "
            f"{section['ceiling_bpm']:g} | {fmt_intervals(section['feasible_intervals'])} | "
            f"{section['target_90_bpm']:g} | floor {section['binding_floor']} · "
            f"{section['binding_gap_ms']:g} ms | {section['large_bends']} | "
            f"{section['verdict']} |"
        )

    focus = [int(value) for value in args.focus.split(",") if value.strip()]
    if focus:
        lines += ["", "## Named tiles", ""]
        for floor in focus:
            section = section_of(sections, floor)
            if section is None:
                lines.append(f"- **floor {floor}**: outside the chart")
                continue
            gap = gaps[floor - 1]
            rotation = gap * 3.0 * section["bpm"] / 1000.0
            lines.append(
                f"- **floor {floor}** — gap {gap:.3f} ms, section {section['tiles'][0]}–"
                f"{section['tiles'][1]} at {section['bpm']:g} BPM → rotation {rotation:.1f}°, "
                f"bend {abs(180.0 - rotation):.1f}°. Section ceiling {section['ceiling_bpm']:g} "
                f"(binding floor {section['binding_floor']}, {section['binding_gap_ms']:g} ms), "
                f"feasible {fmt_intervals(section['feasible_intervals'])}, target 90° "
                f"{section['target_90_bpm']:g} BPM → {section['verdict']}."
            )
        # The bracket around a dense run: what caps it from upstream.
        lines += [
            "",
            "### What brackets a dense run",
            "",
            "A monotone plan cannot raise a section above the highest tempo any "
            "section before it can reach (for a downward chart; upward, the sections "
            "after it). `reach` below is that ceiling, with the section and the single "
            "gap that sets it.",
            "",
        ]
        for floor in focus:
            index = next(
                (i for i, section in enumerate(sections) if section["tiles"][0] <= floor <= section["tiles"][1]),
                None,
            )
            if index is None:
                continue
            target = sections[index]["target_90_bpm"]
            if constraints["direction"] == "down":
                upstream = list(range(index))
                side = "before"
            else:
                upstream = list(range(index + 1, len(sections)))
                side = "after"
            own = sections[index]
            if not own["target_feasible"]:
                lines.append(
                    f"- floor {floor}: 90° needs **{target:g} BPM**; this section "
                    f"({own['tiles'][0]}–{own['tiles'][1]}) cannot encode it at all — "
                    f"feasible {fmt_intervals(own['feasible_intervals'])}, blocked by "
                    f"floor {own['binding_floor']} ({own['binding_gap_ms']:g} ms)."
                )
                continue
            reachable = [(section_high(sections[i]), i) for i in upstream]
            if not reachable:
                continue
            cap, cap_index = min(reachable)
            cap_section = sections[cap_index]
            if target <= cap:
                lines.append(
                    f"- floor {floor}: 90° needs **{target:g} BPM**; this section can "
                    f"encode it and the {side} sections allow up to {cap:g} — no tempo "
                    f"conflict here (the plan still chose {own['bpm']:g} on cost)."
                )
                continue
            lines.append(
                f"- floor {floor}: 90° needs **{target:g} BPM**, and this section can "
                f"encode it (feasible {fmt_intervals(own['feasible_intervals'])}); the "
                f"{side} sections cap a monotone plan at **{cap:g}** — section "
                f"{cap_section['tiles'][0]}–{cap_section['tiles'][1]} at "
                f"{cap_section['bpm']:g} BPM, blocked by floor "
                f"{cap_section['binding_floor']} ({cap_section['binding_gap_ms']:g} ms)."
            )

    lines += [
        "",
        "## What this means",
        "",
        f"With the monotone rule the chart spends {dense} tiles beyond 90° of bend; "
        f"without it {dense_free}. Section boundaries and candidate BPMs move single "
        "sections, but they cannot move that number, because the constraint is the "
        "direction itself: the chart needs a fast section between slow ones, and a "
        "monotone tempo can only serve one side of it.",
        "",
        "The honest options, in order of cost:",
        "",
        "1. Keep monotone and accept the folds — this report is the delivery.",
        "2. Allow a reversal only at a confirmed section seam (a product decision, "
        "explicitly out of scope this round).",
        "3. Encode the conflict as a hold or a per-tile nudge rather than as tempo, "
        "which changes what a 'section tempo' means.",
        "",
    ]

    text = "\n".join(lines) + "\n"
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    print(f"{stem}: {plan['segments']} sections, {plan['speed_changes']} changes, "
          f"bend>90 {dense}/{len(gaps)} (free {dense_free})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
