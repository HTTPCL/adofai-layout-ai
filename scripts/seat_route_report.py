"""Turn a round of arm runs into one readable report.

Reads what `seat_routes_round.py` wrote (arm rows, frozen candidates, model
decisions, single-decision probes) and prints the tables the round is judged on:
the arm comparison, how much the candidates actually differ, and - per phrase -
what the rule picked, what the model picked, and what that one decision did to
the chart and to the phrase after it.

Usage:
    py -3.12 scripts/seat_route_report.py \
        --round output/seat/round-646-final.json \
        --round output/seat/round-1875-final.json \
        --round output/seat/round-1875-model.json \
        --round output/seat/round-646-model.json \
        --candidates output/seat/candidates-646-final.json \
        --candidates output/seat/candidates-1875-final.json \
        --probe output/seat/probe-646/probe.json \
        --probe output/seat/probe-1875/probe.json \
        --out output/seat/round-compare.md
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ARMS = [
    "beam",
    "bucket",
    "chain1",
    "chain1-bucket",
    "chain4",
    "chain8-bucket",
    "chain8",
    "bucket-preview",
    "pareto",
    "preview",
    "model",
]
TITLES = {
    "beam": "plain beam (w=12)",
    "bucket": "bucket frontier + old rule",
    "bucket-preview": "bucket frontier + preview rule",
    "pareto": "Pareto frontier + old rule",
    "preview": "Pareto frontier + preview rule",
    "model": "Pareto frontier + model (frozen decisions)",
    "chain1": "layered key, chain=1 (no lookahead), pareto",
    "chain1-bucket": "layered key, chain=1 (no lookahead), bucket",
    "chain4": "layered key, chain=4, pareto",
    "chain8": "layered key, chain=8, pareto",
    "chain8-bucket": "layered key, chain=8, bucket",
}


def load(path: str) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def arm_table(rows: list[dict], chart: str) -> list[str]:
    seen = {row["arm"]: row for row in rows if row.get("chart") == chart}
    out = [
        f"### {chart}",
        "",
        "| arm | SetSpeed | Twirl | far | total | tiny | step | coverage | loops | rmax | first div | drift (µs) | loader |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm in ARMS:
        row = seen.get(arm)
        if not row:
            continue
        out.append(
            f"| {TITLES[arm]} | {row['speeds']} | {row['twirls']} | {row['far']} | "
            f"{row['total']} | {row['tiny']} | {row.get('centroid_step_median', 0):.1f} | "
            f"{row.get('coverage', 0):.2f} | {row.get('loops', 0):.0f} | "
            f"{row.get('radius_max', 0):.0f} | {row.get('first_divergence', -1)} | "
            f"{row['drift_us']:.2f} | {row['loader']} |"
        )
    out.append("")
    return out


def diversity_table(candidates: dict[str, list], chart: str) -> list[str]:
    entries = candidates.get(chart)
    if not entries:
        return []
    counts = [len(entry["routes"]) for entry in entries]

    def spread(key, accessor=lambda route: route):
        values = []
        for entry in entries:
            points = [accessor(route) for route in entry["routes"]]
            values.append(max(points) - min(points))
        return statistics.median(values)

    next_progress = spread("", lambda route: route["preview"].get("next_progress", 0.0))
    next_total = spread("", lambda route: route["preview"].get("next_best_total", 0))
    exits = statistics.median(
        [len({route["exit"] for route in entry["routes"]}) for entry in entries]
    )
    return [
        f"**Candidate spread — {chart}** ({len(entries)} phrases, "
        f"{min(counts)}–{max(counts)} routes each)",
        "",
        "| between best and worst route | median across phrases |",
        "|---|---|",
        f"| advance along entry (`progress`) | {spread('', lambda r: r['progress']):.1f} tiles |",
        f"| landing radius | {spread('', lambda r: r['radius']):.1f} |",
        f"| fresh ground | {spread('', lambda r: r['fresh']):.0%} |",
        f"| Twirls | {spread('', lambda r: r['twirls']):.0f} |",
        f"| crossings | {spread('', lambda r: r['far'] + r['short'] + r['tiny']):.1f} |",
        f"| **next phrase's advance (`next_progress`)** | **{next_progress:.1f} tiles** |",
        f"| next phrase's crossings (`next_best_total`) | {next_total:.1f} |",
        f"| distinct handover directions | {exits:.0f} |",
        "",
    ]


def chain_table(rows: list[dict], chart: str) -> list[str]:
    """Per phrase of the winning chain: where it stood, what it picked, and its rank."""
    arms = [row for row in rows if row.get("chart") == chart and row.get("history")]
    if not arms:
        return []
    out = []
    for row in arms:
        history = {entry["phrase"]: entry for entry in row["history"]}
        keys = row.get("oracle_key") or []
        out += [
            f"**Chain trace — {chart}, {row['arm']}** "
            f"(chain={row.get('chain')}, key = {keys})",
            "",
            "| phrase | tiles | entry r | target | chosen end r | progress | far/tiny | cum. crossings | cum. Twirl | rank at phrase | discarded better |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for entry in row["log"]:
            index = int(entry["phrase"])
            record = history.get(index, {})
            chosen = entry.get("chosen", {})
            cumulative = entry.get("cumulative", {})
            crossings = (
                cumulative.get("far", 0) + cumulative.get("short", 0) + cumulative.get("tiny", 0)
            )
            rank = "—"
            key = entry.get("key")
            ordered_keys = record.get("keys") or []
            if key and ordered_keys:
                rank = ordered_keys.index(key) + 1 if key in ordered_keys else "—"
            out.append(
                f"| {index} | {entry['tiles']} | {entry.get('entry_radius', 0):.0f} | "
                f"{entry.get('radius_target', 0):.0f} | {chosen.get('radius', 0):.0f} | "
                f"{chosen.get('progress', 0):.1f} | {chosen.get('far', 0)}/{chosen.get('tiny', 0)} | "
                f"{crossings} | {cumulative.get('twirls', 0)} | {rank} | "
                f"{record.get('discarded_better', 0)}/{record.get('expansions', 0)} |"
            )
        out.append("")
    return out


def decision_table(candidates: dict[str, list], decisions: dict, probes: list[dict], chart: str) -> list[str]:
    entries = candidates.get(chart)
    if not entries or not decisions:
        return []
    mine = [row for row in probes if row.get("chart") == chart]
    probe_by_phrase = {row.get("phrase"): row for row in mine if row.get("phrase", -1) >= 0}
    base = next((row for row in mine if row.get("phrase") == -1), None)
    differ = same = 0
    out = [
        f"**Rule vs model — {chart}**",
        "",
        "| phrase | tiles | rule | model | backup | what the model said | one-decision probe: Δfar / Δtotal / ΔTwirl / Δrmax |",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in entries:
        key = str(entry["phrase"])
        decision = decisions.get(key)
        if not isinstance(decision, dict):
            continue
        rule_choice = entry.get("rule_choice")
        model_choice = decision.get("choice")
        if model_choice == rule_choice:
            same += 1
        else:
            differ += 1
        probe = probe_by_phrase.get(entry["phrase"])
        delta = "—"
        if probe:
            delta = (
                f"{probe['d_far']:+d} / {probe['d_total']:+d} / "
                f"{probe['d_twirls']:+d} / {probe['d_rmax']:+.0f}"
            )
        mark = "same" if model_choice == rule_choice else "**differs**"
        reason = str(decision.get("reason", "")).replace("|", "/")[:96]
        out.append(
            f"| {entry['phrase']} | {entry['tiles']} | {rule_choice} | {model_choice} "
            f"({mark}) | {decision.get('backup')} | {reason} | {delta} |"
        )
    out += [
        "",
        f"Model differs from the rule on {differ}/{differ + same} phrases.",
        "",
    ]
    if base:
        out += [
            f"_Reference for the probe column: the unchanged rule chain is "
            f"far {base['far']} / total {base['total']} / Twirl {base['twirls']} / "
            f"rmax {base.get('radius_max', 0):.0f}._",
            "",
        ]
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", action="append", default=[])
    parser.add_argument("--candidates", action="append", default=[])
    parser.add_argument("--probe", action="append", default=[])
    parser.add_argument("--decisions", action="append", default=[])
    parser.add_argument("--out", default="output/seat/round-compare.md")
    args = parser.parse_args()

    rows: list[dict] = []
    for path in args.round:
        rows.extend(load(path))
    candidates: dict[str, list] = {}
    for path in args.candidates:
        candidates.update(load(path))
    probes: list[dict] = []
    for path in args.probe:
        probes.extend(load(path))
    decisions: dict[str, dict[str, dict]] = {}
    for spec in args.decisions:
        chart, _, path = spec.partition("=")
        decisions[chart] = load(path)

    lines = ["# Route frontier round", ""]
    charts = []
    for row in rows:
        if row.get("chart") and row["chart"] not in charts:
            charts.append(row["chart"])
    for chart in charts:
        lines += arm_table(rows, chart)
        lines += diversity_table(candidates, chart)
    for chart in charts:
        lines += chain_table(rows, chart)
    for chart in charts:
        if chart in decisions:
            lines += decision_table(candidates, decisions[chart], probes, chart)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
