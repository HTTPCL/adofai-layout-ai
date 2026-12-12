"""Score a layout policy against the heuristic on charts it has never seen.

The only number that decides whether the language model earns its place is the
count of crossings a player can actually see - segments that come back over a
leg more than a few tiles behind them. Token accuracy was 0.886 under teacher
forcing and the layout was still a spiral, so accuracy is not the metric.

Every candidate is built from the same timestamp grid and then pushed through
the same `repair_tilt` + `untangle` chain, because that is what ships. A policy
that needs the repair more than the heuristic is worse, not equal.

    python scripts/eval_policy.py --adapter models/qwen_policy_dagger --charts 8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adofai_layout import calibrate, untangle  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402
from adofai_layout.rhythm import (  # noqa: E402
    build_with_pause,
    infer_grid,
    repair_tilt,
)
from adofai_layout.timing import simulate_times  # noqa: E402

GUARDS = ((0.0, 60.0), (2.0, 45.0), (3.0, 45.0), (4.0, 60.0))


def tidy(chart, snapped, bpm):
    """The shipping chain: level the seams, then untangle what a player sees."""
    chart, _ = repair_tilt(chart, [b - a for a, b in zip(snapped, snapped[1:])], bpm)
    chart, _ = untangle.untangle(chart, passes=24)
    return chart


def describe(chart, tiles: int) -> dict:
    profile = untangle.crossing_profile(chart)
    twirls = sum(1 for a in chart.actions if a.get("eventType") == "Twirl")
    return {
        "total": profile["total"],
        "far": profile["far"],
        "widest": profile["widest"],
        "twirl_per1000": round(twirls * 1000 / max(1, tiles)),
        "spread": round(calibrate.spread(chart), 2),
    }


def held_out(limit: int) -> list[str]:
    """First-window rows only, one per chart, so each song counts once."""
    seen: list[str] = []
    for line in (ROOT / "data/policy256/eval.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["start"] != 0 or row["chart"] in seen:
            continue
        seen.append(row["chart"])
        if len(seen) >= limit * 4:
            break
    return seen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="models/qwen_policy_dagger")
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--charts", type=int, default=8)
    parser.add_argument("--min-tiles", dest="min_tiles", type=int, default=200)
    parser.add_argument("--max-tiles", dest="max_tiles", type=int, default=900)
    parser.add_argument("--out", default="output/policy-eval.json")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qwen_layout import choose_signs, encode_slots, magnitudes_of, slots_for

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        local_files_only=True,
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cuda").eval()

    paths = {p.stem: p for p in (ROOT / "data/good").glob("*.adofai")}
    rows: list[dict] = []
    for name in held_out(args.charts):
        path = paths.get(name)
        if path is None:
            continue
        reference = load_chart(path)
        beats, _ = simulate_times(reference)
        if not args.min_tiles <= len(beats) <= args.max_tiles:
            continue
        found = infer_grid(beats)
        snapped = [beats[0]]
        for a, b in zip(beats, beats[1:]):
            snapped.append(snapped[-1] + round((b - a) / found["grid_ms"]) * found["grid_ms"])
        if any(b <= a for a, b in zip(snapped, snapped[1:])):
            continue
        bpm = found["bpm"]
        tiles = len(reference.angle_data)

        heuristic, _ = build_with_pause(snapped, bpm, pause_jump=0.0)
        heuristic = tidy(heuristic, snapped, bpm)

        slots = slots_for(snapped, bpm, (45.0, 90.0, 180.0), 3.0, 4.0, 12)
        text = encode_slots(slots)
        magnitudes = magnitudes_of(slots)
        best = None
        for gain, deg in GUARDS:
            signs = choose_signs(
                model, tokenizer, text, magnitudes, guard_gain=gain, guard_deg=deg
            )
            raw, _ = build_with_pause(snapped, bpm, pause_jump=0.0, signs=signs)
            chart = tidy(raw, snapped, bpm)
            value = untangle.crossing_profile(chart)
            rank = 6 * value["far"] + value["total"]
            if best is None or rank < best[0]:
                best = (rank, chart, (gain, deg))
        assert best is not None
        policy = best[1]

        rows.append(
            {
                "chart": name,
                "tiles": tiles,
                "guard": list(best[2]),
                "human": describe(reference, tiles),
                "heuristic": describe(heuristic, tiles),
                "policy": describe(policy, tiles),
            }
        )
        print(
            f"{name[:32]:32s} n{tiles:4d}  "
            f"human far{rows[-1]['human']['far']:3d}  "
            f"heur far{rows[-1]['heuristic']['far']:3d} tw{rows[-1]['heuristic']['twirl_per1000']:3d}  "
            f"policy far{rows[-1]['policy']['far']:3d} tw{rows[-1]['policy']['twirl_per1000']:3d}",
            flush=True,
        )

    if not rows:
        print("no charts matched the size filter")
        return 1

    def total(key: str, field: str) -> int:
        return sum(row[key][field] for row in rows)

    tally = {
        "charts": len(rows),
        "adapter": args.adapter,
        "crossings_far": {
            "human": total("human", "far"),
            "heuristic": total("heuristic", "far"),
            "policy": total("policy", "far"),
        },
        "crossings_total": {
            "human": total("human", "total"),
            "heuristic": total("heuristic", "total"),
            "policy": total("policy", "total"),
        },
        "twirl_per1000_mean": {
            key: round(sum(row[key]["twirl_per1000"] for row in rows) / len(rows))
            for key in ("human", "heuristic", "policy")
        },
        "wins": {
            "policy": sum(1 for r in rows if r["policy"]["far"] < r["heuristic"]["far"]),
            "heuristic": sum(1 for r in rows if r["policy"]["far"] > r["heuristic"]["far"]),
            "tie": sum(1 for r in rows if r["policy"]["far"] == r["heuristic"]["far"]),
        },
    }
    print(json.dumps(tally, ensure_ascii=False, indent=1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tally": tally, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
