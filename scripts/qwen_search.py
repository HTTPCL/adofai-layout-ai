"""Sample several layouts from the policy, keep the one the geometry likes.

Token-level beam search is not affordable here: every beam would need its own
copy of the 646-token KV cache, and copying ~220 MB per step costs more than the
search saves. So the beam is lifted one level up - several whole sequences are
drawn with different guards and temperatures, and the cheapest one by the
geometric objective wins. Same idea (the model proposes, the geometry disposes),
just at sequence granularity.

    python scripts/qwen_search.py --ticks data/ticks/side-story.txt `
        --adapter models/qwen_policy --out output/qwen-search
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from adofai_layout import calibrate, untangle  # noqa: E402
from adofai_layout.parser import export_chart  # noqa: E402
from adofai_layout.rhythm import (  # noqa: E402
    build_with_pause,
    infer_grid,
    insert_pause_jumps,
    read_ticks,
    repair_tilt,
)
from qwen_layout import encode_slots, magnitudes_of, slots_for  # noqa: E402


def score(chart, w_far=6.0, w_short=1.0, w_twirl=0.01, w_lock=2.0) -> float:
    profile = untangle.crossing_profile(chart)
    twirls = sum(1 for a in chart.actions if a.get("eventType") == "Twirl")
    total = 0.0
    total += w_far * profile["far"] + w_short * profile["short"]
    total += w_twirl * twirls
    # A layout that never turns is not a layout; keep the spread in the corpus band.
    spread = calibrate.spread(chart)
    if spread < 1.0:
        total += w_lock * (1.0 - spread) * 10.0
    return round(total, 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default="models/qwen_policy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--rotations", default="45,90,180")
    parser.add_argument("--pause-jump", dest="pause_jump", type=float, default=4.0)
    parser.add_argument("--temps", default="0,0.85")
    parser.add_argument("--guards", default="0:0,2:45,3:45,4:60,6:90")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qwen_layout import choose_signs

    ticks = read_ticks(args.ticks)
    found = infer_grid(ticks)
    bpm = args.bpm or found["bpm"]
    snapped = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        snapped.append(snapped[-1] + round((b - a) / found["grid_ms"]) * found["grid_ms"])
    rotations = tuple(float(x) for x in args.rotations.split(","))
    slots = slots_for(snapped, bpm, rotations, 3.0, 4.0, 12)
    text = encode_slots(slots)
    magnitudes = magnitudes_of(slots)

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    )
    model = PeftModel.from_pretrained(model, args.adapter).to("cuda")
    model.eval()

    guards = []
    for item in args.guards.split(","):
        gain, _, deg = item.partition(":")
        guards.append((float(gain), float(deg or 60)))
    temps = [float(x) for x in args.temps.split(",")]

    rows = []
    best = None
    for (gain, deg), temperature in itertools.product(guards, temps):
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        signs = choose_signs(
            model,
            tokenizer,
            text,
            magnitudes,
            guard_gain=gain,
            guard_deg=deg,
            temperature=temperature,
            generator=generator,
        )
        chart, report = build_with_pause(
            snapped,
            bpm,
            rotations=rotations,
            pause_jump=0.0,
            signs=signs,
        )
        chart, _ = repair_tilt(
            chart, [b - a for a, b in zip(snapped, snapped[1:])], bpm
        )
        # Score what actually ships: the repaired chart, not the raw sample.
        # A sample with 40 crossings the repair can untangle is better than one
        # with 15 that it cannot.
        chart, _ = untangle.untangle(chart, passes=24)
        value = score(chart)
        profile = untangle.crossing_profile(chart)
        twirls = sum(1 for a in chart.actions if a.get("eventType") == "Twirl")
        rows.append(
            {
                "guard": [gain, deg],
                "temperature": temperature,
                "score": value,
                "crossings": profile,
                "twirl_per1000": round(twirls * 1000 / max(1, len(chart.angle_data))),
                "spread": round(calibrate.spread(chart), 2),
            }
        )
        print(f"guard {gain:>3}/{deg:>3} T {temperature:<4} -> {value:8.2f}  {profile}", flush=True)
        if best is None or value < best[0]:
            best = (value, chart, len(rows) - 1)

    assert best is not None
    value, chart, index = best
    chart, jumps = insert_pause_jumps(chart, magnitude=args.pause_jump)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_chart(chart, out / "chart.adofai")
    summary = {
        "chosen": rows[index],
        "candidates": rows,
        "pause_jumps": jumps,
        "after_untangle": untangle.crossing_profile(chart),
        "out": str(out.resolve()),
    }
    (out / "search.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("chosen", "after_untangle")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
