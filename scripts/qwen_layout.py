"""Run the Qwen policy to lay out a chart, then hand it to the exact builder.

The policy only ever answers "left, right or straight" for each tile, so it
cannot break the rhythm: rotations stay whatever the tick list demanded, and
`build_with_pause` still writes the pauses, tempo nudges, pause jumps and the
tilt repair afterwards. That separation is the point - the model is free to be
creative about shape and still cannot produce an unloadable level.

    python scripts/qwen_layout.py --ticks data/ticks/side-story.txt `
        --adapter models/qwen_policy --out output/qwen
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from adofai_layout import calibrate, grid, untangle  # noqa: E402
from adofai_layout.parser import export_chart  # noqa: E402
from adofai_layout.render import save_ab_svg  # noqa: E402
from adofai_layout.rhythm import (  # noqa: E402
    build_with_pause,
    infer_grid,
    read_ticks,
    repair_tilt,
)
from adofai_layout.timing import simulate_times  # noqa: E402

SYSTEM = (
    "你是 ADOFAI 谱面排版器。输入是一串数字，表示每一块砖的转弯角度，"
    "单位是 45 度：0 直行、1 转 45 度、2 转 90 度、3 转 135 度、4 转 180 度；"
    "字母 p 表示这一块上有暂停。"
    "输出必须和输入等长，每块一个字符：l 向左转、r 向右转、s 直行（输入为 0 时只能用 s）。"
    "好排版的要求：整体推进、少回穿、弯的方向成组而不是逐块抖动。"
)


def slots_for(ticks, bpm, rotations, pause_min_beats, shape_bias, max_tilt_tiles):
    origin = ticks[0]
    times = [t - origin for t in ticks]
    gaps = [b - a for a, b in zip(times, times[1:])]
    slots = grid.plan(gaps, bpm, rotations, pause_min_beats=pause_min_beats, shape_bias=shape_bias)
    slots, _ = grid.realign(
        gaps, slots, bpm, rotations, max_tilt_tiles=max_tilt_tiles
    )
    return slots


def encode_slots(slots) -> str:
    out = []
    for slot in slots:
        magnitude = abs(180.0 - slot.rotation)
        bucket = int(round(magnitude / 45.0))
        out.append(str(min(bucket, 4)) + ("p" if slot.pause > 1e-9 else ""))
    return "".join(out)


@torch.no_grad()
def choose_signs(
    model,
    tokenizer,
    text: str,
    magnitudes: list[int],
    *,
    guard_gain: float = 0.0,
    guard_deg: float = 60.0,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> list[int]:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model(**ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1]

    allowed = {
        "l": tokenizer.encode("l", add_special_tokens=False),
        "r": tokenizer.encode("r", add_special_tokens=False),
        "s": tokenizer.encode("s", add_special_tokens=False),
    }
    for name, token_ids in allowed.items():
        if len(token_ids) != 1:
            raise SystemExit(f"token {name!r} is not a single token in this tokenizer: {token_ids}")

    signs: list[int] = []
    heading = 0.0
    for index, magnitude in enumerate(magnitudes):
        biased = logits.clone()
        # A guard, not a policy: the network has no idea how far it has already
        # turned, so once the heading runs past a right angle the drift gets
        # pushed back. Without it the policy keeps turning the same way and
        # draws one enormous spiral.
        if guard_gain:
            if heading > guard_deg:
                biased[allowed["r"][0]] += guard_gain
                biased[allowed["l"][0]] -= guard_gain
            elif heading < -guard_deg:
                biased[allowed["l"][0]] += guard_gain
                biased[allowed["r"][0]] -= guard_gain
        mask = torch.full_like(biased, float("-inf"))
        names = ("s",) if magnitude == 0 else ("l", "r", "s")
        for name in names:
            mask[allowed[name][0]] = 0.0
        scores = (biased + mask) / temperature if temperature > 0 else biased + mask
        if temperature > 0:
            probs = torch.softmax(scores, dim=-1)
            token = int(torch.multinomial(probs, 1, generator=generator))
        else:
            token = int(torch.argmax(scores))
        sign = 1 if token == allowed["l"][0] else (-1 if token == allowed["r"][0] else 1)
        signs.append(sign)
        heading += sign * magnitude
        if index + 1 >= len(magnitudes):
            break
        step = torch.tensor([[token]], device=model.device)
        out = model(input_ids=step, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
    return signs


def magnitudes_of(slots) -> list[int]:
    return [min(int(round(abs(180.0 - slot.rotation) / 45.0)), 4) for slot in slots]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", required=True)
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default="models/qwen_policy")
    parser.add_argument("--out", required=True)
    parser.add_argument("--bpm", type=float, default=None)
    parser.add_argument("--rotations", default="45,90,180")
    parser.add_argument("--pause-min-beats", dest="pause_min_beats", type=float, default=3.0)
    parser.add_argument("--shape-bias", dest="shape_bias", type=float, default=4.0)
    parser.add_argument("--max-tilt-tiles", dest="max_tilt_tiles", type=int, default=12)
    parser.add_argument("--pause-jump", dest="pause_jump", type=float, default=4.0)
    parser.add_argument("--guard-gain", dest="guard_gain", type=float, default=0.0)
    parser.add_argument("--guard-deg", dest="guard_deg", type=float, default=60.0)
    parser.add_argument("--untangle-passes", dest="untangle_passes", type=int, default=24)
    parser.add_argument("--tiles", type=int, default=300)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ticks = read_ticks(args.ticks)
    found = infer_grid(ticks)
    bpm = args.bpm or found["bpm"]
    snapped = [ticks[0]]
    for a, b in zip(ticks, ticks[1:]):
        snapped.append(snapped[-1] + round((b - a) / found["grid_ms"]) * found["grid_ms"])

    rotations = tuple(float(x) for x in args.rotations.split(","))
    slots = slots_for(
        snapped, bpm, rotations, args.pause_min_beats, args.shape_bias, args.max_tilt_tiles
    )
    text = encode_slots(slots)
    magnitudes = magnitudes_of(slots)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.to("cuda")
    model.eval()

    signs = choose_signs(
        model, tokenizer, text, magnitudes,
        guard_gain=args.guard_gain, guard_deg=args.guard_deg,
    )

    chart, report = build_with_pause(
        snapped,
        bpm,
        rotations=rotations,
        pause_min_beats=args.pause_min_beats,
        shape_bias=args.shape_bias,
        max_tilt_tiles=args.max_tilt_tiles,
        pause_jump=args.pause_jump,
        signs=signs,
    )
    chart, repair = repair_tilt(chart, [b - a for a, b in zip(snapped, snapped[1:])], bpm)
    if args.untangle_passes:
        chart, untangle_info = untangle.untangle(chart, passes=args.untangle_passes)
    else:
        untangle_info = {"skipped": "disabled"}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    export_chart(chart, out / "chart.adofai")
    save_ab_svg(chart, str(out / "final.svg"), title="qwen policy", tiles=args.tiles)
    profile = untangle.crossing_profile(chart)
    twirls = sum(1 for action in chart.actions if action.get("eventType") == "Twirl")
    summary = {
        "ticks": str(Path(args.ticks).resolve()),
        "bpm": bpm,
        "adapter": args.adapter,
        "tiles": len(chart.angle_data),
        "twirls": twirls,
        "twirl_per1000": round(twirls * 1000 / max(1, len(chart.angle_data))),
        "crossings": profile,
        "spread": round(calibrate.spread(chart), 3),
        "pauses": report["pause_tiles"],
        "speed_events": report["speed_events"],
        "pause_jumps": report.get("pause_jumps", []),
        "tilt": repair,
        "untangle": {"before": untangle_info.get("before"), "after": untangle_info.get("after")},
        "duration_s": report["duration_s"],
        "out": str(out.resolve()),
    }
    (out / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
