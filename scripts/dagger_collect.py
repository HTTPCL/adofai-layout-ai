"""Collect on-policy layouts, repair them with the geometry, keep as new labels.

The policy trained on human charts is right 88% of the time when it is fed the
human prefix, and 60% when it is fed its own - because it has never seen the
states its own mistakes lead to. This script produces exactly those states:

1. run the current policy on a chart and let it finish, mistakes and all;
2. hand that chart to `untangle`, which mirrors arcs until the far crossings are
   gone - a label that differs from the model's only where the geometry says it
   should;
3. read the signs back out of the repaired chart.

Magnitudes are untouched by the repair (a mirrored range keeps every tile's
rotation), so the repaired sequence is still a valid answer to the same input
string, and `repair_tilt` is deliberately skipped so no 45 degree bend sneaks
into the middle and shifts the magnitudes.

    python scripts/dagger_collect.py --out data/dagger --charts 40
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from adofai_layout import untangle  # noqa: E402
from adofai_layout.parser import load_chart  # noqa: E402
from adofai_layout.rhythm import build_with_pause, infer_grid  # noqa: E402
from adofai_layout.timing import simulate_times  # noqa: E402
from build_policy_dataset import windows  # noqa: E402
from qwen_layout import choose_signs, encode_slots, magnitudes_of, slots_for  # noqa: E402


def wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def signs_of(chart, magnitudes: list[int]) -> list[str] | None:
    """Read the repaired chart back as l/r/s, checking it still fits the input."""
    angles = chart.angle_data
    if len(angles) - 1 != len(magnitudes):
        return None
    out: list[str] = []
    for index in range(1, len(angles)):
        delta = wrap(angles[index] - angles[index - 1])
        bucket = int(round(abs(delta) / 45.0))
        if bucket != magnitudes[index - 1]:
            return None
        out.append("s" if bucket == 0 else ("l" if delta > 0 else "r"))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/good")
    parser.add_argument("--out", default="data/dagger")
    parser.add_argument("--charts", type=int, default=40)
    parser.add_argument("--min-tiles", dest="min_tiles", type=int, default=500)
    parser.add_argument("--max-tiles", dest="max_tiles", type=int, default=900)
    parser.add_argument("--window", type=int, default=384)
    parser.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter", default="models/qwen_policy")
    parser.add_argument("--guard-gain", dest="guard_gain", type=float, default=3.0)
    parser.add_argument("--guard-deg", dest="guard_deg", type=float, default=45.0)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    )
    model = PeftModel.from_pretrained(model, args.adapter).to("cuda")
    model.eval()

    files = sorted(Path(args.root).glob("*.adofai"))
    import random

    random.Random(args.seed).shuffle(files)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    stream = (out / "onpolicy.jsonl").open("w", encoding="utf-8")
    stats = {"tried": 0, "repaired": 0, "kept": 0, "skipped_mismatch": 0}
    for path in files:
        if stats["kept"] >= args.charts:
            break
        try:
            chart = load_chart(path)
        except Exception:
            continue
        times, _ = simulate_times(chart)
        if not (args.min_tiles <= len(times) <= args.max_tiles):
            continue
        stats["tried"] += 1
        found = infer_grid(times)
        snapped = [times[0]]
        for a, b in zip(times, times[1:]):
            snapped.append(snapped[-1] + round((b - a) / found["grid_ms"]) * found["grid_ms"])
        bpm = found["bpm"]
        gaps = [b - a for a, b in zip(snapped, snapped[1:])]
        if any(gap <= 0.0 for gap in gaps):
            # A duplicated timestamp in the source chart; nothing sensible to do.
            continue
        slots = slots_for(snapped, bpm, (45.0, 90.0, 180.0), 3.0, 4.0, 12)
        text = encode_slots(slots)
        magnitudes = magnitudes_of(slots)
        signs = choose_signs(
            model, tokenizer, text, magnitudes, guard_gain=args.guard_gain, guard_deg=args.guard_deg
        )
        try:
            raw, _ = build_with_pause(snapped, bpm, pause_jump=0.0, signs=signs)
        except ValueError:
            continue
        before = untangle.crossing_profile(raw)
        if before["far"] == 0:
            stats["skipped_mismatch"] += 1
            continue
        fixed, info = untangle.untangle(raw, passes=30, budget=500)
        after = untangle.crossing_profile(fixed)
        new_signs = signs_of(fixed, magnitudes)
        if new_signs is None:
            stats["skipped_mismatch"] += 1
            continue
        stats["repaired"] += 1
        stats["kept"] += 1
        # Chop to the same window the stage-1 model was trained on: the memory
        # budget is what set that size, and a window taken from a drifted run is
        # exactly the kind of prefix the model has never seen.
        for start, chunk_in, chunk_out in windows(text, "".join(new_signs), args.window, 160):
            row = {
                "chart": path.stem,
                "start": start,
                "input": chunk_in,
                "output": chunk_out,
                "before": before,
                "after": after,
            }
            rows.append(row)
            # Flush per chart: a crash 30 minutes in must not cost the whole run.
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        print(
            f"{path.stem[:34]:34s} {len(magnitudes):4d} tiles  far {before['far']:3d} -> {after['far']:3d}",
            flush=True,
        )

    stream.close()
    (out / "summary.json").write_text(
        json.dumps({"stats": stats, "rows": len(rows)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
