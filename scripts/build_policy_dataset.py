"""Turn the curated corpus into (turn magnitudes -> left/right choices) pairs.

The only thing a layout generator is free to decide, once the rhythm is fixed, is
which side each tile bends to: a tile's rotation is its duration, so the bend
*magnitude* comes from the tick list and only the sign is left. That makes the
task a sequence labelling problem with a three symbol answer set - left, right,
straight - and it is small enough that a language model can be pointed at it.

    python scripts/build_policy_dataset.py --out data/policy --window 800

Each row is one window of one chart:

    {"chart": "...", "start": 0, "input": "020020...", "output": "llslls..."}

`input` encodes the magnitude of each tile's bend in units of 45 degrees
(`0` straight, `1` 45, `2` 90, `3` 135, `4` 180) with `p` marking a Pause on that
floor. `output` is one of `l`, `r`, `s`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout.parser import load_chart  # noqa: E402


def wrap(degrees: float) -> float:
    value = (degrees + 180.0) % 360.0 - 180.0
    return value


def encode(chart) -> tuple[str, str]:
    """(magnitudes, choices) for one whole chart."""
    angles = chart.angle_data
    pauses = {
        int(action.get("floor", 0))
        for action in chart.actions
        if action.get("eventType") == "Pause"
    }
    mags: list[str] = []
    choices: list[str] = []
    for index in range(1, len(angles)):
        delta = wrap(angles[index] - angles[index - 1])
        magnitude = abs(delta)
        bucket = int(round(magnitude / 45.0))
        mags.append(str(min(bucket, 4)))
        if bucket == 0:
            choices.append("s")
        else:
            choices.append("l" if delta > 0 else "r")
        # A pause fires on arrival, so it belongs to the gap leaving this floor:
        # it is written on the tile whose bend it shares, not the one before it.
        if (index + 1) in pauses:
            mags[-1] = mags[-1] + "p"
    return "".join(mags), "".join(choices)


def windows(text_in: str, text_out: str, window: int, minimum: int):
    """Split a chart into fixed windows; `p` markers must stay with their tile."""
    # Split on tile boundaries: a `p` belongs to the character before it.
    tiles: list[str] = []
    for char in text_in:
        if char == "p":
            tiles[-1] += "p"
        else:
            tiles.append(char)
    assert len(tiles) == len(text_out)
    for start in range(0, len(tiles), window):
        chunk = tiles[start : start + window]
        out = text_out[start : start + window]
        if len(chunk) < minimum:
            continue
        yield start, "".join(chunk), out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/good")
    parser.add_argument("--out", default="data/policy")
    parser.add_argument("--window", type=int, default=800)
    parser.add_argument("--minimum", type=int, default=240)
    parser.add_argument("--holdout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    files = sorted(Path(args.root).glob("*.adofai"))
    if args.limit:
        files = files[: args.limit]
    rng = random.Random(args.seed)
    rng.shuffle(files)
    cut = int(len(files) * (1.0 - args.holdout))
    splits = {"train": files[:cut], "eval": files[cut:]}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, group in splits.items():
        rows = 0
        tiles = 0
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
            for path in group:
                try:
                    chart = load_chart(path)
                except Exception:
                    continue
                if len(chart.angle_data) < args.minimum:
                    continue
                text_in, text_out = encode(chart)
                for start, chunk_in, chunk_out in windows(
                    text_in, text_out, args.window, args.minimum
                ):
                    handle.write(
                        json.dumps(
                            {
                                "chart": path.stem,
                                "start": start,
                                "input": chunk_in,
                                "output": chunk_out,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    rows += 1
                    tiles += len(chunk_out)
        summary[name] = {"charts": len(group), "rows": rows, "tiles": tiles}
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
