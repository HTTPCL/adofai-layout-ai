"""Command line wrapper around `adofai_layout.loader_check`.

    python scripts/validate_chart.py chart.adofai
    python scripts/validate_chart.py chart.adofai --fix

Exit code 0 means the level should open; 1 means it will throw on load.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout.loader_check import fix, validate  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a chart the way ADOFAI's loader does")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--fix", action="store_true", help="rewrite the settings block, then re-check")
    args = parser.parse_args()

    failed = 0
    for raw in args.paths:
        path = Path(raw)
        if not path.exists():
            print(f"{path}: not found")
            failed += 1
            continue
        if args.fix:
            fix(path)
            print(f"{path}: settings rewritten from the version 15 template")
        problems = validate(path)
        if problems:
            failed += 1
            print(f"{path}: {len(problems)} problem(s)")
            for problem in problems:
                print("  -", problem)
        else:
            print(f"{path}: ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
