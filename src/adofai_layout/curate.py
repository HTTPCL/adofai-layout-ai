"""Curate an imported chart folder down to one file per unique layout.

Community downloads ship several saves of the same level (``level.adofai``,
``backup.adofai``, ``noeffect.adofai``, ``bg only.adofai`` ...). Training on all
of them silently weights those songs several times over, so this module keeps
the most canonical save per layout fingerprint and moves the rest aside.

Nothing is deleted: rejected files are moved to a separate folder and listed in
the report so the decision stays reversible.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .parser import load_chart

# Saves that are copies or partial variants of the real chart.
_VARIANT_HINTS = (
    "backup",
    "noeffect",
    "bg only",
    "camera only",
    "sub1",
    "sub2",
    "old",
    "tmp",
)
_CANONICAL_HINTS = ("level", "main", "chart")


def layout_signature(chart: Any) -> str:
    """Fingerprint the playable shape: angle sequence plus base BPM.

    Effects and colours are already stripped, so two saves of the same level
    collapse to the same signature even if their action lists differ.
    """
    angles = ",".join(f"{float(a):.1f}" for a in chart.angle_data)
    payload = f"{angles}|{float(chart.bpm):.4f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _preference(path: Path) -> tuple[int, int, str]:
    """Lower is better: explicit main saves first, partial variants last."""
    stem = path.stem.lower()
    entry = stem.split("__")[-1] if "__" in stem else stem
    if entry.startswith("level") or entry == "chart":
        rank = 0
    elif "main" in entry:
        rank = 1
    elif any(hint in entry for hint in _VARIANT_HINTS):
        rank = 3
    else:
        rank = 2
    return (rank, len(entry), entry)


def curate(
    root: str | Path,
    *,
    rejected_dir: str | Path | None = None,
    output_manifest: str | Path | None = None,
    min_tiles: int = 64,
    dry_run: bool = False,
) -> dict[str, Any]:
    root_path = Path(root)
    rejected = Path(rejected_dir) if rejected_dir else root_path.parent / "rejected"

    files = sorted(p for p in root_path.glob("*.adofai") if p.is_file())
    groups: dict[str, list[Path]] = {}
    unreadable: list[dict[str, str]] = []
    too_short: list[dict[str, Any]] = []
    kept: list[dict[str, Any]] = []

    for path in files:
        try:
            chart = load_chart(path)
        except Exception as exc:  # pragma: no cover - defensive
            unreadable.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
            continue
        if len(chart.angle_data) < min_tiles:
            too_short.append({"path": str(path), "tiles": len(chart.angle_data)})
            continue
        groups.setdefault(layout_signature(chart), []).append(path)

    moved: list[dict[str, str]] = []
    for signature, paths in groups.items():
        paths.sort(key=_preference)
        keeper = paths[0]
        kept.append({"output": str(keeper.resolve()), "layout": signature, "variants": len(paths)})
        for duplicate in paths[1:]:
            moved.append({"path": str(duplicate), "kept": str(keeper), "layout": signature})
            if dry_run:
                continue
            rejected.mkdir(parents=True, exist_ok=True)
            shutil.move(str(duplicate), str(rejected / duplicate.name))

    for entry in too_short:
        if dry_run:
            continue
        rejected.mkdir(parents=True, exist_ok=True)
        source = Path(entry["path"])
        shutil.move(str(source), str(rejected / source.name))

    if output_manifest:
        out = Path(output_manifest)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "root": str(root_path.resolve()),
        "scanned": len(files),
        "kept": len(kept),
        "moved_duplicates": len(moved),
        "moved_too_short": len(too_short),
        "rejected_dir": str(rejected.resolve()),
        "unreadable": unreadable,
        "duplicate_groups": sum(1 for paths in groups.values() if len(paths) > 1),
        "moved": moved[:20],
        "too_short": too_short,
        "dry_run": dry_run,
    }
