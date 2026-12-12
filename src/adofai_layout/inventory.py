"""Inventory which events a workshop chart used, before any stripping.

Stripping visual and movement effects is what makes charts comparable, but it
also erases the evidence that the author relied on movement to keep the track
readable. ``MoveTrack``/``PositionTrack``/``MultiPlanet`` shift the track or the
planet, so a geometry model that assumes a static track will count crossings the
player never sees.

This module reads the original archives without writing any chart, and records
the event inventory keyed by the same name the importer would produce, so later
stages can mark shape features as unreliable instead of silently scoring a
chart as "tangled" when it is not.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

# Events that move the track or planet instead of only recolouring it.
MOVEMENT_EVENTS = frozenset(
    {
        "MoveTrack",
        "PositionTrack",
        "MoveDecorations",
        "MultiPlanet",
        "SetPlanetRotation",
        "ScalePlanets",
        "ScaleRadius",
    }
)

_SAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _safe_stem(value: str) -> str:
    return _SAFE_NAME.sub("_", value).strip(" .")[:120] or "chart"


def output_name(source: Path, entry_name: str) -> str:
    """Same naming rule as archive_import, so rows can be joined by name."""
    return f"{_safe_stem(source.stem)}__{_safe_stem(Path(entry_name).stem)}"


def _events(raw: bytes) -> dict[str, int]:
    text = raw.decode("utf-8-sig", errors="replace")
    counts: dict[str, int] = {}
    for match in re.finditer(r'"eventType"\s*:\s*"([A-Za-z0-9_]+)"', text):
        name = match.group(1)
        counts[name] = counts.get(name, 0) + 1
    return counts


def scan_archives(root: str | Path) -> Iterable[dict[str, Any]]:
    root_path = Path(root)
    for path in sorted(root_path.rglob("*.zip")):
        try:
            archive = zipfile.ZipFile(path)
        except zipfile.BadZipFile:
            continue
        with archive:
            for info in archive.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".adofai"):
                    continue
                if info.file_size > 40 * 1024 * 1024:
                    continue
                events = _events(archive.read(info))
                movement = {k: v for k, v in events.items() if k in MOVEMENT_EVENTS}
                yield {
                    "name": output_name(path, info.filename),
                    "source": str(path),
                    "entry": info.filename,
                    "movement_events": movement,
                    "movement_total": sum(movement.values()),
                    "event_total": sum(events.values()),
                    "events": dict(sorted(events.items(), key=lambda kv: -kv[1])),
                }


def write_inventory(root: str | Path, output: str | Path) -> dict[str, Any]:
    rows = list(scan_archives(root))
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    moved = [row for row in rows if row["movement_total"] > 0]
    return {
        "output": str(out.resolve()),
        "charts": len(rows),
        "with_movement": len(moved),
        "movement_kinds": sorted({k for row in moved for k in row["movement_events"]}),
    }
