"""Import local .adofai archives, strip visual effects, and keep timing intact.

This module intentionally does not download from TUF. TUF's robots.txt declares
`ai-train=no`, so bulk collection for model training is out of scope. It only
processes files the user already has the right to use.

The effect classification below is adapted from ADOFAI-TOOLS (AchryFI/ModsTag,
GPL-3.0): https://github.com/AchryFI/ADOFAI-TOOLS
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Iterable

from .model import Chart
from .parser import dump_chart, parse_chart_text
from .timing import simulate_times

EFFECT_ACTIONS: set[str] = {
    "AddDecoration",
    "MoveDecorations",
    "AddText",
    "SetText",
    "SetObject",
    "AddObject",
    "SetDefaultText",
    "SetFrameRate",
    "SetFilterAdvanced",
    "SetFloorIcon",
    "AnimateTrack",
    "MoveTrack",
    "PositionTrack",
    "RecolorTrack",
    "ColorTrack",
    "CustomBackground",
    "Flash",
    "MoveCamera",
    "SetFilter",
    "HallOfMirrors",
    "ShakeScreen",
    "Bloom",
    "ScalePlanets",
    "ScreenTile",
    "ScreenScroll",
    "RepeatEvents",
    "SetConditionalEvents",
}

VISUAL_MEDIA_FIELDS = (
    "previewImage",
    "previewIcon",
    "bgImage",
    "bgVideo",
    "trackTexture",
)

_SAFE_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def _safe_stem(value: str) -> str:
    value = _SAFE_NAME.sub("_", value).strip(" .")
    return value[:120] or "chart"


def strip_effects(chart: Chart) -> tuple[Chart, dict[str, Any]]:
    """Remove visual actions/decorations and verify timing is unchanged."""
    original_times, _ = simulate_times(chart)
    removed: dict[str, int] = {}
    kept_actions: list[dict[str, Any]] = []
    for action in chart.actions:
        event_type = str(action.get("eventType", ""))
        if event_type in EFFECT_ACTIONS:
            removed[event_type] = removed.get(event_type, 0) + 1
        else:
            kept_actions.append(action)

    stripped = chart.clone()
    stripped.actions = kept_actions
    stripped.decorations = []
    for field in VISUAL_MEDIA_FIELDS:
        if field in stripped.settings:
            stripped.settings[field] = ""

    stripped_times, _ = simulate_times(stripped)
    error = max(
        (abs(a - b) for a, b in zip(original_times, stripped_times)),
        default=0.0,
    )
    report = {
        "ok": error < 1e-6,
        "removed_actions": removed,
        "removed_action_count": sum(removed.values()),
        "removed_decorations": len(chart.decorations),
        "timing_error_ms": round(error, 6),
    }
    if not report["ok"]:
        # Do not silently change gameplay timing. Return the original chart and
        # let the caller decide whether to keep it.
        return chart.clone(), report
    return stripped, report


def _chart_from_bytes(raw: bytes) -> tuple[Chart, list[str]]:
    return parse_chart_text(raw.decode("utf-8-sig"))


def _iter_sources(root: Path) -> Iterable[tuple[str, Path]]:
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".zip", ".adofai"}:
            yield ("zip" if path.suffix.lower() == ".zip" else "file", path)


def import_archives(
    root: str | Path,
    output_dir: str | Path,
    manifest_path: str | Path,
    *,
    strip: bool = True,
) -> dict[str, Any]:
    root_path = Path(root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = Path(manifest_path)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    # Preload hashes of previously imported files so re-running is idempotent.
    for existing in out_dir.glob("*.adofai"):
        try:
            # Normalize CRLF so the digest matches the in-memory serialization.
            raw = existing.read_bytes().replace(b"\r\n", b"\n")
            seen_hashes.add(hashlib.sha256(raw).hexdigest())
        except OSError:
            continue
    imported = 0
    skipped = 0
    skipped_backup = 0

    def handle_chart(raw: bytes, source: str, entry_name: str) -> None:
        nonlocal imported, skipped
        try:
            chart, repairs = _chart_from_bytes(raw)
        except Exception as exc:
            errors.append({"source": source, "entry": entry_name, "error": f"{type(exc).__name__}: {exc}"})
            return
        report: dict[str, Any] = {"ok": True, "removed_actions": {}, "removed_action_count": 0, "removed_decorations": 0}
        if strip:
            chart, report = strip_effects(chart)
        text = dump_chart(chart)
        digest = hashlib.sha256(text.encode("utf-8-sig")).hexdigest()
        if digest in seen_hashes:
            skipped += 1
            return
        seen_hashes.add(digest)
        name = f"{_safe_stem(Path(source).stem)}__{_safe_stem(Path(entry_name).stem)}.adofai"
        target = out_dir / name
        if target.exists():
            target = out_dir / f"{target.stem}_{digest[:8]}.adofai"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8-sig")
        rows.append(
            {
                "source": source,
                "entry": entry_name,
                "output": str(target.resolve()),
                "sha256": digest,
                "stripped": bool(strip and report["ok"]),
                "repairs": repairs,
                **report,
            }
        )
        if not report.get("ok", True):
            errors.append(
                {
                    "source": source,
                    "entry": entry_name,
                    "error": f"timing would change ({report['timing_error_ms']} ms); saved original",
                }
            )
        imported += 1

    for kind, path in _iter_sources(root_path):
        if kind == "file":
            handle_chart(path.read_bytes(), str(path), path.name)
            continue
        try:
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    if info.is_dir() or not info.filename.lower().endswith(".adofai"):
                        continue
                    if "__MACOSX" in info.filename:
                        continue
                    # Charts ship "backup.adofai" copies; they duplicate a main
                    # chart with a different save timestamp.
                    if Path(info.filename).stem.lower().startswith("backup"):
                        skipped_backup += 1
                        continue
                    if info.file_size > 40 * 1024 * 1024:
                        errors.append({"source": str(path), "entry": info.filename, "error": "entry too large"})
                        continue
                    handle_chart(archive.read(info), str(path), info.filename)
        except zipfile.BadZipFile:
            errors.append({"source": str(path), "entry": "", "error": "bad zip file"})

    # Keep provenance from earlier runs: the manifest is cumulative, not per-run.
    carried: list[dict[str, Any]] = []
    if manifest_file.exists():
        try:
            with manifest_file.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    output = row.get("output")
                    if output and Path(output).exists():
                        carried.append(row)
        except (OSError, json.JSONDecodeError):
            carried = []
    written = {row["output"] for row in rows}
    merged = [row for row in carried if row.get("output") not in written] + rows

    with manifest_file.open("w", encoding="utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "root": str(root_path.resolve()),
        "output_dir": str(out_dir.resolve()),
        "manifest": str(manifest_file.resolve()),
        "imported": imported,
        "skipped_duplicates": skipped,
        "skipped_backup": skipped_backup,
        "repaired": sum(1 for row in rows if row.get("repairs")),
        "errors": errors,
    }
