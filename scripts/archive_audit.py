"""Freeze archive provenance before the source zips are removed.

Once the downloads folder is gone, nothing can re-derive which chart came from
which archive entry. This script records that mapping (and the per-archive entry
list) so the curated dataset stays auditable, and reports any archive entry that
never produced an output file.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from adofai_layout.inventory import output_name


def _hash(path: Path) -> str:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def audit(archives: str | Path, data_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    archives_path = Path(archives)
    data = Path(data_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    inventory: dict[str, dict[str, Any]] = {}
    inv_file = data / "event_inventory.jsonl"
    if inv_file.exists():
        for line in inv_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                inventory[row["name"]] = row

    # Every curated chart, indexed by the name the importer would have produced.
    produced: dict[str, dict[str, Any]] = {}
    for folder in ("good", "rejected"):
        for path in sorted((data / folder).glob("*.adofai")):
            produced[path.stem] = {
                "output": str(path.resolve()),
                "folder": folder,
                "sha256": _hash(path),
                "bytes": path.stat().st_size,
            }

    archive_index: list[dict[str, Any]] = []
    entries_total = 0
    for zip_path in sorted(archives_path.glob("*.zip")):
        entry_rows = []
        try:
            with zipfile.ZipFile(zip_path) as archive:
                for info in archive.infolist():
                    entry_rows.append(
                        {"name": info.filename, "bytes": info.file_size, "dir": info.is_dir()}
                    )
        except zipfile.BadZipFile:
            archive_index.append({"archive": zip_path.name, "error": "bad zip"})
            continue
        entries_total += len(entry_rows)
        archive_index.append(
            {"archive": zip_path.name, "bytes": zip_path.stat().st_size, "entries": entry_rows}
        )

    provenance: list[dict[str, Any]] = []
    missing: list[str] = []
    for name, item in inventory.items():
        record = {
            "key": name,
            "source_archive": Path(item["source"]).name,
            "source_entry": item["entry"],
            "movement_events": item["movement_events"],
            "movement_total": item["movement_total"],
            "event_total": item["event_total"],
        }
        hit = produced.get(name)
        if hit:
            record.update(hit)
        else:
            # Trimmed by dedupe or by the minimum-tile rule; the archive is still
            # the only place it existed.
            record["output"] = ""
            record["note"] = "no retained file (duplicate layout or below tile floor)"
            missing.append(name)
        provenance.append(record)

    (out / "provenance.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in provenance) + "\n",
        encoding="utf-8",
    )
    (out / "archive_index.json").write_text(
        json.dumps(archive_index, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    retained = sum(1 for row in provenance if row["output"])
    return {
        "archives": len(archive_index),
        "archive_entries": entries_total,
        "inventory_rows": len(provenance),
        "retained_files": retained,
        "entries_without_file": len(missing),
        "provenance": str((out / "provenance.jsonl").resolve()),
        "archive_index": str((out / "archive_index.json").resolve()),
        "sample_missing": missing[:5],
    }
