"""Rebuild provenance without the source archives.

The importer deletes nothing, but the downloader that produced the zips does:
it wipes its own folder at the start of every batch. Once that happens the
archives are gone and `archive_audit.py` (which walks the zips) can no longer
describe where a chart came from.

This script uses what survives on disk:

* `data/import_manifest.jsonl` records source archive, entry name, sha256,
  stripped effect counts and timing error for every import.
* For the earliest batch, whose manifest rows were overwritten before the
  append fix, the archive can still be recovered from the file name, because
  the importer writes `<archive stem>__<entry stem>.adofai`.

Every row states which of the two it used, so a row is never presented as better
sourced than it is.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _manifest_index(manifest: Path) -> dict[str, dict[str, Any]]:
    if not manifest.exists():
        return {}
    index: dict[str, dict[str, Any]] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        output = row.get("output") or ""
        if not output:
            continue
        index[Path(output).name] = row
    return index


def build(data_dir: str | Path, out_dir: str | Path | None = None) -> dict[str, Any]:
    data = Path(data_dir)
    out = Path(out_dir) if out_dir else data
    out.mkdir(parents=True, exist_ok=True)

    manifest = _manifest_index(data / "import_manifest.jsonl")
    rows: list[dict[str, Any]] = []
    from_manifest = 0
    from_filename = 0
    unknown = 0

    for folder in ("good", "rejected"):
        for path in sorted((data / folder).glob("*.adofai")):
            record: dict[str, Any] = {
                "output": path.name,
                "folder": folder,
                "sha256": _hash(path),
                "bytes": path.stat().st_size,
            }
            hit = manifest.get(path.name)
            if hit:
                record.update(
                    {
                        "source_archive": Path(hit.get("source", "")).name,
                        "source_entry": hit.get("entry", ""),
                        "source_known": "manifest",
                        "stripped": hit.get("stripped"),
                        "removed_action_count": hit.get("removed_action_count"),
                        "removed_decorations": hit.get("removed_decorations"),
                        "timing_error_ms": hit.get("timing_error_ms"),
                        "repairs": hit.get("repairs"),
                    }
                )
                from_manifest += 1
            else:
                stem = path.stem
                if "__" in stem:
                    archive_stem, entry_stem = stem.split("__", 1)
                    record.update(
                        {
                            "source_archive": archive_stem + ".zip",
                            "source_entry": entry_stem + ".adofai",
                            "source_known": "filename",
                            "stripped": None,
                            "removed_action_count": None,
                            "removed_decorations": None,
                            "timing_error_ms": None,
                            "repairs": None,
                        }
                    )
                    from_filename += 1
                else:
                    record.update(
                        {
                            "source_archive": "",
                            "source_entry": "",
                            "source_known": "unknown",
                        }
                    )
                    unknown += 1
            rows.append(record)

    (out / "provenance.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )

    per_archive = Counter(row["source_archive"] for row in rows if row["source_archive"])
    index = {
        "note": (
            "Source .zip files were removed by the downloader between batches. "
            "This index records what the retained files claim about their origin; "
            "byte-level archive listings are unavailable."
        ),
        "retained_files": len(rows),
        "source_known": {
            "manifest": from_manifest,
            "filename": from_filename,
            "unknown": unknown,
        },
        "archives": [
            {"archive": name, "retained_files": count}
            for name, count in per_archive.most_common()
        ],
    }
    (out / "archive_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    return {
        "retained_files": len(rows),
        "source_known": index["source_known"],
        "distinct_archives": len(per_archive),
        "top_archives": per_archive.most_common(3),
        "provenance": str((out / "provenance.jsonl").resolve()),
        "archive_index": str((out / "archive_index.json").resolve()),
    }


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    print(json.dumps(build(target), ensure_ascii=False, indent=2))
