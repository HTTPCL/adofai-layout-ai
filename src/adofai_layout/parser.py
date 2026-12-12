"""Read and write .adofai files.

The parser is deliberately defensive: real workshop charts contain BOMs,
trailing commas, mid-spin tiles (999), and occasional non-finite values.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from .model import Chart
from .settings import DEFAULT_SETTINGS as _TEMPLATE


PATH_MAP = {
    "R": 0,
    "p": 15,
    "J": 30,
    "E": 45,
    "T": 60,
    "o": 75,
    "U": 90,
    "q": 105,
    "G": 120,
    "Q": 135,
    "H": 150,
    "W": 165,
    "L": 180,
    "x": 195,
    "N": 210,
    "Z": 225,
    "F": 240,
    "V": 255,
    "D": 270,
    "Y": 285,
    "B": 300,
    "C": 315,
    "M": 330,
    "A": 345,
    "!": 999,
}

DEFAULT_SETTINGS: dict[str, Any] = dict(_TEMPLATE)


def normalize_angle(value: float) -> float:
    """Normalize any finite angle into [0, 360)."""
    if not math.isfinite(value):
        return 0.0
    value = math.fmod(value, 360.0)
    if value < 0:
        value += 360.0
    if value >= 360.0:
        value -= 360.0
    return value


def path_data_to_angles(path_data: str) -> tuple[list[float], set[int]]:
    """Convert legacy pathData into angleData.

    Returns the angle list and the indices of mid-spin tiles.
    """
    angles: list[float] = []
    mid_twirl: set[int] = set()
    for raw in path_data:
        if raw not in PATH_MAP:
            raise ValueError(f"unknown pathData character: {raw!r}")
        value = PATH_MAP[raw]
        if value == 999:
            if not angles:
                angles.append(180.0)
            else:
                angles.append(normalize_angle(angles[-1] + 180.0))
            mid_twirl.add(len(angles) - 1)
        elif value == 555:
            prev = angles[-1] if angles else 0.0
            angles.append(normalize_angle(prev + 72.0))
        elif value == 666:
            prev = angles[-1] if angles else 0.0
            angles.append(normalize_angle(prev - 72.0))
        elif value == 777:
            prev = angles[-1] if angles else 0.0
            angles.append(normalize_angle(prev + 360.0 / 7.0))
        elif value == 888:
            prev = angles[-1] if angles else 0.0
            angles.append(normalize_angle(prev - 360.0 / 7.0))
        else:
            angles.append(normalize_angle(float(value)))
    return angles, mid_twirl


def parse_chart(data: dict[str, Any], source: str | None = None) -> Chart:
    settings = dict(DEFAULT_SETTINGS)
    settings.update(data.get("settings") or {})
    bpm = float(settings.get("bpm", 100) or 100)
    if bpm <= 0 or not math.isfinite(bpm):
        bpm = 100.0
        settings["bpm"] = bpm

    mid_twirl: set[int] = set()
    path_data: str | None = None

    if data.get("angleData") is not None:
        angles: list[float] = []
        for raw in data["angleData"]:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                value = 0.0
            if value == 999.0:
                if not angles:
                    value = 180.0
                else:
                    value = angles[-1] + 180.0
                mid_twirl.add(len(angles))
            angles.append(normalize_angle(value))
    elif data.get("pathData") is not None:
        path_data = str(data["pathData"])
        angles, mid_twirl = path_data_to_angles(path_data)
    else:
        raise ValueError("chart has neither angleData nor pathData")

    return Chart(
        angle_data=angles,
        bpm=bpm,
        settings=settings,
        actions=list(data.get("actions") or []),
        decorations=list(data.get("decorations") or []),
        path_data=path_data,
        mid_twirl=mid_twirl,
        source=source,
    )


def _strip_trailing_commas(text: str) -> str:
    return re.sub(r",(\s*[}\]])", r"\1", text)


def _insert_missing_commas(text: str, limit: int = 64) -> tuple[str, bool]:
    """Insert commas where the parser reports a missing delimiter.

    Real charts are missing separators in two places: between objects inside an
    array (`}{`) and between a closed array/object and the next key
    (`] "decorations":`). A regex only catches the first, so instead of guessing
    we let the JSON parser point at the exact offset. Bounded, and it only ever
    inserts a comma, never removes content.
    """
    out = text
    inserted = False
    for _ in range(limit):
        try:
            json.loads(out, strict=False)
            return out, inserted
        except json.JSONDecodeError as exc:
            if exc.msg != "Expecting ',' delimiter" or not 0 < exc.pos < len(out):
                return out, inserted
            if out[exc.pos] == ",":
                return out, inserted
            out = out[: exc.pos] + "," + out[exc.pos :]
            inserted = True
    return out, inserted


def parse_chart_text(text: str, *, source: str = "") -> tuple[Chart, list[str]]:
    """Parse .adofai JSON, repairing known real-world defects.

    Returns the chart and the list of repairs applied, so callers can record
    that the file was not byte-identical to the original.
    """
    repairs: list[str] = []
    data: Any = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if data is None:
        try:
            data = json.loads(text, strict=False)
            repairs.append("control_chars")
        except json.JSONDecodeError:
            data = None

    if data is None:
        cleaned = _strip_trailing_commas(text)
        try:
            data = json.loads(cleaned, strict=False)
            repairs = ["control_chars", "trailing_commas"]
        except json.JSONDecodeError:
            data = None

    if data is None:
        patched, inserted = _insert_missing_commas(cleaned, limit=64)
        if inserted:
            try:
                data = json.loads(patched, strict=False)
                repairs = ["control_chars", "trailing_commas", "missing_commas"]
            except json.JSONDecodeError:
                data = None

    if data is None:
        # Last resort: comma insertion on the untouched text, in case removing a
        # trailing comma moved the offsets the parser was pointing at.
        patched, inserted = _insert_missing_commas(text, limit=64)
        if inserted:
            try:
                data = json.loads(patched, strict=False)
                repairs = ["control_chars", "missing_commas"]
            except json.JSONDecodeError:
                data = None

    if data is None:
        # Re-raise the original failure so the message points at the real file.
        json.loads(_strip_trailing_commas(text), strict=False)

    if not isinstance(data, dict):
        raise ValueError("top-level .adofai JSON must be an object")
    return parse_chart(data, source=source), repairs


def load_chart(path: str | Path) -> Chart:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig")
    chart, _ = parse_chart_text(text, source=str(Path(path)))
    return chart


#: Decimals kept in an exported angle. Four was enough to look right and not
#: enough to keep time: a heading that far off moves a tile's duration by up to
#: 5.3e-3 ms, which is over this project's 1e-3 ms budget and enough to change
#: which side of a rounding step a timing comparison falls on. Eight decimals
#: brings the round trip down to ~2e-7 ms, which is float noise.
ANGLE_DECIMALS = 8


def _export_angle(value: float) -> float:
    """Round for export, then keep the result inside [0, 360).

    A heading of 359.999999999 rounds to 360.0, which is not a legal value: the
    game reads it as a full spin and the tile's duration doubles. Fold it to
    zero.
    """
    rounded = round(normalize_angle(float(value)), ANGLE_DECIMALS)
    if rounded >= 360.0:
        return 0.0
    return rounded


def dump_chart(chart: Chart) -> str:
    """Serialize a chart exactly as export_chart would write it."""
    settings = dict(chart.settings)
    settings["bpm"] = chart.bpm
    settings["version"] = int(settings.get("version") or 15)
    payload = {
        "angleData": [_export_angle(x) for x in chart.angle_data],
        "settings": settings,
        "actions": chart.actions,
        "decorations": chart.decorations,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    return text


def export_chart(chart: Chart, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dump_chart(chart), encoding="utf-8-sig")
    return output
