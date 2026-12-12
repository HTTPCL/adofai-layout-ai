"""Check a .adofai file the way the game's loader does, before opening it.

`LevelData.Decode` reads a fixed key list and runs `Convert.ToInt32`,
`Convert.ToBoolean` and `Enum.Parse` on the values. Any mismatch throws and the
level refuses to load with a message that names the .NET call but not the key,
which is why chasing these by hand is painful:

    Input string was not in a correct format.
    at System.Convert.ToInt32 (System.String value, ...)

This script triages that class of failure offline. The command line wrapper lives in `scripts/validate_chart.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .settings import default_settings

INT_KEYS = (
    "version",
    "previewSongStart",
    "previewSongDuration",
    "speedTrialAim",
    "difficulty",
    "volume",
    "offset",
    "pitch",
    "hitsoundVolume",
    "countdownTicks",
    "trackPulseLength",
    "trackGlowIntensity",
    "beatsAhead",
    "beatsBehind",
    "scalingRatio",
    "vidOffset",
    "planetEaseParts",
    "unscaledSize",
)

FLOAT_KEYS = ("bpm", "trackColorAnimDuration", "trackTextureScale", "rotation", "zoom")

BOOL_KEYS = (
    "separateCountdownTime",
    "seizureWarning",
    "showDefaultBGIfNoImage",
    "showDefaultBGTile",
    "imageSmoothing",
    "lockRot",
    "loopBG",
    "pulseOnFloor",
    "loopVideo",
    "floorIconOutlines",
    "stickToFloors",
    "legacyFlash",
    "legacyCamRelativeTo",
    "legacySpriteTiles",
    "legacyTween",
    "disableV15Features",
)

ENUMS: dict[str, set[str]] = {
    "specialArtistType": {"None", "Artist", "Permission", "Custom"},
    "hitsound": {"Kick", "Sizzle", "Hit", "Sidestick", "Stick", "Riser", "Hat", "Chuck", "Shaker", "Shatter", "Reverb", "None"},
    "trackColorType": {"Single", "Stripes", "Gradient", "Blend"},
    "trackColorPulse": {"None", "Forward", "Backward"},
    "trackStyle": {"Standard", "Gems", "Minimal", "Neon", "Basic"},
    "trackAnimation": {"None", "Scrub", "Fade"},
    "trackDisappearAnimation": {"None", "Fade"},
    "bgDisplayMode": {"FitToScreen", "Unscaled", "Tiled"},
    "relativeTo": {"Player", "Tile", "Global"},
    "planetEase": {"Linear", "InOutSine", "OutQuint", "InQuad", "InOutQuad", "InCubic", "InQuart", "InQuint"},
    "planetEasePartBehavior": {"Mirror", "Repeat", "None"},
    "defaultBGShapeType": {"Default", "Disabled"},
}

PAUSE_EVENTS = {"Pause", "Twirl", "SetSpeed", "Flash", "MoveTrack", "ColorTrack", "PositionTrack"}


def _int_like(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return value.is_integer()
    if isinstance(value, str):
        return value.strip().lstrip("+-").isdigit() and value.strip() not in {"", "+", "-"}
    return False


def validate(source: Path | str) -> list[str]:
    """Return a list of load-blocking problems; empty means the level should open.

    Accepts a path or the chart text itself, so tests can check an in-memory dump.
    """
    problems: list[str] = []
    if isinstance(source, Path):
        label = str(source)
        raw = source.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                return [f"{label}: not valid UTF-8"]
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                return [f"{label}: not valid UTF-8 (the game requires UTF-8)"]
    else:
        label = "<text>"
        text = source

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return [f"{label}: JSON syntax error at line {exc.lineno} col {exc.colno}: {exc.msg}"]

    if not isinstance(data, dict):
        return [f"{label}: top level must be an object"]

    settings = data.get("settings")
    if not isinstance(settings, dict):
        problems.append("settings: missing or not an object")
        settings = {}

    for key in INT_KEYS:
        if key in settings and not _int_like(settings[key]):
            problems.append(
                f"settings.{key} = {settings[key]!r}: the game runs Convert.ToInt32 on it, "
                f"so it must be an integer (got {type(settings[key]).__name__})"
            )

    for key in FLOAT_KEYS:
        value = settings.get(key)
        if value is None:
            continue
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"settings.{key} = {value!r}: must be a number")
        elif not math.isfinite(float(value)):
            problems.append(f"settings.{key} = {value!r}: must be finite")

    for key in BOOL_KEYS:
        if key not in settings:
            continue
        value = settings[key]
        if isinstance(value, bool):
            continue
        if isinstance(value, str) and value in {"Enabled", "Disabled"}:
            problems.append(
                f"settings.{key} = {value!r}: version 15 charts use JSON booleans; "
                f"Convert.ToBoolean('Enabled') throws"
            )
        else:
            problems.append(f"settings.{key} = {value!r}: must be true/false")

    for key, allowed in ENUMS.items():
        if key in settings and settings[key] not in allowed:
            problems.append(f"settings.{key} = {settings[key]!r}: not one of {sorted(allowed)}")

    for key in ("parallax", "position"):
        value = settings.get(key)
        if value is not None and (
            not isinstance(value, list) or len(value) != 2 or not all(isinstance(v, (int, float)) for v in value)
        ):
            problems.append(f"settings.{key} = {value!r}: must be a two-number array")

    if "requiredMods" in settings and not isinstance(settings["requiredMods"], list):
        problems.append("settings.requiredMods: must be an array of strings")

    angles = data.get("angleData")
    if angles is None and data.get("pathData") is None:
        problems.append("angleData: neither angleData nor pathData present")
    if isinstance(angles, list):
        for index, value in enumerate(angles):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                problems.append(f"angleData[{index}] = {value!r}: must be a number")
                break
            if not math.isfinite(float(value)):
                problems.append(f"angleData[{index}] = {value!r}: not finite")
                break
            if not 0.0 <= float(value) < 360.0:
                problems.append(f"angleData[{index}] = {value!r}: outside [0, 360)")
                break
    tile_count = len(angles) if isinstance(angles, list) else len(str(data.get("pathData", "")))

    actions = data.get("actions") or []
    if not isinstance(actions, list):
        problems.append("actions: must be an array")
        actions = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            problems.append(f"actions[{index}]: must be an object")
            continue
        floor = action.get("floor")
        event = action.get("eventType")
        if not _int_like(floor):
            problems.append(f"actions[{index}].floor = {floor!r}: must be an integer")
        elif not 1 <= int(float(floor)) <= tile_count:
            problems.append(
                f"actions[{index}].floor = {floor}: outside 1..{tile_count}, the game drops it silently"
            )
        if not isinstance(event, str):
            problems.append(f"actions[{index}].eventType: must be a string")
            continue
        if event == "Pause":
            duration = action.get("duration")
            if not isinstance(duration, (int, float)) or isinstance(duration, bool):
                problems.append(f"actions[{index}].duration = {duration!r}: must be a number of beats")
            elif duration < 0:
                problems.append(f"actions[{index}].duration = {duration}: negative")
        elif event == "SetSpeed":
            mode = action.get("speedType", "Multiplier")
            if mode not in {"Multiplier", "Bpm"}:
                problems.append(f"actions[{index}].speedType = {action.get('speedType')!r}: unknown")
                continue
            field = "bpmMultiplier" if mode == "Multiplier" else "beatsPerMinute"
            speed = action.get(field)
            if speed is None:
                problems.append(f"actions[{index}]: SetSpeed without {field}")
            elif isinstance(speed, (int, float)) and (not math.isfinite(speed) or speed <= 0):
                problems.append(f"actions[{index}].{field} = {speed}: must be finite and positive")
        elif event == "PositionTrack":
            offset = action.get("positionOffset")
            if (
                not isinstance(offset, list)
                or len(offset) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in offset)
            ):
                problems.append(
                    f"actions[{index}].positionOffset = {offset!r}: must be [x, y] numbers"
                )
            relative = action.get("relativeTo")
            if (
                not isinstance(relative, list)
                or len(relative) != 2
                or not isinstance(relative[1], str)
                or relative[1] not in {"ThisTile", "Global", "LastPosition"}
            ):
                problems.append(
                    f"actions[{index}].relativeTo = {relative!r}: must be [tile, "
                    "ThisTile|Global|LastPosition]"
                )
            for flag in ("justThisTile", "editorOnly"):
                value = action.get(flag, False)
                if not isinstance(value, bool):
                    problems.append(f"actions[{index}].{flag} = {value!r}: must be a boolean")
        elif event not in PAUSE_EVENTS:
            problems.append(f"actions[{index}].eventType = {event!r}: unknown event")

    return problems


def fix(path: Path) -> None:
    """Repair the settings block in place, keeping angles, actions and audio name."""
    data = json.loads(path.read_bytes().decode("utf-8-sig"))
    current = data.get("settings") or {}
    repaired = default_settings()
    for key, value in current.items():
        if key == "version":
            continue
        if key in BOOL_KEYS and isinstance(value, str):
            value = value == "Enabled"
        if key in INT_KEYS and isinstance(value, float) and value.is_integer():
            value = int(value)
        repaired[key] = value
    data["settings"] = repaired
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8-sig")


