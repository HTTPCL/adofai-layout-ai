"""A complete, loadable `settings` block.

ADOFAI's `LevelData.Decode` is a straight-line reader: it walks a fixed list of
keys and converts each one with `Convert.ToInt32` / `Convert.ToInt64` /
`Convert.ToBoolean` / `Enum.Parse`. Two consequences matter here:

* A missing key is tolerated (the field keeps its default), but a key that is
  present with the wrong shape is fatal. Writing `"version": "3.0.0"` reads as
  `Convert.ToInt32("3.0.0")` and the level refuses to open with
  "Input string was not in a correct format".
* Booleans must be JSON booleans in version 15+ charts. Older charts store
  `"Enabled"` / `"Disabled"`, and `Convert.ToBoolean("Enabled")` throws too, so
  never mix the two conventions.

The template below is copied from a version 15 chart saved by the current
editor, so every key exists with the type the game expects. `default_settings`
overrides only what a generated chart actually differs in.
"""

from __future__ import annotations

from typing import Any

#: Chart format version. 15 is what most of the current workshop uses, and it is
#: the version our timing model was validated against.
CHART_VERSION = 15

DEFAULT_SETTINGS: dict[str, Any] = {
    "version": CHART_VERSION,
    "artist": "",
    "specialArtistType": "None",
    "artistPermission": "",
    "song": "",
    "author": "",
    "separateCountdownTime": True,
    "previewImage": "",
    "previewIcon": "",
    "previewIconColor": "003f52",
    "previewSongStart": 0,
    "previewSongDuration": 10,
    "seizureWarning": False,
    "levelDesc": "",
    "levelTags": "",
    "artistLinks": "",
    "speedTrialAim": 0,
    "difficulty": 1,
    "requiredMods": [],
    "songFilename": "",
    "bpm": 100,
    "volume": 100,
    "offset": 0,
    "pitch": 100,
    "hitsound": "Kick",
    "hitsoundVolume": 100,
    "countdownTicks": 4,
    "trackColorType": "Single",
    "trackColor": "debb7b",
    "secondaryTrackColor": "ffffff",
    "trackColorAnimDuration": 2,
    "trackColorPulse": "None",
    "trackPulseLength": 10,
    "trackStyle": "Standard",
    "trackTexture": "",
    "trackTextureScale": 1,
    "trackGlowIntensity": 100,
    "trackAnimation": "None",
    "beatsAhead": 3,
    "trackDisappearAnimation": "None",
    "beatsBehind": 4,
    "backgroundColor": "000000",
    "showDefaultBGIfNoImage": True,
    "showDefaultBGTile": False,
    "defaultBGTileColor": "101121",
    "defaultBGShapeType": "Default",
    "defaultBGShapeColor": "ffffff",
    "bgImage": "",
    "bgImageColor": "ffffff",
    "parallax": [100, 100],
    "bgDisplayMode": "FitToScreen",
    "imageSmoothing": True,
    "lockRot": False,
    "loopBG": False,
    "scalingRatio": 100,
    "relativeTo": "Player",
    "position": [0, 0],
    "rotation": 0,
    "zoom": 300,
    "pulseOnFloor": True,
    "bgVideo": "",
    "loopVideo": False,
    "vidOffset": 0,
    "floorIconOutlines": True,
    "stickToFloors": True,
    "planetEase": "Linear",
    "planetEaseParts": 1,
    "planetEasePartBehavior": "Mirror",
    "defaultTextColor": "ffffff",
    "defaultTextShadowColor": "00000050",
    "congratsText": "",
    "perfectText": "",
    "legacyFlash": False,
    "legacyCamRelativeTo": False,
    "legacySpriteTiles": False,
    "legacyTween": False,
    "disableV15Features": False,
    "unscaledSize": 200,
    "startCamLowVFX": "Disabled",
    "songURL": "",
    "customClass": "",
}


def default_settings(**overrides: Any) -> dict[str, Any]:
    """Return a complete settings block with `overrides` applied on top.

    Mutable defaults (lists) are copied so callers can't corrupt the template.
    """
    settings = {key: (list(value) if isinstance(value, list) else value) for key, value in DEFAULT_SETTINGS.items()}
    for key, value in overrides.items():
        if value is None:
            continue
        settings[key] = value
    # The version is not negotiable: the game parses it as an integer.
    settings["version"] = int(settings.get("version") or CHART_VERSION)
    return settings
