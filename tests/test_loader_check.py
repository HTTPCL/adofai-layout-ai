import json

from adofai_layout.loader_check import validate


def test_validate_set_speed_uses_only_the_active_value():
    payload = {
        "angleData": [0, 90],
        "settings": {"bpm": 120},
        "actions": [{"floor": 1, "eventType": "SetSpeed", "speedType": "Bpm",
                     "beatsPerMinute": 790.5, "bpmMultiplier": 0}],
    }
    assert validate(json.dumps(payload)) == []
    payload["actions"][0]["speedType"] = "Multiplier"
    assert any("bpmMultiplier" in problem for problem in validate(json.dumps(payload)))
