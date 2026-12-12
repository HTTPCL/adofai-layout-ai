"""Core chart model.

The model intentionally stores angleData rather than pathData. ADOFAI accepts
both, but angleData is the representation we need for layout and timing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chart:
    angle_data: list[float]
    bpm: float
    settings: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)
    decorations: list[dict[str, Any]] = field(default_factory=list)
    path_data: str | None = None
    mid_twirl: set[int] = field(default_factory=set)
    source: str | None = None

    @property
    def tile_count(self) -> int:
        return len(self.angle_data)

    @property
    def segment_count(self) -> int:
        return max(0, len(self.angle_data) - 1)

    def speed_actions(self) -> list[dict[str, Any]]:
        return [a for a in self.actions if a.get("eventType") == "SetSpeed"]

    def twirl_floors(self) -> set[int]:
        return {
            int(a["floor"])
            for a in self.actions
            if a.get("eventType") == "Twirl" and isinstance(a.get("floor"), int)
        }

    def clone(self) -> "Chart":
        return Chart(
            angle_data=list(self.angle_data),
            bpm=self.bpm,
            settings=dict(self.settings),
            actions=[dict(a) for a in self.actions],
            decorations=[dict(d) for d in self.decorations],
            path_data=self.path_data,
            mid_twirl=set(self.mid_twirl),
            source=self.source,
        )
