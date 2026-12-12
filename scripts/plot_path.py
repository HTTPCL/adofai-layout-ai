"""Rasterise a chart's path to PNG with nothing but the standard library.

No Pillow here, so the drawing is a Bresenham line into a byte buffer and the
encoding is a zlib-compressed RGB scanline stream - enough to eyeball whether a
layout coils into itself or reads as a chart.
"""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adofai_layout.parser import load_chart  # noqa: E402


def jump_offsets(chart, count: int) -> list[tuple[float, float]]:
    """Cumulative `PositionTrack` offset per tile, as the game applies it."""
    offsets = [(0.0, 0.0)] * count
    events = [
        action
        for action in chart.actions
        if action.get("eventType") == "PositionTrack" and not action.get("editorOnly")
    ]
    for index in range(count):
        floor = index + 1
        dx = dy = 0.0
        for action in events:
            try:
                event_floor = int(action.get("floor", 0))
            except (TypeError, ValueError):
                continue
            if action.get("justThisTile"):
                if event_floor != floor:
                    continue
            elif event_floor > floor:
                continue
            offset = action.get("positionOffset") or [0.0, 0.0]
            dx += float(offset[0])
            dy += float(offset[1])
        offsets[index] = (dx, dy)
    return offsets


def path_points(chart) -> list[tuple[float, float]]:
    points = [(0.0, 0.0)]
    heading = 0.0
    for index in range(1, len(chart.angle_data)):
        rotation = (180.0 - (chart.angle_data[index - 1] - chart.angle_data[index])) % 360.0
        if index in chart.mid_twirl:
            rotation = 180.0
        heading += 180.0 - rotation
        x, y = points[-1]
        points.append((x + math.cos(math.radians(heading)), y + math.sin(math.radians(heading))))
    offsets = jump_offsets(chart, len(points))
    return [(x + offsets[i][0], y + offsets[i][1]) for i, (x, y) in enumerate(points)]


class Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray(b"\x0d\x0d\x12" * (width * height))

    def dot(self, x: int, y: int, colour: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            offset = (y * self.width + x) * 3
            self.pixels[offset : offset + 3] = bytes(colour)

    def line(self, x0: int, y0: int, x1: int, y1: int, colour: tuple[int, int, int]) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            self.dot(x0, y0, colour)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def png(self) -> bytes:
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)
            raw += self.pixels[y * stride : (y + 1) * stride]
        def chunk(tag: bytes, payload: bytes) -> bytes:
            return (
                struct.pack(">I", len(payload))
                + tag
                + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
            )

        header = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
            + chunk(b"IEND", b"")
        )


def render(chart_path: str | Path, out_path: str | Path, size: int = 900) -> dict:
    chart = load_chart(chart_path)
    points = path_points(chart)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    scale = (size - 40) / span
    canvas = Canvas(size, size)
    converted = [
        (
            int((x - min(xs)) * scale) + 20,
            size - 20 - int((y - min(ys)) * scale),
        )
        for x, y in points
    ]
    total = len(converted)
    for index in range(total - 1):
        # Older segments fade towards blue so self-overlap is visible as bright
        # crossings rather than a single flat scribble.
        shade = int(70 + 170 * index / max(1, total - 2))
        canvas.line(*converted[index], *converted[index + 1], (shade, 120, 255 - shade // 2))
    canvas.dot(*converted[0], (80, 255, 120))
    canvas.dot(*converted[-1], (255, 90, 90))
    Path(out_path).write_bytes(canvas.png())
    return {"tiles": len(chart.angle_data), "width": round(max(xs) - min(xs), 2), "height": round(max(ys) - min(ys), 2)}


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        source, target = argument.split("=")
        print(source, render(source, target))
