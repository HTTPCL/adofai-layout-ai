# Examples

`timestamps_400ms.json` is a synthetic 19-point timestamp list. It matches the
rosette demo: 18 intervals of 400 ms at 100 BPM, with 120-degree rotations.

Input formats accepted by the CLI:

- a JSON array of milliseconds: `[0, 400, 800, ...]`
- an object with `timestamps_ms`, `timestamps` or `points`
- an array of objects with `t_ms`, `t` or `time`

Timestamps must be strictly increasing. The first point is the starting tile.
