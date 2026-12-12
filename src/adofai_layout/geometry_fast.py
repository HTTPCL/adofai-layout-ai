"""Vectorised twin of `geometry.self_intersections`.

The reference implementation walks every non-adjacent segment pair in Python.
Metrics are computed after downsampling to 400 points, so that is ~80k pairs per
chart and it dominated the whole training pipeline (94% of the time in the
negative-mining loop).

This module reproduces the *exact* same decisions — proper crossings plus the
collinear-overlap fallbacks, including the endpoint and closure rules — but one
chart at a time with NumPy broadcasting, and a batch entry point that can run on
a GPU through PyTorch when it is installed.

The reference function is kept as the source of truth: `tests` assert both agree
on real charts.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

EPS = 1e-9


_MASK_CACHE: dict[int, np.ndarray] = {}


def _pair_mask(count: int) -> np.ndarray:
    """Boolean mask for all (i, j) with j >= i + 2. Cached per segment count."""
    mask = _MASK_CACHE.get(count)
    if mask is None:
        idx = np.arange(count)
        i, j = np.meshgrid(idx, idx, indexing="ij")
        mask = j >= i + 2
        _MASK_CACHE[count] = mask
    return mask


def _closer_than(ax, ay, bx, by, eps: float):
    """|a-b| <= eps via squared distance; hypot is far slower in bulk."""
    dx = ax - bx
    dy = ay - by
    return dx * dx + dy * dy <= eps * eps


def _cross(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _on_segment(ax, ay, bx, by, px, py, eps: float):
    return (
        (np.minimum(ax, bx) - eps <= px)
        & (px <= np.maximum(ax, bx) + eps)
        & (np.minimum(ay, by) - eps <= py)
        & (py <= np.maximum(ay, by) + eps)
        & (np.abs(_cross(ax, ay, bx, by, px, py)) <= eps)
    )


def _hits(points: Sequence[Sequence[float]], eps: float = EPS) -> np.ndarray:
    """Boolean mask over (i, j) pairs: does the pair intersect?"""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        return np.zeros(0, dtype=bool)
    a1, a2 = pts[:-1], pts[1:]
    count = len(a1)
    mask = _pair_mask(count)

    # Broadcast instead of gathering with fancy indices: 400x400 arrays are tiny
    # and this avoids materialising an 80k-element index pair per chart.
    x1 = a1[:, 0][:, None]
    y1 = a1[:, 1][:, None]
    x2 = a2[:, 0][:, None]
    y2 = a2[:, 1][:, None]
    x3 = a1[:, 0][None, :]
    y3 = a1[:, 1][None, :]
    x4 = a2[:, 0][None, :]
    y4 = a2[:, 1][None, :]

    closure_row = np.zeros((1, count), dtype=bool)
    closure_row[0, count - 1] = _closer_than(
        pts[0, 0], pts[0, 1], pts[-1, 0], pts[-1, 1], eps
    )
    closure = closure_row & (np.arange(count)[:, None] == 0)

    shared = (
        _closer_than(x1, y1, x3, y3, eps)
        | _closer_than(x1, y1, x4, y4, eps)
        | _closer_than(x2, y2, x3, y3, eps)
        | _closer_than(x2, y2, x4, y4, eps)
    )

    d1 = _cross(x3, y3, x4, y4, x1, y1)
    d2 = _cross(x3, y3, x4, y4, x2, y2)
    d3 = _cross(x1, y1, x2, y2, x3, y3)
    d4 = _cross(x1, y1, x2, y2, x4, y4)

    proper = (
        (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps)))
        & (((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps)))
    )
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    proper_ok = proper & (np.abs(denom) > eps)

    hit = proper_ok & ~shared & ~closure & mask

    # The collinear/touching branch costs ~40 temporary arrays if evaluated on
    # the full grid, and it can only fire where one of the cross products is
    # already ~0. Evaluate it only on those few pairs.
    near = (np.abs(d1) <= eps) | (np.abs(d2) <= eps) | (np.abs(d3) <= eps) | (np.abs(d4) <= eps)
    near = near & ~shared & ~closure & mask
    if near.any():
        rows, cols = np.nonzero(near)
        shape = (count, count)
        X1, Y1 = np.broadcast_to(x1, shape), np.broadcast_to(y1, shape)
        X2, Y2 = np.broadcast_to(x2, shape), np.broadcast_to(y2, shape)
        X3, Y3 = np.broadcast_to(x3, shape), np.broadcast_to(y3, shape)
        X4, Y4 = np.broadcast_to(x4, shape), np.broadcast_to(y4, shape)
        a1x, a1y = X1[rows, cols], Y1[rows, cols]
        a2x, a2y = X2[rows, cols], Y2[rows, cols]
        b1x, b1y = X3[rows, cols], Y3[rows, cols]
        b2x, b2y = X4[rows, cols], Y4[rows, cols]
        touch = (
            ((np.abs(d1[rows, cols]) <= eps) & _on_segment(b1x, b1y, b2x, b2y, a1x, a1y, eps))
            | ((np.abs(d2[rows, cols]) <= eps) & _on_segment(b1x, b1y, b2x, b2y, a2x, a2y, eps))
            | ((np.abs(d3[rows, cols]) <= eps) & _on_segment(a1x, a1y, a2x, a2y, b1x, b1y, eps))
            | ((np.abs(d4[rows, cols]) <= eps) & _on_segment(a1x, a1y, a2x, a2y, b2x, b2y, eps))
        )
        hit[rows[touch], cols[touch]] = True

    return hit[mask]


def count_intersections(points: Sequence[Sequence[float]], eps: float = EPS) -> int:
    return int(_hits(points, eps).sum())


def count_intersections_batch(
    charts: Sequence[Sequence[Sequence[float]]], eps: float = EPS, chunk: int = 16
) -> list[int]:
    """Count intersections for many charts; uses the GPU when available.

    Batching is the whole point: one 400-point chart is too small to pay for a
    kernel launch, so the GPU only wins when several charts travel together.
    On any backend failure the CPU path answers instead, and the reason is
    recorded so a silent fallback cannot masquerade as a fast run.
    """
    backend = _torch_backend()
    if backend is not None:
        try:
            return backend(charts, eps, chunk)
        except Exception as exc:  # pragma: no cover - hardware dependent
            _TORCH_CACHE["error"] = f"{type(exc).__name__}: {exc}"
            _TORCH_CACHE.pop("fn", None)
    return [count_intersections(points, eps) for points in charts]


def backend_report() -> dict[str, Any]:
    """What actually ran: 'cuda' or 'numpy', plus the last GPU failure if any."""
    name = backend_name()
    return {"backend": name, "error": _TORCH_CACHE.get("error", "")}


_TORCH_CACHE: dict[str, Any] = {}


def _torch_backend():
    """Batched GPU implementation, or None when torch/CUDA is unavailable.

    Charts are padded to a common length and processed in chunks, because a
    single 400-segment chart is far too small to pay for a kernel launch.
    """
    if "fn" in _TORCH_CACHE:
        return _TORCH_CACHE["fn"]
    fn = None
    try:
        import torch as th

        if th.cuda.is_available():
            device = th.device("cuda")

            def run(charts, eps=EPS, chunk=16):
                lengths = [len(c) for c in charts]
                if not lengths:
                    return []
                n = max(lengths)
                if n < 4:
                    return [0] * len(charts)
                seg = n - 1
                idx = th.arange(seg, device=device)
                # j >= i + 2 skips a segment against itself and its neighbours.
                flat_mask = idx[None, :] >= idx[:, None] + 2
                out = [0] * len(charts)
                for start in range(0, len(charts), chunk):
                    block = charts[start : start + chunk]
                    size = len(block)
                    # float64 matters: the reference compares against eps=1e-9,
                    # which float32 cannot represent at this coordinate scale.
                    buf = th.zeros((size, n, 2), dtype=th.float64, device=device)
                    segs = th.zeros(size, dtype=th.int64, device=device)
                    for row, points in enumerate(block):
                        pts = th.as_tensor(np.asarray(points, dtype=np.float64), device=device)
                        buf[row, : pts.shape[0]] = pts
                        segs[row] = max(0, pts.shape[0] - 1)
                    a1, a2 = buf[:, :-1], buf[:, 1:]
                    x1, y1 = a1[:, :, 0][:, :, None], a1[:, :, 1][:, :, None]
                    x2, y2 = a2[:, :, 0][:, :, None], a2[:, :, 1][:, :, None]
                    x3, y3 = a1[:, :, 0][:, None, :], a1[:, :, 1][:, None, :]
                    x4, y4 = a2[:, :, 0][:, None, :], a2[:, :, 1][:, None, :]

                    def cr(ax, ay, bx, by, cx, cy):
                        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

                    def near(ax, ay, bx, by):
                        dx, dy = ax - bx, ay - by
                        return dx * dx + dy * dy <= eps * eps

                    def on_seg(ax, ay, bx, by, px, py):
                        return (
                            (th.minimum(ax, bx) - eps <= px)
                            & (px <= th.maximum(ax, bx) + eps)
                            & (th.minimum(ay, by) - eps <= py)
                            & (py <= th.maximum(ay, by) + eps)
                            & (th.abs(cr(ax, ay, bx, by, px, py)) <= eps)
                        )

                    shared = (
                        near(x1, y1, x3, y3)
                        | near(x1, y1, x4, y4)
                        | near(x2, y2, x3, y3)
                        | near(x2, y2, x4, y4)
                    )
                    d1 = cr(x3, y3, x4, y4, x1, y1)
                    d2 = cr(x3, y3, x4, y4, x2, y2)
                    d3 = cr(x1, y1, x2, y2, x3, y3)
                    d4 = cr(x1, y1, x2, y2, x4, y4)
                    proper = (
                        (((d1 > eps) & (d2 < -eps)) | ((d1 < -eps) & (d2 > eps)))
                        & (((d3 > eps) & (d4 < -eps)) | ((d3 < -eps) & (d4 > eps)))
                    )
                    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                    hit = proper & (th.abs(denom) > eps)
                    touch = (
                        ((th.abs(d1) <= eps) & on_seg(x3, y3, x4, y4, x1, y1))
                        | ((th.abs(d2) <= eps) & on_seg(x3, y3, x4, y4, x2, y2))
                        | ((th.abs(d3) <= eps) & on_seg(x1, y1, x2, y2, x3, y3))
                        | ((th.abs(d4) <= eps) & on_seg(x1, y1, x2, y2, x4, y4))
                    )

                    # Padding rows are zero-filled, so every pair involving a
                    # padded index must be masked out, not just counted.
                    pair_ok = (
                        flat_mask[None, :, :]
                        & (idx[None, :, None] < segs[:, None, None])
                        & (idx[None, None, :] < segs[:, None, None])
                    )
                    last = (segs - 1).clamp(min=0)
                    closure_pair = th.zeros(size, dtype=th.bool, device=device)
                    if seg >= 2:
                        first = buf[:, 0, :]
                        endpt = buf.gather(
                            1, (last + 1)[:, None, None].expand(size, 1, 2)
                        )[:, 0, :]
                        closure_pair = near(
                            first[:, 0], first[:, 1], endpt[:, 0], endpt[:, 1]
                        ) & (segs >= 2)
                    closure_ij = (
                        (idx[None, :, None] == 0)
                        & (idx[None, None, :] == last[:, None, None])
                        & closure_pair[:, None, None]
                    )
                    hits = (hit | touch) & ~shared & ~closure_ij & pair_ok
                    counts = hits.sum(dim=(1, 2)).to("cpu").tolist()
                    for row, value in enumerate(counts):
                        out[start + row] = int(value)
                return out

            fn = run
    except Exception:
        fn = None
    _TORCH_CACHE["fn"] = fn
    return fn


def backend_name() -> str:
    return "cuda" if _torch_backend() is not None else "numpy"


# Candidate order used by both symmetry implementations: rotations of order
# 2..8, then a mirror. An n-fold symmetric shape is also 2-fold symmetric, so
# near-ties are unavoidable; break them towards the higher order, which is the
# more informative description of the shape.
_CANDIDATE_ORDERS = (2, 3, 4, 5, 6, 7, 8, 1)
_TIE_EPS = 1e-9


def _pick_candidate(scores: Sequence[float]) -> int:
    quantised = [round(float(value) / _TIE_EPS) * _TIE_EPS for value in scores]
    best = 0
    for index, value in enumerate(quantised):
        if value > quantised[best] or (
            value == quantised[best]
            and _CANDIDATE_ORDERS[index] > _CANDIDATE_ORDERS[best]
        ):
            best = index
    return best


def symmetry_fast(points: Sequence[Sequence[float]]) -> dict[str, float | int | str]:
    """Vectorised twin of `geometry.symmetry` (same scoring rule and tie-break)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4:
        return {"kind": "none", "order": 0, "score": 0.0}
    centered = pts - pts.mean(axis=0)
    rms = float(np.sqrt((centered ** 2).sum(axis=1).mean()))
    if rms <= 1e-9:
        return {"kind": "point", "order": 0, "score": 1.0}

    candidates: list[tuple[str, int, np.ndarray]] = []
    for order in range(2, 9):
        angle = 2.0 * np.pi / order
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot = np.stack(
            [centered[:, 0] * cos_a - centered[:, 1] * sin_a, centered[:, 0] * sin_a + centered[:, 1] * cos_a],
            axis=1,
        )
        candidates.append(("rotation", order, rot))
    candidates.append(("mirror", 1, np.stack([-centered[:, 0], centered[:, 1]], axis=1)))

    stacked = np.stack([c[2] for c in candidates])  # (C, N, 2)
    xs = centered[:, 0]
    ys = centered[:, 1]
    # Squared distances only: the square root can wait until after the minimum,
    # which avoids ~1M sqrt calls per chart.
    dx = stacked[:, :, 0][:, :, None] - xs[None, None, :]
    dy = stacked[:, :, 1][:, :, None] - ys[None, None, :]
    dist2 = dx * dx + dy * dy
    errors = np.sqrt(dist2.min(axis=2)).mean(axis=1)
    scores = np.clip(1.0 - errors / (2.0 * rms), 0.0, 1.0)

    best_index = _pick_candidate(scores)
    kind, order, _ = candidates[best_index]
    return {"kind": kind, "order": order, "score": float(scores[best_index])}


_TORCH_SYM_CACHE: dict[str, Any] = {}


def _torch_symmetry():
    """Batched GPU twin of `symmetry_fast`, or None when unavailable."""
    if "fn" in _TORCH_SYM_CACHE:
        return _TORCH_SYM_CACHE["fn"]
    fn = None
    try:
        import torch as th

        if th.cuda.is_available():
            device = th.device("cuda")

            def run(point_sets, chunk=8):
                n_total = max((len(p) for p in point_sets), default=0)
                out: list[dict[str, float | int | str]] = [
                    {"kind": "none", "order": 0, "score": 0.0} for _ in point_sets
                ]
                if n_total < 4:
                    return out
                orders = list(range(2, 9))
                for start in range(0, len(point_sets), chunk):
                    block = point_sets[start : start + chunk]
                    size = len(block)
                    buf = th.zeros((size, n_total, 2), dtype=th.float64, device=device)
                    mask = th.zeros((size, n_total), dtype=th.bool, device=device)
                    counts = th.zeros(size, dtype=th.float64, device=device)
                    for row, points in enumerate(block):
                        pts = th.as_tensor(np.asarray(points, dtype=np.float64), device=device)
                        buf[row, : pts.shape[0]] = pts
                        mask[row, : pts.shape[0]] = True
                        counts[row] = float(pts.shape[0])
                    safe = counts.clamp(min=1.0)
                    centroid = (buf * mask[:, :, None]).sum(dim=1) / safe[:, None]
                    centered = (buf - centroid[:, None, :]) * mask[:, :, None]
                    rms = th.sqrt((centered ** 2).sum(dim=2).sum(dim=1) / safe)

                    # Candidates in the same order as the CPU implementation:
                    # rotations of order 2..8, then a mirror.
                    cands = []
                    for order in orders:
                        angle = 2.0 * np.pi / order
                        cos_a, sin_a = np.cos(angle), np.sin(angle)
                        rx = centered[:, :, 0] * cos_a - centered[:, :, 1] * sin_a
                        ry = centered[:, :, 0] * sin_a + centered[:, :, 1] * cos_a
                        cands.append(th.stack([rx, ry], dim=2))
                    cands.append(th.stack([-centered[:, :, 0], centered[:, :, 1]], dim=2))
                    stacked = th.stack(cands, dim=1)  # (B, C, N, 2)

                    xs = centered[:, None, :, 0]
                    ys = centered[:, None, :, 1]
                    dx = stacked[:, :, :, None, 0] - xs[:, :, None, :]
                    dy = stacked[:, :, :, None, 1] - ys[:, :, None, :]
                    dist2 = dx * dx + dy * dy
                    # Padded targets sit at the origin and would otherwise act as
                    # a nearer neighbour than any real point, biasing the score
                    # for charts shorter than the batch's longest one.
                    dist2 = dist2.masked_fill(~mask[:, None, None, :], float("inf"))
                    nearest = dist2.min(dim=3).values.sqrt()  # (B, C, N)
                    valid = mask[:, None, :]
                    errors = (nearest * valid).sum(dim=2) / safe[:, None]
                    scores = th.clamp(1.0 - errors / (2.0 * rms.clamp(min=1e-12))[:, None], 0.0, 1.0)
                    # argmax on CUDA is not required to break ties by index, and
                    # exactly symmetric shapes do tie. Quantise and pick on the
                    # CPU so the order matches the numpy implementation.
                    scores_cpu = scores.to("cpu").numpy()
                    best = [_pick_candidate(row) for row in scores_cpu]
                    best_scores = [float(scores_cpu[row, col]) for row, col in enumerate(best)]
                    point_counts = counts.to("cpu").tolist()
                    rms_list = rms.to("cpu").tolist()
                    for row, index in enumerate(best):
                        if point_counts[row] < 4:
                            continue
                        if rms_list[row] <= 1e-9:
                            out[start + row] = {"kind": "point", "order": 0, "score": 1.0}
                            continue
                        order = orders[index] if index < len(orders) else 1
                        kind = "rotation" if index < len(orders) else "mirror"
                        out[start + row] = {
                            "kind": kind,
                            "order": int(order),
                            "score": float(best_scores[row]),
                        }
                return out

            fn = run
    except Exception:
        fn = None
    _TORCH_SYM_CACHE["fn"] = fn
    return fn


def symmetry_many(point_sets: Sequence[Sequence[Sequence[float]]], chunk: int = 8) -> list[dict[str, Any]]:
    """Symmetry for many point sets; GPU when available, identical results."""
    backend = _torch_symmetry()
    if backend is not None:
        try:
            return backend(point_sets, chunk)
        except Exception as exc:  # pragma: no cover - hardware dependent
            _TORCH_SYM_CACHE["error"] = f"{type(exc).__name__}: {exc}"
            _TORCH_SYM_CACHE.pop("fn", None)
    return [symmetry_fast(points) for points in point_sets]
