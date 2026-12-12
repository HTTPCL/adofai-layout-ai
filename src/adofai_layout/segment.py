"""Where a phrase ends, read from the ticks alone.

The old `phrase_bounds` lived inside `skeleton` and took `slots`, so it could see
`slot.pause` - which meant the tempo planner decided the phrases: every tile it
turned into a silence cut the chart in two. On the 1875-tile chart that produced
29 pauses and 26 one-to-three-tile "phrases", so the layout had no unit to plan
over at all. A phrase boundary is a musical fact, not a side effect of how a
long note was spent, so this module reads only the raw gaps.

Three signals, all computed on the gap sequence:

* **silence** - a gap far above the local median. The one boundary every
  listener hears.
* **density change** - the smoothed note rate before and after. A run of
  sixteenths followed by quarters is a different gesture even with no silence.
* **novelty** - how unlike the previous bar the next one is. This is what finds
  the seam where a repeated figure gives way to a new one, which neither the
  silence nor the density signal can see.

They are combined into one boundary strength per tile, and a small dynamic
program picks the set of boundaries that maximises total strength minus a fixed
cost per phrase. That cost is what keeps the chart from being cut into confetti:
a boundary has to be worth its own price.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from typing import Sequence

__all__ = [
    "boundary_strength", "boundaries", "phrase_bounds", "steady_runs",
    "section_bounds", "detect_sections", "section_windows", "motif_continuations",
]

STEADY_MIN_GAPS = 8
STEADY_TOLERANCE_MS = 0.02


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _window(values: Sequence[float], start: int, end: int) -> list[float]:
    start = max(0, start)
    end = min(len(values), end)
    return [values[index] for index in range(start, end) if values[index] > 0.0]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def boundary_strength(
    gaps: Sequence[float],
    index: int,
    *,
    window: int = 8,
    silence_factor: float = 2.5,
) -> tuple[float, dict[str, float]]:
    """How strongly tile `index` starts a new phrase, in [0, 1].

    `index` is the first tile of the next phrase, so the gap that just ended is
    `gaps[index - 1]`.
    """
    count = len(gaps)
    if index <= 0 or index > count:
        return 0.0, {"silence": 0.0, "density": 0.0, "novelty": 0.0}

    local = _median(_window(gaps, index - 2 * window, index + 2 * window))
    if local <= 0.0:
        return 0.0, {"silence": 0.0, "density": 0.0, "novelty": 0.0}

    # 1. Silence. A long note is the strongest cue there is, but the scale has to
    #    be local: this chart is 90 ms per sixteenth in one section and 350 ms in
    #    another, so a global median would call ordinary quarters a silence.
    last = gaps[index - 1]
    silence = min(1.0, max(0.0, (last / local - silence_factor) / (2.0 * silence_factor)))

    # 2. Density change. Compare the smoothed gap either side of the seam; a
    #    phrase that speeds up or slows down by more than a third is a new
    #    gesture even when nothing holds.
    before = _window(gaps, index - window, index)
    after = _window(gaps, index, index + window)
    if before and after:
        ratio = _median(after) / max(_median(before), 1e-9)
        density = min(1.0, abs(math.log(max(ratio, 1e-9))) / math.log(2.0))
    else:
        density = 0.0

    # 3. Novelty. Log-scaled gaps keep a 500 ms hold from dominating the vector;
    #    cosine similarity then answers "is this bar the same figure as the last
    #    one", which is exactly where a repeated motif ends.
    left = [math.log(gap) for gap in before]
    right = [math.log(gap) for gap in after]
    novelty = min(1.0, max(0.0, 1.0 - _cosine(left, right)))

    total = max(silence, 0.9 * density, 0.7 * novelty)
    return total, {"silence": silence, "density": density, "novelty": novelty}


def boundaries(
    gaps: Sequence[float],
    *,
    min_phrase: int = 16,
    max_phrase: int = 96,
    phrase_cost: float = 0.90,
    window: int = 8,
    silence_factor: float = 2.5,
) -> list[int]:
    """Cut points (first tile of each phrase after the first), DP over strength."""
    count = len(gaps)
    if count <= min_phrase:
        return []
    strength = [
        boundary_strength(gaps, index, window=window, silence_factor=silence_factor)[0]
        for index in range(count)
    ] + [0.0]  # The last gap may be a silence, but it cannot start a new phrase.
    # A boundary may not sit closer than `min_phrase` to either end, and the
    # first tile is never a boundary.
    best = [-math.inf] * (count + 1)
    back = [-1] * (count + 1)
    best[0] = 0.0
    for index in range(min_phrase, count + 1):
        for previous in range(max(0, index - max_phrase), index - min_phrase + 1):
            if best[previous] == -math.inf:
                continue
            price = 0.0 if index == count else phrase_cost
            value = best[previous] + strength[index] - price
            if value > best[index]:
                best[index] = value
                back[index] = previous
    if best[count] == -math.inf:  # pragma: no cover - min/max guarantee reachability
        return []
    cuts: list[int] = []
    cursor = count
    while cursor > 0:
        previous = back[cursor]
        if previous <= 0:
            break
        cuts.append(previous)
        cursor = previous
    cuts.reverse()
    return cuts


def phrase_bounds(
    gaps: Sequence[float],
    *,
    min_phrase: int = 16,
    max_phrase: int = 96,
    phrase_cost: float = 0.90,
    window: int = 8,
    silence_factor: float = 2.5,
) -> list[tuple[int, int]]:
    """[(start, end)] covering the chart, each 16..96 tiles."""
    count = len(gaps)
    if count == 0:
        return []
    edges = [0] + boundaries(
        gaps,
        min_phrase=min_phrase,
        max_phrase=max_phrase,
        phrase_cost=phrase_cost,
        window=window,
        silence_factor=silence_factor,
    ) + [count]
    return [(start, end) for start, end in zip(edges, edges[1:]) if end > start]


def steady_runs(
    gaps: Sequence[float], *, min_run: int = STEADY_MIN_GAPS,
    tolerance_ms: float = STEADY_TOLERANCE_MS,
) -> list[tuple[int, int]]:
    """Runs of effectively equal hit intervals. Limit the full span, not each step."""
    if not gaps:
        return []
    out: list[tuple[int, int]] = []
    start = 0
    low = high = gaps[0]
    for index in range(1, len(gaps)):
        gap = gaps[index]
        if max(high, gap) - min(low, gap) <= tolerance_ms:
            low, high = min(low, gap), max(high, gap)
        else:
            if index - start >= min_run:
                out.append((start, index))
            start = index
            low = high = gap
    if len(gaps) - start >= min_run:
        out.append((start, len(gaps)))
    return out


def section_bounds(gaps: Sequence[float], *, split: bool = True) -> list[tuple[int, int]]:
    """Legacy tempo seams, retained for reproducing route experiments."""
    if not gaps:
        return []
    cuts = {0, len(gaps)}
    if split:
        runs = steady_runs(gaps)
        seams = {edge for run in runs for edge in run} - cuts
        # A brief break between two runs at the same rate does not warrant a
        # separate tempo decision (and often creates a speed bounce).
        protected = {index for start, end in runs for index in range(start + 1, end)}
        for (_, left), (right, _) in zip(runs, runs[1:]):
            if (
                right - left < STEADY_MIN_GAPS
                and abs(gaps[left - 1] - gaps[right]) <= STEADY_TOLERANCE_MS
            ):
                seams.discard(left)
                seams.discard(right)
                protected.update(range(left, right + 1))
        previous_cut = 0
        for cut in sorted(seams):
            if cut - previous_cut >= STEADY_MIN_GAPS and len(gaps) - cut >= STEADY_MIN_GAPS:
                cuts.add(cut)
                previous_cut = cut
        # In syncopated passages, require sustained density evidence. A length
        # cap or isolated silence alone is not a reason to change BPM.
        for cut in boundaries(gaps):
            _, cues = boundary_strength(gaps, cut)
            if (
                cues["density"] >= 0.75
                and cut not in protected
                and min(abs(cut - edge) for edge in cuts) >= STEADY_MIN_GAPS
            ):
                cuts.add(cut)
    edges = sorted(cuts)
    return list(zip(edges, edges[1:]))


def _pattern_distance(left: Sequence[int], right: Sequence[int], order: int) -> float:
    """Compare the rhythm vocabulary regardless of where its cycle starts."""
    a = Counter(zip(*(left[i:] for i in range(order))))
    b = Counter(zip(*(right[i:] for i in range(order))))
    size = len(left) - order + 1
    return sum(abs(a[key] - b[key]) for key in a.keys() | b.keys()) / (2 * size)


def _repeats(tokens: Sequence[int]) -> bool:
    # Only call a reordering a new motif if both sides actually repeat.
    for period in range(1, min(8, len(tokens) // 2) + 1):
        pairs = len(tokens) - period
        matches = sum(a == b for a, b in zip(tokens, tokens[period:]))
        if matches / pairs >= 0.8:
            return True
    return False


def detect_sections(
    gaps: Sequence[float], *, split: bool = True, with_candidates: bool = False,
) -> tuple[list[tuple[int, int]], dict[int, dict[str, float]]] | tuple[
    list[tuple[int, int]], dict[int, dict[str, float]], dict[int, dict[str, float]]
]:
    """Find sustained rhythm changes, using only the original hit intervals.

    Cut indices are gap offsets. Scores are evidence, not probabilities. A
    silence can place a supported cut, but never creates one on its own.
    """
    count = len(gaps)
    if not count or not split or count < 2 * STEADY_MIN_GAPS:
        empty = ([(0, count)] if count else []), {}
        return (*empty, {}) if with_candidates else empty

    logs = [math.log2(gap) for gap in gaps]
    # Stop an isolated long rest from making the following window look like a
    # new rhythmic pattern. Keep the real gap for silence cues and playback.
    for index in range(2, count - 2):
        left = _median(gaps[max(0, index - 8):index])
        right = _median(gaps[index + 1:index + 9])
        local = max(left, right)
        if gaps[index] >= 3.0 * local and max(gaps[index - 1], gaps[index + 1]) < 1.8 * local:
            logs[index] = (math.log2(left) + math.log2(right)) / 2
    tokens = [round(value * 8) for value in logs]
    runs = steady_runs(gaps)
    run_edges = {edge for run in runs for edge in run}
    protected = {i for start, end in runs for i in range(start + 1, end)}
    for (_, end), (start, _) in zip(runs, runs[1:]):
        if start - end < STEADY_MIN_GAPS and abs(gaps[end - 1] - gaps[start]) <= STEADY_TOLERANCE_MS:
            protected.update(range(end, start + 1))

    scores: dict[int, dict[str, float]] = {}
    for cut in range(STEADY_MIN_GAPS, count - STEADY_MIN_GAPS + 1):
        if cut in protected:
            continue
        density_scores, raw_density_scores, pattern_scores = [], [], []
        widths = sorted({min(width, cut, count - cut) for width in (8, 12, 16)})
        for width in widths:
            before, after = slice(cut - width, cut), slice(cut, cut + width)
            # Discard the most extreme matched ranks; a single strange gap
            # shouldn't dominate evidence for a persistent density change.
            trim = width // 8
            left, right = sorted(logs[before]), sorted(logs[after])
            distances = [abs(a - b) for a, b in zip(left, right)]
            density_scores.append(sum(distances[trim:-trim]) / (width - 2 * trim))
            raw_density_scores.append(sum(distances) / width)
            left_tokens, right_tokens = tokens[before], tokens[after]
            pattern_scores.append(
                sum(_pattern_distance(left_tokens, right_tokens, order) for order in (2, 3)) / 2
                if _repeats(left_tokens) and _repeats(right_tokens) else 0.0
            )

        density = min(density_scores)
        steady_edge = cut in run_edges
        # A sustained equal-rate run pins its edge more reliably than a mixed
        # window does; sequence-only cuts need enough context to confirm a motif.
        pattern = min(pattern_scores) if widths[-1] >= 12 or steady_edge else 0.0
        density_threshold = 0.40 if steady_edge else 0.65
        change = max(density / density_threshold, pattern / 0.62)
        if change < 1.0:
            continue
        _, cues = boundary_strength(gaps, cut)
        score = min(change, 2.0) - 0.95 + 0.2 * cues["silence"]
        # Untied evidence above the cap still picks the best-aligned tile.
        score += 0.12 * max(raw_density_scores) + 0.04 * min(raw_density_scores)
        if steady_edge:
            score += 0.23
        scores[cut] = {"density": density, "pattern": pattern, "silence": cues["silence"], "score": score}

    # One seam per evidence peak. Then choose the strongest compatible set
    # rather than committing to the first seam in a cluster.
    peaks = [
        cut for cut, row in scores.items()
        if not any(
            i in scores and (scores[i]["score"], -i) > (row["score"], -cut)
            for i in range(cut - 4, cut + 5)
        )
    ]
    best: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for i, cut in enumerate(peaks):
        total, cuts = best[bisect_right(peaks, cut - STEADY_MIN_GAPS, hi=i)]
        proposed = (total + scores[cut]["score"], (*cuts, cut))
        best.append(proposed if proposed[0] > best[-1][0] else best[-1])
    cuts = best[-1][1]
    edges = (0, *cuts, count)
    chosen = {cut: scores[cut] for cut in cuts}
    if with_candidates:
        return list(zip(edges, edges[1:])), chosen, scores
    return list(zip(edges, edges[1:])), chosen


def section_windows(pieces: Sequence[Sequence[int]], size: int = 96) -> list[tuple[int, int]]:
    """Bound geometry search work without adding tempo or motif boundaries."""
    return [(i, min(i + size, end)) for start, end in pieces for i in range(start, end, size)]


def motif_continuations(runs: Sequence[Sequence[int]]) -> frozenset[int]:
    """Gap indices that inherit the alternating turn phase from the last gap."""
    return frozenset(i for start, end in runs for i in range(start + 1, end))
