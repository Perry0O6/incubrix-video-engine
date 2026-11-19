"""Half-open integer interval `[start, end)` utilities for frames and audio samples.

Assumptions:
- Every valid interval satisfies `start < end` with exact Python `int` endpoints (booleans
  and floats are rejected).
- By default, `validate_interval` enforces non-negative endpoints (`min_bound=0`).
- All operations strictly preserve half-open semantics: `start` is included, `end` is excluded.
  Two intervals `[a, b)` and `[b, c)` are adjacent and do NOT overlap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


def _require_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact int, got {type(value).__name__}.")
    return value


@dataclass(frozen=True, order=True)
class IntInterval:
    """Immutable non-empty half-open integer interval `[start, end)`."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _require_int(self.start, "start")
        _require_int(self.end, "end")
        if self.start >= self.end:
            raise ValueError(
                f"Half-open IntInterval requires start < end, got [{self.start}, {self.end})."
            )

    @property
    def length(self) -> int:
        return self.end - self.start


def validate_interval(
    start: int,
    end: int,
    *,
    min_bound: int = 0,
    max_bound: int | None = None,
) -> IntInterval:
    """Validate and construct a half-open integer interval within optional bounds."""
    _require_int(start, "start")
    _require_int(end, "end")
    _require_int(min_bound, "min_bound")
    if start < min_bound:
        raise ValueError(f"Interval start {start} < min_bound {min_bound}.")
    if max_bound is not None:
        _require_int(max_bound, "max_bound")
        if end > max_bound:
            raise ValueError(f"Interval end {end} > max_bound {max_bound}.")
    return IntInterval(start=start, end=end)


def interval_length(interval: IntInterval) -> int:
    """Return exact integer length `end - start` (> 0)."""
    return interval.end - interval.start


def contains_point(interval: IntInterval, point: int) -> bool:
    """Return True iff `interval.start <= point < interval.end` (half-open)."""
    _require_int(point, "point")
    return interval.start <= point < interval.end


def contains_interval(outer: IntInterval, inner: IntInterval) -> bool:
    """Return True iff `inner` is completely contained within `outer`."""
    return outer.start <= inner.start and inner.end <= outer.end


def overlaps(a: IntInterval, b: IntInterval) -> bool:
    """Return True iff half-open intervals `a` and `b` share at least one integer point."""
    return a.start < b.end and b.start < a.end


def is_adjacent(a: IntInterval, b: IntInterval) -> bool:
    """Return True iff `a` and `b` touch cleanly without overlap (`a.end == b.start` or `b.end == a.start`)."""
    return a.end == b.start or b.end == a.start


def intersect(a: IntInterval, b: IntInterval) -> IntInterval | None:
    """Return the half-open intersection of `a` and `b`, or `None` if disjoint/adjacent."""
    start = max(a.start, b.start)
    end = min(a.end, b.end)
    if start >= end:
        return None
    return IntInterval(start=start, end=end)


def difference(base: IntInterval, cut: IntInterval) -> tuple[IntInterval, ...]:
    """Subtract `cut` from `base`, returning 0, 1, or 2 remaining half-open intervals."""
    if not overlaps(base, cut):
        return (base,)
    remaining: list[IntInterval] = []
    if base.start < cut.start:
        remaining.append(IntInterval(start=base.start, end=cut.start))
    if cut.end < base.end:
        remaining.append(IntInterval(start=cut.end, end=base.end))
    return tuple(remaining)


def split_interval(
    interval: IntInterval,
    split_points: Sequence[int],
) -> tuple[IntInterval, ...]:
    """Split `interval` at any strictly interior points (`start < p < end`).

    Points equal to `start`, equal to `end`, or outside the interval are ignored.
    Duplicate split points are deduplicated deterministically.
    """
    validated_points = [_require_int(p, "split_point") for p in split_points]
    interior = sorted({p for p in validated_points if interval.start < p < interval.end})
    if not interior:
        return (interval,)
    boundaries = [interval.start, *interior, interval.end]
    return tuple(
        IntInterval(start=boundaries[i], end=boundaries[i + 1]) for i in range(len(boundaries) - 1)
    )


def slice_interval(interval: IntInterval, sub: IntInterval) -> IntInterval:
    """Extract sub-interval `sub` from `interval`, raising ValueError if not contained."""
    if not contains_interval(interval, sub):
        raise ValueError(
            f"Slice [{sub.start}, {sub.end}) is not contained within "
            f"[{interval.start}, {interval.end})."
        )
    return sub


def validate_non_overlapping(intervals: Sequence[IntInterval]) -> tuple[IntInterval, ...]:
    """Verify no two intervals overlap and return them sorted in ascending order.

    Adjacent intervals (`prev.end == curr.start`) are permitted.
    """
    ordered = sorted(intervals)
    for idx in range(1, len(ordered)):
        prev = ordered[idx - 1]
        curr = ordered[idx]
        if prev.end > curr.start:
            raise ValueError(
                f"Overlapping intervals detected: [{prev.start}, {prev.end}) and "
                f"[{curr.start}, {curr.end})."
            )
    return tuple(ordered)
