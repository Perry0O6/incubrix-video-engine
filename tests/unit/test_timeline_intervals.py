"""Milestone 1 unit and property-based tests for half-open integer interval utilities."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from timeline.intervals import (
    IntInterval,
    contains_interval,
    contains_point,
    difference,
    intersect,
    interval_length,
    is_adjacent,
    overlaps,
    slice_interval,
    split_interval,
    validate_interval,
    validate_non_overlapping,
)


def test_interval_validation_and_invalid_boundaries() -> None:
    iv = validate_interval(10, 20, min_bound=0, max_bound=30)
    assert iv == IntInterval(10, 20)
    assert interval_length(iv) == 10

    with pytest.raises(ValueError):
        IntInterval(10, 10)
    with pytest.raises(ValueError):
        IntInterval(15, 10)
    with pytest.raises(ValueError):
        validate_interval(-1, 5)
    with pytest.raises(ValueError):
        validate_interval(0, 31, max_bound=30)
    with pytest.raises(TypeError):
        IntInterval(0, True)  # type: ignore[arg-type]


def test_adjacent_overlapping_disjoint_and_nested_intervals() -> None:
    a = IntInterval(0, 10)
    adj = IntInterval(10, 20)
    ov = IntInterval(5, 15)
    disj = IntInterval(25, 30)
    nested = IntInterval(2, 8)

    # Adjacent: half-open [0, 10) and [10, 20) touch without overlapping
    assert is_adjacent(a, adj) is True
    assert overlaps(a, adj) is False
    assert intersect(a, adj) is None

    # Overlapping
    assert overlaps(a, ov) is True
    assert intersect(a, ov) == IntInterval(5, 10)

    # Disjoint
    assert overlaps(a, disj) is False
    assert is_adjacent(a, disj) is False
    assert intersect(a, disj) is None

    # Nested
    assert contains_interval(a, nested) is True
    assert contains_interval(nested, a) is False
    assert slice_interval(a, nested) == nested
    with pytest.raises(ValueError):
        slice_interval(nested, a)


def test_boundary_containment_half_open_semantics() -> None:
    iv = IntInterval(10, 20)
    assert contains_point(iv, 9) is False
    assert contains_point(iv, 10) is True
    assert contains_point(iv, 19) is True
    assert contains_point(iv, 20) is False  # exclusive end


def test_difference_and_split_edge_cases() -> None:
    base = IntInterval(10, 30)

    # Interior cut yields two intervals
    assert difference(base, IntInterval(15, 25)) == (IntInterval(10, 15), IntInterval(25, 30))
    # Complete removal yields empty tuple
    assert difference(base, IntInterval(10, 30)) == ()
    assert difference(base, IntInterval(0, 40)) == ()
    # Disjoint/adjacent cut leaves base unchanged
    assert difference(base, IntInterval(30, 40)) == (base,)
    # Head and tail cuts
    assert difference(base, IntInterval(10, 15)) == (IntInterval(15, 30),)
    assert difference(base, IntInterval(25, 30)) == (IntInterval(10, 25),)

    # Split at start/end/outside ignored; interior points split cleanly
    assert split_interval(base, [5, 10, 30, 35]) == (base,)
    assert split_interval(base, [20, 15, 20, 10, 30]) == (
        IntInterval(10, 15),
        IntInterval(15, 20),
        IntInterval(20, 30),
    )


def test_validate_non_overlapping() -> None:
    ordered = validate_non_overlapping(
        [IntInterval(10, 20), IntInterval(0, 10), IntInterval(25, 30)]
    )
    assert ordered == (IntInterval(0, 10), IntInterval(10, 20), IntInterval(25, 30))

    with pytest.raises(ValueError):
        validate_non_overlapping([IntInterval(0, 11), IntInterval(10, 20)])


@st.composite
def valid_intervals(draw: st.DrawFn) -> IntInterval:
    start = draw(st.integers(min_value=0, max_value=10_000))
    length = draw(st.integers(min_value=1, max_value=1_000))
    return IntInterval(start=start, end=start + length)


@settings(max_examples=100)
@given(a=valid_intervals(), b=valid_intervals())
def test_hypothesis_interval_identities(a: IntInterval, b: IntInterval) -> None:
    inter = intersect(a, b)
    assert (inter is not None) == overlaps(a, b)

    rem = difference(a, b)
    rem_len = sum(interval_length(r) for r in rem)
    inter_len = interval_length(inter) if inter is not None else 0
    assert rem_len + inter_len == interval_length(a)

    # Every remaining interval is strictly inside `a` and disjoint from `b`
    for r in rem:
        assert contains_interval(a, r)
        assert not overlaps(r, b)
    assert validate_non_overlapping(rem) == rem


def test_split_interval_rejects_bool_and_float_even_outside_interval() -> None:
    base = IntInterval(10, 30)

    # Booleans (outside and inside) must raise TypeError
    with pytest.raises(TypeError):
        split_interval(base, [True])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        split_interval(base, [False])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        split_interval(IntInterval(0, 5), [True])  # type: ignore[list-item]

    # Floats (outside and inside) must raise TypeError
    with pytest.raises(TypeError):
        split_interval(base, [3.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        split_interval(base, [15.5])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        split_interval(base, [15, 35.0])  # type: ignore[list-item]


def test_split_interval_duplicate_valid_points_deterministic() -> None:
    base = IntInterval(10, 30)
    expected = (IntInterval(10, 15), IntInterval(15, 22), IntInterval(22, 30))
    assert split_interval(base, [22, 15, 22, 15, 10, 30, 10]) == expected
    assert split_interval(base, [15, 22, 15]) == expected
