"""Min/max and candle downsampling of chart series into terminal cell columns."""

from __future__ import annotations

import dataclasses
import math
import random

import pytest

from fund.tui.charts.downsample import (
    Column,
    candle_columns,
    count_incomplete,
    to_columns,
    window_slice,
)
from fund.tui.charts.model import Ohlc

_NAN = math.nan
_INF = math.inf


def test_to_columns_keeps_min_and_max_of_each_column() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    y = [1.0, 5.0, 3.0, 2.0, 8.0, 0.0, 4.0, 6.0]

    columns = to_columns(x, y, 0.0, 8.0, 2)

    assert columns == [
        Column(lo=1.0, hi=5.0, first=1.0, last=2.0),
        Column(lo=0.0, hi=8.0, first=8.0, last=6.0),
    ]


def test_to_columns_puts_the_right_edge_in_the_last_column() -> None:
    columns = to_columns([0.0, 10.0], [1.0, 9.0], 0.0, 10.0, 4)

    assert columns[0] == Column(1.0, 1.0, 1.0, 1.0)
    assert columns[1:3] == [None, None]
    assert columns[3] == Column(9.0, 9.0, 9.0, 9.0)


def test_to_columns_has_at_most_two_points_per_column() -> None:
    rng = random.Random(20261206)  # noqa: S311 - seeded so a failure reproduces
    count, width = 1260, 80
    x = [float(i) for i in range(count)]
    y: list[float | None] = [rng.uniform(-50.0, 50.0) for _ in range(count)]

    columns = to_columns(x, y, 0.0, float(count - 1), width)

    assert len(columns) == width
    drawn = 0
    for column in columns:
        assert column is not None
        values = {column.lo, column.hi}
        assert len(values) <= 2
        drawn += len(values)
    assert drawn <= 2 * width
    raw = [value for value in y if value is not None]
    assert min(c.lo for c in columns if c) == min(raw)
    assert max(c.hi for c in columns if c) == max(raw)


def test_empty_and_single_point_input() -> None:
    assert to_columns([], [], 0.0, 10.0, 4) == [None] * 4
    assert candle_columns([], [], 0.0, 10.0, 4) == [None] * 4

    columns = to_columns([5.0], [3.0], 0.0, 10.0, 4)

    assert columns == [None, None, Column(3.0, 3.0, 3.0, 3.0), None]


@pytest.mark.parametrize(
    ("x0", "x1", "columns"),
    [
        (10.0, 10.0, 4),
        (10.0, 0.0, 4),
        (0.0, 10.0, 0),
        (0.0, 10.0, -3),
        (_NAN, 10.0, 4),
        (0.0, _NAN, 4),
        (-_INF, 0.0, 4),
        (0.0, _INF, 4),
        (-1e308, 1e308, 4),
    ],
)
def test_an_unusable_window_or_width_returns_no_columns(
    x0: float, x1: float, columns: int
) -> None:
    assert to_columns([0.0, 5.0], [1.0, 2.0], x0, x1, columns) == []
    assert candle_columns([0.0], [Ohlc(1.0, 2.0, 0.5, 1.5)], x0, x1, columns) == []


def test_non_finite_values_are_ignored() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    y = [None, _NAN, 7.0, _INF, -_INF, 3.0]

    columns = to_columns(x, y, 0.0, 6.0, 3)

    assert columns == [None, Column(7.0, 7.0, 7.0, 7.0), Column(3.0, 3.0, 3.0, 3.0)]


def test_first_and_last_are_the_finite_ends_in_x_order() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    y = [None, 4.0, _NAN, 9.0, _INF]

    columns = to_columns(x, y, 0.0, 5.0, 1)

    assert columns == [Column(lo=4.0, hi=9.0, first=4.0, last=9.0)]


def test_points_outside_the_window_are_left_out() -> None:
    x = [-5.0, 0.0, 5.0, 10.0, 15.0]
    y = [100.0, 1.0, 2.0, 3.0, -100.0]

    columns = to_columns(x, y, 0.0, 10.0, 1)

    assert columns == [Column(lo=1.0, hi=3.0, first=1.0, last=3.0)]


def test_to_columns_survives_degenerate_x() -> None:
    nan_x = [0.0, _NAN, 2.0, 3.0]
    unsorted_x = [3.0, 1.0, 2.0, 0.0]
    duplicate_x = [1.0, 1.0, 1.0, 1.0]
    for x in (nan_x, unsorted_x, duplicate_x):
        columns = to_columns(x, [1.0, 2.0, 3.0, 4.0], 0.0, 4.0, 3)

        assert len(columns) == 3
        for column in columns:
            assert column is None or column.lo <= column.hi


def test_to_columns_ignores_values_beyond_the_shorter_input() -> None:
    columns = to_columns([0.0, 1.0, 2.0, 3.0], [1.0, 2.0], 0.0, 4.0, 1)

    assert columns == [Column(lo=1.0, hi=2.0, first=1.0, last=2.0)]


def test_to_columns_does_not_mutate_its_input() -> None:
    x = [0.0, 1.0, 2.0]
    y: list[float | None] = [1.0, None, 3.0]

    to_columns(x, y, 0.0, 2.0, 2)

    assert x == [0.0, 1.0, 2.0]
    assert y == [1.0, None, 3.0]


def test_min_and_max_of_every_column_bracket_the_raw_points() -> None:
    rng = random.Random(7)  # noqa: S311 - seeded so a failure reproduces
    for _ in range(200):
        count = rng.randint(0, 300)
        x = sorted(rng.uniform(-20.0, 120.0) for _ in range(count))
        y: list[float | None] = [
            rng.choice([None, _NAN, _INF, rng.uniform(-1e3, 1e3)]) for _ in x
        ]
        x0 = rng.uniform(-10.0, 50.0)
        x1 = x0 + rng.uniform(0.5, 90.0)
        width = rng.randint(1, 120)

        columns = to_columns(x, y, x0, x1, width)

        assert len(columns) == width
        expected: list[list[float]] = [[] for _ in range(width)]
        for position, value in zip(x, y, strict=True):
            if x0 <= position <= x1 and value is not None and math.isfinite(value):
                index = min(width - 1, int((position - x0) / (x1 - x0) * width))
                expected[index].append(value)
        for column, raw in zip(columns, expected, strict=True):
            if not raw:
                assert column is None
                continue
            assert column == Column(min(raw), max(raw), raw[0], raw[-1])


def test_candle_columns_aggregate_open_high_low_close() -> None:
    x = [0.0, 1.0, 2.0, 3.0]
    bars = [
        Ohlc(10.0, 12.0, 9.0, 11.0),
        Ohlc(11.0, 15.0, 10.5, 14.0),
        Ohlc(14.0, 14.5, 8.0, 9.0),
        Ohlc(9.0, 9.5, 8.5, 9.2),
    ]

    columns = candle_columns(x, bars, 0.0, 4.0, 2)

    assert columns == [
        Ohlc(open=10.0, high=15.0, low=9.0, close=14.0),
        Ohlc(open=14.0, high=14.5, low=8.0, close=9.2),
    ]


def test_candle_columns_leave_a_column_without_bars_empty() -> None:
    columns = candle_columns([0.0], [Ohlc(1.0, 2.0, 0.5, 1.5)], 0.0, 3.0, 3)

    assert columns == [Ohlc(1.0, 2.0, 0.5, 1.5), None, None]


def test_candle_columns_skip_incomplete_bars() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    bars = [
        Ohlc(None, 5.0, 1.0, 3.0),
        Ohlc(2.0, 6.0, 1.5, 4.0),
        Ohlc(4.0, _NAN, 1.0, 2.0),
        Ohlc(3.0, 7.0, 2.5, 5.0),
        Ohlc(_INF, 9.0, 1.0, 2.0),
    ]

    columns = candle_columns(x, bars, 0.0, 5.0, 1)

    assert columns == [Ohlc(open=2.0, high=7.0, low=1.5, close=5.0)]


def test_candle_columns_leave_a_column_of_only_incomplete_bars_empty() -> None:
    x = [0.0, 1.0, 2.0]
    bars = [
        Ohlc(None, None, None, None),
        Ohlc(1.0, 2.0, 0.5, 1.5),
        Ohlc(1.0, 1.0, 1.0, _INF),
    ]

    columns = candle_columns(x, bars, 0.0, 3.0, 3)

    assert columns == [None, Ohlc(1.0, 2.0, 0.5, 1.5), None]


def test_candle_columns_survive_degenerate_x() -> None:
    bar = Ohlc(1.0, 2.0, 0.5, 1.5)
    for x in ([0.0, _NAN, 2.0], [2.0, 1.0, 0.0], [1.0, 1.0, 1.0]):
        columns = candle_columns(x, [bar, bar, bar], 0.0, 3.0, 2)

        assert len(columns) == 2


def test_candle_columns_ignore_bars_beyond_the_shorter_input() -> None:
    bar = Ohlc(1.0, 2.0, 0.5, 1.5)

    columns = candle_columns([0.0, 1.0, 2.0], [bar], 0.0, 3.0, 1)

    assert columns == [bar]


def test_count_incomplete_counts_only_bars_inside_the_window() -> None:
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    bars = [
        Ohlc(None, 5.0, 1.0, 3.0),
        Ohlc(2.0, 6.0, 1.5, 4.0),
        Ohlc(4.0, _NAN, 1.0, 2.0),
        Ohlc(3.0, 7.0, 2.5, None),
        Ohlc(1.0, _INF, 1.0, 2.0),
    ]

    assert count_incomplete(bars, x, 0.0, 4.0) == 4
    assert count_incomplete(bars, x, 1.0, 3.0) == 2
    assert count_incomplete(bars, x, 1.0, 1.0) == 0
    assert count_incomplete(bars, x, 10.0, 20.0) == 0
    assert count_incomplete([], [], 0.0, 4.0) == 0
    assert count_incomplete(bars, x, 4.0, 0.0) == 0


def test_count_incomplete_matches_what_candle_columns_leaves_out() -> None:
    complete = Ohlc(1.0, 2.0, 0.5, 1.5)
    x = [0.0, 1.0, 2.0, 3.0]
    bars = [complete, Ohlc(None, 2.0, 1.0, 1.0), complete, Ohlc(1.0, _NAN, 1.0, 1.0)]

    assert count_incomplete(bars, x, 0.0, 3.0) == 2
    assert candle_columns(x, bars, 0.0, 3.0, 1) == [complete]


def test_window_slice_bounds_are_inclusive() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]

    assert window_slice(x, 2.0, 4.0) == (1, 4)
    assert window_slice(x, 1.0, 5.0) == (0, 5)
    assert window_slice(x, 3.0, 3.0) == (2, 3)
    assert x[slice(*window_slice(x, 2.0, 4.0))] == [2.0, 3.0, 4.0]


def test_window_slice_outside_the_data_is_empty() -> None:
    x = [1.0, 2.0, 3.0]

    assert window_slice(x, 10.0, 20.0) == (3, 3)
    assert window_slice(x, -9.0, -1.0) == (0, 0)
    assert window_slice(x, 1.5, 1.9) == (1, 1)
    assert window_slice([], 0.0, 1.0) == (0, 0)


def test_window_slice_of_a_reversed_or_nan_window_is_empty() -> None:
    x = [1.0, 2.0, 3.0]

    assert window_slice(x, 3.0, 1.0) == (0, 0)
    assert window_slice(x, _NAN, 2.0) == (0, 0)
    assert window_slice(x, 1.0, _NAN) == (0, 0)


def test_window_slice_keeps_every_duplicate_at_the_bounds() -> None:
    x = [1.0, 2.0, 2.0, 2.0, 3.0]

    assert window_slice(x, 2.0, 2.0) == (1, 4)


def test_column_is_frozen() -> None:
    column = Column(1.0, 2.0, 1.5, 1.8)

    with pytest.raises(dataclasses.FrozenInstanceError):
        column.lo = 0.0  # type: ignore[misc]
