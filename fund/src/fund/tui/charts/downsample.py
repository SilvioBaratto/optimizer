"""Min/max and candle downsampling of chart series into terminal cell columns.

A chart is a few dozen cells wide while a series holds thousands of bars, so each cell
column keeps only what the eye can see: the lowest and highest value of a line, or the
open, high, low and close of the bars that fall in a candle's column. Plotting just the
two extremes per column keeps every spike, which averaging or picking every n-th point
would lose.

Everything here is pure standard-library code and sits on the redraw path: one pass over
the points inside the window, a few lists of one slot per column, no copy of the input.
A value that is ``None``, NaN or infinite is a gap, and no function raises on one, on an
empty input, or on an ``x`` that is unsorted, duplicated or holds NaN.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from fund.tui.charts.model import Ohlc

_NO_COLUMN = -1


@dataclass(frozen=True)
class Column:
    """The finite values of one line series that fall inside one cell column.

    Attributes:
        lo: Lowest value in the column.
        hi: Highest value in the column.
        first: Earliest value in x order; it joins the line to the previous column.
        last: Latest value in x order; it joins the line to the next column.
    """

    lo: float
    hi: float
    first: float
    last: float


def window_slice(x: Sequence[float], x0: float, x1: float) -> tuple[int, int]:
    """Return the index range of the points whose position lies in a window.

    Both ends of the window are included, and every duplicate sitting on an end stays
    in the range.

    Args:
        x: Positions in ascending order.
        x0: Left end of the window.
        x1: Right end of the window.

    Returns:
        ``(start, stop)`` for ``x[start:stop]``. A reversed window, or one with a NaN
        end, gives ``(0, 0)``.
    """
    if not x0 <= x1:
        return (0, 0)
    return (bisect_left(x, x0), bisect_right(x, x1))


def to_columns(
    x: Sequence[float],
    y: Sequence[float | None],
    x0: float,
    x1: float,
    columns: int,
) -> list[Column | None]:
    """Reduce a line series to the extremes of each cell column of the window.

    The window is cut into ``columns`` equal parts, and the right end of the window
    belongs to the last part. A value that is ``None``, NaN or infinite is ignored and
    does not make a column.

    Args:
        x: Positions in ascending order.
        y: Values aligned with ``x``; points beyond the shorter of the two are ignored.
        x0: Left end of the window.
        x1: Right end of the window.
        columns: Number of cell columns the window is spread over.

    Returns:
        Exactly ``columns`` entries, ``None`` where no finite point falls. An empty list
        when the window has no width (or no finite width) or ``columns`` is below 1.
    """
    if not _usable_window(x0, x1, columns):
        return []
    lows = [math.inf] * columns
    highs = [-math.inf] * columns
    firsts = [math.nan] * columns
    lasts = [math.nan] * columns
    span = x1 - x0
    start, stop = window_slice(x, x0, x1)
    for index in range(start, min(stop, len(y))):
        value = y[index]
        column = _column_of(x[index], x0, span, columns)
        if column == _NO_COLUMN or value is None or not math.isfinite(value):
            continue
        if lows[column] == math.inf:
            firsts[column] = value
        if value < lows[column]:
            lows[column] = value
        if value > highs[column]:
            highs[column] = value
        lasts[column] = value
    return [
        None if low == math.inf else Column(low, high, first, last)
        for low, high, first, last in zip(lows, highs, firsts, lasts, strict=True)
    ]


def candle_columns(
    x: Sequence[float],
    ohlc: Sequence[Ohlc],
    x0: float,
    x1: float,
    columns: int,
) -> list[Ohlc | None]:
    """Merge the bars of each cell column of the window into one bar.

    The merged bar opens where the column's first bar opened, closes where its last bar
    closed, and spans the highest high and the lowest low. A bar with a missing or
    non-finite price is skipped whole; :func:`count_incomplete` counts those.

    Args:
        x: Positions in ascending order.
        ohlc: Bars aligned with ``x``; bars beyond the shorter of the two are ignored.
        x0: Left end of the window.
        x1: Right end of the window.
        columns: Number of cell columns the window is spread over.

    Returns:
        Exactly ``columns`` entries, ``None`` where no complete bar falls. An empty list
        when the window has no width (or no finite width) or ``columns`` is below 1.
    """
    if not _usable_window(x0, x1, columns):
        return []
    opens = [math.nan] * columns
    highs = [-math.inf] * columns
    lows = [math.inf] * columns
    closes = [math.nan] * columns
    span = x1 - x0
    start, stop = window_slice(x, x0, x1)
    for index in range(start, min(stop, len(ohlc))):
        prices = _complete_prices(ohlc[index])
        column = _column_of(x[index], x0, span, columns)
        if column == _NO_COLUMN or prices is None:
            continue
        open_, high, low, close = prices
        if lows[column] == math.inf:
            opens[column] = open_
        if high > highs[column]:
            highs[column] = high
        if low < lows[column]:
            lows[column] = low
        closes[column] = close
    return [
        None if low == math.inf else Ohlc(open_, high, low, close)
        for open_, high, low, close in zip(opens, highs, lows, closes, strict=True)
    ]


def count_incomplete(
    ohlc: Sequence[Ohlc], x: Sequence[float], x0: float, x1: float
) -> int:
    """Count the bars inside a window that :func:`candle_columns` would skip.

    Args:
        ohlc: Bars aligned with ``x``; bars beyond the shorter of the two are ignored.
        x: Positions in ascending order.
        x0: Left end of the window.
        x1: Right end of the window.

    Returns:
        How many bars in the window lack a finite open, high, low or close, so a chart
        can say how many it left out.
    """
    start, stop = window_slice(x, x0, x1)
    return sum(
        _complete_prices(ohlc[index]) is None
        for index in range(start, min(stop, len(ohlc)))
    )


def _usable_window(x0: float, x1: float, columns: int) -> bool:
    # A span that overflows to infinity would turn every position into NaN below.
    return columns >= 1 and x1 > x0 and math.isfinite(x1 - x0)


def _column_of(position: float, x0: float, span: float, columns: int) -> int:
    # Only the bisect bounds assume x is sorted, so a point can still sit left of the
    # window or be NaN: a negative index would wrap to the end of a list, and int() of
    # NaN or infinity raises.
    offset = position - x0
    if not offset >= 0:
        return _NO_COLUMN
    scaled = offset / span * columns
    return columns - 1 if scaled >= columns else int(scaled)


def _complete_prices(bar: Ohlc) -> tuple[float, float, float, float] | None:
    open_, high, low, close = bar.open, bar.high, bar.low, bar.close
    if open_ is None or high is None or low is None or close is None:
        return None
    if (
        math.isfinite(open_)
        and math.isfinite(high)
        and math.isfinite(low)
        and math.isfinite(close)
    ):
        return (open_, high, low, close)
    return None
