"""Candlestick series: one candle per plot column, one cell row of price precision.

A candle is a wick from the highest to the lowest price and a body from the open to the
close, at least one cell tall. The glyph of the body tells the direction as well as the
colour does, so a chart read in one colour still shows which bars rose: a solid block
for a rise, a left half block for a fall, a dash when the close equals the open.

A window that is short against the width, such as one month on a wide chart, leaves
several columns to each bar. Its candles then grow to three cells, the body across all
three and the wick in the middle one, so they read as candles and not as hair lines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

from fund.tui.charts.canvas import grid_index
from fund.tui.charts.downsample import candle_columns, count_incomplete, window_slice
from fund.tui.charts.drawable import Extent, count_bars
from fund.tui.charts.frame import Cell, Geometry, PaneBox
from fund.tui.charts.model import Ohlc, Series, Window, YScale

WICK = "│"
UP_BODY = "█"
DOWN_BODY = "▌"
FLAT_BODY = "─"
UP_STYLE = "up"
DOWN_STYLE = "down"
FLAT_STYLE = "label"
# Three cells of body leave one empty column before the next candle at four columns.
MIN_COLUMNS_PER_WIDE_CANDLE = 4

_WIDE_REACH = 1
_NO_BAR = Ohlc(None, None, None, None)


@dataclass(frozen=True)
class CandlePoints:
    """The bars of one candle series, ready to draw.

    Attributes:
        xs: Finite positions in strictly ascending order.
        bars: One bar per position; a bar with a missing or non-finite price is kept
            here and skipped when drawing.
    """

    xs: list[float]
    bars: list[Ohlc]

    def extent(self, window: Window) -> Extent | None:
        """Return the lowest low and highest high of the complete bars in the window."""
        merged = candle_columns(self.xs, self.bars, window.x0, window.x1, 1)
        if not merged or merged[0] is None:
            return None
        _, high, low, _ = _prices(merged[0])
        start, stop = window_slice(self.xs, window.x0, window.x1)
        missing = count_incomplete(self.bars, self.xs, window.x0, window.x1)
        return Extent(low, high, stop - start - missing)

    def note(self, window: Window) -> str | None:
        """Return how many bars in the window were left out for a missing price."""
        missing = count_incomplete(self.bars, self.xs, window.x0, window.x1)
        if not missing:
            return None
        return f"{count_bars(missing)} with missing prices not drawn"

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw each plot column's merged candle over the cells it covers.

        A window that leaves every bar at least ``MIN_COLUMNS_PER_WIDE_CANDLE`` columns
        from the next draws each body three cells wide, with the wick in the middle
        cell; a body cut by the left or right edge of the plot stays inside it.
        """
        window = geometry.window
        merged = candle_columns(
            self.xs, self.bars, window.x0, window.x1, geometry.plot_width
        )
        reach = _WIDE_REACH if _is_sparse(merged) else 0
        left, right = geometry.plot_left, geometry.plot_left + geometry.plot_width
        for index, bar in enumerate(merged):
            if bar is not None:
                centre = left + index
                body = range(max(left, centre - reach), min(right, centre + reach + 1))
                _paint_candle(grid, box, centre, body, _prices(bar))


def prepare_candles(series: Series, kind: YScale) -> CandlePoints:
    """Tidy the bars of a candle series for drawing.

    Args:
        series: The series; only ``x`` and ``ohlc`` are read.
        kind: The scale of the pane; on a logarithmic one a bar with a price that is
            not positive counts as having a missing price.

    Returns:
        The bars, sorted by position with a repeated position keeping its last bar.
    """
    bars = list(series.ohlc)
    if kind is YScale.LOG:
        bars = [_without_non_positive(bar) for bar in bars]
    pairs = [
        (x, bar) for x, bar in zip(series.x, bars, strict=False) if math.isfinite(x)
    ]
    if any(left[0] >= right[0] for left, right in pairwise(pairs)):
        # A dict keeps the last bar written for a repeated position.
        pairs = sorted(dict(pairs).items(), key=lambda pair: pair[0])
    return CandlePoints([x for x, _ in pairs], [bar for _, bar in pairs])


def _without_non_positive(bar: Ohlc) -> Ohlc:
    prices = (bar.open, bar.high, bar.low, bar.close)
    return _NO_BAR if any(price is not None and price <= 0 for price in prices) else bar


def _prices(bar: Ohlc) -> tuple[float, float, float, float]:
    # candle_columns merges complete bars only, so no price of a merged bar is None.
    return cast(
        "tuple[float, float, float, float]",
        (bar.open, bar.high, bar.low, bar.close),
    )


def _row(box: PaneBox, price: float) -> int:
    return grid_index((1.0 - box.scale.unit(price)) * box.height, box.height)


def _rows_between(first: int, second: int) -> range:
    return range(min(first, second), max(first, second) + 1)


def _body_of(open_: float, close: float) -> tuple[str, str]:
    if close > open_:
        return UP_BODY, UP_STYLE
    if close < open_:
        return DOWN_BODY, DOWN_STYLE
    return FLAT_BODY, FLAT_STYLE


def _is_sparse(merged: list[Ohlc | None]) -> bool:
    # The gap is counted between columns that hold a candle, so it also covers bars that
    # sit close together beside bars that sit far apart, as before and after a weekend.
    drawn = [index for index, bar in enumerate(merged) if bar is not None]
    return all(
        later - earlier >= MIN_COLUMNS_PER_WIDE_CANDLE
        for earlier, later in pairwise(drawn)
    )


def _paint_candle(
    grid: list[list[Cell]],
    box: PaneBox,
    centre: int,
    body_columns: range,
    prices: tuple[float, float, float, float],
) -> None:
    open_, high, low, close = prices
    glyph, style = _body_of(open_, close)
    for row in _rows_between(_row(box, high), _row(box, low)):
        grid[box.top + row][centre] = Cell(WICK, style)
    for row in _rows_between(_row(box, open_), _row(box, close)):
        for column in body_columns:
            grid[box.top + row][column] = Cell(glyph, style)
