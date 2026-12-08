"""Bar series, such as volume: eighth-block columns that grow from the pane bottom.

One bar per plot column, as tall as the largest value that falls in the column. A bar
has no sign below the baseline in a terminal (an eighth block fills from the bottom), so
a value below zero is not drawn and is counted instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from fund.tui.charts.canvas import grid_index
from fund.tui.charts.downsample import to_columns, window_slice
from fund.tui.charts.drawable import Extent, count_bars, not_positive_note
from fund.tui.charts.frame import Cell, Geometry, PaneBox
from fund.tui.charts.lines import tidy_pairs
from fund.tui.charts.model import Series, Window, YScale

FULL_BLOCK = "█"
EIGHTH_BLOCKS = "▁▂▃▄▅▆▇" + FULL_BLOCK

_STEPS_PER_CELL = len(EIGHTH_BLOCKS)


@dataclass(frozen=True)
class BarPoints:
    """The values of one bar series, ready to draw.

    Attributes:
        style: Theme key of the series.
        xs: Finite positions in strictly ascending order.
        ys: One value per position; ``None`` marks a gap, which includes NaN and
            infinity.
        zero_based: Whether the pane scale must hold zero as the bottom of the bars.
            A logarithmic scale has no zero, so its bars hang from the pane bottom.
    """

    xs: list[float]
    ys: list[float | None]
    style: str
    zero_based: bool

    def extent(self, window: Window) -> Extent | None:
        """Return zero up to the largest positive value in the window.

        A value of zero or less adds no bar, so a pane of such values has no extent.
        """
        start, stop = window_slice(self.xs, window.x0, window.x1)
        values = [v for v in self.ys[start:stop] if v is not None and v > 0]
        if not values:
            return None
        if self.zero_based:
            return Extent(0.0, max(values), len(values), anchor=0.0)
        return Extent(min(values), max(values), len(values))

    def note(self, window: Window) -> str | None:
        """Return how many values in the window were not drawn for being too low.

        A linear pane leaves out the bars below zero; a logarithmic one has no zero to
        grow from, so it also leaves out the bars at zero.
        """
        start, stop = window_slice(self.xs, window.x0, window.x1)
        values = self.ys[start:stop]
        if not self.zero_based:
            return not_positive_note(sum(v is not None and v <= 0 for v in values))
        below = sum(v is not None and v < 0 for v in values)
        return f"{count_bars(below)} below zero not drawn" if below else None

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw a stack of blocks in every plot column that holds a positive value."""
        window = geometry.window
        columns = to_columns(
            self.xs, self.ys, window.x0, window.x1, geometry.plot_width
        )
        for index, column in enumerate(columns):
            if column is not None and column.hi > 0:
                _paint_bar(grid, box, geometry.plot_left + index, column.hi, self.style)


def prepare_bars(series: Series, kind: YScale) -> BarPoints:
    """Tidy the values of a bar series for drawing.

    Args:
        series: The series; only ``x`` and ``y`` are read.
        kind: The scale of the pane; a logarithmic one cannot show zero as a baseline.

    Returns:
        The values, sorted by position with a repeated position keeping its last value.
    """
    xs, ys = tidy_pairs(list(series.x), list(series.y))
    return BarPoints(xs, ys, series.style, zero_based=kind is YScale.LINEAR)


def _paint_bar(
    grid: list[list[Cell]], box: PaneBox, column: int, value: float, style: str
) -> None:
    total = box.height * _STEPS_PER_CELL
    # A value that is positive but rounds to nothing still shows as one eighth.
    eighths = max(1, grid_index(box.scale.unit(value) * total + 0.5, total + 1))
    full, partial = divmod(eighths, _STEPS_PER_CELL)
    bottom = box.top + box.height - 1
    for offset in range(full):
        grid[bottom - offset][column] = Cell(FULL_BLOCK, style)
    if partial:
        grid[bottom - full][column] = Cell(EIGHTH_BLOCKS[partial - 1], style)
