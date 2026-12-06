"""Line series: tidy the points and draw the polyline.

A line is drawn one of two ways. While the window holds no more points than the plot
has dot columns, the polyline runs through the points themselves and breaks at a gap.
Beyond that the series is reduced to the lowest and highest value of every cell column,
so a spike survives however many bars are squeezed into the window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

from fund.tui.charts.canvas import DOTS_PER_CELL_X, BrailleCanvas, grid_index
from fund.tui.charts.downsample import to_columns, window_slice
from fund.tui.charts.drawable import Extent, stamp_canvas
from fund.tui.charts.frame import Cell, Geometry, PaneBox
from fund.tui.charts.model import Series, Window, YScale
from fund.tui.charts.scales import LinearScale, LogScale, positive_only


@dataclass(frozen=True)
class LinePoints:
    """The points of one line series, ready to draw.

    Attributes:
        style: Theme key of the series.
        xs: Finite positions in strictly ascending order.
        ys: One value per position; ``None`` marks a gap, which includes NaN and
            infinity.
    """

    xs: list[float]
    ys: list[float | None]
    style: str

    def extent(self, window: Window) -> Extent | None:
        """Return the lowest and highest finite value inside the window, if any."""
        start, stop = window_slice(self.xs, window.x0, window.x1)
        values = [value for value in self.ys[start:stop] if value is not None]
        if not values:
            return None
        return Extent(min(values), max(values), len(values))

    def note(self, window: Window) -> str | None:
        """Return ``None``: a line leaves out only the gaps its data already has."""
        del window
        return None

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw the line onto a braille canvas and stamp it onto the pane's cells."""
        canvas = BrailleCanvas(geometry.plot_width, box.height)
        draw_line(canvas, self, geometry.window, box.scale)
        stamp_canvas(grid, canvas, box.top, geometry.plot_left, self.style)


def tidy_pairs(
    xs: list[float], ys: list[float | None]
) -> tuple[list[float], list[float | None]]:
    """Sort points by position and keep the last of any that share one.

    Args:
        xs: Positions; one that is NaN or infinite drops its point.
        ys: Values aligned with ``xs``; NaN and infinity become ``None``.

    Returns:
        Finite positions in ascending order, each once, with their values.
    """
    pairs = [
        (x, y if y is not None and math.isfinite(y) else None)
        for x, y in zip(xs, ys, strict=False)
        if math.isfinite(x)
    ]
    if any(left[0] >= right[0] for left, right in pairwise(pairs)):
        # A dict keeps the last value written for a repeated position.
        pairs = sorted(dict(pairs).items())
    return [x for x, _ in pairs], [y for _, y in pairs]


def prepare_line(series: Series, kind: YScale) -> LinePoints:
    """Tidy the points of a line series for drawing.

    Args:
        series: The series; only ``x`` and ``y`` are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first.

    Returns:
        The points, sorted by position with a repeated position keeping its last value.
    """
    xs: tuple[float, ...] = series.x
    ys: tuple[float | None, ...] = series.y
    if not ys:
        return LinePoints([], [], series.style)
    if kind is YScale.LOG:
        xs, kept, _ = positive_only(xs, ys)
        ys = kept
    tidy_xs, tidy_ys = tidy_pairs(list(xs), list(ys))
    return LinePoints(tidy_xs, tidy_ys, series.style)


def _dot_column(x: float, window: Window, dots: int) -> int:
    return grid_index((x - window.x0) / (window.x1 - window.x0) * dots, dots)


def _dot_row(unit: float, dots: int) -> int:
    return grid_index((1.0 - unit) * dots, dots)


def _draw_polyline(
    canvas: BrailleCanvas,
    points: LinePoints,
    window: Window,
    scale: LinearScale | LogScale,
) -> None:
    start, stop = window_slice(points.xs, window.x0, window.x1)
    previous: tuple[int, int] | None = None
    for index in range(start, stop):
        value = points.ys[index]
        if value is None:
            previous = None
            continue
        here = (
            _dot_column(points.xs[index], window, canvas.width_dots),
            _dot_row(scale.unit(value), canvas.height_dots),
        )
        canvas.line(*(previous or here), *here)
        previous = here


def _draw_columns(
    canvas: BrailleCanvas,
    points: LinePoints,
    window: Window,
    scale: LinearScale | LogScale,
) -> None:
    height = canvas.height_dots
    joint: tuple[int, int] | None = None
    columns = to_columns(points.xs, points.ys, window.x0, window.x1, canvas.width_cells)
    for index, column in enumerate(columns):
        if column is None:
            continue
        left = index * DOTS_PER_CELL_X
        first_row = _dot_row(scale.unit(column.first), height)
        last_row = _dot_row(scale.unit(column.last), height)
        if joint is not None:
            canvas.line(*joint, left, first_row)
        canvas.line(
            left,
            _dot_row(scale.unit(column.hi), height),
            left,
            _dot_row(scale.unit(column.lo), height),
        )
        canvas.set_dot(left + 1, last_row)
        joint = (left + 1, last_row)


def draw_line(
    canvas: BrailleCanvas,
    points: LinePoints,
    window: Window,
    scale: LinearScale | LogScale,
) -> None:
    """Draw one line series onto a canvas that spans the whole plot of its pane.

    Args:
        canvas: The canvas; one cell per plot cell.
        points: The tidied points of the series.
        window: The slice of the x axis the canvas columns cover; it must have a
            finite width.
        scale: Maps a value to a position between the canvas bottom (0) and top (1).
    """
    start, stop = window_slice(points.xs, window.x0, window.x1)
    finite = sum(value is not None for value in points.ys[start:stop])
    if finite <= canvas.width_dots:
        _draw_polyline(canvas, points, window, scale)
    else:
        _draw_columns(canvas, points, window, scale)
