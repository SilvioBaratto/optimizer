"""Area, step and scatter series: the line-like kinds that draw from a line's points.

They share the tidying, the extent and the log-scale note of a line, and the choice
between point-by-point and column-by-column drawing, so only the strokes differ. An
area is the line with the space down to a baseline filled with dots of the same style. A
step holds each value until the next point and then jumps, which is how a level that
changes on known dates (a rating, a position size) reads without a false slope. A
scatter is one dot per point and never joins them.
"""

from __future__ import annotations

from collections.abc import Iterator

from fund.tui.charts.canvas import BrailleCanvas
from fund.tui.charts.downsample import window_slice
from fund.tui.charts.lines import (
    LinePoints,
    column_rows,
    dot_row,
    draw_columns,
    draw_line,
    exceeds_dot_columns,
    prepare_points,
    visible_dots,
)
from fund.tui.charts.model import Series, Window, YScale
from fund.tui.charts.scales import LinearScale, LogScale

# One vertical run of dots: the dot column and the first and last dot row of the run.
_Span = tuple[int, int, int]
_Dot = tuple[int, int]


def _segment_spans(start: _Dot, end: _Dot) -> Iterator[_Span]:
    (left, left_row), (right, right_row) = start, end
    if right <= left:
        yield left, min(left_row, right_row), max(left_row, right_row)
        return
    for column in range(left, right + 1):
        offset = (right_row - left_row) * (column - left) / (right - left)
        row = left_row + round(offset)
        yield column, row, row


def _sparse_spans(
    points: LinePoints,
    canvas: BrailleCanvas,
    window: Window,
    scale: LinearScale | LogScale,
) -> Iterator[_Span]:
    previous: _Dot | None = None
    for column, row in visible_dots(points, canvas, window, scale):
        if row is None:
            previous = None
            continue
        yield from _segment_spans(previous or (column, row), (column, row))
        previous = (column, row)


def _dense_spans(
    points: LinePoints,
    canvas: BrailleCanvas,
    window: Window,
    scale: LinearScale | LogScale,
) -> Iterator[_Span]:
    joint: _Dot | None = None
    for rows in column_rows(points, canvas, window, scale):
        if joint is not None:
            yield from _segment_spans(joint, (rows.left, rows.first))
        yield rows.left, rows.top, rows.bottom
        yield rows.left + 1, rows.top, rows.bottom
        joint = (rows.left + 1, rows.last)


def _baseline_row(
    points: LinePoints,
    canvas: BrailleCanvas,
    window: Window,
    scale: LinearScale | LogScale,
) -> int:
    """Return the dot row an area is filled toward.

    Zero when the series crosses it and the pane shows it, so a gain and a loss hang
    on opposite sides of the zero line; otherwise the bottom of the pane.
    """
    bottom = canvas.height_dots - 1
    if not isinstance(scale, LinearScale) or not scale.lo < 0 < scale.hi:
        return bottom
    start, stop = window_slice(points.xs, window.x0, window.x1)
    values = [value for value in points.ys[start:stop] if value is not None]
    if values and min(values) < 0 < max(values):
        return dot_row(scale.unit(0.0), canvas.height_dots)
    return bottom


class AreaPoints(LinePoints):
    """The points of one area series: a line with the space under it filled in."""

    def draw(
        self, canvas: BrailleCanvas, window: Window, scale: LinearScale | LogScale
    ) -> None:
        """Fill every dot column from the line to the baseline, then draw the line.

        Args:
            canvas: The canvas; one cell per plot cell.
            window: The slice of the x axis the canvas columns cover; it must have a
                finite width.
            scale: Maps a value to a position between the canvas bottom (0) and top
                (1).
        """
        baseline = _baseline_row(self, canvas, window, scale)
        spans = (
            _dense_spans if exceeds_dot_columns(self, canvas, window) else _sparse_spans
        )
        for column, top, bottom in spans(self, canvas, window, scale):
            canvas.line(column, min(top, baseline), column, max(bottom, baseline))
        draw_line(canvas, self, window, scale)


class StepPoints(LinePoints):
    """The points of one step series: each value holds until the next point."""

    def draw(
        self, canvas: BrailleCanvas, window: Window, scale: LinearScale | LogScale
    ) -> None:
        """Draw a horizontal run at each value and a vertical jump to the next.

        A window with more points than dot columns is drawn as a line, because at that
        density the steps are narrower than a dot. A gap ends the run that leads up to
        it, and the next value starts a new one.

        Args:
            canvas: The canvas; one cell per plot cell.
            window: The slice of the x axis the canvas columns cover; it must have a
                finite width.
            scale: Maps a value to a position between the canvas bottom (0) and top
                (1).
        """
        if exceeds_dot_columns(self, canvas, window):
            draw_columns(canvas, self, window, scale)
            return
        held: _Dot | None = None
        for column, row in visible_dots(self, canvas, window, scale):
            if held is not None:
                canvas.line(held[0], held[1], column, held[1])
            if row is None:
                held = None
                continue
            canvas.line(column, row if held is None else held[1], column, row)
            held = (column, row)


class ScatterPoints(LinePoints):
    """The points of one scatter series: one dot per value, never joined."""

    def draw(
        self, canvas: BrailleCanvas, window: Window, scale: LinearScale | LogScale
    ) -> None:
        """Set one dot at every point inside the window.

        Args:
            canvas: The canvas; one cell per plot cell.
            window: The slice of the x axis the canvas columns cover; it must have a
                finite width.
            scale: Maps a value to a position between the canvas bottom (0) and top
                (1).
        """
        for column, row in visible_dots(self, canvas, window, scale):
            if row is not None:
                canvas.set_dot(column, row)


def prepare_area(series: Series, kind: YScale) -> AreaPoints:
    """Tidy the points of an area series for drawing.

    Args:
        series: The series; only ``x``, ``y`` and ``style`` are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first.

    Returns:
        The points, sorted by position with a repeated position keeping its last value.
    """
    return prepare_points(AreaPoints, series, kind)


def prepare_step(series: Series, kind: YScale) -> StepPoints:
    """Tidy the points of a step series for drawing.

    Args:
        series: The series; only ``x``, ``y`` and ``style`` are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first.

    Returns:
        The points, sorted by position with a repeated position keeping its last value.
    """
    return prepare_points(StepPoints, series, kind)


def prepare_scatter(series: Series, kind: YScale) -> ScatterPoints:
    """Tidy the points of a scatter series for drawing.

    Args:
        series: The series; only ``x``, ``y`` and ``style`` are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first.

    Returns:
        The points, sorted by position with a repeated position keeping its last value.
    """
    return prepare_points(ScatterPoints, series, kind)
