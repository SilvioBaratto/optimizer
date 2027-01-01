"""Line series: tidy the points, draw the polyline and mark the points.

A line is drawn one of two ways. While the window holds no more points than the plot
has dot columns, the polyline runs through the points themselves and breaks at a gap.
Beyond that the series is reduced to the lowest and highest value of every cell column,
so a spike survives however many bars are squeezed into the window. An ordered line is
neither sorted nor reduced: it is a path, such as a frontier, and not a history.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import TypeVar

from rich.cells import cell_len

from fund.tui.charts.canvas import (
    DOTS_PER_CELL_X,
    DOTS_PER_CELL_Y,
    BrailleCanvas,
    grid_index,
)
from fund.tui.charts.downsample import to_columns, window_slice
from fund.tui.charts.drawable import Extent, Mark, not_positive_note, stamp_canvas
from fund.tui.charts.frame import Cell, Geometry, PaneBox, clean_text
from fund.tui.charts.model import Series, Window, YScale
from fund.tui.charts.scales import LinearScale, LogScale, positive_only

_Points = TypeVar("_Points", bound="LinePoints")

_GLYPH_LIMIT = 2


@dataclass(frozen=True)
class LinePoints:
    """The points of one line-like series, ready to draw.

    The area, step and scatter kinds subclass this and replace :meth:`draw`; they share
    the tidying, the extent and the note.

    Attributes:
        xs: Finite positions in strictly ascending order.
        ys: One value per position; ``None`` marks a gap, which includes NaN and
            infinity.
        style: Theme key of the series.
        non_positive_xs: Positions of the finite values a logarithmic pane could not
            show because they are zero or below; empty on a linear pane.
        glyph: The characters that mark each point; empty marks none.
    """

    xs: list[float]
    ys: list[float | None]
    style: str
    non_positive_xs: tuple[float, ...] = ()
    glyph: str = ""

    def extent(self, window: Window) -> Extent | None:
        """Return the lowest and highest finite value inside the window, if any."""
        start, stop = window_slice(self.xs, window.x0, window.x1)
        values = [value for value in self.ys[start:stop] if value is not None]
        if not values:
            return None
        return Extent(min(values), max(values), len(values))

    def note(self, window: Window) -> str | None:
        """Return how many values in the window a logarithmic pane left out."""
        dropped = sum(window.x0 <= x <= window.x1 for x in self.non_positive_xs)
        return not_positive_note(dropped)

    def paint(self, grid: list[list[Cell]], box: PaneBox, geometry: Geometry) -> None:
        """Draw the series onto a braille canvas and stamp it onto the pane's cells."""
        canvas = BrailleCanvas(geometry.plot_width, box.height)
        self.draw(canvas, geometry.window, box.scale)
        stamp_canvas(grid, canvas, box.top, geometry.plot_left, self.style)

    def marks(self, box: PaneBox, geometry: Geometry) -> list[Mark]:
        """Return the glyph at each point inside the window, kept within the plot."""
        if not self.glyph:
            return []
        window = geometry.window
        dots_across = geometry.plot_width * DOTS_PER_CELL_X
        dots_down = box.height * DOTS_PER_CELL_Y
        last_start = geometry.plot_width - len(self.glyph)
        found = []
        for x, y in zip(self.xs, self.ys, strict=True):
            if y is None or not window.x0 <= x <= window.x1:
                continue
            # The cell of the dot the line itself would set at this point.
            column = dot_column(x, window, dots_across) // DOTS_PER_CELL_X
            row = dot_row(box.scale.unit(y), dots_down) // DOTS_PER_CELL_Y
            start = geometry.plot_left + min(column, last_start)
            found.append(Mark(box.top + row, start, self.glyph, self.style))
        return found

    def draw(
        self, canvas: BrailleCanvas, window: Window, scale: LinearScale | LogScale
    ) -> None:
        """Draw the series as a polyline onto a canvas that spans the whole plot.

        Args:
            canvas: The canvas; one cell per plot cell.
            window: The slice of the x axis the canvas columns cover; it must have a
                finite width.
            scale: Maps a value to a position between the canvas bottom (0) and top
                (1).
        """
        draw_line(canvas, self, window, scale)


class OrderedPoints(LinePoints):
    """The points of a line drawn in the order given, which may turn back along x.

    ``xs`` is not sorted and may repeat, so nothing here searches it.
    """

    def extent(self, window: Window) -> Extent | None:
        """Return the lowest and highest finite value inside the window, if any."""
        values = [
            y
            for x, y in zip(self.xs, self.ys, strict=True)
            if y is not None and window.x0 <= x <= window.x1
        ]
        if not values:
            return None
        return Extent(min(values), max(values), len(values))

    def draw(
        self, canvas: BrailleCanvas, window: Window, scale: LinearScale | LogScale
    ) -> None:
        """Join each point to the next one given.

        A gap breaks the line, and so does a point outside the window.

        Args:
            canvas: The canvas; one cell per plot cell.
            window: The slice of the x axis the canvas columns cover; it must have a
                finite width.
            scale: Maps a value to a position between the canvas bottom (0) and top
                (1).
        """
        previous: tuple[int, int] | None = None
        for x, y in zip(self.xs, self.ys, strict=True):
            if y is None or not window.x0 <= x <= window.x1:
                previous = None
                continue
            column = dot_column(x, window, canvas.width_dots)
            row = dot_row(scale.unit(y), canvas.height_dots)
            canvas.line(*(previous or (column, row)), column, row)
            previous = (column, row)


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


def _non_positive_positions(
    xs: tuple[float, ...], ys: tuple[float | None, ...]
) -> tuple[float, ...]:
    return tuple(
        x
        for x, y in zip(xs, ys, strict=True)
        if math.isfinite(x) and y is not None and math.isfinite(y) and y <= 0
    )


def _narrow_glyph(glyph: str) -> str:
    # A frame cell is one column, so a wide or zero-width character would shift its row.
    cleaned = clean_text(glyph, _GLYPH_LIMIT)
    return "".join(char for char in cleaned if cell_len(char) == 1)


def prepare_points(cls: type[_Points], series: Series, kind: YScale) -> _Points:
    """Tidy the points of a line-like series for drawing.

    Args:
        cls: The points class to build: :class:`LinePoints` or one of its subclasses.
        series: The series; only ``x``, ``y``, ``style`` and ``glyph`` are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first and remembers where they were, so the pane can say so.

    Returns:
        The points, sorted by position with a repeated position keeping its last value.
    """
    xs: tuple[float, ...] = series.x
    ys: tuple[float | None, ...] = series.y
    if not ys:
        return cls([], [], series.style)
    hidden: tuple[float, ...] = ()
    if kind is YScale.LOG:
        hidden = _non_positive_positions(xs, ys)
        xs, kept, _ = positive_only(xs, ys)
        ys = kept
    tidy_xs, tidy_ys = tidy_pairs(list(xs), list(ys))
    return cls(tidy_xs, tidy_ys, series.style, hidden, _narrow_glyph(series.glyph))


def _ordered_points(series: Series, kind: YScale) -> OrderedPoints:
    if not series.y:
        return OrderedPoints([], [], series.style)
    logarithmic = kind is YScale.LOG
    hidden = _non_positive_positions(series.x, series.y) if logarithmic else ()
    # A value that cannot be shown becomes a gap, so its neighbours stay apart.
    ys = [
        y
        if y is not None and math.isfinite(y) and not (logarithmic and y <= 0)
        else None
        for y in series.y
    ]
    glyph = _narrow_glyph(series.glyph)
    return OrderedPoints(list(series.x), ys, series.style, hidden, glyph)


def prepare_line(series: Series, kind: YScale) -> LinePoints:
    """Tidy the points of a line series for drawing.

    Args:
        series: The series; only ``x``, ``y``, ``style``, ``glyph`` and ``ordered``
            are read.
        kind: The scale of the pane; a logarithmic one drops every point that is not
            positive first.

    Returns:
        The points, sorted by position with a repeated position keeping its last value;
        for an ordered series, every point in the order given.
    """
    if series.ordered:
        return _ordered_points(series, kind)
    return prepare_points(LinePoints, series, kind)


def dot_column(x: float, window: Window, dots: int) -> int:
    """Return the dot column of a position, clamped onto a canvas ``dots`` wide."""
    return grid_index((x - window.x0) / (window.x1 - window.x0) * dots, dots)


def dot_row(unit: float, dots: int) -> int:
    """Return the dot row of a scale position (0 bottom, 1 top) on a canvas."""
    return grid_index((1.0 - unit) * dots, dots)


@dataclass(frozen=True)
class ColumnRows:
    """The dot rows that one cell column of a dense series is drawn with.

    Attributes:
        left: Dot column of the left half of the cell column.
        first: Row of the earliest value; it joins the previous column.
        last: Row of the latest value; it joins the next column.
        top: Row of the highest value, the smallest row number.
        bottom: Row of the lowest value, the largest row number.
    """

    left: int
    first: int
    last: int
    top: int
    bottom: int


def visible_dots(
    points: LinePoints,
    canvas: BrailleCanvas,
    window: Window,
    scale: LinearScale | LogScale,
) -> Iterator[tuple[int, int | None]]:
    """Walk the points inside the window as dots, in position order.

    Args:
        points: The tidied points of the series.
        canvas: The canvas the dots are on.
        window: The slice of the x axis the canvas columns cover.
        scale: Maps a value to a position between the canvas bottom and top.

    Yields:
        ``(dot column, dot row)`` per point; the row is ``None`` for a gap, which still
        has a column because a step holds its value up to it.
    """
    start, stop = window_slice(points.xs, window.x0, window.x1)
    for index in range(start, stop):
        value = points.ys[index]
        column = dot_column(points.xs[index], window, canvas.width_dots)
        row = None if value is None else dot_row(scale.unit(value), canvas.height_dots)
        yield column, row


def column_rows(
    points: LinePoints,
    canvas: BrailleCanvas,
    window: Window,
    scale: LinearScale | LogScale,
) -> Iterator[ColumnRows]:
    """Reduce a dense series to the dot rows of each cell column that holds a value."""
    height = canvas.height_dots
    columns = to_columns(points.xs, points.ys, window.x0, window.x1, canvas.width_cells)
    for index, column in enumerate(columns):
        if column is not None:
            yield ColumnRows(
                left=index * DOTS_PER_CELL_X,
                first=dot_row(scale.unit(column.first), height),
                last=dot_row(scale.unit(column.last), height),
                top=dot_row(scale.unit(column.hi), height),
                bottom=dot_row(scale.unit(column.lo), height),
            )


def draw_polyline(
    canvas: BrailleCanvas,
    points: LinePoints,
    window: Window,
    scale: LinearScale | LogScale,
) -> None:
    """Join the points inside the window one by one; a gap breaks the line."""
    previous: tuple[int, int] | None = None
    for column, row in visible_dots(points, canvas, window, scale):
        if row is None:
            previous = None
            continue
        canvas.line(*(previous or (column, row)), column, row)
        previous = (column, row)


def draw_columns(
    canvas: BrailleCanvas,
    points: LinePoints,
    window: Window,
    scale: LinearScale | LogScale,
) -> None:
    """Draw the lowest-to-highest span of every cell column and join the spans."""
    joint: tuple[int, int] | None = None
    for rows in column_rows(points, canvas, window, scale):
        if joint is not None:
            canvas.line(*joint, rows.left, rows.first)
        canvas.line(rows.left, rows.top, rows.left, rows.bottom)
        canvas.set_dot(rows.left + 1, rows.last)
        joint = (rows.left + 1, rows.last)


def exceeds_dot_columns(
    points: LinePoints, canvas: BrailleCanvas, window: Window
) -> bool:
    """Tell whether the window holds more points than the canvas has dot columns.

    Past that point a series is drawn as one span per cell column rather than point by
    point, so every kind that joins points shares this one decision.
    """
    start, stop = window_slice(points.xs, window.x0, window.x1)
    finite = sum(value is not None for value in points.ys[start:stop])
    return finite > canvas.width_dots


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
    if exceeds_dot_columns(points, canvas, window):
        draw_columns(canvas, points, window, scale)
    else:
        draw_polyline(canvas, points, window, scale)
