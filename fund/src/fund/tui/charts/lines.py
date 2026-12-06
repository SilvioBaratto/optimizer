"""Line series: tidy the points, pick the y range of a pane, draw the polyline.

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
from fund.tui.charts.model import Pane, Series, SeriesKind, Window, YScale
from fund.tui.charts.scales import LinearScale, LogScale, make_scale, positive_only

# Keeps the extremes off the very first and last dot row of the pane.
_PAD_FRACTION = 0.03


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


@dataclass(frozen=True)
class LinePlan:
    """What a pane's line series need to be drawn.

    Attributes:
        lines: The tidied line series of the pane, in paint order.
        scale: Maps values to rows, or ``None`` when the pane has no points in the
            window, only equal values, or a range no scale can hold.
        count: Number of finite points of all lines inside the window.
        low: Lowest of those points, 0 when there are none.
        high: Highest of those points, 0 when there are none.
    """

    lines: tuple[LinePoints, ...]
    scale: LinearScale | LogScale | None
    count: int
    low: float = 0.0
    high: float = 0.0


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


def _line_points(series: Series, kind: YScale) -> LinePoints:
    xs: tuple[float, ...] = series.x
    ys: tuple[float | None, ...] = series.y
    if kind is YScale.LOG:
        xs, kept, _ = positive_only(xs, ys)
        ys = kept
    tidy_xs, tidy_ys = tidy_pairs(list(xs), list(ys))
    return LinePoints(tidy_xs, tidy_ys, series.style)


def _visible_values(points: LinePoints, window: Window) -> list[float]:
    start, stop = window_slice(points.xs, window.x0, window.x1)
    return [value for value in points.ys[start:stop] if value is not None]


def _is_flat(kind: YScale, low: float, high: float) -> bool:
    # Two different floats can share a logarithm once they are large enough, and a log
    # scale with no width would divide by zero.
    return low == high or (kind is YScale.LOG and math.log(low) == math.log(high))


def _padded(kind: YScale, low: float, high: float) -> tuple[float, float]:
    if kind is YScale.LOG:
        factor = (high / low) ** _PAD_FRACTION
        return low / factor, high * factor
    pad = (high - low) * _PAD_FRACTION
    return low - pad, high + pad


def _scale_of(kind: YScale, values: list[float]) -> LinearScale | LogScale | None:
    if not values:
        return None
    low, high = min(values), max(values)
    if len(values) > 1 and _is_flat(kind, low, high):
        return None
    try:
        return make_scale(kind, *_padded(kind, low, high))
    except (ValueError, OverflowError):
        # Values near the float limits overflow the span or the padding; such a pane
        # reads as having no data instead of stopping the chart.
        return None


def plan_lines(pane: Pane, window: Window) -> LinePlan:
    """Tidy the line series of a pane and choose the scale that fits them.

    Args:
        pane: The pane; only its ``LINE`` series that carry values are used. A pane
            with a logarithmic scale loses its non-positive points first.
        window: The visible slice of the x axis.

    Returns:
        The plan. A single point gets a scale padded around it, so it draws as one dot;
        a pane with two or more equal points has no scale, as it has no range to show.
    """
    lines = tuple(
        _line_points(series, pane.scale)
        for series in pane.series
        if series.kind is SeriesKind.LINE and series.y
    )
    values = [value for line in lines for value in _visible_values(line, window)]
    scale = _scale_of(pane.scale, values)
    if not values:
        return LinePlan(lines, scale, 0)
    return LinePlan(lines, scale, len(values), min(values), max(values))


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
