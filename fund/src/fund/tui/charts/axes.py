"""Axis furniture of a chart: y labels with gridline rows, and the x label row.

A pane always labels its lowest and highest value. With room for it (six rows or more)
it adds round tick values between them, each with a gridline across the plot, so a short
pane degrades to two labels instead of a crowded axis.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from itertools import pairwise

from fund.tui.charts.canvas import grid_index
from fund.tui.charts.frame import BLANK_CELL, Cell, Geometry, clean_text
from fund.tui.charts.model import XAxis
from fund.tui.charts.scales import (
    LinearScale,
    LogScale,
    date_ticks,
    format_tick,
    log_ticks,
    nice_ticks,
)

MIN_GUTTER = 5
AXIS_STYLE = "axis"
GRID_STYLE = "grid"
GRID_CHAR = "·"

_MIN_ROWS_FOR_TICKS = 6
_ROWS_PER_TICK = 3
_MIN_TICK_TARGET = 2
# A label on the row next to another one reads as one smeared number.
_MIN_LABEL_ROW_GAP = 2
_MAX_NUMBER_CHARS = 10
_SHORT_NUMBER_FORMAT = ".3g"
# From 10,000 up a volume-sized number gets a suffix, so its pane's gutter stays narrow.
_COMPACT_FROM = 10_000.0
_COMPACT_UNITS = ((1e3, "K"), (1e6, "M"), (1e9, "B"))
_UNIT_ROLLOVER = 1_000.0
_ONE_DECIMAL = 0.1
_MAX_UNIT_CHARS = 3
# "Jan 2025" plus a gap: how many columns a date label needs to stand alone.
_X_LABEL_COLUMNS = 11
_MAX_ORDINAL = dt.date.max.toordinal()


@dataclass(frozen=True)
class YAxis:
    """The side labels of one pane.

    Attributes:
        labels: ``(row, text)`` pairs, rows counted from the top of the pane, top first.
        grid_rows: Rows of the pane that carry a gridline: those of the labelled ticks.
    """

    labels: tuple[tuple[int, str], ...]
    grid_rows: tuple[int, ...]

    @property
    def label_width(self) -> int:
        """Width of the widest label, 0 when there is none."""
        return max((len(text) for _, text in self.labels), default=0)


def _ticks(scale: LinearScale | LogScale, target: int) -> tuple[float, ...]:
    if isinstance(scale, LogScale):
        return log_ticks(scale.lo, scale.hi, target)
    return nice_ticks(scale.lo, scale.hi, target)


def _ticks_for(scale: LinearScale | LogScale, height: int) -> tuple[float, ...]:
    target = max(_MIN_TICK_TARGET, height // _ROWS_PER_TICK)
    ticks = _ticks(scale, target)
    # Rounding the step up can leave a single tick, which fixes no spacing for the
    # decimals; a finer target gives the pane a usable step.
    return ticks if len(ticks) >= _MIN_TICK_TARGET else _ticks(scale, 2 * target)


def _label_step(ticks: tuple[float, ...], scale: LinearScale | LogScale) -> float:
    # The step sets how many decimals every label of the pane gets.
    if len(ticks) >= 2:
        return min(right - left for left, right in pairwise(ticks))
    return (scale.hi - scale.lo) / _MIN_TICK_TARGET


def _plain_text(value: float, step: float) -> str:
    text = format_tick(value, step)
    if len(text) > _MAX_NUMBER_CHARS:
        text = format(value, _SHORT_NUMBER_FORMAT)
    return text


def _unit_step(scaled: float, step: float) -> float:
    # A value such as 2.8M must not round to 3M just because the ticks are 2M apart.
    if round(scaled, 1) == round(scaled):
        return step
    return min(step, _ONE_DECIMAL) if step > 0 else _ONE_DECIMAL


def _compact_text(value: float, step: float) -> str:
    # A value that rounds up to 1000 of a unit reads better in the next unit.
    for size, symbol in _COMPACT_UNITS[:-1]:
        scaled = value / size
        text = format_tick(scaled, _unit_step(scaled, step / size))
        if abs(float(text)) < _UNIT_ROLLOVER:
            return text + symbol
    size, symbol = _COMPACT_UNITS[-1]
    scaled = value / size
    return format_tick(scaled, _unit_step(scaled, step / size)) + symbol


def format_axis_value(value: float, step: float) -> str:
    """Format a y-axis value, shortening a large one with a K, M or B suffix.

    Args:
        value: The axis value.
        step: Distance between ticks; sets the decimals, as in
            :func:`fund.tui.charts.scales.format_tick`.

    Returns:
        The plain text for a magnitude below 10,000. From there the compact text
        (``150K``, ``2.8M``, ``1.2B``) at the precision of the step, with one decimal
        when the value needs it, but only when it is shorter than the plain text, so a
        fine step on a large value keeps its digits. Empty when ``value`` is not finite.
    """
    plain = _plain_text(value, step)
    if not (math.isfinite(value) and abs(value) >= _COMPACT_FROM):
        return plain
    compact = _compact_text(value, step)
    return compact if len(compact) < len(plain) else plain


def _label(value: float, step: float, suffix: str) -> str:
    return format_axis_value(value, step) + suffix


def _tick_rows(
    scale: LinearScale | LogScale,
    ticks: tuple[float, ...],
    height: int,
    taken: set[int],
) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    for tick in reversed(ticks):
        row = grid_index((1.0 - scale.unit(tick)) * height, height)
        if all(abs(row - other) >= _MIN_LABEL_ROW_GAP for other in taken):
            taken.add(row)
            rows.append((row, tick))
    return rows


def build_y_axis(
    scale: LinearScale | LogScale, extent: tuple[float, float], height: int, unit: str
) -> YAxis:
    """Choose the labels and gridline rows of a pane.

    Args:
        scale: The pane's scale; it places the ticks.
        extent: The lowest and highest value drawn, which label the bottom and the top
            row. The scale reaches a little beyond them, so they sit within one row of
            the edge.
        height: Number of rows of the pane.
        unit: Suffix for every label, such as ``%``; cut to three characters.

    Returns:
        The labels and gridline rows. Fewer than six rows get the two end labels only,
        and a one-row pane gets the highest. A tick whose row is within one row of
        another label is left out.
    """
    if height < 1:
        return YAxis((), ())
    ticks = _ticks_for(scale, height)
    step = _label_step(ticks, scale)
    suffix = clean_text(unit, _MAX_UNIT_CHARS)
    labels = {height - 1: _label(extent[0], step, suffix)}
    labels[0] = _label(extent[1], step, suffix)
    ticked = (
        _tick_rows(scale, ticks, height, set(labels))
        if height >= _MIN_ROWS_FOR_TICKS
        else []
    )
    for row, tick in ticked:
        labels[row] = _label(tick, step, suffix)
    return YAxis(tuple(sorted(labels.items())), tuple(row for row, _ in ticked))


def gutter_width(axes: list[YAxis]) -> int:
    """Return the width of the label gutter: the widest label plus one space.

    Args:
        axes: The y axes of every pane of the frame.

    Returns:
        The width, at least ``MIN_GUTTER`` columns.
    """
    return max([MIN_GUTTER, *(axis.label_width + 1 for axis in axes)])


def to_date(position: float) -> dt.date:
    """Turn an x position, an ordinal day number, into a date.

    Args:
        position: A finite ordinal as stored in ``Series.x``.

    Returns:
        The date; one outside the supported years is clamped to the first or last day,
        because a window or series built from bad data can lie beyond them.
    """
    return dt.date.fromordinal(min(max(math.floor(position), 1), _MAX_ORDINAL))


def _x_labels(
    x_axis: XAxis, geometry: Geometry, target: int
) -> list[tuple[float, str]]:
    window = geometry.window
    if x_axis is XAxis.DATE:
        return list(date_ticks(to_date(window.x0), to_date(window.x1), target))
    ticks = nice_ticks(window.x0, window.x1, target)
    step = min((b - a for a, b in pairwise(ticks)), default=window.x1 - window.x0)
    return [(tick, format_tick(tick, step)) for tick in ticks]


def x_axis_row(x_axis: XAxis, geometry: Geometry, width: int) -> list[Cell]:
    """Build the row of labels under the plot.

    Args:
        x_axis: Whether the positions are dates or plain numbers.
        geometry: The frame geometry; labels sit under the column of their position.
        width: Width of the frame.

    Returns:
        One row of ``width`` cells. Each label is centred on its column and a label
        that would touch the one before it is skipped.
    """
    row = [BLANK_CELL] * width
    target = max(1, geometry.plot_width // _X_LABEL_COLUMNS)
    free_from = 0
    for position, text in _x_labels(x_axis, geometry, target):
        column = geometry.column_at(position)
        if column is None or len(text) > width:
            continue
        start = min(max(0, column - len(text) // 2), width - len(text))
        if start < free_from:
            continue
        row[start : start + len(text)] = [Cell(char, AXIS_STYLE) for char in text]
        free_from = start + len(text) + 1
    return row


def label_row(
    labels: tuple[tuple[int, str], ...], plot_left: int, width: int
) -> list[Cell]:
    """Build the row under a plot from labels that already know their columns.

    Args:
        labels: ``(column, text)`` pairs, columns counted from the first plot column.
        plot_left: Frame column of the first plot column.
        width: Width of the frame.

    Returns:
        One row of ``width`` cells with each label starting at its column. A label that
        would run past the right edge is left out.
    """
    row = [BLANK_CELL] * width
    for column, text in labels:
        start = plot_left + column
        if start + len(text) <= width:
            row[start : start + len(text)] = [Cell(char, AXIS_STYLE) for char in text]
    return row
