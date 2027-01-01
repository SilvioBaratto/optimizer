"""Rasterise a chart spec into a frame of styled character cells.

``render`` is pure and deterministic: the same spec, window and size always give the
same frame, and no size or data makes it raise. From top to bottom a frame holds the
pane plots, one row of x axis labels and, only when there is something to say, one row
of notes. Left of the plots sits a gutter of y labels. A size below the floor, or a
chart with nothing to draw, becomes one line of text instead (:func:`summary_line`).

Lines, areas, steps, scatters, candles, bars and heatmaps are drawn; a series of a kind
that has no builder in :data:`fund.tui.charts.plan.BUILDERS` is skipped. Each series
paints itself onto the plot area of its pane, which the layout, the axes and the
geometry define independently of the series kind. The glyphs that mark points are
written after every series of the pane has painted. A heatmap pane has no y scale: its
row labels fill the gutter, and when every drawn pane is one the row under the plots
holds their column labels in place of the x axis. A pane with ``rebase`` set shows its
series as 100 at the first bar of the window, with side labels that carry no unit, and a
logarithmic pane leaves out the values at or below zero and says how many. Panes that do
not fit the height are dropped by priority first (:mod:`fund.tui.charts.layout`), then
the side labels shrink to a minimum and a maximum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fund.tui.charts.axes import (
    AXIS_STYLE,
    GRID_CHAR,
    GRID_STYLE,
    gutter_width,
    label_row,
    to_date,
    x_axis_row,
)
from fund.tui.charts.downsample import window_slice
from fund.tui.charts.drawable import Marked, first_scaleless, stamp_marks
from fund.tui.charts.frame import (
    BLANK_CELL,
    Cell,
    Frame,
    Geometry,
    PaneBox,
    clean_text,
    render_text,
)
from fund.tui.charts.layout import (
    NAME_LIMIT,
    NOT_ENOUGH,
    Band,
    choose_layout,
    make_bands,
)
from fund.tui.charts.lines import tidy_pairs
from fund.tui.charts.model import ChartSpec, Series, Window, XAxis
from fund.tui.charts.plan import PanePlan, plan_pane

__all__ = [
    "FLOOR_HEIGHT",
    "FLOOR_WIDTH",
    "Cell",
    "Frame",
    "Geometry",
    "PaneBox",
    "render",
    "render_text",
    "summary_line",
]

FLOOR_WIDTH = 24
FLOOR_HEIGHT = 6

LABEL_STYLE = "label"
_DEFAULT_NAME = "chart"
_NOTE_LIMIT = 200
_UNIT_LIMIT = 3
_PLAIN_VALUE_LIMIT = 1e12
_PERCENT = 100.0
_PLAIN_VALUE_FORMAT = ",.2f"
_SCIENTIFIC_VALUE_FORMAT = ".4g"
_CHANGE_FORMAT = "+.1f"
_CHANGE_DECIMALS = 1


@dataclass(frozen=True)
class _Reading:
    name: str
    unit: str
    first: float
    last: float
    last_x: float
    count: int


def _usable_window(window: Window) -> bool:
    return (
        math.isfinite(window.x0)
        and math.isfinite(window.x1)
        and window.x1 > window.x0
        and math.isfinite(window.x1 - window.x0)
    )


def _clean_notes(notes: tuple[str, ...]) -> list[str]:
    cleaned = (clean_text(note, _NOTE_LIMIT) for note in notes)
    return [note for note in cleaned if note]


def _paint_labels(grid: list[list[Cell]], band: Band, plot_left: int) -> None:
    for row, text in band.axis.labels:
        start = plot_left - 1 - len(text)
        grid[band.box.top + row][start : start + len(text)] = [
            Cell(char, AXIS_STYLE) for char in text
        ]


def _paint_gridlines(grid: list[list[Cell]], band: Band, geometry: Geometry) -> None:
    left, width = geometry.plot_left, geometry.plot_width
    for row in band.axis.grid_rows:
        grid[band.box.top + row][left : left + width] = [
            Cell(GRID_CHAR, GRID_STYLE)
        ] * width


def _paint_band(grid: list[list[Cell]], band: Band, geometry: Geometry) -> None:
    _paint_labels(grid, band, geometry.plot_left)
    _paint_gridlines(grid, band, geometry)
    if not band.plan.drawable:
        return
    for item in band.plan.items:
        item.paint(grid, band.box, geometry)
    # Marks go on last, so no later series draws its dots over one.
    stamp_marks(
        grid,
        [
            mark
            for item in band.plan.items
            if isinstance(item, Marked)
            for mark in item.marks(band.box, geometry)
        ],
    )


def _bottom_row(
    x_axis: XAxis, bands: list[Band], geometry: Geometry, width: int
) -> list[Cell]:
    # The window is not an axis the columns of a heatmap follow, so a date row under a
    # chart that draws nothing else would show dates that mean nothing.
    drawn = [band for band in bands if band.plan.drawable]
    if not drawn or not all(band.plan.scaleless for band in drawn):
        return x_axis_row(x_axis, geometry, width)
    nearest = first_scaleless(drawn[-1].plan.items)
    labels = nearest.column_labels(geometry.plot_width) if nearest else ()
    return label_row(labels, geometry.plot_left, width)


def _notes_row(notes: list[str], width: int) -> list[Cell]:
    text = "; ".join(notes)
    if len(text) > width:
        text = text[: width - 1] + "…"
    return [Cell(char, LABEL_STYLE) for char in text] + [BLANK_CELL] * (
        width - len(text)
    )


def _chart_frame(
    spec: ChartSpec,
    window: Window,
    plans: list[PanePlan],
    size: tuple[int, int],
    notes: list[str],
) -> Frame:
    width, height = size
    layout = choose_layout(spec.panes, plans, notes, height)
    bands = make_bands(
        [spec.panes[index] for index in layout.indices],
        [plans[index] for index in layout.indices],
        layout.heights,
    )
    notes = layout.notes
    plot_rows = sum(layout.heights)
    plot_left = gutter_width([band.axis for band in bands])
    geometry = Geometry(
        plot_left, width - plot_left, tuple(band.box for band in bands), window
    )
    grid = [[BLANK_CELL] * width for _ in range(height)]
    for band in bands:
        _paint_band(grid, band, geometry)
    grid[plot_rows] = _bottom_row(spec.x_axis, bands, geometry, width)
    if notes:
        grid[plot_rows + 1] = _notes_row(notes, width)
    return Frame(tuple(tuple(row) for row in grid), geometry, tuple(notes))


def render(spec: ChartSpec, window: Window, width: int, height: int) -> Frame:
    """Draw a chart into a frame of the requested size.

    Never raises: any size, window and data give a frame. Points are sorted by position
    first and a repeated position keeps its last value, except on an ordered line, and a
    value that is ``None``, NaN or infinite is a gap.

    Args:
        spec: The chart to draw; its line, area, step, scatter, candle, bar and heatmap
            series are drawn.
        window: The slice of the x axis to show.
        width: Frame width in columns.
        height: Frame height in rows.

    Returns:
        A chart frame of exactly ``width`` by ``height`` cells, with the geometry to map
        columns back to positions. Panes that would get fewer than three rows are left
        out, highest ``priority`` first, so a short frame holds fewer panes and the
        geometry lists only those drawn. Below ``FLOOR_WIDTH`` by ``FLOOR_HEIGHT``, with
        a window that has no finite width, or when no pane has a range to draw, a
        one-row summary frame with no geometry.
    """
    notes = _clean_notes(spec.notes)
    if width < FLOOR_WIDTH or height < FLOOR_HEIGHT or not _usable_window(window):
        return _summary_frame(spec, window, notes)
    plans = [plan_pane(pane, window) for pane in spec.panes]
    if not any(plan.drawable for plan in plans):
        return _summary_frame(spec, window, notes)
    return _chart_frame(spec, window, plans, (width, height), notes)


def _summary_frame(spec: ChartSpec, window: Window, notes: list[str]) -> Frame:
    text = summary_line(spec, window)
    return Frame((tuple(Cell(char, LABEL_STYLE) for char in text),), None, tuple(notes))


def _values_of(series: Series) -> list[float | None]:
    if series.ohlc:
        return [bar.close for bar in series.ohlc]
    return list(series.y)


def _reading_of(series: Series, unit: str, window: Window) -> _Reading | None:
    xs, ys = tidy_pairs(list(series.x), _values_of(series))
    start, stop = window_slice(xs, window.x0, window.x1)
    seen = [
        (x, y)
        for x, y in zip(xs[start:stop], ys[start:stop], strict=True)
        if y is not None
    ]
    if not seen:
        return None
    values = [value for _, value in seen]
    if len(seen) > 1 and min(values) == max(values):
        return None
    return _Reading(
        name=clean_text(series.label, NAME_LIMIT),
        unit=clean_text(unit, _UNIT_LIMIT),
        first=values[0],
        last=values[-1],
        last_x=seen[-1][0],
        count=len(seen),
    )


def _first_reading(spec: ChartSpec, window: Window) -> _Reading | None:
    for pane in spec.panes:
        for series in pane.series:
            reading = _reading_of(series, pane.unit, window)
            if reading is not None:
                return reading
    return None


def _format_value(value: float) -> str:
    if 1 <= abs(value) < _PLAIN_VALUE_LIMIT:
        return format(value, _PLAIN_VALUE_FORMAT)
    return format(value, _SCIENTIFIC_VALUE_FORMAT)


def _format_change(reading: _Reading) -> str | None:
    if reading.count == 1:
        return "1 point"
    if reading.first == 0:
        return None
    change = round(
        (reading.last - reading.first) / abs(reading.first) * _PERCENT,
        _CHANGE_DECIMALS,
    )
    if not math.isfinite(change):
        return None
    # Adding 0.0 turns a rounded -0.0 into 0.0, so a flat series reads +0.0% not -0.0%.
    return f"{change + 0.0:{_CHANGE_FORMAT}}%"


def _as_of(spec: ChartSpec, reading: _Reading) -> str | None:
    if spec.asof is not None:
        return spec.asof.isoformat()
    if spec.x_axis is XAxis.DATE:
        return to_date(reading.last_x).isoformat()
    return None


def _fallback_name(spec: ChartSpec) -> str:
    names = (
        clean_text(series.label, NAME_LIMIT)
        for pane in spec.panes
        for series in pane.series
    )
    return (
        clean_text(spec.title, NAME_LIMIT)
        or next((name for name in names if name), "")
        or _DEFAULT_NAME
    )


def summary_line(spec: ChartSpec, window: Window) -> str:
    """Describe a chart in one line of words.

    Used below the size floor and when there is nothing to draw. It reports the first
    series that has a range of values inside the window, or a single point.

    Args:
        spec: The chart to describe.
        window: The slice of the x axis to look at.

    Returns:
        ``<title or series label> <last value><unit> (<change>) as of <date>``. The
        change is the signed percentage from the first to the last value of the window,
        or ``1 point``, and it is left out when the first value is zero. ``as of`` is
        the spec's date, else the date of the last point, and is left out on a number
        axis. When no series has usable data, ``<title or label> not enough data``. The
        text is one line without control characters.
    """
    reading = _first_reading(spec, window)
    if reading is None:
        return f"{_fallback_name(spec)} {NOT_ENOUGH}"
    name = clean_text(spec.title, NAME_LIMIT) or reading.name or _DEFAULT_NAME
    parts = [f"{name} {_format_value(reading.last)}{reading.unit}"]
    change = _format_change(reading)
    if change:
        parts.append(f"({change})")
    as_of = _as_of(spec, reading)
    if as_of:
        parts.append(f"as of {as_of}")
    return " ".join(parts)
