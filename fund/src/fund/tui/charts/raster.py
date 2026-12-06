"""Rasterise a chart spec into a frame of styled character cells.

``render`` is pure and deterministic: the same spec, window and size always give the
same frame, and no size or data makes it raise. From top to bottom a frame holds the
pane plots, one row of x axis labels and, only when there is something to say, one row
of notes. Left of the plots sits a gutter of y labels. A size below the floor, or a
chart with nothing to draw, becomes one line of text instead (:func:`summary_line`).

Only ``LINE`` series are drawn; a series of another kind is skipped. Each drawn series
paints onto the plot area of its pane, which the layout, the axes and the geometry
define independently of the series kind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fund.tui.charts.axes import (
    AXIS_STYLE,
    GRID_CHAR,
    GRID_STYLE,
    YAxis,
    build_y_axis,
    gutter_width,
    to_date,
    x_axis_row,
)
from fund.tui.charts.canvas import BLANK, BrailleCanvas, merge_braille
from fund.tui.charts.downsample import window_slice
from fund.tui.charts.frame import (
    BLANK_CELL,
    Cell,
    Frame,
    Geometry,
    PaneBox,
    clean_text,
    render_text,
)
from fund.tui.charts.lines import LinePlan, draw_line, plan_lines, tidy_pairs
from fund.tui.charts.model import ChartSpec, Pane, Series, Window, XAxis
from fund.tui.charts.scales import LinearScale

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
_NOT_ENOUGH = "not enough data"
_DEFAULT_NAME = "chart"
_NAME_LIMIT = 60
_NOTE_LIMIT = 200
_UNIT_LIMIT = 3
# The x label row, plus a notes row that a pane may have to give up.
_SHARED_ROWS = 2
_PLAIN_VALUE_LIMIT = 1e12
_PERCENT = 100.0
# A pane with nothing to show still needs a scale for its box.
_EMPTY_SCALE = LinearScale(0.0, 1.0)
_NO_AXIS = YAxis((), ())


@dataclass(frozen=True)
class _Band:
    box: PaneBox
    plan: LinePlan
    axis: YAxis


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


def _split_rows(total: int, weights: list[int]) -> list[int]:
    # Every pane gets a row of its own; the rest follow the weights, and the rows left
    # over by rounding go to the largest remainders.
    spare = total - len(weights)
    quotas = [spare * weight / sum(weights) for weight in weights]
    extra = [int(quota) for quota in quotas]
    by_remainder = sorted(range(len(weights)), key=lambda i: (extra[i] - quotas[i], i))
    for index in by_remainder[: spare - sum(extra)]:
        extra[index] += 1
    return [1 + rows for rows in extra]


def _pane_note(index: int, pane: Pane, plan: LinePlan) -> str | None:
    if plan.scale is None:
        name = clean_text(pane.title, _NAME_LIMIT) or f"pane {index + 1}"
        return f"{name}: {_NOT_ENOUGH}"
    return "1 point" if plan.count == 1 else None


def _with_renderer_notes(
    notes: list[str], panes: tuple[Pane, ...], plans: list[LinePlan], shown: int
) -> list[str]:
    found = (
        _pane_note(index, pane, plan)
        for index, (pane, plan) in enumerate(
            zip(panes[:shown], plans[:shown], strict=True)
        )
    )
    added = [note for note in found if note is not None]
    if shown < len(plans):
        added.append(f"{len(plans) - shown} panes not shown: too little room")
    # A dict removes repeats while keeping the order the notes were found in.
    return list(dict.fromkeys([*notes, *added]))


def _make_bands(
    panes: tuple[Pane, ...], plans: list[LinePlan], heights: list[int]
) -> list[_Band]:
    bands: list[_Band] = []
    top = 0
    for pane, plan, rows in zip(panes, plans, heights, strict=True):
        scale = plan.scale or _EMPTY_SCALE
        axis = (
            build_y_axis(plan.scale, (plan.low, plan.high), rows, pane.unit)
            if plan.scale
            else _NO_AXIS
        )
        bands.append(_Band(PaneBox(top, rows, scale, pane), plan, axis))
        top += rows
    return bands


def _paint_labels(grid: list[list[Cell]], band: _Band, plot_left: int) -> None:
    for row, text in band.axis.labels:
        start = plot_left - 1 - len(text)
        grid[band.box.top + row][start : start + len(text)] = [
            Cell(char, AXIS_STYLE) for char in text
        ]


def _paint_gridlines(grid: list[list[Cell]], band: _Band, geometry: Geometry) -> None:
    left, width = geometry.plot_left, geometry.plot_width
    for row in band.axis.grid_rows:
        grid[band.box.top + row][left : left + width] = [
            Cell(GRID_CHAR, GRID_STYLE)
        ] * width


def _stamp(
    grid: list[list[Cell]], canvas: BrailleCanvas, top: int, left: int, style: str
) -> None:
    for offset, text in enumerate(canvas.cell_chars()):
        target = grid[top + offset]
        for column, char in enumerate(text, start=left):
            if char != BLANK:
                target[column] = Cell(merge_braille(target[column].char, char), style)


def _paint_band(grid: list[list[Cell]], band: _Band, geometry: Geometry) -> None:
    _paint_labels(grid, band, geometry.plot_left)
    _paint_gridlines(grid, band, geometry)
    scale = band.plan.scale
    if scale is None:
        return
    for line in band.plan.lines:
        canvas = BrailleCanvas(geometry.plot_width, band.box.height)
        draw_line(canvas, line, geometry.window, scale)
        _stamp(grid, canvas, band.box.top, geometry.plot_left, line.style)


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
    plans: list[LinePlan],
    size: tuple[int, int],
    notes: list[str],
) -> Frame:
    width, height = size
    shown = min(len(plans), height - _SHARED_ROWS)
    notes = _with_renderer_notes(notes, spec.panes, plans, shown)
    plot_rows = height - 1 - (1 if notes else 0)
    weights = [max(1, pane.weight) for pane in spec.panes[:shown]]
    heights = _split_rows(plot_rows, weights)
    bands = _make_bands(spec.panes[:shown], plans[:shown], heights)
    plot_left = gutter_width([band.axis for band in bands])
    geometry = Geometry(
        plot_left, width - plot_left, tuple(band.box for band in bands), window
    )
    grid = [[BLANK_CELL] * width for _ in range(height)]
    for band in bands:
        _paint_band(grid, band, geometry)
    grid[plot_rows] = x_axis_row(spec.x_axis, geometry, width)
    if notes:
        grid[plot_rows + 1] = _notes_row(notes, width)
    return Frame(tuple(tuple(row) for row in grid), geometry, tuple(notes))


def render(spec: ChartSpec, window: Window, width: int, height: int) -> Frame:
    """Draw a chart into a frame of the requested size.

    Never raises: any size, window and data give a frame. Points are sorted by position
    first, a repeated position keeps its last value, and a value that is ``None``, NaN
    or infinite is a gap.

    Args:
        spec: The chart to draw; only its ``LINE`` series are drawn.
        window: The slice of the x axis to show.
        width: Frame width in columns.
        height: Frame height in rows.

    Returns:
        A chart frame of exactly ``width`` by ``height`` cells, with the geometry to map
        columns back to positions. Below ``FLOOR_WIDTH`` by ``FLOOR_HEIGHT``, with a
        window that has no finite width, or when no pane has a range to draw, a
        one-row summary frame with no geometry.
    """
    notes = _clean_notes(spec.notes)
    if width < FLOOR_WIDTH or height < FLOOR_HEIGHT or not _usable_window(window):
        return _summary_frame(spec, window, notes)
    plans = [plan_lines(pane, window) for pane in spec.panes]
    if all(plan.scale is None for plan in plans):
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
        name=clean_text(series.label, _NAME_LIMIT),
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
        return f"{value:,.2f}"
    return format(value, ".4g")


def _format_change(reading: _Reading) -> str | None:
    if reading.count == 1:
        return "1 point"
    if reading.first == 0:
        return None
    change = round((reading.last - reading.first) / abs(reading.first) * _PERCENT, 1)
    if not math.isfinite(change):
        return None
    return f"{change + 0.0:+.1f}%"


def _as_of(spec: ChartSpec, reading: _Reading) -> str | None:
    if spec.asof is not None:
        return spec.asof.isoformat()
    if spec.x_axis is XAxis.DATE:
        return to_date(reading.last_x).isoformat()
    return None


def _fallback_name(spec: ChartSpec) -> str:
    names = (
        clean_text(series.label, _NAME_LIMIT)
        for pane in spec.panes
        for series in pane.series
    )
    return (
        clean_text(spec.title, _NAME_LIMIT)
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
        return f"{_fallback_name(spec)} {_NOT_ENOUGH}"
    name = clean_text(spec.title, _NAME_LIMIT) or reading.name or _DEFAULT_NAME
    parts = [f"{name} {_format_value(reading.last)}{reading.unit}"]
    change = _format_change(reading)
    if change:
        parts.append(f"({change})")
    as_of = _as_of(spec, reading)
    if as_of:
        parts.append(f"as of {as_of}")
    return " ".join(parts)
