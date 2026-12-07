"""Rasterising candles, volume bars and stacked panes, and how a chart shrinks."""

from __future__ import annotations

import datetime as dt
import math
import time

import pytest
from _charts_helpers import assert_golden

from fund.tui.charts.model import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    YScale,
)
from fund.tui.charts.raster import Frame, Geometry, render, render_text
from fund.tui.charts.theme import style_for

_FIRST_DAY = dt.date(2025, 1, 2).toordinal()
_EIGHTHS = "▁▂▃▄▅▆▇█"
_FULL_BLOCK = "█"
_WICK = "│"
_UP_BODY = "█"
_DOWN_BODY = "▌"
_FLAT_BODY = "─"
_CANDLE_GLYPHS = {_WICK, _UP_BODY, _DOWN_BODY, _FLAT_BODY}
_GRID = "·"
_NAN = math.nan
_INF = math.inf
_BUDGET_SECONDS = 0.150
_THEME_KEYS = {"", "axis", "grid", "label", "price", "volume", "drawdown", "up", "down"}
_MIN_PANE_ROWS = 3
_ONE_MISSING = "1 bar with missing prices not drawn"


def _days(count: int, start: int = _FIRST_DAY) -> tuple[float, ...]:
    return tuple(float(start + index) for index in range(count))


def _walk(count: int) -> list[Ohlc]:
    # Sums and products of small integers only, so every platform draws the same bars.
    bars = []
    previous = 100.0
    for i in range(count):
        close = previous + ((i * 7) % 11 - 5) * 0.6 + ((i * 3) % 7 - 3) * 0.4 + 0.15
        high = max(previous, close) + 0.4 + (i % 3) * 0.3
        low = min(previous, close) - 0.4 - (i % 4) * 0.25
        bars.append(Ohlc(previous, high, low, close))
        previous = close
    return bars


def _candles(bars: list[Ohlc], *, x: tuple[float, ...] | None = None) -> Series:
    return Series(
        SeriesKind.CANDLE,
        "Price",
        "price",
        x=_days(len(bars)) if x is None else x,
        ohlc=tuple(bars),
    )


def _volume(count: int) -> Series:
    values = tuple(1_000_000.0 + ((i * 37) % 13) * 150_000.0 for i in range(count))
    return Series(SeriesKind.BAR, "Volume", "volume", x=_days(count), y=values)


def _drawdown(count: int) -> Series:
    values = tuple(-0.5 * ((i * 5) % 9) for i in range(count))
    return Series(SeriesKind.LINE, "Drawdown", "drawdown", x=_days(count), y=values)


def _price_over_volume(count: int = 70) -> ChartSpec:
    return ChartSpec(
        panes=(
            Pane(series=(_candles(_walk(count)),), weight=3, title="Price"),
            Pane(series=(_volume(count),), weight=1, title="Volume", priority=2),
        )
    )


def _three_panes(count: int = 60) -> ChartSpec:
    return ChartSpec(
        panes=(
            Pane(series=(_candles(_walk(count)),), weight=3, title="Price"),
            Pane(series=(_volume(count),), weight=1, title="Volume", priority=2),
            Pane(series=(_drawdown(count),), weight=1, title="Drawdown", priority=3),
        )
    )


def _three_bars() -> ChartSpec:
    bars = [
        Ohlc(100.0, 120.0, 90.0, 110.0),
        Ohlc(110.0, 120.0, 90.0, 100.0),
        Ohlc(105.0, 120.0, 90.0, 105.0),
    ]
    return ChartSpec(panes=(Pane(series=(_candles(bars),)),))


def _single_candle_pane(bars: list[Ohlc], scale: YScale = YScale.LINEAR) -> ChartSpec:
    return ChartSpec(panes=(Pane(series=(_candles(bars),), scale=scale),))


def _window(spec: ChartSpec) -> Window:
    positions = [
        value
        for pane in spec.panes
        for series in pane.series
        for value in series.x
        if math.isfinite(value)
    ]
    return Window(min(positions), max(positions))


def _render(spec: ChartSpec, width: int, height: int) -> Frame:
    return render(spec, _window(spec), width, height)


def _geometry(frame: Frame) -> Geometry:
    assert frame.geometry is not None
    return frame.geometry


def _column_of(frame: Frame, x: float) -> int:
    column = _geometry(frame).column_at(x)
    assert column is not None
    return column


def _cells_with(frame: Frame, char: str) -> list[tuple[int, int, str]]:
    return [
        (row, column, cell.style)
        for row, cells in enumerate(frame.rows)
        for column, cell in enumerate(cells)
        if cell.char == char
    ]


def _styles_of(frame: Frame, char: str) -> set[str]:
    return {style for _, _, style in _cells_with(frame, char)}


def _pane_column(frame: Frame, pane_index: int, column: int) -> list[str]:
    box = _geometry(frame).panes[pane_index]
    return [
        frame.rows[row][column].char for row in range(box.top, box.top + box.height)
    ]


def _gutter_label(frame: Frame, row: int) -> str:
    left = _geometry(frame).plot_left
    return "".join(cell.char for cell in frame.rows[row][:left]).strip()


def _labelled_rows(frame: Frame, pane_index: int) -> list[int]:
    box = _geometry(frame).panes[pane_index]
    return [
        row for row in range(box.top, box.top + box.height) if _gutter_label(frame, row)
    ]


def _titles(frame: Frame) -> list[str]:
    return [box.pane.title for box in _geometry(frame).panes]


def _all_chars(frame: Frame) -> set[str]:
    return {cell.char for row in frame.rows for cell in row}


def _plot_chars(frame: Frame, pane_index: int) -> set[str]:
    geometry = _geometry(frame)
    box = geometry.panes[pane_index]
    return {
        cell.char
        for row in frame.rows[box.top : box.top + box.height]
        for cell in row[geometry.plot_left :]
    }


def _has_braille(frame: Frame) -> bool:
    return any(0x2801 <= ord(char) <= 0x28FF for char in _all_chars(frame))


def test_candles_with_volume_golden_80x20() -> None:
    frame = _render(_price_over_volume(), 80, 20)

    assert_golden("candles_volume_80x20", render_text(frame))


def test_candles_golden_40x12() -> None:
    frame = _render(_single_candle_pane(_walk(30)), 40, 12)

    assert_golden("candles_40x12", render_text(frame))


def test_sparse_candles_golden_60x12() -> None:
    frame = _render(_single_candle_pane(_walk(12)), 60, 12)

    assert_golden("candles_sparse_60x12", render_text(frame))


def _candle_cells(frame: Frame, column: int) -> dict[str, int]:
    """Count the cells of each candle glyph in one frame column of the first pane."""
    counts: dict[str, int] = {}
    for char in _pane_column(frame, 0, column):
        if char in _CANDLE_GLYPHS:
            counts[char] = counts.get(char, 0) + 1
    return counts


def _body_columns(frame: Frame, around: int, glyph: str) -> list[int]:
    """Frame columns within two of ``around`` that hold ``glyph`` in the first pane.

    Two columns reach one past a wide candle, and stay clear of a neighbour, which
    starts three columns from the centre at the nearest.
    """
    return [
        column
        for column in range(max(0, around - 2), min(len(frame.rows[0]), around + 3))
        if glyph in _pane_column(frame, 0, column)
    ]


def _inner_bar(spec: ChartSpec, index: int) -> tuple[float, Ohlc]:
    series = spec.panes[0].series[0]
    return series.x[index], series.ohlc[index]


def _body_glyph(bar: Ohlc) -> str:
    assert bar.open is not None and bar.close is not None
    if bar.close > bar.open:
        return _UP_BODY
    return _DOWN_BODY if bar.close < bar.open else _FLAT_BODY


@pytest.mark.parametrize("index", [3, 4, 5, 6, 7, 8])
def test_a_sparse_candle_has_a_three_cell_body_and_a_wick_in_the_middle(
    index: int,
) -> None:
    spec = _single_candle_pane(_walk(12))
    frame = _render(spec, 66, 12)
    x, bar = _inner_bar(spec, index)
    centre = _column_of(frame, x)
    glyph = _body_glyph(bar)

    assert _body_columns(frame, centre, glyph) == [centre - 1, centre, centre + 1]
    assert _body_columns(frame, centre, _WICK) in ([centre], [])
    assert _WICK not in _pane_column(frame, 0, centre - 1)
    assert _WICK not in _pane_column(frame, 0, centre + 1)


def test_every_cell_of_a_wide_candle_takes_the_direction_style() -> None:
    spec = _single_candle_pane(_walk(12))
    frame = _render(spec, 66, 12)
    box = _geometry(frame).panes[0]
    x, bar = _inner_bar(spec, 5)
    centre = _column_of(frame, x)
    expected = {_UP_BODY: "up", _DOWN_BODY: "down", _FLAT_BODY: "label"}[
        _body_glyph(bar)
    ]

    cells = [
        (column, frame.rows[row][column].style)
        for row in range(box.top, box.top + box.height)
        for column in range(centre - 2, centre + 3)
        if frame.rows[row][column].char in _CANDLE_GLYPHS
    ]

    assert {column for column, _ in cells} == {centre - 1, centre, centre + 1}
    assert {style for _, style in cells} == {expected}


@pytest.mark.parametrize(
    ("width", "cells"),
    [(46, 1), (48, 1), (52, 3), (60, 3), (66, 3), (120, 3)],
)
def test_candles_are_three_cells_wide_from_four_columns_per_bar(
    width: int, cells: int
) -> None:
    spec = _single_candle_pane(_walk(12))
    frame = _render(spec, width, 12)
    columns_per_bar = _geometry(frame).plot_width / 11
    x, bar = _inner_bar(spec, 5)
    centre = _column_of(frame, x)

    assert (columns_per_bar >= 4.2) == (cells == 3)
    assert len(_body_columns(frame, centre, _body_glyph(bar))) == cells


def test_bars_closer_than_four_columns_stay_one_cell_wide_among_far_ones() -> None:
    # Eight bars over thirteen days with a week-long hole: the average share of a bar is
    # wide, yet two neighbours sit three columns apart, and a wide candle would touch.
    days = (0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0)
    bars = [_walk(8)[index] for index in range(8)]
    series = Series(
        SeriesKind.CANDLE,
        "Price",
        "price",
        x=tuple(_FIRST_DAY + day for day in days),
        ohlc=tuple(bars),
    )
    spec = ChartSpec(panes=(Pane(series=(series,)),))
    frame = _render(spec, 45, 12)
    geometry = _geometry(frame)
    centre = _column_of(frame, series.x[1])

    assert geometry.plot_width / 13 < 4 < geometry.plot_width / 8
    assert len(_body_columns(frame, centre, _body_glyph(bars[1]))) == 1


def test_a_wide_candle_at_an_edge_is_cut_at_the_plot_and_spares_the_gutter() -> None:
    spec = _single_candle_pane(_walk(12))
    frame = _render(spec, 66, 12)
    geometry = _geometry(frame)
    box = geometry.panes[0]
    first, last = geometry.plot_left, geometry.plot_left + geometry.plot_width - 1
    x_first, bar_first = _inner_bar(spec, 0)
    x_last, bar_last = _inner_bar(spec, 11)

    assert _column_of(frame, x_first) == first
    assert _column_of(frame, x_last) == last
    assert _body_columns(frame, first, _body_glyph(bar_first)) == [first, first + 1]
    assert _body_columns(frame, last, _body_glyph(bar_last)) == [last - 1, last]
    for row in range(box.top, box.top + box.height):
        assert frame.rows[row][first - 1].char == " "
        assert len(frame.rows[row]) == 66


def test_the_pointer_over_any_cell_of_a_wide_candle_selects_that_bar() -> None:
    spec = _single_candle_pane(_walk(12))
    frame = _render(spec, 66, 12)
    geometry = _geometry(frame)
    xs = spec.panes[0].series[0].x
    plot = range(geometry.plot_left, geometry.plot_left + geometry.plot_width)

    for owner in xs:
        centre = _column_of(frame, owner)
        assert _candle_cells(frame, centre)
        for column in (centre - 1, centre, centre + 1):
            if column not in plot:
                continue
            assert _candle_cells(frame, column)
            pointed = geometry.x_at(column)
            assert pointed is not None
            assert min(xs, key=lambda candidate: abs(candidate - pointed)) == owner


def test_up_and_down_bodies_use_different_glyphs() -> None:
    spec = _three_bars()
    frame = _render(spec, 60, 14)
    up, down, flat = (_column_of(frame, x) for x in spec.panes[0].series[0].x)

    assert _UP_BODY in _pane_column(frame, 0, up)
    assert _DOWN_BODY not in _pane_column(frame, 0, up)
    assert _DOWN_BODY in _pane_column(frame, 0, down)
    assert _UP_BODY not in _pane_column(frame, 0, down)
    assert _FLAT_BODY in _pane_column(frame, 0, flat)
    assert {_UP_BODY, _DOWN_BODY}.isdisjoint(_pane_column(frame, 0, flat))
    assert _styles_of(frame, _UP_BODY) == {"up"}
    assert _styles_of(frame, _DOWN_BODY) == {"down"}
    assert _styles_of(frame, _FLAT_BODY) == {"label"}


def test_the_wick_runs_from_high_to_low_in_the_direction_style() -> None:
    spec = _three_bars()
    frame = _render(spec, 60, 14)
    box = _geometry(frame).panes[0]

    for x, style in zip(
        spec.panes[0].series[0].x, ("up", "down", "label"), strict=True
    ):
        column = _column_of(frame, x)
        wick_rows = [
            row
            for row in range(box.top, box.top + box.height)
            if frame.rows[row][column].char == _WICK
        ]
        assert min(wick_rows) == box.top
        assert max(wick_rows) == box.top + box.height - 1
        assert {frame.rows[row][column].style for row in wick_rows} == {style}
    assert _gutter_label(frame, box.top) == "120"
    assert _gutter_label(frame, box.top + box.height - 1) == "90"


def test_a_body_is_at_least_one_cell_tall() -> None:
    bars = [
        Ohlc(100.0, 100.5, 99.5, 100.1),
        Ohlc(100.0, 100.5, 99.5, 99.9),
        Ohlc(100.0, 130.0, 70.0, 100.0),
    ]
    spec = _single_candle_pane(bars)
    frame = _render(spec, 60, 10)
    up, down, flat = (_column_of(frame, x) for x in spec.panes[0].series[0].x)

    assert _UP_BODY in _pane_column(frame, 0, up)
    assert _DOWN_BODY in _pane_column(frame, 0, down)
    assert _FLAT_BODY in _pane_column(frame, 0, flat)


def test_every_style_of_a_candle_frame_is_a_theme_key() -> None:
    frame = _render(_price_over_volume(), 80, 20)

    styles = {cell.style for row in frame.rows for cell in row}

    assert styles <= _THEME_KEYS
    assert {"up", "down", "volume"} <= styles
    assert all(style_for(style) is not None for style in styles)


def test_missing_ohlc_bar_is_skipped_and_noted() -> None:
    bars = _walk(10)
    bars[3] = Ohlc(None, bars[3].high, bars[3].low, bars[3].close)
    bars[5] = Ohlc(bars[5].open, bars[5].high, bars[5].low, _NAN)
    spec = _single_candle_pane(bars)
    frame = _render(spec, 70, 14)
    skipped = _column_of(frame, float(_FIRST_DAY + 3))
    drawn = _column_of(frame, float(_FIRST_DAY + 4))

    assert frame.notes == ("2 bars with missing prices not drawn",)
    assert _CANDLE_GLYPHS.isdisjoint(_pane_column(frame, 0, skipped))
    assert _WICK in _pane_column(frame, 0, drawn)
    assert render_text(frame).splitlines()[-1] == frame.notes[0]


def test_one_missing_bar_is_noted_in_the_singular() -> None:
    bars = _walk(10)
    bars[3] = Ohlc(bars[3].open, None, bars[3].low, bars[3].close)

    assert _render(_single_candle_pane(bars), 70, 14).notes == (_ONE_MISSING,)


def test_no_missing_bar_adds_no_note() -> None:
    assert _render(_single_candle_pane(_walk(10)), 70, 14).notes == ()


def test_only_the_bars_inside_the_window_are_counted_as_missing() -> None:
    bars = _walk(30)
    bars[2] = Ohlc(None, None, None, None)
    spec = _single_candle_pane(bars)
    later = Window(float(_FIRST_DAY + 10), float(_FIRST_DAY + 29))

    assert render(spec, later, 70, 14).notes == ()
    assert render(spec, _window(spec), 70, 14).notes == (_ONE_MISSING,)


def test_a_candle_pane_of_only_incomplete_bars_says_not_enough_data() -> None:
    empty = Ohlc(None, None, None, None)
    candles = Series(SeriesKind.CANDLE, "Price", "price", x=_days(5), ohlc=(empty,) * 5)
    spec = ChartSpec(
        panes=(
            Pane(series=(candles,), weight=3, title="Price"),
            Pane(series=(_volume(5),), weight=1, title="Volume"),
        )
    )

    frame = _render(spec, 70, 20)

    assert frame.notes == (
        "5 bars with missing prices not drawn",
        "Price: not enough data",
    )
    assert _CANDLE_GLYPHS.isdisjoint(_plot_chars(frame, 0))


def test_a_single_candle_pane_of_incomplete_bars_is_a_summary() -> None:
    empty = Ohlc(None, None, None, None)
    candles = Series(SeriesKind.CANDLE, "Price", "price", x=_days(3), ohlc=(empty,) * 3)
    spec = ChartSpec(panes=(Pane(series=(candles,)),), title="ABC")

    frame = _render(spec, 70, 14)

    assert frame.geometry is None
    assert render_text(frame) == "ABC not enough data"


def test_one_complete_bar_draws_and_says_so() -> None:
    spec = _single_candle_pane([Ohlc(100.0, 110.0, 95.0, 105.0)])

    frame = render(spec, Window(_FIRST_DAY - 5.0, _FIRST_DAY + 5.0), 50, 10)

    assert _cells_with(frame, _UP_BODY)
    assert "1 point" in frame.notes


def test_pane_heights_follow_weights() -> None:
    frame = _render(_three_panes(), 80, 20)
    first, second, third = _geometry(frame).panes

    assert (first.height, second.height, third.height) == (11, 4, 4)
    assert (first.top, second.top, third.top) == (0, 11, 15)


def test_panes_share_one_x_axis_and_one_gutter() -> None:
    frame = _render(_three_panes(), 80, 20)
    geometry = _geometry(frame)

    assert len(frame.rows) == 20
    assert {len(row) for row in frame.rows} == {80}
    assert geometry.plot_left + geometry.plot_width == 80
    assert sum(box.height for box in geometry.panes) == 19


# 19 plot rows give 11/4/4 and 13 give 7/3/3, all with at least 3 rows. At height 10
# the drawdown pane (priority 3) would get 2 rows, so it goes: price and volume share 9
# rows as 6/3. At height 7 the volume pane (priority 2) would get 2 of 6 rows and goes
# too. A single pane is never dropped.
@pytest.mark.parametrize(
    ("height", "kept"),
    [
        (20, ["Price", "Volume", "Drawdown"]),
        (14, ["Price", "Volume", "Drawdown"]),
        (10, ["Price", "Volume"]),
        (7, ["Price"]),
        (6, ["Price"]),
    ],
)
def test_short_height_drops_the_drawdown_pane_first_then_volume(
    height: int, kept: list[str]
) -> None:
    frame = _render(_three_panes(), 80, height)

    assert _titles(frame) == kept
    assert len(frame.rows) == height
    assert all(box.height >= _MIN_PANE_ROWS for box in _geometry(frame).panes)
    assert not any("not shown" in note for note in frame.notes)


def test_a_dropped_pane_adds_no_note_even_when_it_has_no_data() -> None:
    quiet = Series(SeriesKind.LINE, "Drawdown", "drawdown", x=_days(60), y=(0.0,) * 60)
    spec = ChartSpec(
        panes=(
            Pane(series=(_candles(_walk(60)),), weight=3, title="Price"),
            Pane(series=(quiet,), title="Drawdown", priority=3),
        )
    )

    tall = _render(spec, 80, 20)
    short = _render(spec, 80, 8)

    assert tall.notes == ("Drawdown: not enough data",)
    assert short.notes == ()
    assert _titles(short) == ["Price"]


def test_the_pane_with_the_highest_priority_goes_first_wherever_it_sits() -> None:
    price = Pane(series=(_candles(_walk(60)),), weight=3, title="Price")
    early = Pane(series=(_drawdown(60),), title="Early", priority=5)
    late = Pane(series=(_volume(60),), title="Late", priority=1)

    frame = _render(ChartSpec(panes=(price, early, late)), 80, 10)

    assert _titles(frame) == ["Price", "Late"]


def test_equal_priorities_drop_the_later_pane_first() -> None:
    panes = tuple(
        Pane(series=(_drawdown(60),), title=f"Pane {index}") for index in range(9)
    )

    frame = _render(ChartSpec(panes=panes), 80, 12)

    assert _titles(frame) == ["Pane 0", "Pane 1", "Pane 2"]
    assert not any("not shown" in note for note in frame.notes)


def test_a_notes_row_can_cost_a_pane() -> None:
    plain = _three_panes()
    noted = ChartSpec(panes=plain.panes, notes=("a remark",))

    assert len(_titles(_render(plain, 80, 13))) == 3
    assert _titles(_render(noted, 80, 13)) == ["Price", "Volume"]


def test_every_height_gives_a_frame_of_that_height_and_panes_only_drop() -> None:
    counts = []
    for height in range(6, 50):
        frame = _render(_three_panes(), 70, height)
        geometry = _geometry(frame)
        assert len(frame.rows) == height
        assert sum(box.height for box in geometry.panes) == height - 1
        if len(geometry.panes) > 1:
            assert all(box.height >= _MIN_PANE_ROWS for box in geometry.panes)
        counts.append(len(geometry.panes))

    assert counts == sorted(counts)
    assert counts[0] == 1 and counts[-1] == 3


def test_labels_and_grid_drop_before_the_summary_floor() -> None:
    spec = _single_candle_pane(_walk(40))

    roomy = _render(spec, 60, 14)
    six_rows = _render(spec, 60, 7)
    short = _render(spec, 60, 6)
    below = _render(spec, 60, 5)

    assert len(_labelled_rows(roomy, 0)) > 2 and _cells_with(roomy, _GRID)
    assert _geometry(six_rows).panes[0].height == 6
    assert len(_labelled_rows(six_rows, 0)) > 2 and _cells_with(six_rows, _GRID)
    box = _geometry(short).panes[0]
    assert box.height == 5
    assert _labelled_rows(short, 0) == [box.top, box.top + box.height - 1]
    assert not _cells_with(short, _GRID)
    assert below.geometry is None and len(below.rows) == 1


def test_volume_bars_are_eighth_blocks_that_grow_from_the_pane_bottom() -> None:
    volume = Series(
        SeriesKind.BAR,
        "Volume",
        "volume",
        x=_days(40),
        y=tuple(1000.0 * (index + 1) for index in range(40)),
    )
    spec = ChartSpec(panes=(Pane(series=(volume,), title="Volume"),))
    frame = _render(spec, 60, 14)
    box = _geometry(frame).panes[0]

    heights = []
    for x in volume.x:
        column = _column_of(frame, x)
        cells = [
            frame.rows[row][column] for row in range(box.top, box.top + box.height)
        ]
        upwards = "".join(cell.char for cell in reversed(cells))
        stack = upwards[: len(upwards) - len(upwards.lstrip(_EIGHTHS))]
        assert stack
        assert set(stack[:-1]) <= {_FULL_BLOCK} and stack[-1] in _EIGHTHS
        # Above the stack there is only background: blank cells and gridlines.
        assert set(upwards[len(stack) :]) <= {" ", _GRID}
        assert {cell.style for cell in cells if cell.char in _EIGHTHS} == {"volume"}
        heights.append(len(stack))

    assert heights == sorted(heights)
    assert heights[0] == 1
    assert heights[-1] >= box.height - 1
    assert _FULL_BLOCK in _pane_column(frame, 0, _column_of(frame, volume.x[-1]))


def test_a_bar_pane_scale_always_includes_zero_as_its_baseline() -> None:
    frame = _render(_price_over_volume(), 80, 20)
    box = _geometry(frame).panes[1]

    assert _gutter_label(frame, box.top + box.height - 1) == "0"
    assert box.scale.unit(0.0) == 0.0
    assert _gutter_label(frame, box.top) == "2.8M"


def test_a_zero_volume_bar_draws_nothing_and_a_tiny_one_still_shows() -> None:
    volume = Series(
        SeriesKind.BAR, "Volume", "volume", x=_days(3), y=(0.0, 0.001, 1_000_000.0)
    )
    frame = _render(ChartSpec(panes=(Pane(series=(volume,)),)), 50, 10)
    box = _geometry(frame).panes[0]
    bottom = box.top + box.height - 1
    zero, tiny, big = (_column_of(frame, x) for x in volume.x)

    assert frame.rows[bottom][zero].char == " "
    assert frame.rows[bottom][tiny].char == "▁"
    assert frame.rows[bottom][big].char == _FULL_BLOCK


def test_a_volume_pane_of_zeros_says_not_enough_data() -> None:
    volume = Series(SeriesKind.BAR, "Volume", "volume", x=_days(30), y=(0.0,) * 30)
    spec = ChartSpec(
        panes=(
            Pane(series=(_candles(_walk(30)),), weight=3, title="Price"),
            Pane(series=(volume,), title="Volume"),
        )
    )

    frame = _render(spec, 70, 20)

    assert frame.notes == ("Volume: not enough data",)
    assert not any(char in render_text(frame) for char in _EIGHTHS[:-1])


def test_negative_volume_is_not_drawn_and_noted() -> None:
    volume = Series(
        SeriesKind.BAR, "Volume", "volume", x=_days(4), y=(5.0, -3.0, 4.0, -1.0)
    )
    frame = _render(ChartSpec(panes=(Pane(series=(volume,)),)), 50, 10)

    assert frame.notes == ("2 bars below zero not drawn",)
    assert set(_pane_column(frame, 0, _column_of(frame, volume.x[1]))) <= {" ", _GRID}


def test_one_negative_bar_is_noted_in_the_singular() -> None:
    volume = Series(SeriesKind.BAR, "Volume", "volume", x=_days(3), y=(5.0, -3.0, 4.0))

    frame = _render(ChartSpec(panes=(Pane(series=(volume,)),)), 50, 10)

    assert frame.notes == ("1 bar below zero not drawn",)


def test_bar_gaps_and_non_finite_values_draw_nothing() -> None:
    volume = Series(
        SeriesKind.BAR, "Volume", "volume", x=_days(5), y=(4.0, None, _NAN, _INF, 3.0)
    )
    frame = _render(ChartSpec(panes=(Pane(series=(volume,)),)), 50, 10)

    for index in (1, 2, 3):
        column = _column_of(frame, volume.x[index])
        assert set(_pane_column(frame, 0, column)) <= {" ", _GRID}
    assert frame.notes == ()


def test_bars_in_a_log_pane_hang_from_the_bottom_and_skip_zero() -> None:
    volume = Series(
        SeriesKind.BAR, "Volume", "volume", x=_days(4), y=(10.0, 0.0, 1000.0, 100.0)
    )
    spec = ChartSpec(panes=(Pane(series=(volume,), scale=YScale.LOG),))
    frame = _render(spec, 50, 10)
    box = _geometry(frame).panes[0]
    bottom = box.top + box.height - 1

    assert frame.rows[bottom][_column_of(frame, volume.x[1])].char == " "
    assert frame.rows[bottom][_column_of(frame, volume.x[0])].char in _EIGHTHS


def test_many_bars_per_column_keep_the_extremes_of_the_column() -> None:
    bars = _walk(400)
    bars[200] = Ohlc(bars[200].open, 500.0, bars[200].low, bars[200].close)
    frame = _render(_single_candle_pane(bars), 50, 14)
    box = _geometry(frame).panes[0]
    spike = _column_of(frame, float(_FIRST_DAY + 200))

    assert _gutter_label(frame, box.top) == "500"
    assert frame.rows[box.top][spike].char == _WICK


def test_a_column_opens_with_its_first_bar_and_closes_with_its_last() -> None:
    # Four bars share one column: the first opens at 100 and the last closes at 110, so
    # the merged candle rose although the bars in between fell.
    day = float(_FIRST_DAY)
    bars = [
        Ohlc(100.0, 112.0, 95.0, 96.0),
        Ohlc(96.0, 97.0, 90.0, 91.0),
        Ohlc(91.0, 93.0, 88.0, 89.0),
        Ohlc(89.0, 111.0, 88.0, 110.0),
    ]
    x = (day, day + 0.1, day + 0.2, day + 0.3)
    spec = ChartSpec(panes=(Pane(series=(_candles(bars, x=x),)),))

    frame = render(spec, Window(day, day + 100.0), 40, 10)

    assert _cells_with(frame, _UP_BODY)
    assert not _cells_with(frame, _DOWN_BODY)


def test_candles_and_a_line_share_one_pane_and_one_scale() -> None:
    average = Series(
        SeriesKind.LINE, "Average", "benchmark", x=_days(30), y=(60.0,) * 29 + (65.0,)
    )
    spec = ChartSpec(panes=(Pane(series=(_candles(_walk(30)), average)),))

    frame = _render(spec, 60, 14)
    box = _geometry(frame).panes[0]

    assert float(_gutter_label(frame, box.top + box.height - 1)) < 70
    assert _has_braille(frame)
    assert _cells_with(frame, _UP_BODY)


def test_unsorted_candle_positions_draw_like_sorted_ones() -> None:
    bars = _walk(20)
    x = _days(20)
    order = [3, 1, 0, 2, *range(4, 20)]
    shuffled_series = _candles([bars[i] for i in order], x=tuple(x[i] for i in order))
    shuffled = ChartSpec(panes=(Pane(series=(shuffled_series,)),))
    in_order = _single_candle_pane(bars)
    window = _window(in_order)

    assert (
        render(shuffled, window, 60, 12).rows == render(in_order, window, 60, 12).rows
    )


def test_a_repeated_candle_position_keeps_the_last_bar() -> None:
    bars = _walk(3)
    x = _days(3)
    repeated = ChartSpec(panes=(Pane(series=(_candles(bars, x=(x[0], x[1], x[1])),)),))
    kept = ChartSpec(
        panes=(Pane(series=(_candles([bars[0], bars[2]], x=(x[0], x[1])),)),)
    )
    window = Window(x[0], x[1])

    assert render(repeated, window, 60, 12).rows == render(kept, window, 60, 12).rows


def test_a_log_candle_pane_counts_a_non_positive_price_as_missing() -> None:
    bars = _walk(10)
    bars[4] = Ohlc(0.0, 5.0, -1.0, 4.0)

    frame = _render(_single_candle_pane(bars, scale=YScale.LOG), 60, 14)

    assert frame.notes == (_ONE_MISSING,)
    assert _cells_with(frame, _UP_BODY) or _cells_with(frame, _DOWN_BODY)


@pytest.mark.parametrize(
    "bar",
    [
        Ohlc(_NAN, _NAN, _NAN, _NAN),
        Ohlc(_INF, _INF, -_INF, _INF),
        Ohlc(100.0, 90.0, 110.0, 105.0),
        Ohlc(1e308, 1e308, -1e308, 1e308),
        Ohlc(105.0, 100.0, 100.0, 100.0),
        Ohlc(95.0, 100.0, 100.0, 120.0),
    ],
)
def test_hostile_bars_never_raise(bar: Ohlc) -> None:
    bars = [*_walk(5), bar, *_walk(5)]

    for scale in (YScale.LINEAR, YScale.LOG):
        frame = _render(_single_candle_pane(bars, scale=scale), 50, 12)
        assert len(frame.rows) >= 1


@pytest.mark.parametrize(
    "window", [Window(5.0, 5.0), Window(9.0, 1.0), Window(_NAN, 3.0)]
)
def test_candle_charts_with_an_unusable_window_give_the_summary(window: Window) -> None:
    frame = render(_single_candle_pane(_walk(5)), window, 50, 12)

    assert frame.geometry is None


@pytest.mark.parametrize(
    ("width", "height"), [(0, 0), (1, 1), (24, 6), (30, 8), (200, 3), (23, 40)]
)
def test_odd_sizes_never_raise_and_keep_the_size(width: int, height: int) -> None:
    frame = _render(_three_panes(), width, height)

    if width >= 24 and height >= 6:
        assert len(frame.rows) == height
        assert {len(row) for row in frame.rows} == {width}
    else:
        assert frame.geometry is None


def test_a_kind_without_a_builder_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    from fund.tui.charts.plan import BUILDERS

    monkeypatch.delitem(BUILDERS, SeriesKind.BAR)

    frame = _render(_price_over_volume(), 80, 20)

    assert "Volume: not enough data" in frame.notes
    assert not any(char in render_text(frame) for char in _EIGHTHS[:-1])


def test_a_candle_render_is_deterministic_and_leaves_the_spec_alone() -> None:
    spec = _price_over_volume()
    before = repr(spec)

    first = _render(spec, 80, 20)
    second = _render(spec, 80, 20)

    assert first == second
    assert repr(spec) == before


def test_hostile_text_in_a_pane_title_is_never_drawn_raw() -> None:
    hostile = "\x1b]0;owned\x07[red]bad[/]\nline"
    empty = Series(SeriesKind.BAR, hostile, "volume", x=_days(5), y=(0.0,) * 5)
    spec = ChartSpec(
        panes=(
            Pane(series=(_candles(_walk(5)),), weight=3),
            Pane(series=(empty,), title=hostile),
        ),
        notes=(hostile,),
    )

    frame = _render(spec, 60, 14)
    text = render_text(frame)

    assert "\x1b" not in text and "\x07" not in text
    assert all("\n" not in cell.char for row in frame.rows for cell in row)
    assert all("\x1b" not in note and "\n" not in note for note in frame.notes)


def test_1260_bars_at_188x48_renders_within_budget() -> None:
    spec = _price_over_volume(1260)
    window = _window(spec)

    started = time.perf_counter()
    frame = render(spec, window, 188, 48)
    elapsed = time.perf_counter() - started

    print(f"render of 1260 candles and volume at 188x48: {elapsed * 1000:.1f} ms")
    assert frame.geometry is not None and len(frame.rows) == 48
    assert elapsed < _BUDGET_SECONDS
