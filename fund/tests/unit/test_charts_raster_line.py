"""Rasterising line charts: braille canvas, axes, geometry and the text summary."""

from __future__ import annotations

import datetime as dt
import itertools
import math
import re

import pytest
from _charts_helpers import assert_golden

from fund.tui.charts.axes import (
    YAxis,
    build_y_axis,
    format_axis_value,
    gutter_width,
    x_axis_row,
)
from fund.tui.charts.model import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
    YScale,
)
from fund.tui.charts.raster import (
    Cell,
    Frame,
    Geometry,
    render,
    render_text,
    summary_line,
)
from fund.tui.charts.scales import LinearScale

_FIRST_DAY = dt.date(2025, 1, 1).toordinal()
_BRAILLE_FIRST = 0x2801
_BRAILLE_LAST = 0x28FF
_NAN = math.nan
_INF = math.inf
_NOT_ENOUGH = "not enough data"
_AROUND_FIRST_DAY = Window(_FIRST_DAY - 10.0, _FIRST_DAY + 10.0)


def _days(count: int) -> tuple[float, ...]:
    return tuple(float(_FIRST_DAY + index) for index in range(count))


def _spec(
    values: list[float | None] | tuple[float | None, ...],
    *,
    x: tuple[float, ...] | None = None,
    label: str = "Price",
    style: str = "price",
    scale: YScale = YScale.LINEAR,
    title: str = "",
    asof: dt.date | None = None,
    notes: tuple[str, ...] = (),
    x_axis: XAxis = XAxis.DATE,
) -> ChartSpec:
    series = Series(
        SeriesKind.LINE,
        label,
        style,
        x=_days(len(values)) if x is None else x,
        y=tuple(values),
    )
    return ChartSpec(
        panes=(Pane(series=(series,), scale=scale),),
        x_axis=x_axis,
        title=title,
        asof=asof,
        notes=notes,
    )


def _full_window(spec: ChartSpec) -> Window:
    positions = [
        value
        for pane in spec.panes
        for series in pane.series
        for value in series.x
        if math.isfinite(value)
    ]
    return Window(min(positions), max(positions))


def _wavy_values(count: int = 250) -> list[float | None]:
    # No sin(): its last digit can differ between math libraries, and a golden file
    # must be bit-identical on every platform.
    return [100.0 + 0.1 * i + abs((i % 50) - 25) * 0.4 for i in range(count)]


def _is_braille(char: str) -> bool:
    return _BRAILLE_FIRST <= ord(char) <= _BRAILLE_LAST


def _braille_cells(frame: Frame) -> list[tuple[int, int]]:
    return [
        (row_index, column_index)
        for row_index, row in enumerate(frame.rows)
        for column_index, cell in enumerate(row)
        if _is_braille(cell.char)
    ]


def _dot_count(frame: Frame) -> int:
    return sum(
        bin(ord(cell.char) - 0x2800).count("1")
        for row in frame.rows
        for cell in row
        if _is_braille(cell.char)
    )


def _render(spec: ChartSpec, width: int, height: int) -> Frame:
    return render(spec, _full_window(spec), width, height)


def _geometry(frame: Frame) -> Geometry:
    assert frame.geometry is not None
    return frame.geometry


def test_line_chart_golden_40x10() -> None:
    frame = _render(_spec(_wavy_values()), 40, 10)

    assert_golden("line_40x10", render_text(frame))


def test_line_chart_golden_80x20() -> None:
    frame = _render(_spec(_wavy_values()), 80, 20)

    assert_golden("line_80x20", render_text(frame))


def test_rising_line_ends_higher_than_it_starts() -> None:
    frame = _render(_spec([float(i) for i in range(30)]), 40, 10)
    geometry = _geometry(frame)
    cells = _braille_cells(frame)

    first_column = min(column for _, column in cells)
    last_column = max(column for _, column in cells)
    first_rows = [row for row, column in cells if column == first_column]
    last_rows = [row for row, column in cells if column == last_column]

    assert first_column == geometry.plot_left
    assert last_column == geometry.plot_left + geometry.plot_width - 1
    assert min(last_rows) < min(first_rows)
    assert max(first_rows) == geometry.panes[0].top + geometry.panes[0].height - 1
    assert min(last_rows) == geometry.panes[0].top


def test_geometry_maps_columns_to_x_and_back() -> None:
    spec = _spec(_wavy_values())
    window = _full_window(spec)
    geometry = _geometry(render(spec, window, 60, 12))
    first, last = geometry.plot_left, geometry.plot_left + geometry.plot_width - 1

    positions = []
    for column in range(first, last + 1):
        x = geometry.x_at(column)
        assert x is not None
        assert window.x0 <= x <= window.x1
        assert geometry.column_at(x) == column
        positions.append(x)

    assert positions == sorted(positions)
    assert geometry.x_at(first - 1) is None
    assert geometry.x_at(last + 1) is None
    assert geometry.column_at(window.x0 - 1) is None
    assert geometry.column_at(window.x1 + 1) is None
    assert geometry.column_at(_NAN) is None
    assert geometry.column_at(window.x0) == first
    assert geometry.column_at(window.x1) == last


def test_geometry_of_a_window_without_width_maps_to_the_first_column() -> None:
    geometry = Geometry(plot_left=5, plot_width=10, panes=(), window=Window(3.0, 3.0))

    assert geometry.x_at(7) == 3.0
    assert geometry.column_at(3.0) == 5
    assert geometry.column_at(4.0) is None


@pytest.mark.parametrize(("width", "height"), [(23, 10), (40, 5), (23, 5), (10, 3)])
def test_below_the_floor_returns_the_summary_line(width: int, height: int) -> None:
    spec = _spec([100.0, 105.0, 110.0], label="ABC", asof=dt.date(2026, 12, 5))
    window = _full_window(spec)

    frame = render(spec, window, width, height)

    assert frame.geometry is None
    assert len(frame.rows) == 1
    assert render_text(frame) == summary_line(spec, window)
    assert {cell.style for cell in frame.rows[0]} == {"label"}


def test_the_floor_itself_still_draws_a_chart() -> None:
    frame = _render(_spec([float(i) for i in range(30)]), 24, 6)

    assert frame.geometry is not None
    assert len(frame.rows) == 6
    assert all(len(row) == 24 for row in frame.rows)


def test_flat_series_says_not_enough_data() -> None:
    spec = _spec([5.0] * 30, label="Flat")

    frame = _render(spec, 40, 10)

    assert frame.geometry is None
    assert _NOT_ENOUGH in render_text(frame)
    assert "Flat" in render_text(frame)


@pytest.mark.parametrize(
    "spec",
    [
        ChartSpec(panes=(), title="Empty"),
        ChartSpec(panes=(Pane(series=()),), title="Empty"),
        _spec([], title="Empty"),
        _spec([None, None, None], title="Empty"),
        _spec([_NAN, _INF, -_INF], title="Empty"),
    ],
)
def test_empty_series_says_not_enough_data(spec: ChartSpec) -> None:
    frame = render(spec, Window(0.0, 10.0), 40, 10)

    assert frame.geometry is None
    assert render_text(frame) == f"Empty {_NOT_ENOUGH}"


def test_single_point_draws_one_dot_and_says_so() -> None:
    spec = _spec([42.0], label="One", asof=dt.date(2026, 12, 5))

    frame = render(spec, _AROUND_FIRST_DAY, 40, 10)

    assert frame.geometry is not None
    assert _dot_count(frame) == 1
    assert "1 point" in frame.notes
    assert "1 point" in summary_line(spec, _AROUND_FIRST_DAY)


def test_none_values_break_the_line() -> None:
    gap: list[float | None] = [float(i) for i in range(20)]
    for index in range(8, 12):
        gap[index] = None
    spec, joined = _spec(gap), _spec([float(i) for i in range(20)])
    window = _full_window(spec)

    broken = render(spec, window, 60, 10)
    unbroken = render(joined, window, 60, 10)
    geometry = _geometry(broken)
    before = geometry.column_at(spec.panes[0].series[0].x[7])
    after = geometry.column_at(spec.panes[0].series[0].x[12])
    assert before is not None and after is not None
    inside = range(before + 1, after)
    assert len(inside) > 3

    broken_columns = {column for _, column in _braille_cells(broken)}
    unbroken_columns = {column for _, column in _braille_cells(unbroken)}
    assert not broken_columns & set(inside)
    assert set(inside) <= unbroken_columns


@pytest.mark.parametrize("bad", [_NAN, _INF, -_INF])
def test_a_non_finite_value_breaks_the_line_like_none(bad: float) -> None:
    values: list[float | None] = [float(i) for i in range(20)]
    values[10] = bad
    spec = _spec(values)

    frame = _render(spec, 60, 10)
    geometry = _geometry(frame)
    middle = geometry.column_at(spec.panes[0].series[0].x[10])
    assert middle is not None

    assert middle not in {column for _, column in _braille_cells(frame)}


@pytest.mark.parametrize(
    ("width", "height"),
    [(0, 0), (1, 1), (0, 10), (10, 0), (-3, -3), (24, 6), (300, 90)],
)
def test_zero_and_one_by_one_sizes_do_not_raise(width: int, height: int) -> None:
    spec = _spec(_wavy_values(40), notes=("a note",))

    frame = _render(spec, width, height)

    assert isinstance(frame, Frame)
    assert isinstance(render_text(frame), str)


def test_render_is_deterministic() -> None:
    spec = _spec(_wavy_values())
    window = _full_window(spec)

    first = render(spec, window, 80, 20)
    second = render(spec, window, 80, 20)

    assert first == second
    assert render_text(first) == render_text(second)


def test_render_does_not_change_its_input() -> None:
    spec = _spec(list(reversed(_wavy_values(60))))
    snapshot = repr(spec)

    _render(spec, 50, 12)

    assert repr(spec) == snapshot


def test_unsorted_and_duplicate_x_draw_like_sorted_unique_x() -> None:
    messy = _spec(
        [30.0, 10.0, 20.0, 25.0, 40.0, 5.0],
        x=tuple(_FIRST_DAY + float(offset) for offset in (3, 1, 2, 2, 4, 0)),
    )
    clean = _spec(
        [5.0, 10.0, 25.0, 30.0, 40.0],
        x=tuple(_FIRST_DAY + float(i) for i in range(5)),
    )
    window = Window(_FIRST_DAY + 0.0, _FIRST_DAY + 4.0)

    from_messy = render(messy, window, 40, 10)
    from_clean = render(clean, window, 40, 10)

    assert from_messy.rows == from_clean.rows
    assert from_messy.notes == from_clean.notes


@pytest.mark.parametrize(
    "x",
    [
        (_NAN, 1.0, 2.0, 3.0),
        (0.0, _INF, 2.0, 3.0),
        (0.0, 1.0, 2.0, -_INF),
        (5.0, 5.0, 5.0, 5.0),
        (3.0, 2.0, 1.0, 0.0),
    ],
)
def test_hostile_x_positions_never_raise(x: tuple[float, ...]) -> None:
    spec = _spec([1.0, 2.0, 3.0, 4.0], x=x)

    for window in (Window(0.0, 3.0), Window(-_INF, _INF), Window(_NAN, 1.0)):
        assert isinstance(render(spec, window, 40, 10), Frame)


@pytest.mark.parametrize(
    "window",
    [
        Window(5.0, 1.0),
        Window(3.0, 3.0),
        Window(_NAN, _NAN),
        Window(-_INF, _INF),
        Window(0.0, _INF),
        Window(-1.7e308, 1.7e308),
    ],
)
def test_an_unusable_window_gives_the_summary_text(window: Window) -> None:
    spec = _spec([1.0, 2.0, 3.0])

    frame = render(spec, window, 40, 10)

    assert frame.geometry is None
    assert render_text(frame)


def test_huge_values_never_raise() -> None:
    spec = _spec([-1.7e308, 1.7e308, 0.0, 1e-320])

    frame = _render(spec, 40, 10)

    assert isinstance(frame, Frame)


def test_log_pane_filters_non_positive_values_and_draws_the_rest() -> None:
    values: list[float | None] = [1.0, 10.0, 0.0, -5.0, 100.0, 1000.0]
    spec = _spec(values, scale=YScale.LOG)

    frame = _render(spec, 40, 10)

    assert frame.geometry is not None
    assert _dot_count(frame) > 0


def test_log_pane_of_almost_equal_values_does_not_raise() -> None:
    spec = _spec([1e300, 1e300 * (1 + 2e-16), 1e300], scale=YScale.LOG)

    assert isinstance(_render(spec, 40, 10), Frame)


def test_a_dense_series_draws_a_line_without_holes() -> None:
    frame = _render(_spec([float(i * i) for i in range(30)]), 80, 12)

    columns = sorted({column for _, column in _braille_cells(frame)})

    assert columns == list(range(columns[0], columns[-1] + 1))
    assert columns[0] == _geometry(frame).plot_left


def test_a_series_denser_than_the_plot_draws_a_line_without_holes() -> None:
    values = [float(i % 97) + 0.01 * i for i in range(1500)]

    frame = _render(_spec(values), 50, 12)
    geometry = _geometry(frame)
    columns = {column for _, column in _braille_cells(frame)}

    assert columns == set(
        range(geometry.plot_left, geometry.plot_left + geometry.plot_width)
    )


def test_points_far_apart_are_still_joined_by_a_line() -> None:
    xs = tuple(float(v) for v in (0, 1, 2, 3, 50, 51, 52, 53))
    spec = _spec([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], x=xs)

    frame = _render(spec, 60, 10)
    geometry = _geometry(frame)
    columns = {column for _, column in _braille_cells(frame)}

    assert columns == set(
        range(geometry.plot_left, geometry.plot_left + geometry.plot_width)
    )


def test_empty_columns_do_not_break_a_downsampled_line() -> None:
    xs = tuple(float(v) for v in [*range(750), *range(5000, 5750)])
    spec = _spec([float(i % 50) for i in range(1500)], x=xs)

    frame = _render(spec, 50, 12)
    geometry = _geometry(frame)
    columns = {column for _, column in _braille_cells(frame)}

    assert columns == set(
        range(geometry.plot_left, geometry.plot_left + geometry.plot_width)
    )


def test_series_style_picks_the_cell_style() -> None:
    price = Series(SeriesKind.LINE, "P", "price", x=_days(30), y=tuple(range(30)))
    other = Series(
        SeriesKind.LINE, "B", "benchmark", x=_days(30), y=tuple(range(30, 0, -1))
    )
    spec = ChartSpec(panes=(Pane(series=(price, other)),))

    frame = _render(spec, 40, 10)

    drawn = {cell.style for row in frame.rows for cell in row if _is_braille(cell.char)}
    assert drawn == {"price", "benchmark"}
    assert all(isinstance(cell, Cell) for row in frame.rows for cell in row)
    assert all(isinstance(cell.style, str) for row in frame.rows for cell in row)


def test_a_zoomed_window_stretches_the_visible_slice_over_the_plot() -> None:
    spec = _spec([float(i) for i in range(200)])
    window = Window(_FIRST_DAY + 100.0, _FIRST_DAY + 150.0)

    frame = render(spec, window, 60, 10)
    geometry = _geometry(frame)
    columns = {column for _, column in _braille_cells(frame)}

    assert geometry.window == window
    assert min(columns) == geometry.plot_left
    assert max(columns) == geometry.plot_left + geometry.plot_width - 1


def _gutter_labels(frame: Frame, plot_left: int) -> list[str]:
    return [
        "".join(cell.char for cell in row[:plot_left]).strip() for row in frame.rows
    ]


def test_min_and_max_labels_show_even_when_the_pane_is_short() -> None:
    frame = _render(_spec([100.0 + i for i in range(30)]), 30, 6)
    geometry = _geometry(frame)

    labels = _gutter_labels(frame, geometry.plot_left)
    pane = geometry.panes[0]
    shown = [label for label in labels[: pane.height] if label]

    assert pane.height < 6
    assert len(shown) == 2
    assert float(shown[0]) > float(shown[1])
    assert labels[0] == shown[0]
    assert labels[pane.height - 1] == shown[1]
    assert "·" not in render_text(frame)


def test_tall_panes_get_nice_ticks_and_gridlines() -> None:
    frame = _render(_spec([100.0 + i for i in range(30)]), 50, 20)
    geometry = _geometry(frame)
    pane = geometry.panes[0]

    shown = [
        float(label)
        for label in _gutter_labels(frame, geometry.plot_left)[: pane.height]
        if label
    ]

    assert pane.height >= 6
    assert len(shown) > 2
    assert shown == sorted(shown, reverse=True)
    assert "·" in render_text(frame)
    grid_cells = [cell for row in frame.rows for cell in row if cell.char == "·"]
    assert {cell.style for cell in grid_cells} == {"grid"}


def test_gutter_is_one_space_wider_than_the_widest_label() -> None:
    wide = _geometry(_render(_spec([123456.0 + i for i in range(30)]), 60, 12))
    narrow = _geometry(_render(_spec([1.0 + i for i in range(30)]), 60, 12))

    assert wide.plot_left >= 7
    assert narrow.plot_left == 5


@pytest.mark.parametrize(
    ("value", "step", "expected"),
    [
        (9_999.0, 1_000.0, "9999"),
        (10_000.0, 1_000.0, "10K"),
        (-9_999.0, 1_000.0, "-9999"),
        (-10_000.0, 1_000.0, "-10K"),
        (150_000.0, 50_000.0, "150K"),
        (-150_000.0, 50_000.0, "-150K"),
        (2_800_000.0, 500_000.0, "2.8M"),
        (2_800_000.0, 2_000_000.0, "2.8M"),
        (2_000_000.0, 1_000_000.0, "2M"),
        (1_200_000_000.0, 100_000_000.0, "1.2B"),
        (999_999.0, 1_000.0, "999999"),
        (123_456.0, 5.0, "123456"),
        (12_345.5, 0.5, "12345.5"),
        (0.0, 1_000.0, "0"),
        (1e15, 1e14, "1e+15"),
        (_NAN, 1.0, ""),
    ],
)
def test_large_axis_values_are_compact_only_when_that_is_shorter(
    value: float, step: float, expected: str
) -> None:
    assert format_axis_value(value, step) == expected


def test_a_volume_pane_labels_stay_narrow_with_a_suffix() -> None:
    axis = build_y_axis(LinearScale(0.0, 2.9e6), (0.0, 2.8e6), 5, "")

    assert axis.labels == ((0, "2.8M"), (4, "0"))
    assert gutter_width([axis]) == 5


def test_compact_labels_keep_the_unit_after_the_suffix() -> None:
    axis = build_y_axis(LinearScale(0.0, 160_000.0), (0.0, 150_000.0), 5, "$")

    assert axis.labels == ((0, "150K$"), (4, "0$"))


def test_a_negative_pane_is_compact_on_both_ends() -> None:
    axis = build_y_axis(LinearScale(-3e6, 1e6), (-2.5e6, 0.0), 5, "")

    assert axis.labels[-1][1] == "-2.5M"


def test_a_volume_pane_next_to_prices_keeps_a_narrow_gutter() -> None:
    price = _spec([100.0 + i for i in range(30)]).panes[0].series[0]
    volume = Series(
        SeriesKind.BAR,
        "Volume",
        "volume",
        x=price.x,
        y=tuple(1_000_000.0 + (i % 5) * 400_000.0 for i in range(30)),
    )
    spec = ChartSpec(panes=(Pane(series=(price,), weight=3), Pane(series=(volume,))))

    frame = _render(spec, 60, 20)

    assert _geometry(frame).plot_left <= 6


def test_absurdly_wide_labels_fall_back_to_short_numbers() -> None:
    frame = _render(_spec([1.0e15, 2.0e15, 3.0e15]), 24, 8)
    geometry = _geometry(frame)

    assert geometry.plot_left <= 12
    assert geometry.plot_width >= 12


def test_date_axis_labels_are_calendar_labels_that_never_overlap() -> None:
    label = r"[A-Z][a-z]{2}(?: \d{4})?"
    pattern = re.compile(rf"^{label}(?:\s+{label})*$")

    for width in (24, 40, 80, 160):
        frame = _render(_spec(_wavy_values()), width, 10)
        axis_text = render_text(frame).splitlines()[-1]

        assert pattern.match(axis_text.strip()), axis_text
        assert axis_text.strip().startswith("Jan 2025")


def test_date_axis_label_sits_under_its_column() -> None:
    spec = _spec(_wavy_values())
    frame = _render(spec, 80, 10)
    geometry = _geometry(frame)
    axis_text = render_text(frame).splitlines()[-1]
    first_of_may = float(dt.date(2025, 5, 1).toordinal())
    column = geometry.column_at(first_of_may)
    assert column is not None

    start = axis_text.index("May")

    assert abs((start + 1) - column) <= 1


def test_a_number_axis_gets_nice_numeric_labels() -> None:
    spec = _spec(
        [float(i) for i in range(101)],
        x=tuple(float(i) for i in range(101)),
        x_axis=XAxis.NUMBER,
    )

    frame = _render(spec, 60, 10)
    labels = [float(token) for token in render_text(frame).splitlines()[-1].split()]

    assert len(labels) >= 3
    assert labels == sorted(labels)
    assert labels[0] >= 0.0
    assert labels[-1] <= 100.0


def test_notes_get_a_row_only_when_there_are_notes() -> None:
    plain = _render(_spec(_wavy_values(40)), 60, 10)
    noted = _render(_spec(_wavy_values(40), notes=("3 bars not drawn",)), 60, 10)

    assert plain.notes == ()
    assert noted.notes == ("3 bars not drawn",)
    assert len(plain.rows) == len(noted.rows) == 10
    assert render_text(noted).splitlines()[-1] == "3 bars not drawn"
    assert _geometry(noted).panes[0].height == _geometry(plain).panes[0].height - 1
    assert render_text(plain).splitlines()[-1] != "3 bars not drawn"


def test_renderer_notes_come_after_the_spec_notes() -> None:
    spec = _spec([42.0], notes=("from the spec",))

    frame = render(spec, _AROUND_FIRST_DAY, 60, 10)

    assert frame.notes == ("from the spec", "1 point")
    assert render_text(frame).splitlines()[-1] == "from the spec; 1 point"


def test_hostile_text_is_cleaned_before_it_is_drawn() -> None:
    hostile = "\x1b]0;owned\x07[red]bad[/]\nline\two\x9b"
    values: list[float | None] = [float(i) for i in range(30)]
    spec = _spec(
        values,
        label=hostile,
        title=hostile,
        notes=(hostile,),
        asof=dt.date(2026, 12, 5),
    )
    window = _full_window(spec)

    for frame in (render(spec, window, 60, 10), render(spec, window, 10, 3)):
        text = render_text(frame)
        assert "\x1b" not in text and "\x07" not in text and "\x9b" not in text
        assert all("\n" not in cell.char for row in frame.rows for cell in row)
        assert all("\x1b" not in note for note in frame.notes)
    assert "\x1b" not in summary_line(spec, window)
    assert "\n" not in summary_line(spec, window)


def test_an_overlong_title_is_cut() -> None:
    spec = _spec([1.0, 2.0, 3.0], title="x" * 5000)

    assert len(summary_line(spec, _full_window(spec))) < 400


def test_pane_heights_follow_the_weights() -> None:
    top = Series(SeriesKind.LINE, "A", "price", x=_days(30), y=tuple(range(30)))
    falling = tuple(range(30, 0, -1))
    bottom = Series(SeriesKind.LINE, "B", "price", x=_days(30), y=falling)
    spec = ChartSpec(
        panes=(Pane(series=(top,), weight=3), Pane(series=(bottom,), weight=1))
    )

    geometry = _geometry(_render(spec, 60, 20))
    first, second = geometry.panes

    assert (first.height, second.height) == (14, 5)
    assert first.top == 0
    assert second.top == first.height


def test_more_panes_than_rows_keeps_the_first_one_without_a_note() -> None:
    series = Series(SeriesKind.LINE, "A", "price", x=_days(30), y=tuple(range(30)))
    panes = tuple(Pane(series=(series,), title=f"Pane {i}") for i in range(9))

    frame = _render(ChartSpec(panes=panes), 40, 6)

    assert [box.pane.title for box in _geometry(frame).panes] == ["Pane 0"]
    assert frame.notes == ()


def test_a_pane_without_data_is_blank_and_noted_when_another_pane_has_data() -> None:
    data = Series(SeriesKind.LINE, "A", "price", x=_days(30), y=tuple(range(30)))
    empty = Series(SeriesKind.LINE, "B", "price", x=_days(30), y=(None,) * 30)
    spec = ChartSpec(
        panes=(Pane(series=(data,)), Pane(series=(empty,), title="Volume"))
    )

    frame = _render(spec, 60, 20)
    geometry = _geometry(frame)
    second = geometry.panes[1]
    rows_of_second = range(second.top, second.top + second.height)

    assert not [r for r, _ in _braille_cells(frame) if r in rows_of_second]
    assert any(_NOT_ENOUGH in note and "Volume" in note for note in frame.notes)


def test_a_pane_mixing_kinds_still_renders_its_lines() -> None:
    line = Series(SeriesKind.LINE, "A", "price", x=_days(30), y=tuple(range(30)))
    bars = Series(SeriesKind.BAR, "V", "volume", x=_days(30), y=(1.0,) * 30)
    spec = ChartSpec(panes=(Pane(series=(bars, line)),))

    frame = _render(spec, 40, 10)

    assert frame.geometry is not None
    assert _dot_count(frame) > 0


def test_summary_line_gives_last_value_change_and_date() -> None:
    spec = _spec([100.0, 105.0, 110.0], label="ABC", asof=dt.date(2026, 12, 5))

    line = summary_line(spec, _full_window(spec))

    assert line == "ABC 110.00 (+10.0%) as of 2026-12-05"


def test_summary_line_prefers_the_title_and_falls_back_to_the_last_date() -> None:
    spec = _spec([200.0, 150.0], label="ABC", title="Apple")

    line = summary_line(spec, _full_window(spec))

    assert line == "Apple 150.00 (-25.0%) as of 2025-01-02"


def test_summary_line_measures_the_change_over_the_window_only() -> None:
    spec = _spec([1.0, 100.0, 110.0, 120.0], label="ABC")
    window = Window(_FIRST_DAY + 1.0, _FIRST_DAY + 3.0)

    assert summary_line(spec, window) == "ABC 120.00 (+20.0%) as of 2025-01-04"


def test_summary_line_omits_the_change_when_it_starts_from_zero() -> None:
    spec = _spec([0.0, 5.0], label="ABC")

    assert summary_line(spec, _full_window(spec)) == "ABC 5.00 as of 2025-01-02"


def test_summary_line_on_a_number_axis_has_no_date() -> None:
    spec = _spec([1.0, 2.0], x=(0.0, 1.0), label="ABC", x_axis=XAxis.NUMBER)

    assert summary_line(spec, Window(0.0, 1.0)) == "ABC 2.00 (+100.0%)"


def test_summary_line_adds_the_pane_unit_to_the_value() -> None:
    series = Series(SeriesKind.LINE, "Fee", "price", x=_days(2), y=(1.5, 2.25))
    spec = ChartSpec(panes=(Pane(series=(series,), unit="%"),))

    assert summary_line(spec, _full_window(spec)).startswith("Fee 2.25% (")


def test_summary_line_formats_small_values_with_significant_digits() -> None:
    spec = _spec([0.00012, 0.00015], label="Tiny")

    assert summary_line(spec, _full_window(spec)).startswith("Tiny 0.00015 (+25.0%)")


def test_summary_line_skips_a_flat_first_series_for_one_with_data() -> None:
    flat = Series(SeriesKind.LINE, "Flat", "price", x=_days(3), y=(1.0, 1.0, 1.0))
    moving = Series(SeriesKind.LINE, "Move", "benchmark", x=_days(3), y=(1.0, 2.0, 3.0))
    spec = ChartSpec(panes=(Pane(series=(flat, moving)),))

    assert summary_line(spec, _full_window(spec)).startswith("Move 3.00 (+200.0%)")


def test_summary_line_names_the_first_series_when_nothing_is_usable() -> None:
    spec = _spec([None, None], label="Gone")

    assert summary_line(spec, Window(0.0, 1.0)) == f"Gone {_NOT_ENOUGH}"
    assert summary_line(ChartSpec(panes=()), Window(0.0, 1.0)) == (
        f"chart {_NOT_ENOUGH}"
    )


def test_summary_line_uses_the_closes_of_a_candle_series() -> None:
    bars = Series(
        SeriesKind.CANDLE,
        "OHLC",
        "price",
        x=_days(2),
        ohlc=(Ohlc(10, 12, 9, 11), Ohlc(11, 14, 10, 13.2)),
    )
    spec = ChartSpec(panes=(Pane(series=(bars,)),), title="Candles")

    assert summary_line(spec, _full_window(spec)).startswith("Candles 13.20 (+20.0%)")


def test_summary_line_never_raises_on_hostile_data() -> None:
    spec = _spec([_NAN, _INF, 1.0, -_INF, 2.0], x=(0.0, 1.0, _NAN, 3.0, 4.0))

    assert isinstance(summary_line(spec, Window(0.0, 4.0)), str)
    assert isinstance(summary_line(spec, Window(_NAN, _INF)), str)


def test_render_text_has_characters_only_and_no_trailing_spaces() -> None:
    frame = _render(_spec(_wavy_values(60)), 50, 10)

    lines = render_text(frame).split("\n")

    assert len(lines) == 10
    assert all(line == line.rstrip(" ") for line in lines)
    assert all(len(line) <= 50 for line in lines)


def test_a_long_notes_row_is_cut_with_an_ellipsis() -> None:
    spec = _spec(_wavy_values(40), notes=("a" * 30, "b" * 30))

    frame = _render(spec, 40, 10)
    last_row = render_text(frame).splitlines()[-1]

    assert len(last_row) == 40
    assert last_row.endswith("…")
    assert frame.notes == ("a" * 30, "b" * 30)


def test_a_change_too_large_to_compute_is_left_out_of_the_summary() -> None:
    spec = _spec([-1.7e308, 1.7e308], label="Huge")

    assert summary_line(spec, _full_window(spec)) == "Huge 1.7e+308 as of 2025-01-02"


def test_a_number_axis_of_giant_values_never_raises() -> None:
    spec = _spec(
        [1.0, 2.0, 3.0], x=(0.0, 5e29, 1e30), x_axis=XAxis.NUMBER, title="Giant"
    )

    frame = _render(spec, 24, 6)

    assert frame.geometry is not None


def test_x_labels_that_would_touch_are_skipped() -> None:
    geometry = Geometry(5, 22, (), Window(0.0, 1e9))

    row = x_axis_row(XAxis.NUMBER, geometry, 27)

    assert re.fullmatch(r"\s+0\s+500000000", "".join(c.char for c in row).rstrip())


def test_a_date_tick_left_of_a_fractional_window_is_skipped() -> None:
    spec = _spec([float(i) for i in range(40)])
    window = Window(_FIRST_DAY + 0.5, _FIRST_DAY + 30.5)

    axis_text = render_text(render(spec, window, 60, 10)).splitlines()[-1]

    assert axis_text.strip()
    assert "01 Jan" not in axis_text


def test_y_labels_carry_the_pane_unit() -> None:
    series = Series(SeriesKind.LINE, "Fee", "price", x=_days(30), y=tuple(range(30)))
    spec = ChartSpec(panes=(Pane(series=(series,), unit="%"),))

    frame = _render(spec, 40, 12)
    labels = _gutter_labels(frame, _geometry(frame).plot_left)

    assert all(label.endswith("%") for label in labels[:11] if label)
    assert len([label for label in labels[:11] if label]) >= 2


def test_log_pane_labels_sit_on_decades_between_the_data_extremes() -> None:
    values: list[float | None] = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    frame = _render(_spec(values, scale=YScale.LOG), 40, 12)
    pane = _geometry(frame).panes[0]
    labels = _gutter_labels(frame, _geometry(frame).plot_left)[: pane.height]

    assert labels[0] == "10000"
    assert labels[-1] == "1"
    assert "100" in labels


def test_y_labels_show_the_lowest_and_highest_value_drawn() -> None:
    frame = _render(_spec([101.25, 110.0, 130.5]), 40, 8)
    labels = _gutter_labels(frame, _geometry(frame).plot_left)

    assert float(labels[0]) == pytest.approx(130.5, abs=0.5)
    assert float(labels[6]) == pytest.approx(101.25, abs=0.5)


def test_tick_labels_never_sit_on_neighbouring_rows() -> None:
    frame = _render(_spec([float(i) for i in range(60)]), 40, 24)
    pane = _geometry(frame).panes[0]
    labelled = [
        row
        for row, label in enumerate(_gutter_labels(frame, _geometry(frame).plot_left))
        if label and row < pane.height
    ]

    assert all(later - earlier >= 2 for earlier, later in itertools.pairwise(labelled))


def test_the_y_axis_of_a_tiny_range_and_of_no_rows_does_not_raise() -> None:
    assert build_y_axis(LinearScale(0.0, 1.0), (0.2, 0.8), 0, "") == YAxis((), ())

    tiny = build_y_axis(LinearScale(1e-320, 2e-320), (1e-320, 2e-320), 8, "")

    assert len(tiny.labels) >= 2
    assert gutter_width([tiny]) >= 5
    assert gutter_width([]) == 5
