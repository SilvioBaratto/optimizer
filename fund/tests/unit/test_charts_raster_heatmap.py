"""Rasterising heatmaps: the bounded diverging palette, labels and resampling."""

from __future__ import annotations

import datetime as dt
import math
import time
from collections.abc import Iterator, Sequence

import pytest
from _charts_helpers import assert_golden

from fund.tui.charts.axes import label_row
from fund.tui.charts.frame import Cell
from fund.tui.charts.heatmap import axis_spans
from fund.tui.charts.model import (
    ChartSpec,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
)
from fund.tui.charts.plan import plan_pane
from fund.tui.charts.raster import Frame, Geometry, render, render_text

_FIRST_DAY = dt.date(2025, 1, 2).toordinal()
_BLOCK = "█"
_HEAT_KEYS = {f"heat:{bucket}" for bucket in range(-4, 5)}
_WINDOW = Window(0.0, 1.0)
_LABELS = ("A", "B", "C", "D", "E")
_LEGEND = "-1.0 .. 0 .. +1.0"
_NOT_ENOUGH = "not enough data"
_BUDGET_SECONDS = 0.150
_LCG_MODULUS = 2**31
_ODD_VALUES = (None, math.nan, math.inf, -math.inf, 0.0, 1e308, -1e308, 5e-324, 1e-300)
_FUZZ_SIZES = [(0, 0), (1, 1), (23, 5), (24, 6), (24, 8), (60, 20), (120, 40)]
_FUZZ_SHAPES = [
    (0, 0),
    (1, 1),
    (1, 7),
    (7, 1),
    (5, 5),
    (40, 12),
    (150, 200),
    (300, 300),
]

_Matrix = Sequence[Sequence[float | None]]

# Symmetric, with the pair C-E unknown, as for an asset that has too little history.
_CORRELATION: _Matrix = (
    (1.0, 0.8, 0.3, -0.2, -1.0),
    (0.8, 1.0, 0.0, -0.5, -0.4),
    (0.3, 0.0, 1.0, 0.6, None),
    (-0.2, -0.5, 0.6, 1.0, 0.45),
    (-1.0, -0.4, None, 0.45, 1.0),
)


def _heatmap(
    matrix: _Matrix,
    *,
    row_labels: tuple[str, ...] = (),
    col_labels: tuple[str, ...] = (),
) -> Series:
    return Series(
        SeriesKind.HEATMAP,
        "Correlation",
        "heat:0",
        matrix=tuple(tuple(row) for row in matrix),
        row_labels=row_labels,
        col_labels=col_labels,
    )


def _spec(
    matrix: _Matrix,
    *,
    row_labels: tuple[str, ...] = (),
    col_labels: tuple[str, ...] = (),
    x_axis: XAxis = XAxis.NUMBER,
) -> ChartSpec:
    series = _heatmap(matrix, row_labels=row_labels, col_labels=col_labels)
    return ChartSpec(panes=(Pane(series=(series,)),), x_axis=x_axis)


def _correlation_spec() -> ChartSpec:
    return _spec(_CORRELATION, row_labels=_LABELS, col_labels=_LABELS)


def _render(spec: ChartSpec, width: int, height: int) -> Frame:
    return render(spec, _WINDOW, width, height)


def _geometry(frame: Frame) -> Geometry:
    assert frame.geometry is not None
    return frame.geometry


def _origin(count: int, room: int) -> tuple[int, int]:
    """Return the cells one entry covers and the blank cells before the first entry."""
    block = room // count
    return block, (room - block * count) // 2


def _block_of(
    frame: Frame, shape: tuple[int, int], row: int, column: int
) -> list[Cell]:
    geometry = _geometry(frame)
    box = geometry.panes[0]
    block_high, lead_high = _origin(shape[0], box.height)
    block_wide, lead_wide = _origin(shape[1], geometry.plot_width)
    top = box.top + lead_high + row * block_high
    left = geometry.plot_left + lead_wide + column * block_wide
    return [
        frame.rows[top + down][left + across]
        for down in range(block_high)
        for across in range(block_wide)
    ]


def _cell_of(frame: Frame, shape: tuple[int, int], row: int, column: int) -> Cell:
    return _block_of(frame, shape, row, column)[0]


def _plot_row(frame: Frame, plot_row: int) -> list[Cell]:
    geometry = _geometry(frame)
    top = geometry.panes[0].top
    return list(frame.rows[top + plot_row][geometry.plot_left :])


def _styles_of(cells: list[Cell]) -> list[str]:
    return [cell.style for cell in cells]


def _gutter(frame: Frame, row: int) -> str:
    left = _geometry(frame).plot_left
    return "".join(cell.char for cell in frame.rows[row][:left])


def _bucket(cell: Cell) -> int:
    assert cell.style in _HEAT_KEYS, cell
    return int(cell.style.removeprefix("heat:"))


def _lcg(seed: int) -> Iterator[float]:
    state = seed
    while True:
        state = (state * 1103515245 + 12345) % _LCG_MODULUS
        yield state / _LCG_MODULUS


def _random_matrix(draw: Iterator[float], shape: tuple[int, int]) -> _Matrix:
    def entry() -> float | None:
        if next(draw) < 0.25:
            return _ODD_VALUES[int(next(draw) * len(_ODD_VALUES))]
        return next(draw) * 2.0 - 1.0

    return tuple(tuple(entry() for _ in range(shape[1])) for _ in range(shape[0]))


def _waves(rows: int, columns: int) -> _Matrix:
    # Integer arithmetic only, so every platform draws the same matrix.
    return [
        [((i * 7 + j * 13) % 41 - 20) / 20.0 for j in range(columns)]
        for i in range(rows)
    ]


def _labels_for(count: int, prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}{index}" + "x" * (index % 17) for index in range(count))


def test_heatmap_golden_24x8() -> None:
    frame = _render(_correlation_spec(), 24, 8)

    assert_golden("heatmap_24x8", render_text(frame))


def test_heatmap_diagonal_is_the_hottest_bucket_and_zero_is_neutral() -> None:
    frame = _render(_correlation_spec(), 24, 8)
    shape = (5, 5)

    assert [_cell_of(frame, shape, i, i).style for i in range(5)] == ["heat:4"] * 5
    assert _cell_of(frame, shape, 1, 2).style == "heat:0"
    assert _cell_of(frame, shape, 0, 4).style == "heat:-4"
    assert _cell_of(frame, shape, 4, 0).style == "heat:-4"
    assert _cell_of(frame, shape, 0, 1).style == "heat:3"
    assert _cell_of(frame, shape, 3, 1).style == "heat:-2"


def test_every_filled_cell_is_a_full_block_whatever_its_bucket() -> None:
    frame = _render(_correlation_spec(), 24, 8)

    drawn = {
        cell.char
        for row in range(6)
        for cell in _plot_row(frame, row)
        if cell.style in _HEAT_KEYS
    }
    assert drawn == {_BLOCK}


def test_heatmap_buckets_are_symmetric_around_zero() -> None:
    values = [-1.0, -0.7, -0.4, -0.1, 0.0, 0.1, 0.4, 0.7, 1.0]
    frame = _render(_spec([values]), 40, 8)

    buckets = [_bucket(_cell_of(frame, (1, 9), 0, column)) for column in range(9)]

    assert buckets == [-4, -3, -2, 0, 0, 0, 2, 3, 4]
    assert buckets == [-bucket for bucket in reversed(buckets)]


def test_the_largest_absolute_value_sets_the_bucket_edges() -> None:
    frame = _render(_spec([[-2.0, 1.0, 0.5]]), 40, 8)

    buckets = [_bucket(_cell_of(frame, (1, 3), 0, column)) for column in range(3)]

    assert buckets == [-4, 2, 1]


def test_heatmap_uses_at_most_nine_distinct_styles() -> None:
    frame = _render(_spec(_waves(24, 24)), 60, 30)

    styles = {cell.style for row in frame.rows for cell in row if cell.char == _BLOCK}

    assert styles <= _HEAT_KEYS
    assert 5 <= len(styles) <= 9
    heat_styles = {cell.style for row in frame.rows for cell in row} & _HEAT_KEYS
    assert heat_styles == styles


def test_heatmap_none_cells_are_blank() -> None:
    matrix = [[1.0, 0.5, -0.5], [0.2, None, 0.1], [-1.0, 0.3, 0.9]]
    frame = _render(_spec(matrix), 30, 12)

    hole = _block_of(frame, (3, 3), 1, 1)
    assert hole
    assert all(cell.char == " " and cell.style == "" for cell in hole)
    assert all(cell.char == _BLOCK for cell in _block_of(frame, (3, 3), 0, 0))


def test_nan_and_infinite_entries_are_missing_cells() -> None:
    matrix = [[1.0, math.nan], [math.inf, -1.0], [-math.inf, 0.0]]
    frame = _render(_spec(matrix), 30, 12)
    shape = (3, 2)

    assert _cell_of(frame, shape, 0, 1).char == " "
    assert _cell_of(frame, shape, 1, 0).char == " "
    assert _cell_of(frame, shape, 2, 0).char == " "
    assert _cell_of(frame, shape, 0, 0).style == "heat:4"
    assert _cell_of(frame, shape, 1, 1).style == "heat:-4"
    assert _cell_of(frame, shape, 2, 1).style == "heat:0"


def test_heatmap_legend_names_the_extremes() -> None:
    frame = _render(_correlation_spec(), 24, 8)

    assert _LEGEND in frame.notes
    assert render_text(frame).splitlines()[-1] == _LEGEND


def test_the_legend_follows_the_largest_absolute_value() -> None:
    scaled = [
        [value * 0.5 if value is not None else None for value in row]
        for row in _CORRELATION
    ]

    frame = _render(_spec(scaled), 40, 10)

    assert "-0.50 .. 0 .. +0.50" in frame.notes


def test_heatmap_larger_than_the_plot_is_resampled_without_raising() -> None:
    frame = _render(_spec(_waves(200, 150)), 40, 12)

    geometry = _geometry(frame)
    assert (len(frame.rows), {len(row) for row in frame.rows}) == (12, {40})
    for row in range(geometry.panes[0].height):
        cells = _plot_row(frame, row)
        assert len(cells) == geometry.plot_width
        assert all(cell.char == _BLOCK and cell.style in _HEAT_KEYS for cell in cells)


def test_resampling_averages_the_columns_that_fall_in_a_cell() -> None:
    values = [1.0] * 10 + [1.0, -1.0] * 5 + [-1.0] * 18
    frame = _render(_spec([values]), 24, 8)

    styles = _styles_of(_plot_row(frame, 0))

    assert styles == ["heat:4"] * 5 + ["heat:0"] * 5 + ["heat:-4"] * 9


def test_resampling_averages_the_rows_that_fall_in_a_cell() -> None:
    column = [[1.0]] * 15 + [[-1.0]] * 15
    frame = _render(_spec(column), 24, 8)

    styles = [_plot_row(frame, row)[0].style for row in range(6)]

    assert styles == ["heat:4"] * 3 + ["heat:-4"] * 3


def test_averaging_skips_the_missing_entries_of_a_cell() -> None:
    values: list[float | None] = [None, 1.0] * 19
    frame = _render(_spec([values]), 24, 8)

    assert set(_styles_of(_plot_row(frame, 0))) == {"heat:4"}


def test_a_smaller_matrix_is_stretched_over_whole_blocks_and_centred() -> None:
    frame = _render(_spec([[1.0, -1.0, 0.5, -0.5]]), 24, 8)

    cells = _plot_row(frame, 0)

    assert [cell.char for cell in cells] == [" "] + [_BLOCK] * 16 + [" "] * 2
    assert _styles_of(cells[1:17:4]) == ["heat:4", "heat:-4", "heat:2", "heat:-2"]
    assert len(set(_styles_of(cells[1:5]))) == 1


def test_a_matrix_fills_the_rows_of_its_blocks_and_leaves_the_rest_blank() -> None:
    frame = _render(_spec([[1.0], [-1.0], [0.5]]), 30, 12)

    box = _geometry(frame).panes[0]
    chars = ["".join(cell.char for cell in _plot_row(frame, row)) for row in range(10)]

    assert box.height == 10
    assert all(set(line) == {_BLOCK} for line in chars[:9])
    assert chars[9].strip() == ""


def test_all_zero_matrix_is_neutral() -> None:
    frame = _render(_spec([[0.0] * 4 for _ in range(3)]), 30, 12)

    cells = [cell for row in frame.rows for cell in row if cell.char == _BLOCK]
    assert cells
    assert {cell.style for cell in cells} == {"heat:0"}
    assert "0" in frame.notes
    assert not any(".." in note for note in frame.notes)


def test_a_matrix_with_one_value_only_is_the_hottest_bucket() -> None:
    frame = _render(_spec([[None, -3.0], [None, None]]), 30, 12)

    assert _cell_of(frame, (2, 2), 0, 1).style == "heat:-4"
    assert _cell_of(frame, (2, 2), 0, 0).char == " "


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        [[]],
        [[None, None], [None, None]],
        [[math.nan, math.inf], [-math.inf, math.nan]],
    ],
)
def test_a_heatmap_without_a_finite_cell_says_there_is_not_enough_data(
    matrix: _Matrix,
) -> None:
    frame = _render(_spec(matrix), 40, 10)

    assert frame.geometry is None
    assert _NOT_ENOUGH in render_text(frame)


def test_a_heatmap_with_no_data_beside_a_good_pane_notes_it_by_title() -> None:
    empty = Pane(series=(_heatmap([[None]]),), title="Correlation matrix")
    days = tuple(float(_FIRST_DAY + i) for i in range(20))
    line = Series(
        SeriesKind.LINE, "Price", "price", x=days, y=tuple(100.0 + i for i in range(20))
    )
    spec = ChartSpec(panes=(empty, Pane(series=(line,))), x_axis=XAxis.DATE)

    frame = render(spec, Window(days[0], days[-1]), 50, 16)

    assert f"Correlation matrix: {_NOT_ENOUGH}" in frame.notes
    assert len(_geometry(frame).panes) == 2


def test_the_plan_of_a_heatmap_pane_has_cells_and_no_scale() -> None:
    plan = plan_pane(Pane(series=(_heatmap(_CORRELATION),)), _WINDOW)

    assert plan.scale is None
    assert plan.count == 0
    assert plan.cells == 23
    assert plan.drawable
    assert plan.scaleless


def test_the_plan_of_a_heatmap_without_cells_is_not_drawable() -> None:
    plan = plan_pane(Pane(series=(_heatmap([[None, math.nan]]),)), _WINDOW)

    assert plan.cells == 0
    assert not plan.drawable
    assert not plan.scaleless


def test_row_labels_are_drawn_in_the_gutter_beside_their_rows() -> None:
    labels = ("AAPL", "MSFT", "GOOG")
    frame = _render(_spec([[1.0] * 3] * 3, row_labels=labels), 30, 10)

    box = _geometry(frame).panes[0]
    block_high, lead = _origin(3, box.height)
    rows = [box.top + lead + index * block_high for index in range(3)]
    assert [_gutter(frame, row) for row in rows] == ["AAPL ", "MSFT ", "GOOG "]
    other = [row for row in range(box.height) if row + box.top not in rows]
    assert all(_gutter(frame, box.top + row).strip() == "" for row in other)


def test_the_gutter_is_the_widest_row_label_plus_one_space() -> None:
    frame = _render(_spec([[1.0], [2.0]], row_labels=("ab", "abcdefg")), 30, 10)

    assert _geometry(frame).plot_left == 8


def test_a_long_row_label_is_cut_to_twelve_columns() -> None:
    frame = _render(_spec([[1.0, 2.0]], row_labels=("X" * 30,)), 40, 10)

    box = _geometry(frame).panes[0]
    assert _geometry(frame).plot_left == 13
    labelled = [_gutter(frame, box.top + row) for row in range(box.height)]
    assert "X" * 12 + " " in labelled
    assert not any("X" * 13 in text for text in labelled)


def test_hostile_text_in_labels_is_cleaned_before_it_is_drawn() -> None:
    hostile = "A\x1b[31mB\nC[red]x[/]"
    frame = _render(
        _spec([[1.0, 0.5]], row_labels=(hostile,), col_labels=(hostile, "ok")), 40, 10
    )

    chars = [cell.char for row in frame.rows for cell in row]
    assert "\x1b" not in chars
    assert "\n" not in chars
    assert all(len(char) == 1 for char in chars)


def test_row_labels_are_left_out_when_the_rows_are_averaged() -> None:
    labels = tuple(f"row{index}" for index in range(30))
    frame = _render(_spec([[1.0]] * 30, row_labels=labels), 24, 8)

    box = _geometry(frame).panes[0]
    assert _geometry(frame).plot_left == 5
    assert all(_gutter(frame, box.top + row).strip() == "" for row in range(box.height))


def test_column_labels_sit_below_the_plot_when_each_fits_its_block() -> None:
    frame = _render(_spec([[1.0, 2.0, 3.0]], col_labels=("a", "b", "c")), 30, 10)

    geometry = _geometry(frame)
    box = geometry.panes[0]
    below = frame.rows[box.top + box.height]
    block, lead = _origin(3, geometry.plot_width)
    assert "".join(cell.char for cell in below).split() == ["a", "b", "c"]
    for index, letter in enumerate("abc"):
        start = geometry.plot_left + lead + index * block
        assert letter in [cell.char for cell in below[start : start + block]]


def test_column_labels_are_left_out_when_one_does_not_fit_its_block() -> None:
    frame = _render(
        _spec([[1.0, 2.0, 3.0]], col_labels=("a", "b", "a much too long label")), 30, 10
    )

    box = _geometry(frame).panes[0]
    below = frame.rows[box.top + box.height]
    assert "".join(cell.char for cell in below).strip() == ""


def test_column_labels_are_left_out_when_the_columns_are_averaged() -> None:
    labels = tuple(f"c{index}" for index in range(38))
    frame = _render(_spec([[1.0] * 38], col_labels=labels), 24, 8)

    box = _geometry(frame).panes[0]
    below = frame.rows[box.top + box.height]
    assert "".join(cell.char for cell in below).strip() == ""


def test_a_heatmap_only_chart_shows_no_dates_under_the_plot() -> None:
    window = Window(float(_FIRST_DAY), float(_FIRST_DAY + 90))
    spec = _spec([[1.0, 2.0]], x_axis=XAxis.DATE)

    frame = render(spec, window, 30, 10)

    box = _geometry(frame).panes[0]
    below = frame.rows[box.top + box.height]
    assert "".join(cell.char for cell in below).strip() == ""


def test_a_date_axis_stays_under_a_heatmap_that_shares_the_chart_with_a_line() -> None:
    days = tuple(float(_FIRST_DAY + i) for i in range(30))
    line = Series(
        SeriesKind.LINE, "Price", "price", x=days, y=tuple(100.0 + i for i in range(30))
    )
    heat = _heatmap(_CORRELATION, row_labels=_LABELS, col_labels=_LABELS)
    spec = ChartSpec(
        panes=(Pane(series=(heat,)), Pane(series=(line,))), x_axis=XAxis.DATE
    )

    frame = render(spec, Window(days[0], days[-1]), 60, 20)

    geometry = _geometry(frame)
    last = geometry.panes[-1]
    axis_row = "".join(cell.char for cell in frame.rows[last.top + last.height])
    assert len(geometry.panes) == 2
    assert "Jan" in axis_row
    assert geometry.panes[0].height >= 3


def test_a_heatmap_sharing_a_pane_with_a_line_does_not_raise() -> None:
    days = tuple(float(_FIRST_DAY + i) for i in range(20))
    line = Series(
        SeriesKind.LINE, "Price", "price", x=days, y=tuple(100.0 + i for i in range(20))
    )
    pane = Pane(series=(_heatmap(_CORRELATION, row_labels=_LABELS), line))

    frame = render(ChartSpec(panes=(pane,)), Window(days[0], days[-1]), 50, 14)

    assert len(frame.rows) == 14


def test_a_chart_whose_only_drawn_pane_is_a_heatmap_shows_no_dates() -> None:
    nothing = Series(SeriesKind.LINE, "Price", "price", x=(), y=())
    spec = ChartSpec(
        panes=(Pane(series=(_heatmap(_CORRELATION),)), Pane(series=(nothing,))),
        x_axis=XAxis.DATE,
    )

    frame = render(spec, Window(float(_FIRST_DAY), _FIRST_DAY + 30.0), 60, 20)

    last = _geometry(frame).panes[-1]
    below = frame.rows[last.top + last.height]
    assert "".join(cell.char for cell in below).strip() == ""


def test_a_chart_left_with_only_an_empty_pane_keeps_its_date_axis() -> None:
    nothing = Series(SeriesKind.LINE, "Price", "price", x=(), y=())
    spec = ChartSpec(
        panes=(
            Pane(series=(_heatmap(_CORRELATION),), priority=5),
            Pane(series=(nothing,), priority=0),
        ),
        x_axis=XAxis.DATE,
    )

    frame = render(spec, Window(float(_FIRST_DAY), _FIRST_DAY + 30.0), 24, 6)

    assert len(_geometry(frame).panes) == 1
    assert len(frame.rows) == 6


def test_axis_spans_give_each_cell_the_entries_it_averages() -> None:
    assert axis_spans(5, 2) == [range(0, 2), range(2, 5)]
    assert axis_spans(4, 4) == [range(index, index + 1) for index in range(4)]


def test_axis_spans_stretch_a_smaller_matrix_over_whole_blocks() -> None:
    nothing = range(0)

    assert axis_spans(2, 7) == [range(0, 1)] * 3 + [range(1, 2)] * 3 + [nothing]
    assert axis_spans(3, 8) == (
        [nothing]
        + [range(0, 1)] * 2
        + [range(1, 2)] * 2
        + [range(2, 3)] * 2
        + [nothing]
    )


def test_axis_spans_without_room_or_entries() -> None:
    assert axis_spans(3, 0) == []
    assert axis_spans(0, 3) == [range(0)] * 3


def test_label_row_leaves_out_a_label_that_would_run_past_the_edge() -> None:
    row = label_row(((0, "ab"), (8, "cdef")), plot_left=2, width=12)

    assert "".join(cell.char for cell in row) == "  ab        "


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1)])
def test_one_row_one_column_and_one_cell_matrices_are_drawn(
    shape: tuple[int, int],
) -> None:
    matrix = [[1.0 - 0.1 * (i + j) for j in range(shape[1])] for i in range(shape[0])]

    frame = _render(_spec(matrix), 40, 12)

    assert _cell_of(frame, shape, 0, 0).style == "heat:4"
    assert _cell_of(frame, shape, shape[0] - 1, shape[1] - 1).char == _BLOCK


def test_rows_of_different_lengths_leave_the_missing_cells_blank() -> None:
    frame = _render(_spec([[1.0, 0.5, 0.2], [0.3], []]), 30, 12)

    assert _cell_of(frame, (3, 3), 0, 2).char == _BLOCK
    assert _cell_of(frame, (3, 3), 1, 0).char == _BLOCK
    assert _cell_of(frame, (3, 3), 1, 1).char == " "
    assert _cell_of(frame, (3, 3), 2, 0).char == " "


def test_extreme_magnitudes_never_overflow_a_bucket() -> None:
    frame = _render(_spec([[1e308, -1e308, 1e308, 5e-324]]), 40, 8)

    buckets = [_bucket(_cell_of(frame, (1, 4), 0, column)) for column in range(4)]
    assert buckets == [4, -4, 4, 0]
    assert any("e+308" in note for note in frame.notes)


def test_a_heatmap_below_the_chart_floor_is_one_line() -> None:
    frame = _render(_correlation_spec(), 23, 5)

    assert len(frame.rows) == 1
    assert frame.geometry is None


@pytest.mark.parametrize(("width", "height"), _FUZZ_SIZES)
def test_random_heatmaps_render_at_any_size_without_raising(
    width: int, height: int
) -> None:
    draw = _lcg(width * 1000 + height + 7)
    allowed = _HEAT_KEYS | {"", "axis", "label", "grid"}
    for shape in _FUZZ_SHAPES:
        matrix = _random_matrix(draw, shape)
        spec = _spec(
            matrix,
            row_labels=_labels_for(shape[0], "r"),
            col_labels=_labels_for(shape[1], "c"),
        )

        frame = _render(spec, width, height)

        assert {cell.style for row in frame.rows for cell in row} <= allowed
        if frame.geometry is not None:
            assert len(frame.rows) == height
            assert {len(row) for row in frame.rows} == {width}


def test_a_large_heatmap_renders_within_the_budget() -> None:
    spec = _spec(_waves(100, 100), row_labels=_labels_for(100, "r"))

    timings = []
    for _ in range(3):
        started = time.perf_counter()
        _render(spec, 188, 48)
        timings.append(time.perf_counter() - started)

    print(f"render of a 100 by 100 heatmap at 188x48: {min(timings) * 1000:.1f} ms")
    assert min(timings) < _BUDGET_SECONDS
