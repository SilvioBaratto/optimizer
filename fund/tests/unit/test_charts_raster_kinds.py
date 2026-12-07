"""Rasterising area, step and scatter series, rebased panes and log panes."""

from __future__ import annotations

import datetime as dt
import math
import time

import pytest
from _charts_helpers import assert_golden

from fund.tui.charts.canvas import grid_index
from fund.tui.charts.model import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    YScale,
)
from fund.tui.charts.plan import plan_pane
from fund.tui.charts.raster import Frame, Geometry, render, render_text

_FIRST_DAY = dt.date(2025, 1, 2).toordinal()
_BRAILLE_FIRST = 0x2801
_BRAILLE_LAST = 0x28FF
_BRAILLE_BASE = 0x2800
# Unicode numbers the dots down the left column of a cell, then down the right one.
_DOT_OF_BIT = {
    0x01: (0, 0),
    0x02: (0, 1),
    0x04: (0, 2),
    0x40: (0, 3),
    0x08: (1, 0),
    0x10: (1, 1),
    0x20: (1, 2),
    0x80: (1, 3),
}
_NAN = math.nan
_INF = math.inf
# CI runs the suite under branch coverage on a shared runner, which makes the area fill
# (about 110,000 single-dot writes per render) five to eight times slower than the
# 30 ms it takes untraced: 153 to 241 ms there. The budget is there to catch a change
# of order of magnitude, not a few milliseconds.
_BUDGET_SECONDS = 0.500
_FILLED_KINDS = [SeriesKind.AREA, SeriesKind.STEP, SeriesKind.SCATTER]
_DRAWN_KINDS = [SeriesKind.LINE, *_FILLED_KINDS]
_NOT_ENOUGH = "not enough data"
_ONE_DROPPED = "1 value at or below zero not drawn"


def _days(count: int, start: int = _FIRST_DAY) -> tuple[float, ...]:
    return tuple(float(start + index) for index in range(count))


def _series(
    kind: SeriesKind,
    values: list[float | None] | tuple[float | None, ...],
    *,
    label: str = "Price",
    style: str = "price",
    x: tuple[float, ...] | None = None,
) -> Series:
    return Series(
        kind,
        label,
        style,
        x=_days(len(values)) if x is None else x,
        y=tuple(values),
    )


def _spec(
    kind: SeriesKind,
    values: list[float | None] | tuple[float | None, ...],
    *,
    scale: YScale = YScale.LINEAR,
    rebase: bool = False,
    unit: str = "",
    x: tuple[float, ...] | None = None,
) -> ChartSpec:
    pane = Pane(
        series=(_series(kind, values, x=x),), scale=scale, rebase=rebase, unit=unit
    )
    return ChartSpec(panes=(pane,))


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


def _is_braille(char: str) -> bool:
    return _BRAILLE_FIRST <= ord(char) <= _BRAILLE_LAST


def _dots(frame: Frame, pane_index: int = 0) -> set[tuple[int, int]]:
    """Return the lit dots of a pane as ``(column, row)`` counted from its corner."""
    geometry = _geometry(frame)
    box = geometry.panes[pane_index]
    lit: set[tuple[int, int]] = set()
    for row in range(box.height):
        for column in range(geometry.plot_width):
            char = frame.rows[box.top + row][geometry.plot_left + column].char
            if not _is_braille(char):
                continue
            for bit, (across, down) in _DOT_OF_BIT.items():
                if ord(char) - _BRAILLE_BASE & bit:
                    lit.add((column * 2 + across, row * 4 + down))
    return lit


def _dot_of(
    frame: Frame, x: float, value: float, pane_index: int = 0
) -> tuple[int, int]:
    """Return where a point lands, in the coordinates of ``_dots``."""
    geometry = _geometry(frame)
    box = geometry.panes[pane_index]
    wide, high = geometry.plot_width * 2, box.height * 4
    window = geometry.window
    column = grid_index((x - window.x0) / (window.x1 - window.x0) * wide, wide)
    row = grid_index((1.0 - box.scale.unit(value)) * high, high)
    return column, row


def _plot_column(frame: Frame, column: int, pane_index: int = 0) -> list[str]:
    geometry = _geometry(frame)
    box = geometry.panes[pane_index]
    return [
        frame.rows[row][geometry.plot_left + column].char
        for row in range(box.top, box.top + box.height)
    ]


def _braille_styles(frame: Frame) -> set[str]:
    return {cell.style for row in frame.rows for cell in row if _is_braille(cell.char)}


def _gutter_labels(frame: Frame) -> list[str]:
    left = _geometry(frame).plot_left
    return ["".join(cell.char for cell in row[:left]).strip() for row in frame.rows]


def _hills(count: int = 30) -> list[float | None]:
    return [100.0 + 0.5 * i + abs((i % 15) - 7) * 2.0 for i in range(count)]


def _jagged(count: int = 24) -> list[float | None]:
    return [100.0 + ((i * 7) % 11) * 2.0 for i in range(count)]


def _scatter_cloud(count: int = 28) -> list[float | None]:
    return [100.0 + ((i * 5) % 13) * 1.5 + (i % 3) for i in range(count)]


def _triangle(count: int = 40) -> list[float | None]:
    return [abs((i % 20) - 10) * 2.0 - 10.0 for i in range(count)]


def _drawdown(count: int = 40) -> list[float | None]:
    # Two slides from the peak at 0 down to -15 and back, like an equity drawdown.
    return [-min(i % 20, 20 - i % 20) * 1.5 for i in range(count)]


def _log_values() -> list[float | None]:
    return [1.0, 3.0, 8.0, 0.0, 30.0, 90.0, -4.0, 250.0, 800.0, 3000.0, 9000.0]


def _rebase_panes(*, rebase: bool = True, unit: str = "") -> tuple[Pane, ...]:
    # Two scales an order of magnitude apart: only rebasing makes them comparable.
    price = [50.0 + 0.3 * i + ((i * 5) % 7) * 0.4 for i in range(40)]
    index = [4000.0 + 6.0 * i - ((i * 3) % 5) * 10.0 for i in range(40)]
    asset = _series(SeriesKind.LINE, price, label="Asset", style="price")
    bench = _series(SeriesKind.LINE, index, label="Index", style="benchmark")
    return (Pane(series=(asset, bench), rebase=rebase, unit=unit),)


def _rebase_spec(*, rebase: bool = True, unit: str = "") -> ChartSpec:
    return ChartSpec(panes=_rebase_panes(rebase=rebase, unit=unit))


def test_area_golden_40x10() -> None:
    frame = _render(_spec(SeriesKind.AREA, _hills()), 40, 10)

    assert_golden("area_40x10", render_text(frame))


def test_step_golden_40x10() -> None:
    frame = _render(_spec(SeriesKind.STEP, _jagged()), 40, 10)

    assert_golden("step_40x10", render_text(frame))


def test_scatter_golden_40x10() -> None:
    frame = _render(_spec(SeriesKind.SCATTER, _scatter_cloud()), 40, 10)

    assert_golden("scatter_40x10", render_text(frame))


def test_rebased_pane_golden_60x14() -> None:
    frame = _render(_rebase_spec(), 60, 14)

    assert_golden("rebase_60x14", render_text(frame))


def test_log_scale_golden_40x10() -> None:
    frame = _render(_spec(SeriesKind.LINE, _log_values(), scale=YScale.LOG), 40, 10)

    assert_golden("log_40x10", render_text(frame))


def test_log_scale_golden_60x14() -> None:
    frame = _render(_spec(SeriesKind.AREA, _log_values(), scale=YScale.LOG), 60, 14)

    assert_golden("log_60x14", render_text(frame))


def _filled_below_the_top(frame: Frame, column: int) -> bool:
    cells = _plot_column(frame, column)
    first = next((i for i, char in enumerate(cells) if _is_braille(char)), None)
    return first is not None and all(_is_braille(char) for char in cells[first:])


def _all_columns_filled(frame: Frame) -> bool:
    return all(
        _filled_below_the_top(frame, column)
        for column in range(_geometry(frame).plot_width)
    )


def test_area_fills_every_cell_under_the_line_down_to_the_pane_bottom() -> None:
    values = [100.0 + 2.0 * i for i in range(30)]
    frame = _render(_spec(SeriesKind.AREA, values), 50, 12)

    assert _all_columns_filled(frame)
    last = _plot_column(frame, _geometry(frame).plot_width - 1)
    assert all(_is_braille(char) for char in last[1:])


def test_a_line_over_the_same_data_leaves_the_cells_under_it_empty() -> None:
    values = [100.0 + 2.0 * i for i in range(30)]
    frame = _render(_spec(SeriesKind.LINE, values), 50, 12)

    assert not _filled_below_the_top(frame, _geometry(frame).plot_width // 2)


def test_area_has_more_dots_than_the_line_it_is_built_on() -> None:
    line = _dots(_render(_spec(SeriesKind.LINE, _hills()), 40, 10))
    area = _dots(_render(_spec(SeriesKind.AREA, _hills()), 40, 10))

    assert len(line) < len(area)
    assert line <= area


def test_area_fill_takes_the_style_of_the_series() -> None:
    series = _series(SeriesKind.AREA, _hills(), style="volume")
    frame = _render(ChartSpec(panes=(Pane(series=(series,)),)), 40, 10)

    assert _braille_styles(frame) == {"volume"}


def _zero_row(frame: Frame) -> int:
    box = _geometry(frame).panes[0]
    return grid_index((1.0 - box.scale.unit(0.0)) * box.height, box.height)


def _column_of_day(frame: Frame, day: float) -> int:
    column = _geometry(frame).column_at(day)
    assert column is not None
    return column - _geometry(frame).plot_left


def test_area_of_mixed_sign_values_fills_toward_zero() -> None:
    frame = _render(_spec(SeriesKind.AREA, _triangle()), 50, 12)
    zero = _zero_row(frame)
    peak = _plot_column(frame, _column_of_day(frame, _FIRST_DAY + 20.0))
    trough = _plot_column(frame, _column_of_day(frame, _FIRST_DAY + 10.0))

    assert all(_is_braille(char) for char in peak[: zero + 1])
    assert not any(_is_braille(char) for char in peak[zero + 1 :])
    assert not any(_is_braille(char) for char in trough[:zero])
    assert all(_is_braille(char) for char in trough[zero:])


def test_area_of_one_sign_fills_toward_zero_when_zero_is_in_view() -> None:
    area = _series(SeriesKind.AREA, [5.0 + i % 4 for i in range(30)], label="Up")
    other = _series(SeriesKind.LINE, [-8.0 + i % 3 for i in range(30)], style="down")
    frame = _render(ChartSpec(panes=(Pane(series=(area, other)),)), 50, 14)

    zero = _zero_row(frame)
    assert zero < _geometry(frame).panes[0].height - 1
    last = _plot_column(frame, _geometry(frame).plot_width - 4)
    assert _is_braille(last[zero])
    assert not any(_is_braille(char) for char in last[zero + 1 : zero + 3])


def test_area_pane_with_only_negative_values_hangs_from_zero() -> None:
    frame = _render(_spec(SeriesKind.AREA, _drawdown()), 50, 12)

    zero = _zero_row(frame)
    trough = _plot_column(frame, _column_of_day(frame, _FIRST_DAY + 10.0))
    shallow = _plot_column(frame, _column_of_day(frame, _FIRST_DAY + 2.0))
    assert not any(_is_braille(char) for char in trough[:zero])
    assert all(_is_braille(char) for char in trough[zero:-1])
    assert _is_braille(shallow[zero])
    assert not _is_braille(shallow[-1])


def test_area_pane_not_containing_zero_fills_to_the_bottom() -> None:
    lifted = [60.0 + value for value in _drawdown()]
    frame = _render(_spec(SeriesKind.AREA, lifted), 50, 12)

    assert _all_columns_filled(frame)
    columns = range(_geometry(frame).plot_width)
    assert all(_is_braille(_plot_column(frame, column)[-1]) for column in columns)


def test_area_drawdown_golden_40x8() -> None:
    frame = _render(_spec(SeriesKind.AREA, _drawdown()), 40, 8)

    assert_golden("area_drawdown_40x8", render_text(frame))


def test_area_breaks_at_a_gap() -> None:
    values: list[float | None] = [110.0 + i for i in range(10)]
    values[4:7] = [None, None, None]
    frame = _render(_spec(SeriesKind.AREA, values), 60, 12)
    inside = _column_of_day(frame, _FIRST_DAY + 5.0)

    assert not any(_is_braille(char) for char in _plot_column(frame, inside))
    assert _filled_below_the_top(frame, _geometry(frame).plot_width - 1)


def test_a_dense_area_fills_down_without_holes() -> None:
    values = [100.0 + (i % 50) * 0.7 + i * 0.1 for i in range(600)]
    frame = _render(_spec(SeriesKind.AREA, values), 60, 12)

    assert _all_columns_filled(frame)


def test_a_dense_area_keeps_a_spike() -> None:
    values: list[float | None] = [100.0 + i * 0.01 for i in range(600)]
    values[300] = 400.0
    frame = _render(_spec(SeriesKind.AREA, values), 60, 12)
    spike = _column_of_day(frame, _FIRST_DAY + 300.0)

    assert _is_braille(_plot_column(frame, spike)[0])


def test_step_holds_a_value_until_the_next_point_and_then_jumps() -> None:
    spec = _spec(SeriesKind.STEP, [10.0, 30.0, 20.0], x=(0.0, 10.0, 20.0))
    frame = render(spec, Window(0.0, 20.0), 40, 10)
    dots = _dots(frame)
    first = _dot_of(frame, 0.0, 10.0)
    second = _dot_of(frame, 10.0, 30.0)
    third = _dot_of(frame, 20.0, 20.0)

    for column in range(first[0], second[0] + 1):
        assert (column, first[1]) in dots
    for row in range(min(first[1], second[1]), max(first[1], second[1]) + 1):
        assert (second[0], row) in dots
    for column in range(second[0], third[0] + 1):
        assert (column, second[1]) in dots
    for row in range(min(second[1], third[1]), max(second[1], third[1]) + 1):
        assert (third[0], row) in dots
    middle = (first[0] + second[0]) // 2
    assert {row for column, row in dots if column == middle} == {first[1]}


def test_a_line_over_the_same_points_runs_diagonally_where_a_step_does_not() -> None:
    spec = _spec(SeriesKind.LINE, [10.0, 30.0, 20.0], x=(0.0, 10.0, 20.0))
    frame = render(spec, Window(0.0, 20.0), 40, 10)
    first = _dot_of(frame, 0.0, 10.0)
    second = _dot_of(frame, 10.0, 30.0)
    middle = (first[0] + second[0]) // 2

    assert {row for column, row in _dots(frame) if column == middle} != {first[1]}


def test_step_ends_its_hold_at_a_gap() -> None:
    values: list[float | None] = [10.0, 20.0, None, 30.0, 25.0]
    spec = _spec(SeriesKind.STEP, values, x=(0.0, 10.0, 20.0, 30.0, 40.0))
    frame = render(spec, Window(0.0, 40.0), 60, 10)
    dots = _dots(frame)
    held = _dot_of(frame, 10.0, 20.0)
    gap_end = _dot_of(frame, 20.0, 20.0)
    after = _dot_of(frame, 30.0, 30.0)

    assert all((column, held[1]) in dots for column in range(held[0], gap_end[0] + 1))
    assert not any(gap_end[0] < column < after[0] for column, _ in dots)


def test_a_dense_step_draws_without_holes() -> None:
    values = [100.0 + (i % 50) * 0.7 for i in range(600)]
    frame = _render(_spec(SeriesKind.STEP, values), 60, 12)

    columns = {column // 2 for column, _ in _dots(frame)}
    assert columns == set(range(_geometry(frame).plot_width))


def test_scatter_draws_one_dot_per_point_and_does_not_join_them() -> None:
    values = [100.0, 140.0, 110.0, 150.0, 120.0]
    xs = (0.0, 10.0, 20.0, 30.0, 40.0)
    frame = render(_spec(SeriesKind.SCATTER, values, x=xs), Window(0.0, 40.0), 50, 10)
    expected = {_dot_of(frame, x, v) for x, v in zip(xs, values, strict=True)}

    assert _dots(frame) == expected
    assert len(expected) == len(values)


def test_scatter_skips_gaps_and_non_finite_values() -> None:
    values: list[float | None] = [100.0, None, _NAN, _INF, -_INF, 120.0, 110.0]
    frame = _render(_spec(SeriesKind.SCATTER, values), 50, 10)

    assert len(_dots(frame)) == 3


def test_scatter_with_many_points_draws_dots_and_no_fill() -> None:
    values = [100.0 + (i * 37) % 101 for i in range(300)]
    frame = _render(_spec(SeriesKind.SCATTER, values), 60, 12)

    assert len(_dots(frame)) > 60
    assert not _filled_below_the_top(frame, _geometry(frame).plot_width // 2)


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_a_single_point_draws_a_dot_and_says_so(kind: SeriesKind) -> None:
    spec = _spec(kind, [100.0], x=(float(_FIRST_DAY),))

    frame = render(spec, Window(_FIRST_DAY - 10.0, _FIRST_DAY + 10.0), 40, 10)

    assert frame.geometry is not None
    assert len(_dots(frame)) >= 1
    assert "1 point" in frame.notes


@pytest.mark.parametrize("kind", _FILLED_KINDS)
@pytest.mark.parametrize(
    "values", [[], [5.0, 5.0, 5.0], [_NAN, _INF, None], [None, None]]
)
def test_data_without_a_range_says_not_enough_data(
    kind: SeriesKind, values: list[float | None]
) -> None:
    frame = _render(_spec(kind, values, x=_days(len(values)) or (0.0,)), 40, 10)

    assert frame.geometry is None
    assert _NOT_ENOUGH in render_text(frame)


@pytest.mark.parametrize("kind", _FILLED_KINDS)
@pytest.mark.parametrize(
    "xs",
    [
        (_NAN, 1.0, 2.0, 3.0),
        (3.0, 1.0, 2.0, 1.0),
        (_INF, -_INF, 0.0, 1.0),
        (5.0, 5.0, 5.0, 5.0),
        (1e308, -1e308, 0.0, 1.0),
    ],
)
def test_hostile_positions_never_raise(kind: SeriesKind, xs: tuple[float, ...]) -> None:
    spec = _spec(kind, [1.0, 2.0, 3.0, 4.0], x=xs)

    for window in (Window(0.0, 10.0), Window(-_INF, _INF), Window(_NAN, 1.0)):
        assert isinstance(render(spec, window, 40, 10), Frame)


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_unsorted_and_duplicate_positions_draw_like_sorted_unique_ones(
    kind: SeriesKind,
) -> None:
    clean = _spec(kind, [10.0, 12.0, 11.0, 15.0, 13.0], x=(1.0, 2.0, 3.0, 4.0, 5.0))
    messy = _spec(
        kind, [13.0, 11.0, 99.0, 10.0, 15.0, 12.0], x=(5.0, 3.0, 4.0, 1.0, 4.0, 2.0)
    )
    window = Window(1.0, 5.0)

    assert render(messy, window, 40, 10).rows == render(clean, window, 40, 10).rows


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_values_near_the_float_limits_never_raise(kind: SeriesKind) -> None:
    spec = _spec(kind, [1e308, -1e308, 1e-308, 5e307])

    assert isinstance(_render(spec, 40, 10), Frame)


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_a_render_is_deterministic_and_leaves_the_spec_alone(kind: SeriesKind) -> None:
    spec = _spec(kind, _hills())
    before = repr(spec)

    assert _render(spec, 40, 10) == _render(spec, 40, 10)
    assert repr(spec) == before


def _timed(spec: ChartSpec, window: Window) -> float:
    started = time.perf_counter()
    frame = render(spec, window, 188, 48)
    elapsed = time.perf_counter() - started
    assert frame.geometry is not None and len(frame.rows) == 48
    return elapsed


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_1260_points_at_188x48_render_within_budget(kind: SeriesKind) -> None:
    values = [100.0 + (i * 37) % 101 + i * 0.05 for i in range(1260)]
    spec = _spec(kind, values)
    window = _window(spec)

    elapsed = min(_timed(spec, window) for _ in range(3))

    print(f"render of 1260 {kind.value} points at 188x48: {elapsed * 1000:.1f} ms")
    assert elapsed < _BUDGET_SECONDS


@pytest.mark.parametrize("zoomed", [False, True])
def test_rebased_lines_both_start_at_100_in_the_window(zoomed: bool) -> None:
    first = 20 if zoomed else 0
    asset = _series(SeriesKind.LINE, [100.0 + i for i in range(40)], label="A")
    bench = _series(SeriesKind.LINE, [200.0 + 2 * i for i in range(40)], label="B")
    pane = Pane(series=(asset, bench), rebase=True)
    window = Window(_FIRST_DAY + float(first), _FIRST_DAY + 39.0)

    plan = plan_pane(pane, window)

    assert plan.low == pytest.approx(100.0)
    assert plan.high == pytest.approx((139.0 / (100.0 + first)) * 100.0)


def _end_labels(frame: Frame) -> tuple[float, float]:
    box = _geometry(frame).panes[0]
    labels = _gutter_labels(frame)
    return float(labels[box.top]), float(labels[box.top + box.height - 1])


def test_a_zoomed_window_re_anchors_the_rebased_labels() -> None:
    asset = _series(SeriesKind.LINE, [100.0 + i for i in range(40)], label="A")
    spec = ChartSpec(panes=(Pane(series=(asset,), rebase=True),))
    full = render(spec, Window(_FIRST_DAY, _FIRST_DAY + 39.0), 60, 14)
    zoomed = render(spec, Window(_FIRST_DAY + 20.0, _FIRST_DAY + 39.0), 60, 14)

    assert _end_labels(full) == (139.0, 100.0)
    assert _end_labels(zoomed) == (116.0, 100.0)


def test_a_rebased_pane_shows_rebased_numbers() -> None:
    frame = _render(_rebase_spec(), 60, 14)
    labels = [label for label in _gutter_labels(frame)[:13] if label]

    assert len(labels) >= 2
    assert all(90.0 <= float(label) <= 130.0 for label in labels)


def test_a_rebased_pane_labels_are_plain_index_numbers_without_the_unit() -> None:
    frame = _render(_rebase_spec(unit="GBp"), 60, 14)
    labels = [label for label in _gutter_labels(frame)[:13] if label]

    assert len(labels) >= 2
    assert all(float(label) > 0 for label in labels)
    assert {"110", "120"} <= set(labels)
    assert "GBp" not in render_text(frame)


def test_a_pane_without_rebase_keeps_its_unit_on_the_labels() -> None:
    frame = _render(_rebase_spec(rebase=False, unit="%"), 60, 14)
    labels = [label for label in _gutter_labels(frame)[:13] if label]

    assert len(labels) >= 2
    assert all(label.endswith("%") for label in labels)


def test_a_pane_without_rebase_keeps_the_raw_values() -> None:
    pane = _rebase_panes(rebase=False)[0]

    plan = plan_pane(pane, Window(_FIRST_DAY, _FIRST_DAY + 39.0))

    assert plan.low == pytest.approx(50.0, abs=1.0)
    assert plan.high > 3000.0


def test_both_series_of_a_rebased_pane_share_one_scale() -> None:
    frame = _render(_rebase_spec(), 60, 14)

    assert len(_geometry(frame).panes) == 1
    assert _braille_styles(frame) == {"price", "benchmark"}


def test_a_series_that_starts_late_is_rebased_at_its_first_visible_value() -> None:
    early = _series(SeriesKind.LINE, [10.0 + i for i in range(20)], label="A")
    late = _series(
        SeriesKind.LINE, [None] * 5 + [500.0 + 10 * i for i in range(15)], label="B"
    )
    pane = Pane(series=(early, late), rebase=True)

    plan = plan_pane(pane, Window(_FIRST_DAY, _FIRST_DAY + 19.0))

    assert plan.low == pytest.approx(100.0)
    assert plan.high == pytest.approx(max(29.0 / 10.0 * 100.0, 640.0 / 500.0 * 100.0))


@pytest.mark.parametrize("kind", _FILLED_KINDS)
def test_rebasing_applies_to_every_drawn_kind(kind: SeriesKind) -> None:
    pane = Pane(series=(_series(kind, [40.0 + i for i in range(20)]),), rebase=True)

    plan = plan_pane(pane, Window(_FIRST_DAY, _FIRST_DAY + 19.0))

    assert plan.low == pytest.approx(100.0)


def test_rebasing_leaves_candles_alone() -> None:
    bars = tuple(Ohlc(50.0, 60.0, 40.0, 55.0) for _ in range(5))
    candles = Series(SeriesKind.CANDLE, "P", "price", x=_days(5), ohlc=bars)
    pane = Pane(series=(candles,), rebase=True)

    plan = plan_pane(pane, Window(_FIRST_DAY, _FIRST_DAY + 4.0))

    assert (plan.low, plan.high) == (40.0, 60.0)


def test_rebasing_does_not_change_the_spec() -> None:
    spec = _rebase_spec()
    before = repr(spec)

    _render(spec, 60, 14)

    assert repr(spec) == before


def test_benchmark_overlay_uses_the_benchmark_style() -> None:
    frame = _render(_rebase_spec(), 60, 14)
    benchmark = [
        cell
        for row in frame.rows
        for cell in row
        if _is_braille(cell.char) and cell.style == "benchmark"
    ]

    assert benchmark
    assert "price" in _braille_styles(frame)


def _dropped(count: int) -> str:
    return f"{count} values at or below zero not drawn"


def test_log_scale_with_zero_values_notes_dropped_points_and_does_not_raise() -> None:
    frame = _render(_spec(SeriesKind.LINE, _log_values(), scale=YScale.LOG), 40, 10)

    assert frame.geometry is not None
    assert frame.notes == (_dropped(2),)
    assert len(_dots(frame)) > 0


@pytest.mark.parametrize("kind", _DRAWN_KINDS)
def test_every_drawn_kind_notes_what_a_log_pane_leaves_out(kind: SeriesKind) -> None:
    frame = _render(_spec(kind, _log_values(), scale=YScale.LOG), 50, 12)

    assert frame.notes == (_dropped(2),)


@pytest.mark.parametrize("kind", _DRAWN_KINDS)
def test_one_dropped_value_is_noted_in_the_singular(kind: SeriesKind) -> None:
    values = [1.0, 10.0, 0.0, 100.0, 1000.0]
    frame = _render(_spec(kind, values, scale=YScale.LOG), 50, 12)

    assert frame.notes == (_ONE_DROPPED,)


@pytest.mark.parametrize("kind", _DRAWN_KINDS)
def test_a_linear_pane_notes_nothing_for_values_below_zero(kind: SeriesKind) -> None:
    frame = _render(_spec(kind, [-5.0, 0.0, 3.0, 8.0, -2.0]), 50, 12)

    assert frame.notes == ()


def test_only_the_dropped_values_inside_the_window_are_counted() -> None:
    values: list[float | None] = [0.0, -1.0, 5.0, 8.0, 0.0, 20.0, 30.0, -3.0]
    spec = _spec(SeriesKind.LINE, values, scale=YScale.LOG)

    frame = render(spec, Window(_FIRST_DAY + 2.0, _FIRST_DAY + 6.0), 50, 12)

    assert frame.notes == (_ONE_DROPPED,)


def test_gaps_and_non_finite_values_are_not_counted_as_dropped() -> None:
    values: list[float | None] = [1.0, None, _NAN, _INF, -_INF, 10.0, 0.0, 100.0]
    frame = _render(_spec(SeriesKind.LINE, values, scale=YScale.LOG), 50, 12)

    assert frame.notes == (_ONE_DROPPED,)


def test_a_log_bar_pane_notes_the_values_it_cannot_draw() -> None:
    values = [10.0, 0.0, 1000.0, 100.0, -5.0]
    volume = _series(SeriesKind.BAR, values, label="Volume", style="volume")
    pane = Pane(series=(volume,), scale=YScale.LOG)

    frame = _render(ChartSpec(panes=(pane,)), 50, 10)

    assert frame.notes == (_dropped(2),)


def test_a_log_pane_with_nothing_positive_says_so_beside_a_good_pane() -> None:
    good = Pane(series=(_series(SeriesKind.LINE, _hills()),), weight=3)
    dead = Pane(
        series=(_series(SeriesKind.LINE, [0.0, -1.0, 0.0, -2.0]),),
        scale=YScale.LOG,
        title="Log",
    )

    frame = _render(ChartSpec(panes=(good, dead)), 60, 16)

    assert frame.notes == (_dropped(4), f"Log: {_NOT_ENOUGH}")


@pytest.mark.parametrize("kind", _DRAWN_KINDS)
def test_a_log_pane_of_almost_equal_values_never_raises(kind: SeriesKind) -> None:
    spec = _spec(kind, [1e300, 1e300 * (1 + 2e-16), 1e300], scale=YScale.LOG)

    assert isinstance(_render(spec, 40, 10), Frame)


@pytest.mark.parametrize("kind", _DRAWN_KINDS)
def test_a_log_pane_of_only_non_positive_values_gives_a_summary_line(
    kind: SeriesKind,
) -> None:
    frame = _render(_spec(kind, [0.0, -1.0, -2.0], scale=YScale.LOG), 40, 10)

    assert frame.geometry is None
    assert len(frame.rows) == 1


def test_a_log_area_fills_down_to_the_pane_bottom() -> None:
    values = [1.0 * 2**i for i in range(20)]
    frame = _render(_spec(SeriesKind.AREA, values, scale=YScale.LOG), 50, 12)

    assert _all_columns_filled(frame)


def test_log_labels_land_on_decades() -> None:
    values = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    frame = _render(_spec(SeriesKind.AREA, values, scale=YScale.LOG), 50, 14)
    labels = [label for label in _gutter_labels(frame)[:13] if label]

    assert labels == ["10000", "100", "1"]
