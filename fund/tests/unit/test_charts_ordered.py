"""What FRONT needs of the engine: lines in their own order, point marks and clicks."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import ClassVar

import pytest
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui.charts.builders import frontier_spec
from fund.tui.charts.controller import ChartController
from fund.tui.charts.frame import Frame, render_text
from fund.tui.charts.legend import legend_text
from fund.tui.charts.model import (
    ChartSpec,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
    YScale,
)
from fund.tui.charts.raster import render
from fund.tui.charts.widget import ChartView

_Points = Sequence[tuple[float, float]]
_Marks = Sequence[tuple[str, float, float]]

_SIZES = ((40, 12), (100, 30))
_FRONTIER = ((10.0, 4.0), (11.0, 6.0), (13.0, 7.5), (16.0, 8.5), (20.0, 9.0))


def _frontier(
    curves: Sequence[_Points] = (_FRONTIER,),
    marks: _Marks = (),
    selected: tuple[float, float] | None = None,
) -> ChartSpec:
    return frontier_spec(
        [(f"curve {at}", "price", points) for at, points in enumerate(curves)],
        marks,
        selected,
        x_label="volatility % a year",
        y_label="average return % a year",
    )


def _draw(spec: ChartSpec, size: tuple[int, int] = (60, 16)) -> Frame:
    return render(spec, ChartController(spec).window, *size)


def _plot(frame: Frame) -> list[str]:
    """The plot cells only: no side labels, no axis row, no notes."""
    geometry = frame.geometry
    assert geometry is not None, render_text(frame)
    rows = sum(box.height for box in geometry.panes)
    return [
        "".join(cell.char for cell in row[geometry.plot_left :])
        for row in frame.rows[:rows]
    ]


def _is_braille(char: str) -> bool:
    return "⠀" < char <= "⣿"


def _cell_of(frame: Frame, x: float, y: float) -> tuple[int, int]:
    """The plot row and plot column a point belongs to."""
    geometry = frame.geometry
    assert geometry is not None
    column = geometry.column_at(x)
    assert column is not None
    box = geometry.panes[0]
    row = int((1.0 - box.scale.unit(y)) * box.height)
    return row, column - geometry.plot_left


def _found(frame: Frame, text: str) -> list[tuple[int, int]]:
    return [
        (row, line.index(text)) for row, line in enumerate(_plot(frame)) if text in line
    ]


@pytest.mark.parametrize("size", _SIZES)
def test_an_ordered_line_is_not_sorted(size: tuple[int, int]) -> None:
    # Along the floor first and back up to the middle: sorting by x would draw a roof.
    turning_back = ((0.0, 0.0), (10.0, 0.0), (5.0, 10.0))

    plot = _plot(_draw(_frontier((turning_back,)), size))

    assert all(_is_braille(char) for char in plot[-1]), "\n".join(plot)


def test_two_points_that_share_an_x_are_both_kept() -> None:
    step_up = ((0.0, 0.0), (5.0, 0.0), (5.0, 10.0), (10.0, 10.0))

    frame = _draw(_frontier((step_up,)))

    _, middle = _cell_of(frame, 5.0, 5.0)
    assert all(_is_braille(line[middle]) for line in _plot(frame))


def test_a_line_that_is_not_ordered_is_still_sorted() -> None:
    series = Series(
        SeriesKind.LINE, "f", "price", x=(0.0, 10.0, 5.0), y=(0.0, 0.0, 10.0)
    )

    plot = _plot(_draw(ChartSpec((Pane((series,)),), XAxis.NUMBER)))

    assert not all(_is_braille(char) for char in plot[-1])


def test_an_ordered_line_breaks_at_a_gap_and_outside_the_window() -> None:
    series = Series(
        SeriesKind.LINE,
        "f",
        "price",
        x=(0.0, 2.0, 4.0, 6.0, 20.0, 8.0),
        y=(1.0, 1.0, None, 1.0, 1.0, 1.0),
        ordered=True,
    )
    spec = ChartSpec((Pane((series,), draw_flat=True),), XAxis.NUMBER)

    plot = _plot(render(spec, Window(0.0, 10.0), 60, 8))

    (line,) = [line for line in plot if any(_is_braille(char) for char in line)]
    # One run from 0 to 2, then lone dots at 6 and 8: nothing crosses a break.
    assert len([run for run in line.replace("·", " ").split(" ") if run]) == 3


def test_an_ordered_line_on_a_log_scale_says_what_it_left_out() -> None:
    series = Series(
        SeriesKind.LINE,
        "f",
        "price",
        x=(3.0, 1.0, 2.0),
        y=(10.0, -1.0, 100.0),
        ordered=True,
    )
    spec = ChartSpec((Pane((series,), scale=YScale.LOG),), XAxis.NUMBER)

    frame = render(spec, Window(1.0, 3.0), 60, 12)

    assert frame.notes == ("1 value at or below zero not drawn",)


def test_an_ordered_series_without_values_is_not_drawn_and_never_raises() -> None:
    bare = Series(SeriesKind.LINE, "f", "price", x=(1.0, 2.0), ordered=True)
    spec = ChartSpec((Pane((bare,), scale=YScale.LOG),), XAxis.NUMBER, "Bare")

    frame = render(spec, Window(1.0, 2.0), 60, 12)

    assert render_text(frame) == "Bare not enough data"


@pytest.mark.parametrize("size", _SIZES)
def test_a_glyph_is_drawn_at_its_point(size: tuple[int, int]) -> None:
    marks = (("3", 10.0, 4.0), ("7", 15.0, 8.0), ("12", 20.0, 9.0))

    frame = _draw(_frontier(marks=marks), size)

    for glyph, x, y in marks[:2]:
        assert _found(frame, glyph) == [_cell_of(frame, x, y)], render_text(frame)
    # Two characters at the right edge are moved left so that both fit.
    row, column = _cell_of(frame, 20.0, 9.0)
    assert _found(frame, "12") == [(row, column - 1)]


def test_a_glyph_is_drawn_at_every_point_of_a_series_that_has_one() -> None:
    series = Series(
        SeriesKind.SCATTER, "f", "price", x=(0.0, 5.0), y=(0.0, 10.0), glyph="x"
    )

    frame = _draw(ChartSpec((Pane((series,)),), XAxis.NUMBER))

    assert len(_found(frame, "x")) == 2


def test_a_glyph_is_cut_to_two_narrow_characters() -> None:
    frame = _draw(_frontier(marks=(("ABC", 10.0, 4.0), ("漢Z", 16.0, 8.5))))

    assert _found(frame, "AB") and _found(frame, "Z")
    assert not _found(frame, "C") and not _found(frame, "漢")


def test_a_mark_outside_the_curve_is_inside_the_window() -> None:
    spec = _frontier(marks=(("a", 4.0, 1.0), ("b", 45.0, 12.0)))

    frame = _draw(spec)

    assert ChartController(spec).window == Window(4.0, 45.0)
    assert _found(frame, "a") and _found(frame, "b")


def test_a_chart_of_one_point_still_draws_it() -> None:
    frame = _draw(_frontier((), marks=(("1", 12.0, 5.0),)))

    assert _found(frame, "1"), render_text(frame)


def test_a_curve_is_drawn_under_the_marks() -> None:
    frame = _draw(_frontier((_FRONTIER, _FRONTIER), marks=(("3", 13.0, 7.5),)))

    assert _found(frame, "3") == [_cell_of(frame, 13.0, 7.5)]


def test_a_later_mark_hides_an_earlier_one_whole() -> None:
    frame = _draw(_frontier(marks=(("12", 15.0, 8.0), ("3", 15.0, 8.0))))

    assert _found(frame, "3") == [_cell_of(frame, 15.0, 8.0)]
    assert not _found(frame, "1") and not _found(frame, "2")


def _beside(left: str, right: str) -> Frame:
    """Draw two marks one column apart, between two others that fix the window."""
    ends = (("a", 0.0, 0.0), ("b", 51.0, 10.0))
    geometry = _draw(_frontier((), marks=ends)).geometry
    assert geometry is not None
    step = 51.0 / geometry.plot_width
    first = 20.5 * step
    return _draw(
        _frontier((), marks=(*ends, (left, first, 5.0), (right, first + step, 5.0)))
    )


def test_two_numbers_never_run_together() -> None:
    # Side by side "1" and "2" would read as row 12.
    frame = _beside("1", "2")

    assert _found(frame, "2") and not _found(frame, "1"), render_text(frame)


def test_a_symbol_may_touch_a_number() -> None:
    frame = _beside("1", "◆")

    assert _found(frame, "1◆"), render_text(frame)


def test_the_selected_point_is_marked_over_the_mark_under_it() -> None:
    frame = _draw(_frontier(marks=(("1", 10.0, 4.0),), selected=(10.0, 4.0)))

    assert _found(frame, "◆") == [_cell_of(frame, 10.0, 4.0)]
    assert not _found(frame, "1")


def test_frontier_spec_orders_curves_then_marks_then_the_selected_point() -> None:
    spec = frontier_spec(
        [("Main curve", "price", _FRONTIER), ("Failed", "benchmark", ())],
        [("1", 12.0, 5.0)],
        (11.0, 6.0),
        x_label="volatility % a year",
        y_label="average return % a year",
    )

    (pane,) = spec.panes
    assert spec.x_axis is XAxis.NUMBER
    assert [(s.label, s.style, s.glyph) for s in pane.series] == [
        ("Main curve", "price", ""),
        ("1", "label", "1"),
        ("selected", "cross", "◆"),
    ]
    assert all(s.ordered for s in pane.series)
    assert spec.notes == ("across: volatility % a year · up: average return % a year",)


def test_frontier_spec_of_nothing_says_there_is_not_enough_data() -> None:
    frame = _draw(_frontier(()))

    assert render_text(frame) == "Frontier not enough data"


def test_legend_names_the_curves_not_the_marks() -> None:
    spec = _frontier(marks=(("1", 12.0, 5.0),), selected=(11.0, 6.0))

    assert legend_text(spec).plain == "● curve 0"


def test_the_readout_of_an_ordered_line_says_no_change() -> None:
    controller = ChartController(_frontier())

    controller.hover(16.0)

    assert controller.readout().text == "16 · curve 0 8.50"


def test_a_full_view_follows_the_points_that_arrive_later() -> None:
    controller = ChartController(_frontier())

    controller.set_spec(_frontier(marks=(("a", 30.0, 2.0),)))

    assert controller.window == Window(10.0, 30.0)


def test_a_zoomed_view_stays_when_points_arrive() -> None:
    longer = tuple((float(x), float(x)) for x in range(10, 21))
    controller = ChartController(_frontier((longer,)))
    controller.zoom(0.5, 10.0)
    zoomed = controller.window

    controller.set_spec(_frontier((longer,), marks=(("a", 30.0, 2.0),)))

    assert controller.window == zoomed


class _ManualView(ChartView):
    """A view whose redraw timer never fires, so a test decides when to flush."""

    REDRAW_INTERVAL = 3600.0


class _Screen(Vertical, can_focus=True):
    """Stands for a screen that keeps the arrow keys while its chart is clicked."""

    BINDINGS: ClassVar[list[BindingType]] = [Binding("right", "move", "Move")]

    def __init__(self, view: ChartView) -> None:
        super().__init__()
        self.view = view
        self.moves = 0

    def compose(self) -> ComposeResult:
        yield self.view

    def action_move(self) -> None:
        self.moves += 1


class _Host(App[None]):
    def __init__(self, view: ChartView) -> None:
        super().__init__()
        self.stand_in = _Screen(view)
        self.clicks: list[float] = []

    def compose(self) -> ComposeResult:
        yield self.stand_in

    def on_chart_view_clicked(self, message: ChartView.Clicked) -> None:
        self.clicks.append(message.x)


@asynccontextmanager
async def _shown(view: ChartView) -> AsyncIterator[tuple[_Host, Pilot[None]]]:
    host = _Host(view)
    async with host.run_test(size=(80, 20)) as pilot:
        view.set_spec(_frontier())
        view.flush()
        await pilot.pause()
        yield host, pilot


def _plot_offset(view: ChartView, share: float) -> tuple[int, int]:
    geometry = view.plot_geometry
    assert geometry is not None
    return geometry.plot_left + int(geometry.plot_width * share), view.plot_top + 2


def _x_under(view: ChartView, column: int) -> float:
    geometry = view.plot_geometry
    assert geometry is not None
    x = geometry.x_at(column)
    assert x is not None
    return x


def _shown_buttons(view: ChartView) -> list[str | None]:
    return [button.id for button in view.query(Button) if button.display]


@pytest.mark.asyncio
async def test_a_click_that_did_not_pan_posts_its_x() -> None:
    view = _ManualView()
    async with _shown(view) as (host, pilot):
        column, row = _plot_offset(view, 0.5)

        await pilot.click(view, offset=(column, row))
        await pilot.pause()

        assert host.clicks == [_x_under(view, column)]
        assert view.controller.pinned_x is not None


@pytest.mark.asyncio
async def test_a_drag_posts_no_click() -> None:
    view = _ManualView()
    async with _shown(view) as (host, pilot):
        column, row = _plot_offset(view, 0.5)

        await pilot.mouse_down(view, offset=(column, row))
        await pilot.hover(view, offset=(column + 10, row))
        await pilot.mouse_up(view, offset=(column + 10, row))
        await pilot.pause()

        assert host.clicks == []


@pytest.mark.asyncio
async def test_a_chart_whose_host_selects_leaves_the_keys_to_the_host() -> None:
    view = _ManualView(host_selects=True)
    async with _shown(view) as (host, pilot):
        column, row = _plot_offset(view, 0.5)

        await pilot.click(view, offset=(column, row))
        await pilot.press("right")
        view.flush()

        assert host.focused is host.stand_in
        assert host.stand_in.moves == 1
        assert host.clicks == [_x_under(view, column)]
        assert view.controller.pinned_x is None
        readout = view.render_line(view.size.height - 1).text.strip()
        assert readout == "click selects  wheel zooms  drag pans"


@pytest.mark.asyncio
async def test_a_number_axis_offers_only_the_whole_range() -> None:
    view = _ManualView()
    async with _shown(view) as (_host, pilot):
        assert _shown_buttons(view) == ["range-MAX"]

        view.set_spec(None, message="computing")
        await pilot.pause()
        assert _shown_buttons(view) == ["range-MAX"]

        days = (739000.0, 739001.0)
        series = Series(SeriesKind.LINE, "f", "price", x=days, y=(1.0, 2.0))
        view.set_spec(ChartSpec((Pane((series,)),)))
        await pilot.pause()
        assert len(_shown_buttons(view)) == 6
