"""The ChartView widget: painting, the crosshair overlay, input and the buttons."""

from __future__ import annotations

import datetime as dt
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from rich.segment import Segment
from rich.style import Style
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui.charts import static_rows as static_rows_module
from fund.tui.charts.controller import RangeKey
from fund.tui.charts.frame import Cell, Frame
from fund.tui.charts.model import ChartSpec, Ohlc, Pane, Series, SeriesKind
from fund.tui.charts.raster import summary_line
from fund.tui.charts.strips import (
    crosshair_glyph,
    frame_strips,
    overlay_column,
    text_strip,
)
from fund.tui.charts.theme import style_for
from fund.tui.charts.widget import ChartView, ToggleSpec

_FIRST_DAY = dt.date(2026, 1, 1).toordinal()
_DAYS = 120
_HINTS = "←/→ move  +/- zoom  0 reset  click pin"
_PLAIN_CROSS = "│┆"
_PINNED_CROSS = "┃┇"


def _spec(days: int = _DAYS, notes: tuple[str, ...] = ()) -> ChartSpec:
    xs = tuple(float(_FIRST_DAY + index) for index in range(days))
    bars = tuple(
        Ohlc(
            100.0 + index,
            103.0 + index,
            98.0 + index,
            101.0 + index + (2.0 if index % 2 else -2.0),
        )
        for index in range(days)
    )
    candles = Series(SeriesKind.CANDLE, "AAPL", "price", x=xs, ohlc=bars)
    volume = Series(
        SeriesKind.BAR,
        "Volume",
        "volume",
        x=xs,
        y=tuple(1_000_000.0 + 10_000.0 * index for index in range(days)),
    )
    return ChartSpec(
        panes=(Pane((candles,), weight=3), Pane((volume,), weight=1, priority=1)),
        title="AAPL",
        notes=notes,
    )


class _ManualView(ChartView):
    """A view whose redraw timer never fires, so a test decides when to flush."""

    REDRAW_INTERVAL = 3600.0


class _Host(App[None]):
    BINDINGS = [Binding("escape", "noted", "Noted")]  # noqa: RUF012

    def __init__(self, view: ChartView) -> None:
        super().__init__()
        self.view = view
        self.ranges: list[RangeKey] = []
        self.toggles: list[tuple[str, bool]] = []
        self.escapes = 0

    def compose(self) -> ComposeResult:
        yield self.view

    def on_chart_view_range_chosen(self, message: ChartView.RangeChosen) -> None:
        self.ranges.append(message.key)

    def on_chart_view_toggle_changed(self, message: ChartView.ToggleChanged) -> None:
        self.toggles.append((message.key, message.on))

    def action_noted(self) -> None:
        self.escapes += 1


@asynccontextmanager
async def _shown(
    spec: ChartSpec | None,
    *,
    size: tuple[int, int] = (80, 20),
    view: ChartView | None = None,
) -> AsyncIterator[tuple[_Host, ChartView, Pilot[None]]]:
    chart = view if view is not None else _ManualView()
    host = _Host(chart)
    async with host.run_test(size=size) as pilot:
        if spec is not None:
            chart.set_spec(spec)
        chart.flush()
        await pilot.pause()
        yield host, chart, pilot


def _lines(view: ChartView) -> list[str]:
    """The widget's own rows: the plot and the readout, never its child buttons."""
    return [view.render_line(y).text for y in range(view.size.height)]


def _screen_lines(host: _Host) -> list[str]:
    """What the compositor paints, buttons included."""
    return [strip.text for strip in host.screen._compositor.render_strips()]


def _event(
    kind: type[events.MouseEvent], view: ChartView, column: int, row: int
) -> events.MouseEvent:
    region = view.content_region
    return kind(
        view,
        column,
        row,
        0,
        0,
        1,
        False,
        False,
        False,
        screen_x=region.x + column,
        screen_y=region.y + row,
    )


def _column(view: ChartView, share: float) -> int:
    geometry = view.plot_geometry
    assert geometry is not None
    return geometry.plot_left + int(geometry.plot_width * share)


def _row(view: ChartView) -> int:
    return view.plot_top + 2


def _width(view: ChartView) -> float:
    window = view.controller.window
    return window.x1 - window.x0


def _style_at(view: ChartView, y: int, column: int) -> Style:
    position = 0
    for segment in view.render_line(y):
        end = position + len(segment.text)
        if position <= column < end:
            return segment.style or Style()
        position = end
    raise AssertionError(f"no cell at column {column}")


def _cross_rows(view: ChartView, glyphs: str, column: int) -> list[int]:
    """Rows where the crosshair overlay sits in ``column`` with one of ``glyphs``.

    The chart itself draws vertical bars (candle wicks), so the glyph alone does not
    tell an overlay from data: the overlay is the cell in reverse video.
    """
    return [
        y
        for y, line in enumerate(_lines(view))
        if len(line) > column
        and line[column] in glyphs
        and _style_at(view, y, column).reverse
    ]


def _pane_rows(view: ChartView) -> int:
    assert view.plot_geometry is not None
    return sum(box.height for box in view.plot_geometry.panes)


def _label(view: ChartView, selector: str) -> str:
    return view.query_one(selector, Button).label.plain


@pytest.mark.asyncio
async def test_hover_shows_the_readout_after_a_flush() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        before = _lines(view)[-1]
        assert before.strip() == _HINTS

        await pilot.hover(view, offset=(_column(view, 0.5), _row(view)))

        assert _lines(view)[-1] == before
        view.flush()
        readout = _lines(view)[-1]
        assert "click pin" not in readout
        assert "2026-" in readout
        assert any(glyph in readout for glyph in "▲▼■")


@pytest.mark.asyncio
async def test_wheel_zooms_in_about_the_pointer() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        before = view.controller.window
        column = _column(view, 0.25)
        pointer = view.plot_geometry.x_at(column)
        share = (pointer - before.x0) / _width(view)

        view.post_message(_event(events.MouseScrollUp, view, column, _row(view)))
        await pilot.pause()
        view.flush()

        after = view.controller.window
        assert _width(view) == pytest.approx((before.x1 - before.x0) * 0.8)
        assert (pointer - after.x0) / _width(view) == pytest.approx(share)


@pytest.mark.asyncio
async def test_wheel_down_zooms_out() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        narrow = _width(view)
        column = _column(view, 0.5)

        view.post_message(_event(events.MouseScrollDown, view, column, _row(view)))
        await pilot.pause()
        view.flush()

        assert _width(view) == pytest.approx(narrow * 1.25)


@pytest.mark.asyncio
async def test_drag_pans_the_window() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        view.flush()
        before = view.controller.window
        per_column = _width(view) / view.plot_geometry.plot_width
        start, row = _column(view, 0.6), _row(view)

        await pilot.mouse_down(view, offset=(start, row))
        await pilot.hover(view, offset=(start + 10, row))
        await pilot.mouse_up(view, offset=(start + 10, row))
        view.flush()

        after = view.controller.window
        assert after.x1 - after.x0 == pytest.approx(before.x1 - before.x0)
        assert before.x0 - after.x0 == pytest.approx(10 * per_column)
        assert view.controller.pinned_x is None


@pytest.mark.asyncio
async def test_a_one_column_wobble_is_a_click_not_a_drag() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        window = view.controller.window
        start, row = _column(view, 0.5), _row(view)

        await pilot.mouse_down(view, offset=(start, row))
        await pilot.hover(view, offset=(start + 1, row))
        await pilot.mouse_up(view, offset=(start + 1, row))

        assert view.controller.window == window
        assert view.controller.pinned_x is not None


@pytest.mark.asyncio
async def test_click_pins_and_a_second_click_unpins() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column, row = _column(view, 0.5), _row(view)

        await pilot.click(view, offset=(column, row))
        view.flush()
        assert view.controller.pinned_x is not None
        assert _cross_rows(view, _PINNED_CROSS, column)

        await pilot.click(view, offset=(column, row))
        view.flush()
        assert view.controller.pinned_x is None
        assert not _cross_rows(view, _PINNED_CROSS, column)


@pytest.mark.asyncio
async def test_keys_step_the_crosshair_zoom_and_reset() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        view.focus()
        full = view.controller.window

        await pilot.press("left")
        first = view.controller.pinned_x
        assert first is not None
        await pilot.press("left")
        assert view.controller.pinned_x < first
        await pilot.press("right")
        assert view.controller.pinned_x == first

        await pilot.press("plus")
        assert _width(view) == pytest.approx((full.x1 - full.x0) * 0.8)
        await pilot.press("minus")
        assert _width(view) == pytest.approx(full.x1 - full.x0)
        await pilot.press("equals_sign")
        assert _width(view) < full.x1 - full.x0
        await pilot.press("0")
        assert view.controller.window == full

        await pilot.press("escape")
        assert view.controller.pinned_x is None


@pytest.mark.asyncio
async def test_escape_goes_on_to_the_app_unless_a_point_is_pinned() -> None:
    async with _shown(_spec()) as (host, view, pilot):
        view.focus()

        await pilot.press("escape")
        assert host.escapes == 1

        await pilot.press("left")
        await pilot.press("escape")
        assert host.escapes == 1
        assert view.controller.pinned_x is None


@pytest.mark.asyncio
async def test_range_button_sets_the_range_marks_it_active_and_posts_range_chosen() -> (
    None
):
    async with _shown(_spec()) as (host, view, pilot):
        assert _label(view, "#range-MAX").startswith("●")

        await pilot.click("#range-3M")
        await pilot.pause()

        assert _width(view) == pytest.approx(91)
        assert host.ranges == [RangeKey.M3]
        assert _label(view, "#range-3M").startswith("●")
        assert not _label(view, "#range-MAX").startswith("●")
        assert view.query_one("#range-3M").has_class("range-active")
        assert not view.query_one("#range-MAX").has_class("range-active")


@pytest.mark.asyncio
async def test_a_second_click_on_the_same_range_button_is_not_swallowed() -> None:
    async with _shown(_spec()) as (host, _view, pilot):
        await pilot.click("#range-1M")
        await pilot.click("#range-1M")

        assert host.ranges == [RangeKey.M1, RangeKey.M1]


@pytest.mark.asyncio
async def test_show_range_applies_and_marks_a_range_without_telling_the_host() -> None:
    async with _shown(_spec()) as (host, view, pilot):
        view.show_range(RangeKey.M3)
        await pilot.pause()

        assert _width(view) == pytest.approx(91)
        assert _label(view, "#range-3M").startswith("●")
        assert not _label(view, "#range-MAX").startswith("●")
        assert host.ranges == []


@pytest.mark.asyncio
async def test_zooming_clears_the_range_mark() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        view.focus()

        await pilot.press("plus")

        assert not _label(view, "#range-3M").startswith("●")
        assert not view.query_one("#range-3M").has_class("range-active")


@pytest.mark.asyncio
async def test_max_button_resets_the_pin_and_the_window() -> None:
    async with _shown(_spec()) as (host, view, pilot):
        full = view.controller.window
        await pilot.click("#range-1M")
        await pilot.click(view, offset=(_column(view, 0.5), _row(view)))
        assert view.controller.pinned_x is not None

        await pilot.click("#range-MAX")

        assert view.controller.window == full
        assert view.controller.pinned_x is None
        assert host.ranges == [RangeKey.M1, RangeKey.MAX]


@pytest.mark.asyncio
async def test_toggle_button_posts_toggle_changed() -> None:
    async with _shown(_spec()) as (host, view, pilot):
        view.set_toggles(
            [
                ToggleSpec("Volume", "Volume", True),
                ToggleSpec("bench", "Benchmark", False),
            ]
        )
        await pilot.pause()
        buttons = list(view.query(".chart-toggle").results(Button))
        assert [b.label.plain for b in buttons] == ["● Volume", "○ Benchmark"]

        await pilot.click(buttons[0])
        view.flush()
        await pilot.click(buttons[1])

        assert host.toggles == [("Volume", False), ("bench", True)]
        assert view.controller.hidden == frozenset({"Volume"})
        assert [b.label.plain for b in buttons] == ["○ Volume", "● Benchmark"]
        assert len(view.plot_geometry.panes) == 1


@pytest.mark.asyncio
async def test_a_toggle_that_starts_off_hides_its_series() -> None:
    async with _shown(_spec()) as (_host, view, _pilot):
        view.set_toggles([ToggleSpec("Volume", "Volume", False)])
        view.flush()

        assert view.controller.hidden == frozenset({"Volume"})
        assert len(view.plot_geometry.panes) == 1


@pytest.mark.asyncio
async def test_toggles_set_before_the_view_is_mounted_are_shown() -> None:
    view = _ManualView()
    view.set_toggles([ToggleSpec("Volume", "Volume", True)])
    async with _shown(_spec(), view=view) as (host, chart, _pilot):
        assert chart.plot_top == 2
        assert "● Volume" in _screen_lines(host)[1]


@pytest.mark.asyncio
async def test_the_toggle_row_takes_a_row_only_while_toggles_are_set() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        assert view.plot_top == 1
        without = _pane_rows(view)

        view.set_toggles([ToggleSpec("Volume", "Volume", True)])
        await pilot.pause()
        view.flush()
        assert view.plot_top == 2
        assert _pane_rows(view) == without - 1

        view.set_toggles([])
        await pilot.pause()
        view.flush()
        assert view.plot_top == 1
        assert _pane_rows(view) == without


@pytest.mark.asyncio
async def test_a_hostile_toggle_label_is_drawn_as_plain_text() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        view.set_toggles([ToggleSpec("k", "[red]Bench[/red]\x1b[2J\nx", True)])
        await pilot.pause()

        label = next(iter(view.query(".chart-toggle").results(Button))).label.plain

        assert "[red]Bench[/red]" in label
        assert "\x1b" not in label
        assert "\n" not in label


@pytest.mark.asyncio
async def test_none_spec_shows_the_message_cleaned_with_markup_off() -> None:
    async with _shown(None) as (_host, view, _pilot):
        view.set_spec(None, message="[red]No[/red] bars\x1b[31m\nfor today")
        view.flush()

        lines = _lines(view)
        text = "\n".join(lines)
        assert "[red]No[/red] bars" in text
        assert "\x1b" not in text
        shown = [line for line in lines if "No" in line]
        assert len(shown) == 1
        left = len(shown[0]) - len(shown[0].lstrip())
        right = len(shown[0]) - len(shown[0].rstrip())
        assert abs(left - right) <= 1
        plot_rows = view.size.height - view.plot_top - 1
        expected = view.plot_top + (plot_rows - 1) // 2
        assert abs(lines.index(shown[0]) - expected) <= 1
        assert lines[-1].strip() == ""


@pytest.mark.asyncio
async def test_a_spec_after_a_message_brings_the_chart_back() -> None:
    async with _shown(_spec()) as (_host, view, _pilot):
        view.set_spec(None, message="loading")
        view.flush()
        assert view.plot_geometry is None

        view.set_spec(_spec())
        view.flush()

        assert view.plot_geometry is not None
        assert "loading" not in "\n".join(_lines(view))
        assert _width(view) > 0


@pytest.mark.asyncio
async def test_mouse_flood_repaints_at_most_once_per_interval() -> None:
    async with _shown(_spec()) as (_host, view, _pilot):
        before = view.paint_count
        row = _row(view)
        for index in range(2000):
            column = _column(view, 0.2) + index % 30
            view.on_mouse_move(_event(events.MouseMove, view, column, row))

        view.flush()
        view.flush()

        assert view.paint_count - before == 1


@pytest.mark.asyncio
async def test_the_redraw_timer_flushes_without_a_call() -> None:
    async with _shown(_spec(), view=ChartView()) as (_host, view, pilot):
        before = view.paint_count

        column = _column(view, 0.5)
        view.on_mouse_move(_event(events.MouseMove, view, column, _row(view)))
        await pilot.pause(0.2)

        assert view.paint_count > before
        assert "click pin" not in _lines(view)[-1]


@pytest.mark.asyncio
async def test_flush_does_nothing_when_nothing_changed() -> None:
    async with _shown(_spec()) as (_host, view, _pilot):
        view.flush()
        count = view.paint_count

        view.flush()

        assert view.paint_count == count


@pytest.mark.asyncio
async def test_hover_and_pin_never_render_the_chart_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    real = static_rows_module.render

    def counting(*args: object) -> Frame:
        calls.append(args)
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(static_rows_module, "render", counting)
    async with _shown(_spec()) as (_host, view, pilot):
        built = len(calls)
        for share in (0.1, 0.4, 0.8):
            column = _column(view, share)
            view.on_mouse_move(_event(events.MouseMove, view, column, _row(view)))
            view.flush()
        await pilot.click(view, offset=(_column(view, 0.5), _row(view)))
        view.flush()
        assert len(calls) == built

        await pilot.click("#range-3M")
        view.flush()
        assert len(calls) == built + 1


@pytest.mark.asyncio
async def test_hover_repaints_through_the_styles_cache() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        region = view.size.region
        stale = [strip.text for strip in view.render_lines(region)]
        column = _column(view, 0.5)

        await pilot.hover(view, offset=(column, _row(view)))
        view.flush()
        fresh = [strip.text for strip in view.render_lines(region)]

        assert fresh != stale
        assert any(line[column] in _PLAIN_CROSS for line in fresh[:-1])
        assert "click pin" not in fresh[-1]


@pytest.mark.asyncio
async def test_resize_to_1x1_and_below_the_floor_while_pinned_does_not_raise() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click(view, offset=(_column(view, 0.5), _row(view)))
        assert view.controller.pinned_x is not None

        for size in ((1, 1), (10, 3), (23, 5), (30, 6), (80, 2), (80, 20)):
            await pilot.resize_terminal(*size)
            view.flush()
            for y in range(max(view.size.height, 1)):
                view.render_line(y)

        assert view.plot_geometry is not None


@pytest.mark.asyncio
async def test_summary_line_is_shown_below_the_floor() -> None:
    spec = _spec(notes=("prices delayed",))
    async with _shown(spec, size=(20, 8)) as (_host, view, pilot):
        window = view.controller.window
        body = [line.strip() for line in _lines(view)[view.plot_top : -1]]

        assert view.plot_geometry is None
        wrapped = " ".join(line for line in body if line)
        assert wrapped.startswith(summary_line(spec, window))
        assert wrapped.endswith("prices delayed")

        await pilot.hover(view, offset=(5, _row(view)))
        view.flush()
        assert _lines(view)[-1].startswith(_HINTS[:8])
        assert not _cross_rows(view, _PLAIN_CROSS + _PINNED_CROSS, 5)


@pytest.mark.asyncio
async def test_notes_show_once_under_a_chart_on_a_dim_row() -> None:
    async with _shown(_spec(notes=("prices delayed",))) as (_host, view, _pilot):
        lines = _lines(view)
        rows = [y for y, line in enumerate(lines) if "prices delayed" in line]

        assert len(rows) == 1
        column = lines[rows[0]].index("prices")
        assert _style_at(view, rows[0], column).dim is True


@pytest.mark.asyncio
async def test_crosshair_is_not_colour_only() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        plain = _lines(view)
        column = _column(view, 0.5)

        await pilot.hover(view, offset=(column, _row(view)))
        view.flush()
        hovered = _lines(view)

        marked = _cross_rows(view, _PLAIN_CROSS, column)
        assert marked
        assert any(plain[y][column] != hovered[y][column] for y in marked)
        for y in marked:
            assert hovered[y][:column] == plain[y][:column]
            assert hovered[y][column + 1 :] == plain[y][column + 1 :]
            assert _style_at(view, y, column).reverse is True
        assert "┆" in {hovered[y][column] for y in marked}


@pytest.mark.asyncio
async def test_the_crosshair_covers_the_panes_and_nothing_else() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column = _column(view, 0.5)
        await pilot.hover(view, offset=(column, _row(view)))
        view.flush()

        boxes = view.plot_geometry.panes
        rows = {
            view.plot_top + row
            for box in boxes
            for row in range(box.top, box.top + box.height)
        }

        assert set(_cross_rows(view, _PLAIN_CROSS, column)) == rows


@pytest.mark.asyncio
async def test_a_pinned_point_wins_over_the_hover() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        pinned_column, hover_column = _column(view, 0.3), _column(view, 0.7)
        await pilot.click(view, offset=(pinned_column, _row(view)))

        await pilot.hover(view, offset=(hover_column, _row(view)))
        view.flush()

        assert _cross_rows(view, _PINNED_CROSS, pinned_column)
        assert not _cross_rows(view, _PLAIN_CROSS, hover_column)
        assert _lines(view)[-1].strip().startswith("2026-")


@pytest.mark.asyncio
async def test_pinned_point_outside_the_window_has_no_crosshair_and_says_so() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column = _column(view, 0.1)
        await pilot.click(view, offset=(column, _row(view)))

        await pilot.click("#range-1M")
        view.flush()

        assert view.controller.pinned_x is not None
        assert not _cross_rows(view, _PINNED_CROSS + _PLAIN_CROSS, column)
        readout = _lines(view)[-1].strip()
        assert readout.startswith("pinned, outside the window")
        assert "2026-" in readout


@pytest.mark.asyncio
async def test_hover_outside_the_plot_clears_the_crosshair() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column = _column(view, 0.5)
        await pilot.hover(view, offset=(column, _row(view)))
        view.flush()
        assert _cross_rows(view, _PLAIN_CROSS, column)

        await pilot.hover(view, offset=(0, _row(view)))
        view.flush()

        assert view.controller.hover_x is None
        assert not _cross_rows(view, _PLAIN_CROSS, column)
        assert _lines(view)[-1].strip() == _HINTS


@pytest.mark.asyncio
async def test_leaving_the_widget_forgets_the_hover_but_not_during_a_drag() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column, row = _column(view, 0.5), _row(view)
        await pilot.hover(view, offset=(column, row))
        assert view.controller.hover_x is not None

        view.post_message(events.Leave(view))
        await pilot.pause()
        assert view.controller.hover_x is None

        await pilot.mouse_down(view, offset=(column, row))
        view.controller.hover(view.plot_geometry.x_at(column))
        view.post_message(events.Leave(view))
        await pilot.pause()
        assert view.controller.hover_x is not None
        await pilot.mouse_up(view, offset=(column, row))


@pytest.mark.asyncio
async def test_losing_the_mouse_capture_ends_the_drag() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        column, row = _column(view, 0.5), _row(view)
        await pilot.mouse_down(view, offset=(column, row))
        window = view.controller.window

        view.release_mouse()
        await pilot.pause()
        view.on_mouse_move(_event(events.MouseMove, view, column + 9, row))

        assert view.controller.window == window


@pytest.mark.asyncio
async def test_a_drag_survives_a_resize_below_the_floor() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        window = view.controller.window
        start, row = _column(view, 0.5), _row(view)
        await pilot.mouse_down(view, offset=(start, row))

        await pilot.resize_terminal(20, 8)
        view.flush()
        view.on_mouse_move(_event(events.MouseMove, view, start + 5, row))
        view.on_mouse_up(_event(events.MouseUp, view, start + 5, row))

        assert view.plot_geometry is None
        assert view.controller.window == window


@pytest.mark.asyncio
async def test_a_button_that_is_not_the_charts_is_left_alone() -> None:
    async with _shown(_spec()) as (host, view, pilot):
        view.on_button_pressed(Button.Pressed(Button("elsewhere")))
        await pilot.pause()

        assert host.ranges == []
        assert host.toggles == []


@pytest.mark.asyncio
async def test_a_new_spec_keeps_the_window_the_user_zoomed_to() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        view.focus()
        await pilot.press("plus")
        window = view.controller.window

        view.set_spec(_spec())
        await pilot.pause()

        assert view.controller.window == window
        assert not _label(view, "#range-3M").startswith("●")
        assert not _label(view, "#range-MAX").startswith("●")


@pytest.mark.asyncio
async def test_a_new_spec_keeps_the_range_the_user_chose() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        window = view.controller.window

        view.set_spec(_spec())
        await pilot.pause()

        assert view.controller.window == window
        assert _label(view, "#range-3M").startswith("●")


@pytest.mark.asyncio
async def test_the_first_spec_after_a_message_marks_the_whole_range() -> None:
    async with _shown(_spec()) as (_host, view, pilot):
        await pilot.click("#range-3M")
        view.focus()
        await pilot.press("plus")
        view.set_spec(None, message="loading")

        view.set_spec(_spec())
        await pilot.pause()
        view.flush()

        assert _label(view, "#range-MAX").startswith("●")
        assert view.query_one("#range-MAX").has_class("range-active")


@pytest.mark.asyncio
async def test_size_80x20_leaves_room_for_buttons_plot_and_readout() -> None:
    async with _shown(_spec()) as (host, view, _pilot):
        lines = _screen_lines(host)

        assert (view.size.width, view.size.height) == (80, 20)
        assert len(lines) == 20
        assert all(label in lines[0] for label in ("1M", "3M", "6M", "1Y", "5Y", "MAX"))
        assert "● MAX" in lines[0]
        assert view.plot_top == 1
        boxes = view.plot_geometry.panes
        assert boxes[0].top == 0
        assert sum(box.height for box in boxes) == 17
        assert lines[18].strip() != ""
        assert all(len(line) == 80 for line in lines)
        assert lines[19].strip() == _HINTS


def test_frame_strips_merge_runs_of_one_style() -> None:
    frame = Frame(
        (
            (
                Cell("a", "up"),
                Cell("b", "up"),
                Cell("c"),
                Cell("d", "up"),
                Cell("e", "up"),
            ),
            (),
        ),
        None,
    )

    first, second = frame_strips(frame)

    assert [segment.text for segment in first] == ["ab", "c", "de"]
    assert [segment.style for segment in first] == [
        style_for("up"),
        style_for(""),
        style_for("up"),
    ]
    runs = list(first)
    assert runs[0].style is runs[2].style
    assert second.text == ""


def test_a_style_per_cell_costs_a_segment_per_run_and_two_style_objects() -> None:
    row = tuple(Cell("x", "up" if index % 2 else "down") for index in range(80))

    (strip,) = frame_strips(Frame((row,), None))

    assert len(list(strip)) == 80
    assert len({id(segment.style) for segment in strip}) == 2
    assert all(isinstance(segment, Segment) for segment in strip)


def test_text_with_no_width_to_draw_in_is_an_empty_strip() -> None:
    assert text_strip("abc", 0, Style()).text == ""


def test_overlay_column_replaces_one_cell_and_keeps_the_rest() -> None:
    (strip,) = frame_strips(
        Frame(((Cell("a", "up"), Cell("b", "up"), Cell("c", "down")),), None)
    )

    marked = overlay_column(strip, 1, "│")

    assert marked.text == "a│c"
    assert marked.cell_length == 3
    assert [segment.text for segment in marked] == ["a", "│", "c"]
    assert list(marked)[1].style.reverse is True


@pytest.mark.parametrize("column", [-1, 3, 99])
def test_overlay_column_outside_the_strip_changes_nothing(column: int) -> None:
    (strip,) = frame_strips(Frame(((Cell("a"), Cell("b"), Cell("c")),), None))

    assert overlay_column(strip, column, "│") is strip


@pytest.mark.parametrize(
    ("char", "pinned", "expected"),
    [("█", False, "│"), (" ", False, "┆"), ("█", True, "┃"), (" ", True, "┇")],
)
def test_crosshair_glyphs_tell_hover_from_pin_and_data_from_blank(
    char: str, pinned: bool, expected: str
) -> None:
    assert crosshair_glyph(char, pinned) == expected
