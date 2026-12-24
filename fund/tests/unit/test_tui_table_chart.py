"""Charting one column of the table open in the TABLE grid.

The tests patch an in-memory ``FakeTableReader`` in for the real reader and run the
shell under Textual's headless pilot, as ``test_tui_table`` does. The chart replaces the
grid in its panel and ``Back to grid`` returns it; a read that is refused, fails or
finds nothing leaves the grid on screen with the reason.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

import pytest
from _table_fakes import FakeTable, FakeTableReader
from _table_tool_helpers import SERIES, filter_to_the_instrument, series_table
from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TablePage,
)
from test_tui import _screen_lines
from test_tui_table import (
    _NARROW,
    _SIZE,
    _WAIT_SECONDS,
    _disabled,
    _grid,
    _open_grid,
    _open_list,
    _page_requests,
    _patch_reader,
    _press,
    _select_rows,
    _settle,
    _until,
)
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``table_env``)
from textual.pilot import Pilot
from textual.widgets import Select

from fund.tui._views.table import TableView
from fund.tui._views.table_chart import BACK_ID, COLUMN_ID, ChartPane
from fund.tui._views.table_tools import OFF_CLASS
from fund.tui.app import ShellApp

_CHART = "#table-chart"
_BACK_TO_GRID = f"#{BACK_ID}"
_PICKER = f"#{COLUMN_ID}"
_BODY = "#table-grid-body"
_PANE = "#table-chart-pane"
_HEADING = "#table-chart-heading"
_TABLES_BUTTON = "#table-back"
_EXPORT = "#table-export"
_LOGGER = "fund.tui.views"
_FORTY = 40
_MANY_ROWS = CHART_ROW_LIMIT + 200
_MIN_PLOT_ROWS = 8
_FILTER_ARGUMENT = "instrument_id first"


@pytest.fixture
def table_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _chart_requests(fake: FakeTableReader) -> list[PageRequest]:
    return [r for r in _page_requests(fake) if r.limit == CHART_ROW_LIMIT]


def _pane(view: TableView) -> ChartPane:
    return view.query_one(_PANE, ChartPane)


def _plotted_days(view: TableView) -> tuple[float, ...]:
    spec = _pane(view).chart_view.controller.spec
    return spec.panes[0].series[0].x


def _plotted_values(view: TableView) -> tuple[float | None, ...]:
    return _pane(view).chart_view.controller.spec.panes[0].series[0].y


async def _open_series(
    app: ShellApp,
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    table: FakeTable | None = None,
    reader: FakeTableReader | None = None,
) -> tuple[TableView, FakeTableReader]:
    """Open the series table in the grid, filtered to its one instrument."""
    fake = reader or FakeTableReader([table or series_table(_FORTY)])
    _patch_reader(monkeypatch, fake)
    view = await _open_grid(app, pilot, SERIES)
    await filter_to_the_instrument(view, pilot, fake)
    return view, fake


async def _chart(app: ShellApp, pilot: Pilot, view: TableView) -> None:
    await _press(app, pilot, _CHART)
    await _until(pilot, lambda: _pane(view).is_open)
    await pilot.pause()


@pytest.mark.asyncio
async def test_chart_button_is_off_with_the_reason_until_filtered(
    table_env, monkeypatch
) -> None:
    fake = FakeTableReader([series_table(_FORTY)])
    _patch_reader(monkeypatch, fake)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot, SERIES)
        button = view.query_one(_CHART)

        assert button.has_class(OFF_CLASS)
        # A disabled button gets no click, so it stays clickable and only looks off.
        assert button.disabled is False
        assert str(button.tooltip) == f"filter {_FILTER_ARGUMENT}"

        await pilot.click(_CHART)
        await pilot.pause()

        assert view.status_text == f"filter {_FILTER_ARGUMENT}"
        assert _pane(view).is_open is False
        assert view.query_one(_BODY).display is True
        assert _chart_requests(fake) == []

        await filter_to_the_instrument(view, pilot, fake)

        assert not button.has_class(OFF_CLASS)
        assert "instrument_id" not in str(button.tooltip)


@pytest.mark.asyncio
async def test_chart_replaces_the_grid_and_back_returns(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        before = view.status_text

        await _chart(app, pilot, view)

        assert view.query_one(_BODY).display is False
        assert view.query_one(_PANE).display is True
        assert len(_plotted_days(view)) == _FORTY
        assert _plotted_values(view)[0] == 100.0
        assert _plotted_values(view)[-1] == 139.0
        assert _pane(view).heading_text == f"{SERIES}.close"
        assert _pane(view).heading_text in "\n".join(_screen_lines(app))
        assert view.query_one(_PICKER, Select).value == "close"
        (request,) = _chart_requests(fake)
        assert request.columns == ("date", "close")
        assert (request.sort, request.direction) == ("date", SortDirection.DESC)

        await pilot.click(_BACK_TO_GRID)
        await pilot.pause()

        assert view.query_one(_BODY).display is True
        assert view.query_one(_PANE).display is False
        assert view.screen_name == "grid"
        assert view.status_text == before
        assert app.focused is _grid(view)


@pytest.mark.asyncio
async def test_chart_reads_at_most_5000_rows(table_env, monkeypatch) -> None:
    table = series_table(_MANY_ROWS)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch, table)

        await _chart(app, pilot, view)

        (request,) = _chart_requests(fake)
        assert request.limit == CHART_ROW_LIMIT
        assert request.after is None
        days = _plotted_days(view)
        assert len(days) == CHART_ROW_LIMIT
        # The newest rows are kept, oldest first.
        assert (
            days[-1] == (dt.date(2026, 1, 1) + dt.timedelta(_MANY_ROWS - 1)).toordinal()
        )
        assert days == tuple(sorted(days))
        assert days[0] == days[-1] - (CHART_ROW_LIMIT - 1)
        assert _pane(view).heading_text == f"{SERIES}.close  newest 5,000 rows"


@pytest.mark.asyncio
async def test_a_chart_that_holds_every_row_has_no_cut_note(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)

        await _chart(app, pilot, view)

        assert "newest" not in _pane(view).heading_text


@pytest.mark.asyncio
async def test_a_row_with_no_value_is_left_out_of_the_chart(
    table_env, monkeypatch
) -> None:
    table = series_table(
        _FORTY,
        nullable_close=True,
        close=lambda n: None if n % 2 else Decimal(n),
    )
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, table)

        await _chart(app, pilot, view)

        assert len(_plotted_days(view)) == _FORTY // 2


@pytest.mark.asyncio
async def test_the_picker_lists_the_numeric_columns_and_reads_again(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        await _chart(app, pilot, view)
        picker = view.query_one(_PICKER, Select)

        assert _select_rows(picker) == ["close", "volume"]

        picker.value = "volume"
        await _until(pilot, lambda: len(_chart_requests(fake)) == 2)
        await _settle(app, pilot)

        assert _chart_requests(fake)[-1].columns == ("date", "volume")
        assert _pane(view).heading_text == f"{SERIES}.volume"
        assert _plotted_values(view)[0] == 1_000.0
        assert (
            _pane(view).chart_view.controller.spec.panes[0].title == f"{SERIES}.volume"
        )


@pytest.mark.asyncio
async def test_a_chart_opens_on_the_column_last_picked(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        await _chart(app, pilot, view)
        view.query_one(_PICKER, Select).value = "volume"
        await _until(pilot, lambda: len(_chart_requests(fake)) == 2)
        await _settle(app, pilot)
        await pilot.click(_BACK_TO_GRID)
        await pilot.pause()

        await _chart(app, pilot, view)

        assert _chart_requests(fake)[-1].columns == ("date", "volume")
        assert view.query_one(_PICKER, Select).value == "volume"


@pytest.mark.asyncio
async def test_the_g_key_charts_and_escape_returns_to_the_grid(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)
        view.grid.focus_table()

        await pilot.press("g")
        await _until(pilot, lambda: _pane(view).is_open)
        await pilot.pause()

        assert view.query_one(_BODY).display is False

        view.grid.action_back()
        await pilot.pause()

        assert view.screen_name == "grid"
        assert view.query_one(_BODY).display is True
        assert _pane(view).is_open is False


@pytest.mark.asyncio
async def test_a_refused_chart_read_keeps_the_grid_and_says_why(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        fake.refusal = (Refusal.WOULD_SCAN, "that read would scan the table")

        await _press(app, pilot, _CHART)

        assert view.status_text == "that read would scan the table"
        assert view.query_one(_BODY).display is True
        assert _pane(view).is_open is False


@pytest.mark.asyncio
async def test_a_failed_chart_read_keeps_the_grid_logs_and_can_be_retried(
    table_env, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        fake.error = ConnectionError("down")

        await _press(app, pilot, _CHART)

        assert view.status_text == (
            f"Could not read the chart of {SERIES}.close (ConnectionError). "
            "Press Chart to try again."
        )
        assert _pane(view).is_open is False
        assert [r.getMessage() for r in caplog.records if r.name == _LOGGER] == [
            f"table {SERIES} chart read failed: ConnectionError: down"
        ]

        fake.error = None
        await _chart(app, pilot, view)

        assert len(_plotted_days(view)) == _FORTY


@pytest.mark.asyncio
async def test_a_chart_with_no_values_says_so_and_stays_on_the_grid(
    table_env, monkeypatch
) -> None:
    table = series_table(_FORTY, nullable_close=True, close=lambda n: None)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, table)

        await _press(app, pilot, _CHART)

        assert view.status_text == "no values to chart"
        assert _pane(view).is_open is False
        assert view.query_one(_BODY).display is True


@pytest.mark.asyncio
async def test_a_failed_read_after_a_column_change_says_so_in_the_chart(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(app, pilot, monkeypatch)
        await _chart(app, pilot, view)
        fake.refusal = (Refusal.TIMED_OUT, "the read took too long")

        view.query_one(_PICKER, Select).value = "volume"
        await _until(pilot, lambda: len(_chart_requests(fake)) == 2)
        await _settle(app, pilot)

        assert _pane(view).is_open is True
        assert _pane(view).heading_text == f"{SERIES}.volume"
        assert view.status_text == "the read took too long"


class _BlockedChartReader(FakeTableReader):
    """Answers the chart's read only when the test lets it."""

    def __init__(self, tables: Sequence[FakeTable]) -> None:
        super().__init__(tables)
        self.entered = threading.Event()
        self.release = threading.Event()

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        if request.limit == CHART_ROW_LIMIT:
            self.entered.set()
            assert self.release.wait(_WAIT_SECONDS), "the test never released the read"
        return super().read_page(detail, request)


@pytest.mark.asyncio
async def test_a_late_chart_for_a_closed_table_is_dropped(
    table_env, monkeypatch
) -> None:
    slow = _BlockedChartReader([series_table(_FORTY)])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=slow)
        delivered: list[int] = []
        apply = _pane(view)._apply

        def spy(result: Any) -> None:
            delivered.append(result.request)
            apply(result)

        monkeypatch.setattr(_pane(view), "_apply", spy)
        await pilot.click(_CHART)
        await _until(pilot, slow.entered.is_set)

        await pilot.click(_TABLES_BUTTON)
        slow.release.set()
        await _until(pilot, lambda: len(delivered) == 1)
        await _settle(app, pilot)

        assert view.screen_name == "list"
        assert _pane(view).is_open is False
        assert view.query_one(_PANE).display is False


@pytest.mark.asyncio
async def test_a_page_read_started_after_the_chart_drops_its_answer(
    table_env, monkeypatch
) -> None:
    slow = _BlockedChartReader([series_table(_FORTY)])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=slow)
        await pilot.click(_CHART)
        await _until(pilot, slow.entered.is_set)

        view.grid.action_reload()
        slow.release.set()
        await _settle(app, pilot)

        assert _pane(view).is_open is False
        assert view.query_one(_BODY).display is True
        assert view.status_text == f"{_FORTY} rows"
        assert len(_chart_requests(slow)) == 1


@pytest.mark.asyncio
async def test_the_toolbar_and_the_chart_fit_80x24(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)
        screen = app.screen.region
        controls = (_TABLES_BUTTON, "#table-prev", "#table-next", _CHART, _EXPORT)
        for selector in controls:
            region = view.query_one(selector).region
            assert region.width > 0, selector
            assert screen.contains_region(region), selector
        # Every control of the toolbar stays on one line.
        assert len({view.query_one(s).region.y for s in controls}) == 1

        await _chart(app, pilot, view)

        for selector in (_BACK_TO_GRID, _PICKER, _HEADING):
            region = view.query_one(selector).region
            assert region.width > 0, selector
            assert screen.contains_region(region), selector
        plot = _pane(view).chart_view.region
        assert screen.contains_region(plot)
        assert plot.height >= _MIN_PLOT_ROWS


@pytest.mark.asyncio
async def test_the_chart_looks_right_at_120x40(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)

        await _chart(app, pilot, view)

        shown = "\n".join(_screen_lines(app))
        assert "Back to grid" in shown
        assert f"{SERIES}.close" in shown


@pytest.mark.asyncio
async def test_the_export_button_is_off_until_a_table_is_described(
    table_env, monkeypatch
) -> None:
    fake = FakeTableReader([series_table(_FORTY)])
    _patch_reader(monkeypatch, fake)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _disabled(view, _CHART) is True
        assert _disabled(view, _EXPORT) is True
