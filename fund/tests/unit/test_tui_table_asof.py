"""How current a table is, and what an empty grid says, in the TABLE grid's header.

The date is read once the first page is on screen, on a worker, through the same
``FakeTableReader`` the grid uses. ``price_history`` supplies the newest trading session
a daily table is measured against.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
from collections.abc import Sequence

import pytest
from _table_fakes import FakeTable, FakeTableReader, make_table, price_history_table
from _table_tool_helpers import SERIES, series_table
from portopt_db.table_browser import (
    ColumnKind,
    FilterOp,
    TableDetail,
)
from test_tui import _screen_lines
from test_tui_table import (
    _BARS,
    _GRID,
    _GRID_HEADER,
    _HEADER_ROWS,
    _NARROW,
    _PAGE,
    _SIZE,
    _WAIT_SECONDS,
    _apply_filter,
    _bars,
    _calls,
    _click_header,
    _click_row,
    _grid_rows,
    _open_grid,
    _open_list,
    _page_requests,
    _patch_reader,
    _press,
    _settle,
    _until,
    _until_read,
)
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``table_env``)
from textual.pilot import Pilot

from fund import observe
from fund.tui._views.table import TableView
from fund.tui._views.table_asof import as_of_text, header_rows
from fund.tui.app import ShellApp

_LOGGER = "fund.tui.views"
_TABLES_BUTTON = "#table-back"
_NEXT = "#table-next"
_NEWEST_BAR = dt.date(2026, 12, 11)
_BARS_BEFORE_STALE = observe.TABLE_STALE_DAYS
_FOUR_MONTHS = 120


@pytest.fixture
def table_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _dated_until(latest: dt.date, *, daily: bool, days: int = _PAGE) -> FakeTable:
    """A ``series`` table whose newest row is dated ``latest``."""
    first = latest - dt.timedelta(days=days - 1)
    return series_table(days, first_day=first, daily=daily)


async def _open(
    app: ShellApp,
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    *tables: FakeTable,
    key: str = SERIES,
    reader: FakeTableReader | None = None,
) -> tuple[TableView, FakeTableReader]:
    fake = reader or FakeTableReader([price_history_table(_NEWEST_BAR), *tables])
    _patch_reader(monkeypatch, fake)
    view = await _open_grid(app, pilot, key)
    return view, fake


def _has_date(view: TableView) -> bool:
    return "latest" in view.header_text


def _asof(latest: dt.date | None, session: dt.date | None, *, stale: bool):
    return observe.TableAsOf(latest=latest, session_date=session, stale=stale)


def test_a_current_table_shows_its_latest_date_with_a_dot() -> None:
    text = as_of_text(_asof(dt.date(2026, 12, 11), dt.date(2026, 12, 11), stale=False))

    assert text == "● latest 2026-12-11"


def test_a_stale_table_says_how_far_behind_it_is() -> None:
    text = as_of_text(_asof(dt.date(2026, 12, 1), dt.date(2026, 12, 11), stale=True))

    assert text == "! latest 2026-12-01 · stale (10 days behind the newest price bar)"


def test_a_table_with_no_known_date_says_nothing() -> None:
    assert as_of_text(_asof(None, None, stale=False)) == ""
    assert as_of_text(_asof(None, dt.date(2026, 12, 11), stale=False)) == ""


def test_a_stale_flag_without_a_session_date_still_shows_the_date() -> None:
    assert as_of_text(_asof(dt.date(2026, 12, 1), None, stale=True)) == (
        "● latest 2026-12-01"
    )


_HEAD = "public.series  ~50 rows  page 1  sorted by date ↓"
_CURRENT = "● latest 2026-12-10"
_ONE_ROW = f"{_HEAD}  {_CURRENT}"


def test_the_header_is_one_row_while_everything_fits() -> None:
    width = len(_ONE_ROW)

    assert header_rows(_HEAD, _CURRENT, width) == (_ONE_ROW,)
    assert header_rows(_HEAD, _CURRENT, width + 40) == (_ONE_ROW,)


def test_the_date_takes_a_row_of_its_own_one_column_short_of_fitting() -> None:
    assert header_rows(_HEAD, _CURRENT, len(_ONE_ROW) - 1) == (_HEAD, _CURRENT)


def test_the_header_stays_one_row_until_it_has_a_width() -> None:
    assert header_rows(_HEAD, _CURRENT, 0) == (_ONE_ROW,)


def test_a_header_without_a_date_or_without_a_head_is_one_row() -> None:
    assert header_rows(_HEAD, "", 10) == (_HEAD,)
    assert header_rows("", _CURRENT, 5) == (_CURRENT,)
    assert header_rows("", "", 5) == ("",)


@pytest.mark.asyncio
async def test_the_header_shows_the_latest_date_and_flags_a_stale_table(
    table_env, monkeypatch
) -> None:
    stale = _dated_until(dt.date(2026, 12, 1), daily=True)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, stale)

        await _until(pilot, lambda: _has_date(view))

        assert view.header_text == (
            "public.series  ~50 rows  page 1  sorted by date ↓  "
            "! latest 2026-12-01 · stale (10 days behind the newest price bar)"
        )
        assert "stale (10 days behind the newest price bar)" in "\n".join(
            _screen_lines(app)
        )


@pytest.mark.asyncio
async def test_a_table_that_is_current_shows_its_date_without_a_warning(
    table_env, monkeypatch
) -> None:
    fresh = _dated_until(_NEWEST_BAR - dt.timedelta(days=1), daily=True)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, fresh)

        await _until(pilot, lambda: _has_date(view))

        assert "● latest 2026-12-10" in view.header_text
        assert "stale" not in view.header_text
        assert "!" not in view.header_text


@pytest.mark.asyncio
async def test_a_table_that_is_not_daily_is_never_called_stale(
    table_env, monkeypatch
) -> None:
    old = _dated_until(dt.date(2025, 6, 30), daily=False)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, old)

        await _until(pilot, lambda: _has_date(view))

        assert "● latest 2025-06-30" in view.header_text
        assert "stale" not in view.header_text


@pytest.mark.asyncio
async def test_a_table_without_a_date_column_shows_no_date_and_reads_none(
    table_env, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open(app, pilot, monkeypatch, _bars(), key=_BARS)
        await _settle(app, pilot)

        assert view.header_text == "public.bars  ~120 rows  page 1  key order"
        assert _calls(fake, "latest_value") == []


@pytest.mark.asyncio
async def test_the_date_stays_while_paging_and_sorting(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        table = _dated_until(dt.date(2026, 12, 1), daily=True, days=_FOUR_MONTHS)
        view, _fake = await _open(app, pilot, monkeypatch, table)
        await _until(pilot, lambda: _has_date(view))

        await _press(app, pilot, _NEXT)

        assert "page 2" in view.header_text
        assert "! latest 2026-12-01" in view.header_text

        await _click_header(app, pilot, view, "volume")

        assert "sorted by volume ↑" in view.header_text
        assert "! latest 2026-12-01" in view.header_text


_STALE_SENTENCE = "! latest 2026-12-01 · stale (10 days behind the newest price bar)"
# At 80x24 the grid keeps its header row and ten rows of data at the least.
_MIN_DATA_ROWS = 10


def _header_rows(app: ShellApp, view: TableView) -> list[str]:
    """The painted rows the header covers, one string each."""
    region = view.query_one(_GRID_HEADER).region
    return _screen_lines(app)[region.y : region.bottom]


@pytest.mark.asyncio
async def test_the_header_is_one_line_at_120x40(table_env, monkeypatch) -> None:
    stale = _dated_until(dt.date(2026, 12, 1), daily=True)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, stale)
        await _until(pilot, lambda: _has_date(view))
        await pilot.pause()

        rows = _header_rows(app, view)
        assert len(rows) == 1
        assert "page 1" in rows[0]
        assert _STALE_SENTENCE in rows[0]


@pytest.mark.asyncio
async def test_a_stale_note_that_does_not_fit_wraps_whole_onto_a_second_row(
    table_env, monkeypatch
) -> None:
    stale = _dated_until(dt.date(2026, 12, 1), daily=True)
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, stale)
        await _until(pilot, lambda: _has_date(view))
        await pilot.pause()

        first, second = _header_rows(app, view)
        assert "public.series" in first
        assert "page 1" in first
        assert _STALE_SENTENCE in second
        data_rows = view.query_one(_GRID).region.height - _HEADER_ROWS
        assert data_rows >= _MIN_DATA_ROWS


@pytest.mark.asyncio
async def test_the_page_number_stays_in_view_at_80_columns(
    table_env, monkeypatch
) -> None:
    table = _dated_until(dt.date(2026, 12, 1), daily=True, days=_FOUR_MONTHS)
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, table)
        await _until(pilot, lambda: _has_date(view))

        await _press(app, pilot, _NEXT)
        await pilot.pause()

        first, second = _header_rows(app, view)
        assert "page 2" in first
        assert _STALE_SENTENCE in second

        await _click_header(app, pilot, view, "volume")
        await pilot.pause()

        first, second = _header_rows(app, view)
        assert "page 1" in first
        assert "sorted by volume ↑" in first + second
        assert _STALE_SENTENCE in second


@pytest.mark.asyncio
async def test_the_header_takes_a_second_row_only_when_the_date_does_not_fit(
    table_env, monkeypatch
) -> None:
    fresh = _dated_until(_NEWEST_BAR - dt.timedelta(days=1), daily=True)
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, fresh)
        await _until(pilot, lambda: _has_date(view))
        await pilot.pause()

        rows = _header_rows(app, view)
        assert len(rows) == 1
        assert "page 1" in rows[0]
        assert "● latest 2026-12-10" in rows[0]


class _LatestFailsReader(FakeTableReader):
    """Serves pages but cannot say how current a table is."""

    def latest_value(self, detail: TableDetail, column: str):
        super().latest_value(detail, column)
        raise ConnectionError("down")


@pytest.mark.asyncio
async def test_a_failed_date_read_is_logged_and_leaves_the_grid_alone(
    table_env, monkeypatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    broken = _LatestFailsReader([price_history_table(_NEWEST_BAR), series_table()])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open(app, pilot, monkeypatch, reader=broken)
        await _settle(app, pilot)
        await _until(
            pilot,
            lambda: any(r.name == _LOGGER for r in caplog.records),
        )

        assert not _has_date(view)
        assert len(_grid_rows(view)) == 40
        assert view.status_text == "40 rows"
        messages = [r.getMessage() for r in caplog.records if r.name == _LOGGER]
        assert messages == [f"table {SERIES} as-of read failed: ConnectionError: down"]


class _SlowLatestReader(FakeTableReader):
    """Answers the date of ``series`` only when the test lets it."""

    def __init__(self, tables: Sequence[FakeTable]) -> None:
        super().__init__(tables)
        self.entered = threading.Event()
        self.release = threading.Event()

    def latest_value(self, detail: TableDetail, column: str):
        if detail.info.ref.name == "series":
            self.entered.set()
            assert self.release.wait(_WAIT_SECONDS), "the test never released the read"
        return super().latest_value(detail, column)


def _slow_tables() -> list[FakeTable]:
    return [
        price_history_table(_NEWEST_BAR),
        _dated_until(dt.date(2026, 12, 1), daily=True),
        _bars(),
    ]


async def _open_while_the_date_is_pending(
    app: ShellApp, pilot: Pilot, slow: _SlowLatestReader
) -> TableView:
    """Open ``series`` and wait for its first page while its date read stays blocked."""
    view = await _open_list(app, pilot)
    await _click_row(pilot, view, SERIES)
    await _until(pilot, lambda: len(_grid_rows(view)) == _PAGE)
    await _until(pilot, slow.entered.is_set)
    return view


@pytest.mark.asyncio
async def test_a_late_date_for_a_closed_table_is_dropped(
    table_env, monkeypatch
) -> None:
    slow = _SlowLatestReader(_slow_tables())
    _patch_reader(monkeypatch, slow)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_while_the_date_is_pending(app, pilot, slow)

        await pilot.click(_TABLES_BUTTON)
        slow.release.set()
        await _settle(app, pilot)

        assert view.screen_name == "list"
        assert not _has_date(view)


@pytest.mark.asyncio
async def test_a_date_that_arrives_after_another_table_opened_is_not_shown_on_it(
    table_env, monkeypatch
) -> None:
    slow = _SlowLatestReader(_slow_tables())
    _patch_reader(monkeypatch, slow)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_while_the_date_is_pending(app, pilot, slow)
        await pilot.click(_TABLES_BUTTON)
        await pilot.pause()
        await _click_row(pilot, view, _BARS)
        await _until(pilot, lambda: len(_grid_rows(view)) == _PAGE)

        slow.release.set()
        await _settle(app, pilot)

        assert view.header_text == "public.bars  ~120 rows  page 1  key order"


def _hollow() -> FakeTable:
    return make_table(
        "public",
        "hollow",
        [("id", ColumnKind.NUMBER), ("name", ColumnKind.TEXT)],
        [],
        primary_key=("id",),
        estimated_rows=0,
        group="Fund",
    )


@pytest.mark.asyncio
async def test_an_empty_table_says_so_in_words(table_env, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        _patch_reader(monkeypatch, FakeTableReader([_hollow()]))
        view = await _open_grid(app, pilot, "public.hollow")

        assert view.status_text == "This table has no rows."
        assert _grid_rows(view) == []
        assert view.grid_state is not None


@pytest.mark.asyncio
async def test_an_empty_filter_result_says_so_in_words(table_env, monkeypatch) -> None:
    fake = FakeTableReader([_bars()])
    _patch_reader(monkeypatch, fake)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot, _BARS)

        await _apply_filter(app, pilot, fake, "title", FilterOp.EQUALS, "no such title")

        assert view.status_text == "No rows match the filters."
        assert _grid_rows(view) == []

        reads = len(_page_requests(fake))
        await pilot.click("#table-filter-remove-0")
        await _until_read(pilot, fake, reads)

        assert view.status_text == "50 rows"


@pytest.mark.asyncio
async def test_an_empty_page_after_a_full_one_is_only_the_end_of_the_table(
    table_env, monkeypatch
) -> None:
    _patch_reader(monkeypatch, FakeTableReader([_bars(2 * _PAGE)]))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot, _BARS)

        await _press(app, pilot, _NEXT)
        await _press(app, pilot, _NEXT)

        assert view.status_text == "no rows on this page"


@pytest.mark.asyncio
async def test_the_list_still_opens_before_any_table_is_chosen(
    table_env, monkeypatch
) -> None:
    _patch_reader(monkeypatch, FakeTableReader([_hollow()]))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert view.header_text == ""
