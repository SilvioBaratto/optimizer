"""The ``TABLE`` function: the list of every table, and the grid of one table's rows.

``TableView`` reads the list, a table's description and its pages through
``fund.observe`` on a worker. The tests patch an
in-memory ``FakeTableReader`` in for ``fund.readers.table_browser_reader``, so no
database is needed, and run the shell under Textual's headless pilot over an empty
SQLite file that only supplies sessions. The reads are driven by hand: a test decides
when a read starts and when its answer arrives.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import pytest
from _table_fakes import FakeTable, FakeTableReader, make_table
from _workspace_helpers import open_view
from portopt_db.table_browser import (
    SMALL_TABLE_BYTES,
    ColumnKind,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TableInfo,
    TablePage,
    TableRef,
)
from portopt_db.table_notes import TABLE_GROUPS
from sqlalchemy.exc import OperationalError
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``table_env``)
from textual.app import App, ComposeResult
from textual.message import Message
from textual.pilot import Pilot
from textual.widgets import Button, DataTable, Input

from fund.tui._views.table import TableView, _ListRead
from fund.tui._views.table_grid import (
    ReadCounter,
    TableGrid,
    _GridRead,
    failure_cause,
)
from fund.tui._views.table_text import estimate_text, size_text
from fund.tui.app import ShellApp
from fund.tui.workspace import TickerAware

_SIZE = (120, 40)
_NARROW = (80, 24)
_WAIT_SECONDS = 10.0
_KIB = 1024
_MIB = _KIB * 1024
_GIB = _MIB * 1024
_TIB = _GIB * 1024
# The header takes the first row of the table; the first column is wide enough for a
# click at this offset to land inside it.
_HEADER_ROWS = 1
_FIRST_COLUMN = 3
_LIST = "#table-list"
_SEARCH = "#table-search"
_RELOAD = "#table-reload"
_STATUS = "#table-status"


@pytest.fixture
def table_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _table(
    qualified: str,
    group: str,
    *,
    estimated: int | None,
    size: int = 8 * _KIB,
    description: str = "A test table.",
    rows: int = 0,
    **kwargs: Any,
) -> FakeTable:
    schema, name = qualified.split(".")
    return make_table(
        schema,
        name,
        [("id", ColumnKind.NUMBER)],
        [(number,) for number in range(rows)],
        primary_key=("id",),
        estimated_rows=estimated,
        size_bytes=size,
        group=group,
        description=description,
        **kwargs,
    )


def _catalog() -> list[FakeTable]:
    """Tables of four groups; the fake lists the groups by name, not as the notes do."""
    return [
        _table(
            "public.instruments",
            "Universe",
            estimated=5_200,
            size=64 * _KIB,
            description="Every tradable listing",
        ),
        _table(
            "public.exchanges",
            "Universe",
            estimated=412,
            size=48 * _KIB,
            description="Trading venues",
        ),
        _table(
            "public.price_history",
            "Prices and FX",
            estimated=33_000_000,
            size=10 * _GIB,
            description="Daily bars of every listing",
        ),
        _table(
            "public.fx_rates",
            "Prices and FX",
            estimated=756_000,
            size=812 * _MIB,
            description="Daily exchange rates",
        ),
        _table("public.paper_orders", "Fund", estimated=None, rows=3),
        _table("public.counted", "Fund", estimated=None, rows=1_234),
        _table(
            "public.big_log",
            "Operations",
            estimated=None,
            size=SMALL_TABLE_BYTES + 1,
        ),
    ]


def _patch_reader(monkeypatch: pytest.MonkeyPatch, fake: FakeTableReader) -> None:
    monkeypatch.setattr("fund.readers.table_browser_reader", lambda session: fake)


@pytest.fixture
def reader(monkeypatch: pytest.MonkeyPatch) -> FakeTableReader:
    """A fake reader over :func:`_catalog`, patched in for the real one."""
    fake = FakeTableReader(_catalog())
    _patch_reader(monkeypatch, fake)
    return fake


def _calls(fake: FakeTableReader, method: str) -> list[tuple[object, ...]]:
    return [arguments for name, arguments in fake.calls if name == method]


def _counted_tables(fake: FakeTableReader) -> set[str]:
    """The tables the fake was asked to count exactly."""
    return {
        info.ref.qualified
        for (info,) in _calls(fake, "exact_row_count")
        if isinstance(info, TableInfo)
    }


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _open_list(app: ShellApp, pilot: Pilot) -> TableView:
    """Show TABLE and wait for the read its first refresh starts."""
    view = await open_view(app, "table", pilot)
    assert isinstance(view, TableView)
    await app.workers.wait_for_complete()
    await pilot.pause()
    return view


async def _reload(app: ShellApp, pilot: Pilot) -> None:
    await pilot.click(_RELOAD)
    await app.workers.wait_for_complete()
    await pilot.pause()


def _list_table(view: TableView) -> DataTable[Any]:
    return view.query_one(_LIST, DataTable)


def _keys(view: TableView) -> list[str]:
    return [str(row.key.value) for row in _list_table(view).ordered_rows]


def _cells(view: TableView, key: str) -> list[str]:
    return [cell.plain for cell in _list_table(view).get_row(key)]


def _watch_opens(view: TableView, monkeypatch: pytest.MonkeyPatch) -> list[TableRef]:
    """Collect the tables the view asks to open."""
    opened: list[TableRef] = []
    post = view.post_message

    def spy(message: Message) -> bool:
        if isinstance(message, TableView.OpenRequested):
            opened.append(message.ref)
        return post(message)

    monkeypatch.setattr(view, "post_message", spy)
    return opened


async def _click_row(pilot: Pilot, view: TableView, key: str, times: int = 1) -> None:
    row = _list_table(view).get_row_index(key)
    offset = (_FIRST_COLUMN, row + _HEADER_ROWS)
    await pilot.click(_LIST, offset=offset, times=times)
    await pilot.pause()


# --- the list ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_list_groups_tables_by_domain(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        # The fake sorts groups by name; the view must order them as the notes do.
        assert _keys(view) == [
            "group:Universe",
            "public.exchanges",
            "public.instruments",
            "group:Prices and FX",
            "public.fx_rates",
            "public.price_history",
            "group:Fund",
            "public.counted",
            "public.paper_orders",
            "group:Operations",
            "public.big_log",
        ]
        order = [group for group in TABLE_GROUPS if f"group:{group}" in _keys(view)]
        assert order == ["Universe", "Prices and FX", "Fund", "Operations"]
        heading = _list_table(view).get_row("group:Fund")[0]
        assert heading.plain == "Fund"
        assert "bold" in str(heading.style)
        assert len(view.tables) == len(_catalog())
        assert view.screen_name == "list"


@pytest.mark.asyncio
async def test_a_group_the_notes_do_not_know_is_listed_last(
    table_env, monkeypatch
) -> None:
    unknown = [
        _table("public.zeta", "Experimental", estimated=1),
        _table("public.alpha", "Operations", estimated=1),
    ]
    _patch_reader(monkeypatch, FakeTableReader(unknown))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _keys(view) == [
            "group:Operations",
            "public.alpha",
            "group:Experimental",
            "public.zeta",
        ]


@pytest.mark.asyncio
async def test_a_row_shows_estimate_size_and_description(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _cells(view, "public.price_history") == [
            "public.price_history",
            "~33.0M",
            "10 GB",
            "Daily bars of every listing",
        ]
        assert _cells(view, "public.fx_rates")[1:3] == ["~756k", "812 MB"]
        assert _cells(view, "public.exchanges")[1:3] == ["~412", "48 kB"]
        assert any("~33.0M" in row for row in _screen_lines(app))
        assert view.status_text == "7 tables"


@pytest.mark.asyncio
async def test_an_unestimated_small_table_shows_its_exact_count(
    table_env, reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _cells(view, "public.paper_orders")[1] == "3"
        assert _cells(view, "public.counted")[1] == "1,234"
        assert _counted_tables(reader) == {"public.paper_orders", "public.counted"}


@pytest.mark.asyncio
async def test_an_unestimated_large_table_shows_unknown(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _cells(view, "public.big_log")[1] == "unknown"
        assert "public.big_log" not in _counted_tables(reader)
        for key in _keys(view):
            assert "-1" not in "".join(_cells(view, key))


@pytest.mark.asyncio
async def test_a_negative_estimate_is_shown_as_unknown(table_env, monkeypatch) -> None:
    _patch_reader(
        monkeypatch, FakeTableReader([_table("public.odd", "Fund", estimated=-1)])
    )
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _cells(view, "public.odd")[1] == "unknown"


class _CountFailsReader(FakeTableReader):
    def exact_row_count(self, info: TableInfo) -> int:
        raise ConnectionError("password=hunter2")


@pytest.mark.asyncio
async def test_a_failed_exact_count_shows_unknown_and_keeps_the_list(
    table_env, monkeypatch
) -> None:
    _patch_reader(monkeypatch, _CountFailsReader(_catalog()))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert _cells(view, "public.paper_orders")[1] == "unknown"
        assert _cells(view, "public.price_history")[1] == "~33.0M"
        assert "hunter2" not in "\n".join(_screen_lines(app))


@pytest.mark.parametrize(
    ("rows", "text"),
    [
        (0, "~0"),
        (412, "~412"),
        (999, "~999"),
        (1_000, "~1k"),
        (756_000, "~756k"),
        (999_499, "~999k"),
        (999_500, "~1.0M"),
        (1_000_000, "~1.0M"),
        (33_000_000, "~33.0M"),
    ],
)
def test_an_estimate_is_rounded_and_marked_approximate(rows: int, text: str) -> None:
    assert estimate_text(rows) == text


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (-5, "0 B"),
        (0, "0 B"),
        (812, "812 B"),
        (64 * _KIB, "64 kB"),
        (1_536, "1.5 kB"),
        (_MIB - 1, "1 MB"),
        (812 * _MIB, "812 MB"),
        (10 * _GIB, "10 GB"),
        (5 * _GIB + _GIB // 2, "5.5 GB"),
        (3 * _TIB, "3 TB"),
        (5000 * _TIB, "5000 TB"),
    ],
)
def test_a_size_uses_binary_units(size: int, text: str) -> None:
    assert size_text(size) == text


# --- search -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_filters_by_name_and_description_without_a_read(
    table_env, reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        reads = len(reader.calls)
        field = view.query_one(_SEARCH, Input)

        field.value = "FX"
        await pilot.pause()
        assert view.search == "FX"
        assert _keys(view) == ["group:Prices and FX", "public.fx_rates"]
        assert view.status_text == "1 of 7 tables"

        field.value = "LISTING"
        await pilot.pause()
        assert _keys(view) == [
            "group:Universe",
            "public.instruments",
            "group:Prices and FX",
            "public.price_history",
        ]

        field.value = "zzz"
        await pilot.pause()
        assert _keys(view) == []
        assert view.status_text == 'no table matches "zzz"'

        field.value = ""
        await pilot.pause()
        assert len(_keys(view)) == 11
        assert len(reader.calls) == reads


@pytest.mark.asyncio
async def test_typing_in_the_search_box_filters_and_does_not_reload(
    table_env, reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        reads = len(reader.calls)

        await pilot.click(_SEARCH)
        # ``r`` is also the reload key; in the box it is a letter.
        await pilot.press(*"rates")
        await pilot.pause()

        assert view.search == "rates"
        assert _keys(view) == ["group:Prices and FX", "public.fx_rates"]
        assert len(reader.calls) == reads


# --- opening a table ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_clicking_a_table_requests_it_open(
    table_env, reader, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        opened = _watch_opens(view, monkeypatch)

        await _click_row(pilot, view, "public.exchanges")

        assert opened == [TableRef("public", "exchanges")]
        assert view.opened == TableRef("public", "exchanges")


@pytest.mark.asyncio
async def test_a_double_click_requests_the_table_once(
    table_env, reader, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        opened = _watch_opens(view, monkeypatch)

        await _click_row(pilot, view, "public.fx_rates", times=2)

        assert opened == [TableRef("public", "fx_rates")]


@pytest.mark.asyncio
async def test_enter_on_a_table_requests_it_open(
    table_env, reader, monkeypatch
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        opened = _watch_opens(view, monkeypatch)

        view.focus_primary()
        await pilot.press("down", "enter")
        await pilot.pause()

        assert opened == [TableRef("public", "exchanges")]


@pytest.mark.asyncio
async def test_a_group_heading_cannot_be_opened(table_env, reader, monkeypatch) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        opened = _watch_opens(view, monkeypatch)
        before = view.status_text

        await _click_row(pilot, view, "group:Fund")
        view.focus_primary()
        await pilot.press("enter")
        await pilot.pause()

        assert opened == []
        assert view.opened is None
        assert view.status_text == before


def _unmapped(table: FakeTable, description: str) -> FakeTable:
    info = dataclasses.replace(
        table.detail.info, mapped=False, group="Unmapped", description=description
    )
    detail = dataclasses.replace(table.detail, info=info)
    return dataclasses.replace(table, detail=detail)


@pytest.mark.asyncio
async def test_unbrowsable_and_unmapped_tables_say_why(table_env, monkeypatch) -> None:
    reason = "it has no primary key to page by"
    keyless = _table(
        "public.keyless",
        "Operations",
        estimated=5,
        description="Held rows",
        browsable=False,
        reason=reason,
    )
    mystery = _unmapped(
        _table("public.mystery", "Unmapped", estimated=5), "not described yet"
    )
    odd = _unmapped(_table("public.odd", "Unmapped", estimated=5), "Odd rows")
    _patch_reader(monkeypatch, FakeTableReader([keyless, mystery, odd]))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        opened = _watch_opens(view, monkeypatch)

        keyless_cell = _cells(view, "public.keyless")[3]
        assert keyless_cell == f"Held rows (not browsable: {reason})"
        assert _cells(view, "public.mystery")[3] == "not described yet"
        assert _cells(view, "public.odd")[3] == "Odd rows (not described yet)"

        await _click_row(pilot, view, "public.keyless")
        assert view.status_text == reason
        assert reason in "\n".join(_screen_lines(app))

        await _click_row(pilot, view, "public.mystery")
        assert "public.mystery" in view.status_text
        assert "not described yet" in view.status_text

        await _click_row(pilot, view, "public.odd")
        assert "public.odd" in view.status_text

        assert opened == []
        assert view.opened is None


# --- reading ----------------------------------------------------------------------


class _DatabaseDownError(Exception):
    pass


@pytest.mark.asyncio
async def test_a_failed_list_read_shows_a_message_and_reload_recovers(
    table_env, reader
) -> None:
    reader.error = _DatabaseDownError("password=hunter2 host=10.0.0.5")
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert view.tables == ()
        assert (
            view.status_text
            == "Could not read the tables (_DatabaseDownError). Press Reload."
        )
        shown = "\n".join(_screen_lines(app))
        assert "Could not read the tables (_DatabaseDownError)" in shown
        assert "hunter2" not in shown
        assert "10.0.0.5" not in shown

        reader.error = None
        await _reload(app, pilot)

        assert len(view.tables) == len(_catalog())
        assert view.status_text == "7 tables"
        assert "public.price_history" in _keys(view)


@pytest.mark.asyncio
async def test_a_failed_reload_keeps_the_list_on_screen(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        before = _keys(view)

        reader.error = _DatabaseDownError("down")
        await _reload(app, pilot)

        assert _keys(view) == before
        assert len(view.tables) == len(_catalog())
        assert view.status_text.startswith("Could not read the tables")

        # The message stays while the user narrows the list.
        view.query_one(_SEARCH, Input).value = "fx"
        await pilot.pause()
        assert view.status_text.startswith("Could not read the tables")


@pytest.mark.asyncio
async def test_the_r_key_reloads_the_list(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        assert len(_calls(reader, "list_tables")) == 1

        view.focus_primary()
        await pilot.press("r")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert len(_calls(reader, "list_tables")) == 2


@pytest.mark.asyncio
async def test_a_reload_keeps_the_search(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        view.query_one(_SEARCH, Input).value = "fx"
        await pilot.pause()

        await _reload(app, pilot)

        assert _keys(view) == ["group:Prices and FX", "public.fx_rates"]


@pytest.mark.asyncio
async def test_the_list_is_read_once_not_on_every_poll(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        for _tick in range(3):
            app._poll()
            await app.workers.wait_for_complete()
            await pilot.pause()

        assert view.poll_task() is None
        assert len(_calls(reader, "list_tables")) == 1


class _SlowFirstListReader(FakeTableReader):
    """Answers its first ``list_tables`` late and with the tables it held before."""

    def __init__(self, old: Sequence[FakeTable], new: Sequence[FakeTable]) -> None:
        super().__init__(new)
        self._old = FakeTableReader(old)
        self._lock = threading.Lock()
        self._lists = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    def list_tables(self) -> list[TableInfo]:
        with self._lock:
            self._lists += 1
            first = self._lists == 1
        if not first:
            return super().list_tables()
        self.entered.set()
        assert self.release.wait(_WAIT_SECONDS), "the test never released the read"
        return self._old.list_tables()


@pytest.mark.asyncio
async def test_a_stale_answer_is_dropped(table_env, monkeypatch) -> None:
    old = [_table("public.old_table", "Fund", estimated=1)]
    new = [_table("public.new_table", "Fund", estimated=2)]
    slow = _SlowFirstListReader(old, new)
    _patch_reader(monkeypatch, slow)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await open_view(app, "table", pilot)
        assert isinstance(view, TableView)
        await _until(pilot, slow.entered.is_set)
        delivered: list[int] = []
        apply = view._apply_list

        def spy(result: Any) -> None:
            delivered.append(result.request)
            apply(result)

        monkeypatch.setattr(view, "_apply_list", spy)

        await pilot.click(_RELOAD)
        await _until(pilot, lambda: delivered == [2])
        assert _keys(view) == ["group:Fund", "public.new_table"]

        slow.release.set()
        await _until(pilot, lambda: delivered == [2, 1])
        await pilot.pause()

        assert _keys(view) == ["group:Fund", "public.new_table"]
        assert [info.ref.name for info in view.tables] == ["new_table"]
        assert view.status_text == "1 table"


# --- the workspace ticker, the imports and the screen size --------------------------


@pytest.mark.asyncio
async def test_the_view_records_the_linked_ticker(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)

        assert isinstance(view, TickerAware)
        assert view.symbol is None
        view.set_ticker("ABC.L")
        assert view.symbol == "ABC.L"
        view.set_ticker(None)
        assert view.symbol is None


def test_importing_the_view_pulls_no_database_layer_or_agent_stack() -> None:
    banned = (
        "sqlalchemy",
        "fund.readers",
        "portopt_db.repositories",
        "deepagents",
        "langgraph",
        "optimizer",
        "skfolio",
    )
    code = (
        "import sys, fund.tui._views.table; "
        f"leaked = [name for name in {banned!r} if name in sys.modules]; "
        "assert not leaked, f'leaked at import: {leaked}'; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


@pytest.mark.asyncio
async def test_the_list_fits_80x24(table_env, reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view = await _open_list(app, pilot)
        await pilot.pause()

        screen = app.screen.region
        for selector in (_SEARCH, _RELOAD, _STATUS, _LIST):
            region = view.query_one(selector).region
            assert region.width > 0, selector
            assert region.height > 0, selector
            assert screen.contains_region(region), selector
        assert _list_table(view).max_scroll_x == 0
        shown = "\n".join(_screen_lines(app))
        assert "public.price_history" in shown
        assert "~33.0M" in shown
        assert "10 GB" in shown


# --- the grid ---------------------------------------------------------------------

_GRID = "#table-grid"
_GRID_HEADER = "#table-grid-header"
_GRID_STATUS = "#table-grid-status"
_GRID_RELOAD = "#table-grid-reload"
_BACK = "#table-back"
_PREVIOUS = "#table-prev"
_NEXT = "#table-next"
_HIDDEN = "#table-hidden"
_LIST_SCREEN = "#table-list-screen"
_GRID_SCREEN = "#table-grid-screen"
_BARS = "public.bars"
_PAGE = 50
_BAR_ROWS = 120
_CLIP = 40
_COMPACT_JSON = '{"a": 1, "b": 1}'


def _bars(rows: int = _BAR_ROWS, *, title: Callable[[int], str] | None = None):
    """A table of ``rows`` rows whose price falls as its id rises."""
    label = title or (lambda number: f"title {number}")
    return make_table(
        "public",
        "bars",
        [
            ("id", ColumnKind.NUMBER),
            ("title", ColumnKind.TEXT),
            ("price", ColumnKind.NUMBER),
            ("rank", ColumnKind.NUMBER),
            ("payload", ColumnKind.JSON),
        ],
        [
            (number, label(number), 1_000 - number, None, {"b": number, "a": 1})
            for number in range(1, rows + 1)
        ],
        primary_key=("id",),
        nullable=("rank",),
        hidden=("payload",),
        estimated_rows=rows,
        group="Fund",
    )


def _dated() -> FakeTable:
    """A table that opens newest first, on an indexed date column."""
    return make_table(
        "public",
        "dated",
        [("id", ColumnKind.NUMBER), ("day", ColumnKind.DATE)],
        [(n, dt.date(2026, 1, 1) + dt.timedelta(days=n)) for n in range(1, 61)],
        primary_key=("id",),
        indexed=("day",),
        date_column="day",
        estimated_rows=60,
        group="Fund",
    )


def _wide() -> FakeTable:
    names = [f"column_{number}" for number in range(12)]
    return make_table(
        "public",
        "wide",
        [("id", ColumnKind.NUMBER), *((name, ColumnKind.TEXT) for name in names)],
        [(1, *("a fairly long cell value " * 2 for _name in names))],
        primary_key=("id",),
        estimated_rows=1,
        group="Fund",
    )


def _patch_grid_reader(
    monkeypatch: pytest.MonkeyPatch, *tables: FakeTable
) -> FakeTableReader:
    fake = FakeTableReader(tables or [_bars()])
    _patch_reader(monkeypatch, fake)
    return fake


@pytest.fixture
def grid_reader(monkeypatch: pytest.MonkeyPatch) -> FakeTableReader:
    """A fake reader over a 120-row table, patched in for the real one."""
    return _patch_grid_reader(monkeypatch, _bars())


async def _settle(app: ShellApp, pilot: Pilot) -> None:
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _open_grid(app: ShellApp, pilot: Pilot, key: str = _BARS) -> TableView:
    """List the tables, click one and wait for its first page."""
    view = await _open_list(app, pilot)
    await _click_row(pilot, view, key)
    await _settle(app, pilot)
    return view


async def _press(app: ShellApp, pilot: Pilot, selector: str) -> None:
    button = app.query_one(selector, Button)
    await pilot.click(selector)
    await _settle(app, pilot)
    # A button ignores a click while its press effect lasts, so the next press of a
    # test would otherwise land on nothing.
    await _until(pilot, lambda: not button.has_class("-active"))


def _grid(view: TableView) -> DataTable[Any]:
    return view.query_one(_GRID, DataTable)


def _grid_rows(view: TableView) -> list[list[str]]:
    table = _grid(view)
    return [
        [cell.plain for cell in table.get_row_at(i)] for i in range(table.row_count)
    ]


def _grid_ids(view: TableView) -> list[int]:
    return [int(row[0].replace(",", "")) for row in _grid_rows(view)]


def _grid_labels(view: TableView) -> list[str]:
    return [str(column.label) for column in _grid(view).ordered_columns]


def _page_requests(fake: FakeTableReader) -> list[PageRequest]:
    return [arguments[1] for arguments in _calls(fake, "read_page")]  # type: ignore[misc]


def _disabled(view: TableView, selector: str) -> bool:
    return view.query_one(selector, Button).disabled


def _header_x(view: TableView, name: str) -> int:
    """A column offset inside the header cell of ``name``."""
    table = _grid(view)
    left = 0
    for column in table.ordered_columns:
        if column.key.value == name:
            return left + 2
        left += column.get_render_width(table)
    raise AssertionError(f"no column {name}")


async def _click_header(
    app: ShellApp, pilot: Pilot, view: TableView, name: str
) -> None:
    await pilot.click(_GRID, offset=(_header_x(view, name), 0))
    await _settle(app, pilot)


@pytest.mark.asyncio
async def test_opening_a_table_shows_its_first_page(table_env, grid_reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        assert view.screen_name == "grid"
        assert view.opened == TableRef("public", "bars")
        assert view.query_one(_LIST_SCREEN).display is False
        assert view.query_one(_GRID_SCREEN).display is True
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert _grid_labels(view) == ["id", "title", "price", "rank", "payload"]
        assert view.header_text == "public.bars  ~120 rows  key order  page 1"
        assert view.header_text in "\n".join(_screen_lines(app))
        assert view.status_text == "50 rows"
        assert view.grid_state is not None
        assert view.grid_state.page_number == 1
        assert _disabled(view, _PREVIOUS) is True
        assert _disabled(view, _NEXT) is False
        assert app.focused is _grid(view)

        assert [
            arguments[0] for arguments in _calls(grid_reader, "describe_table")
        ] == [TableRef("public", "bars")]
        (request,) = _page_requests(grid_reader)
        assert request.columns == ("id", "title", "price", "rank")
        assert (request.sort, request.after, request.limit) == (None, None, _PAGE)


@pytest.mark.asyncio
async def test_next_and_previous_page_through_the_table(table_env, grid_reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        await _press(app, pilot, _NEXT)
        assert _grid_ids(view) == list(range(51, 101))
        assert "page 2" in view.header_text
        assert _disabled(view, _PREVIOUS) is False
        assert _disabled(view, _NEXT) is False

        await _press(app, pilot, _NEXT)
        assert _grid_ids(view) == list(range(101, 121))
        assert "page 3" in view.header_text
        assert view.status_text == "20 rows, last page"
        assert _disabled(view, _NEXT) is True

        await _press(app, pilot, _PREVIOUS)
        assert _grid_ids(view) == list(range(51, 101))
        await _press(app, pilot, _PREVIOUS)
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert "page 1" in view.header_text
        assert _disabled(view, _PREVIOUS) is True

        assert [request.after for request in _page_requests(grid_reader)] == [
            None,
            (50,),
            (100,),
            (50,),
            None,
        ]


@pytest.mark.asyncio
async def test_two_next_presses_before_the_answer_move_one_page(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        view.grid._next_page()
        view.grid._next_page()
        # The first read is cancelled when the second starts, so the workers cannot be
        # awaited as a group.
        await _until(pilot, lambda: view.status_text == "50 rows")

        assert _grid_ids(view) == list(range(51, 101))
        assert view.grid_state is not None
        assert view.grid_state.page_number == 2
        assert "page 2" in view.header_text


@pytest.mark.asyncio
async def test_a_full_last_page_leads_to_an_empty_one_that_says_so(
    table_env, monkeypatch
) -> None:
    _patch_grid_reader(monkeypatch, _bars(2 * _PAGE))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        await _press(app, pilot, _NEXT)
        assert _disabled(view, _NEXT) is False

        await _press(app, pilot, _NEXT)

        assert _grid_rows(view) == []
        assert view.status_text == "no rows on this page"
        assert _disabled(view, _NEXT) is True
        assert _disabled(view, _PREVIOUS) is False


@pytest.mark.asyncio
async def test_reload_reads_the_current_page_again(table_env, grid_reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        await _press(app, pilot, _NEXT)

        await _press(app, pilot, _GRID_RELOAD)
        view.focus_primary()
        await pilot.press("r")
        await _settle(app, pilot)

        assert _grid_ids(view) == list(range(51, 101))
        assert [request.after for request in _page_requests(grid_reader)] == [
            None,
            (50,),
            (50,),
            (50,),
        ]
        assert len(_calls(grid_reader, "list_tables")) == 1


@pytest.mark.asyncio
async def test_a_header_click_sorts_when_allowed_and_explains_when_not(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        await _press(app, pilot, _NEXT)

        await _click_header(app, pilot, view, "price")
        assert _grid_ids(view)[:3] == [120, 119, 118]
        assert view.header_text == "public.bars  ~120 rows  sorted by price ↑  page 1"
        assert _grid_labels(view)[2] == "price ↑"
        request = _page_requests(grid_reader)[-1]
        assert (request.sort, request.direction, request.after) == (
            "price",
            SortDirection.ASC,
            None,
        )

        await _click_header(app, pilot, view, "price")
        assert _grid_ids(view)[:3] == [1, 2, 3]
        assert "sorted by price ↓" in view.header_text
        assert _page_requests(grid_reader)[-1].direction is SortDirection.DESC

        await _click_header(app, pilot, view, "price")
        assert "key order" in view.header_text
        assert _page_requests(grid_reader)[-1].sort is None
        assert _grid_labels(view)[2] == "price"

        reads = len(_page_requests(grid_reader))
        await _click_header(app, pilot, view, "rank")
        assert "rank" in view.status_text
        assert "empty" in view.status_text
        assert len(_page_requests(grid_reader)) == reads
        assert "key order" in view.header_text

        await _click_header(app, pilot, view, "payload")
        assert "payload" in view.status_text
        assert len(_page_requests(grid_reader)) == reads
        assert view.status_text in "\n".join(_screen_lines(app))


@pytest.mark.asyncio
async def test_hidden_columns_show_as_hidden_until_toggled(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        assert {row[4] for row in _grid_rows(view)} == {"(hidden)"}
        assert "payload" not in _page_requests(grid_reader)[-1].columns
        assert str(view.query_one(_HIDDEN, Button).label) == "○ Show hidden"
        await _press(app, pilot, _NEXT)

        await _press(app, pilot, _HIDDEN)

        assert _grid_rows(view)[0][4] == _COMPACT_JSON
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert "page 1" in view.header_text
        assert _page_requests(grid_reader)[-1].columns[-1] == "payload"
        assert str(view.query_one(_HIDDEN, Button).label) == "● Show hidden"

        await _press(app, pilot, _HIDDEN)

        assert {row[4] for row in _grid_rows(view)} == {"(hidden)"}
        assert "payload" not in _page_requests(grid_reader)[-1].columns


@pytest.mark.asyncio
async def test_a_refused_page_shows_the_reason_and_keeps_the_last_page(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        reason = "Reading public.bars in that order would scan the table."
        grid_reader.refusal = (Refusal.WOULD_SCAN, reason)

        await _press(app, pilot, _NEXT)

        assert view.status_text == reason
        assert reason in "\n".join(_screen_lines(app))
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert "page 1" in view.header_text
        assert _disabled(view, _NEXT) is False

        await _click_header(app, pilot, view, "price")

        assert view.status_text == reason
        assert "key order" in view.header_text
        assert _grid_labels(view)[2] == "price"
        assert _grid_ids(view) == list(range(1, _PAGE + 1))

        grid_reader.refusal = None
        await _press(app, pilot, _NEXT)
        assert _grid_ids(view) == list(range(51, 101))


class _RefuseSortReader(FakeTableReader):
    """Refuses every ordered request, as the real reader refuses a scan."""

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        if request.sort is None:
            return super().read_page(detail, request)
        self.calls.append(("read_page", (detail, request)))
        return TablePage(
            columns=request.columns,
            rows=(),
            next_cursor=None,
            refusal=Refusal.WOULD_SCAN,
            detail=f"Sorting {detail.info.ref.name} by {request.sort} would scan it.",
        )


@pytest.mark.asyncio
async def test_a_default_order_the_reader_refuses_falls_back_to_key_order(
    table_env, monkeypatch
) -> None:
    fake = _RefuseSortReader([_dated()])
    _patch_reader(monkeypatch, fake)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot, "public.dated")

        assert [(r.sort, r.after) for r in _page_requests(fake)] == [
            ("day", None),
            (None, None),
        ]
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert "key order" in view.header_text
        assert view.status_text == (
            "Shown in key order. Sorting dated by day would scan it."
        )
        assert view.grid_state is not None
        assert view.grid_state.is_default_order is True

        await _press(app, pilot, _NEXT)
        assert _grid_ids(view)[0] == _PAGE + 1
        assert [(r.sort, r.after) for r in _page_requests(fake)][-1] == (None, (_PAGE,))

        await _click_header(app, pilot, view, "day")
        assert view.status_text == "Sorting dated by day would scan it."
        assert _grid_ids(view)[0] == _PAGE + 1
        assert "page 2" in view.header_text


@pytest.mark.asyncio
async def test_a_refused_first_page_shows_the_reason_and_reload_recovers(
    table_env, grid_reader
) -> None:
    grid_reader.refusal = (Refusal.TIMED_OUT, "The read took longer than 5 seconds.")
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        assert view.screen_name == "grid"
        assert view.status_text == "The read took longer than 5 seconds."
        assert view.header_text.startswith("public.bars")
        assert _grid_rows(view) == []
        assert _disabled(view, _NEXT) is True

        grid_reader.refusal = None
        await _press(app, pilot, _GRID_RELOAD)

        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert view.status_text == "50 rows"


@pytest.mark.asyncio
async def test_a_read_error_shows_a_message_and_reload_recovers(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        grid_reader.error = _DatabaseDownError("password=hunter2 host=10.0.0.5")

        await _press(app, pilot, _NEXT)

        assert (
            view.status_text
            == "Could not read public.bars (_DatabaseDownError). Press Reload."
        )
        shown = "\n".join(_screen_lines(app))
        assert "Could not read public.bars (_DatabaseDownError)" in shown
        assert "hunter2" not in shown
        assert "10.0.0.5" not in shown
        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert "page 1" in view.header_text

        grid_reader.error = None
        await _press(app, pilot, _GRID_RELOAD)

        assert _grid_ids(view) == list(range(1, _PAGE + 1))
        assert view.status_text == "50 rows"
        assert _page_requests(grid_reader)[-1].after is None


@pytest.mark.asyncio
async def test_a_failed_open_keeps_the_grid_and_reload_opens_the_table(
    table_env, grid_reader
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        grid_reader.error = _DatabaseDownError("down")

        await _click_row(pilot, view, _BARS)
        await _settle(app, pilot)

        assert view.screen_name == "grid"
        assert view.grid_state is None
        assert view.header_text == "public.bars"
        assert (
            view.status_text
            == "Could not read public.bars (_DatabaseDownError). Press Reload."
        )

        grid_reader.error = None
        await _press(app, pilot, _GRID_RELOAD)

        assert view.grid_state is not None
        assert _grid_ids(view) == list(range(1, _PAGE + 1))


class _SlowFirstPageReader(FakeTableReader):
    """Answers its first ``read_page`` only when the test lets it."""

    def __init__(self, tables: Sequence[FakeTable]) -> None:
        super().__init__(tables)
        self._lock = threading.Lock()
        self._reads = 0
        self.entered = threading.Event()
        self.release = threading.Event()

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        with self._lock:
            self._reads += 1
            first = self._reads == 1
        if first:
            self.entered.set()
            assert self.release.wait(_WAIT_SECONDS), "the test never released the read"
        return super().read_page(detail, request)


@pytest.mark.asyncio
async def test_a_late_answer_for_a_closed_table_is_dropped(
    table_env, monkeypatch
) -> None:
    slow = _SlowFirstPageReader([_bars()])
    _patch_reader(monkeypatch, slow)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        delivered: list[int] = []
        apply = view.grid._apply_grid

        def spy(result: Any) -> None:
            delivered.append(result.request)
            apply(result)

        monkeypatch.setattr(view.grid, "_apply_grid", spy)
        await _click_row(pilot, view, _BARS)
        await _until(pilot, slow.entered.is_set)

        await pilot.click(_BACK)
        slow.release.set()
        await _until(pilot, lambda: len(delivered) == 1)
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert view.screen_name == "list"
        assert view.grid_state is None
        assert view.query_one(_LIST_SCREEN).display is True
        assert view.query_one(_GRID_SCREEN).display is False
        assert _grid(view).row_count == 0
        assert view.status_text == "1 table"


@pytest.mark.asyncio
async def test_markup_in_a_cell_is_drawn_literally(table_env, monkeypatch) -> None:
    titles = {1: "[red]x[/]", 2: "\x1b[31mred\x1b[0m", 3: "[bold]b"}
    _patch_grid_reader(monkeypatch, _bars(3, title=lambda number: titles[number]))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        cells = [_grid(view).get_row_at(index)[1] for index in range(3)]
        assert [cell.plain for cell in cells] == [
            "[red]x[/]",
            "[31mred[0m",
            "[bold]b",
        ]
        assert all(not cell.spans for cell in cells)
        shown = "\n".join(_screen_lines(app))
        assert "[red]x[/]" in shown
        assert "[bold]b" in shown
        assert "\x1b" not in shown


@pytest.mark.asyncio
async def test_a_long_cell_is_clipped_in_the_grid_and_whole_in_the_data(
    table_env, monkeypatch
) -> None:
    _patch_grid_reader(monkeypatch, _bars(2, title=lambda number: "x" * 100))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        assert _grid_rows(view)[0][1] == "x" * (_CLIP - 1) + "…"
        assert view.grid_page is not None
        assert view.grid_page.rows[0][1] == "x" * 100


@pytest.mark.asyncio
async def test_a_null_cell_reads_null(table_env, grid_reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)

        assert {row[3] for row in _grid_rows(view)} == {"NULL"}


@pytest.mark.asyncio
async def test_back_to_tables_returns_to_the_list_and_keeps_the_search(
    table_env, monkeypatch
) -> None:
    other = _table("public.other", "Fund", estimated=3)
    fake = _patch_grid_reader(monkeypatch, _bars(), other)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        field = view.query_one(_SEARCH, Input)
        field.value = "bar"
        await pilot.pause()
        await _click_row(pilot, view, _BARS)
        await _settle(app, pilot)
        assert view.screen_name == "grid"

        await pilot.click(_BACK)
        await pilot.pause()

        assert view.screen_name == "list"
        assert view.grid_state is None
        assert view.query_one(_LIST_SCREEN).display is True
        assert view.query_one(_GRID_SCREEN).display is False
        assert view.search == "bar"
        assert field.value == "bar"
        assert _keys(view) == ["group:Fund", _BARS]
        assert _list_table(view).cursor_row == 1
        assert view.status_text == "1 of 2 tables"
        assert app.focused is _list_table(view)
        assert "public.bars" in "\n".join(_screen_lines(app))
        # Going back shows the list as it was; it is not read again.
        assert len(_calls(fake, "list_tables")) == 1

        await _click_row(pilot, view, _BARS)
        await _settle(app, pilot)
        assert _grid_ids(view) == list(range(1, _PAGE + 1))


@pytest.mark.asyncio
async def test_the_grid_fits_80x24(table_env, monkeypatch) -> None:
    _patch_grid_reader(monkeypatch, _wide())
    app = _make_shell(table_env)
    async with app.run_test(size=_NARROW) as pilot:
        view = await _open_grid(app, pilot, "public.wide")
        await pilot.pause()

        screen = app.screen.region
        controls = (_BACK, _PREVIOUS, _NEXT, _HIDDEN, _GRID_RELOAD)
        for selector in (*controls, _GRID_HEADER, _GRID_STATUS, _GRID):
            region = view.query_one(selector).region
            assert region.width > 0, selector
            assert region.height > 0, selector
            assert screen.contains_region(region), selector
        assert len({view.query_one(s).region.y for s in controls}) == 1
        assert view.query_one(_GRID).region.height >= 5
        assert _grid(view).max_scroll_x > 0
        assert "public.wide" in "\n".join(_screen_lines(app))


@pytest.mark.asyncio
async def test_the_grid_looks_right_at_120x40(table_env, grid_reader) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        await pilot.pause()

        screen = app.screen.region
        for selector in (_BACK, _PREVIOUS, _NEXT, _HIDDEN, _GRID_RELOAD, _GRID):
            assert screen.contains_region(view.query_one(selector).region), selector
        assert _grid(view).max_scroll_x == 0
        assert view.query_one(_GRID).region.height >= 20
        shown = "\n".join(_screen_lines(app))
        assert "title 1" in shown
        assert "Show hidden" in shown


# --- the grid as a widget of its own ---------------------------------------------


def test_a_read_is_stale_once_a_newer_one_has_started() -> None:
    counter = ReadCounter()
    assert counter.started is False

    first = counter.start()
    assert counter.started is True
    assert counter.is_current(first) is True

    second = counter.start()
    assert counter.is_current(first) is False
    assert counter.is_current(second) is True


class _LoneGridApp(App[None]):
    """Hosts a grid with no list around it, and counts the times it asks to go back."""

    def __init__(self, grid: TableGrid) -> None:
        super().__init__()
        self.grid = grid
        self.backs = 0

    def compose(self) -> ComposeResult:
        yield self.grid

    def on_table_grid_back_requested(self, event: TableGrid.BackRequested) -> None:
        self.backs += 1


@pytest.mark.asyncio
async def test_the_grid_reads_pages_and_asks_to_go_back_without_a_list(
    monkeypatch,
) -> None:
    _patch_grid_reader(monkeypatch, _bars())
    counter = ReadCounter()
    grid = TableGrid(counter, lambda: nullcontext(object()))
    app = _LoneGridApp(grid)
    async with app.run_test(size=_SIZE) as pilot:
        grid.open(TableRef("public", "bars"), None)
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert grid.header_text == "public.bars  ~120 rows  key order  page 1"
        assert grid.status_text == "50 rows"
        assert grid.page is not None
        assert len(grid.page.rows) == _PAGE

        await pilot.click(_NEXT)
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert grid.state is not None
        assert grid.state.page_number == 2

        await pilot.click(_BACK)
        await pilot.pause()
        assert app.backs == 1

        grid.reset()
        assert (grid.ref, grid.state, grid.page) == (None, None, None)
        assert counter.is_current(1) is False


# --- every failed read reaches the log -------------------------------------------

_VIEW_LOGGER = "fund.tui.views"
_NEEDLE = "secret-needle"


class _DriverError(Exception):
    """What psycopg2 raises under a SQLAlchemy ``DBAPIError``."""

    pgcode = "08006"


class _ClientDriverError(Exception):
    """A driver failure that never reached a statement, so it has no SQLSTATE."""


def _database_error(driver: Exception | None = None) -> OperationalError:
    """An error as SQLAlchemy words it: the statement and its bound values follow."""
    return OperationalError(
        "SELECT id FROM bars WHERE id > %(after)s",
        {"after": _NEEDLE},
        driver or _DriverError("connection to server was lost"),
    )


def _logged(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [record for record in caplog.records if record.name == _VIEW_LOGGER]


def test_the_cause_of_a_plain_failure_is_its_class_and_first_line() -> None:
    assert failure_cause(ConnectionError("down\nsecond")) == "ConnectionError: down"


def test_the_cause_of_a_database_error_leaves_out_the_statement_and_its_values() -> (
    None
):
    cause = failure_cause(_database_error())

    assert cause == "OperationalError: _DriverError (sqlstate 08006)"
    assert _NEEDLE not in cause


def test_the_cause_of_a_failure_before_a_statement_keeps_the_drivers_line() -> None:
    driver = _ClientDriverError("connection refused\nDETAIL: secret-needle")

    cause = failure_cause(_database_error(driver))

    assert cause == "OperationalError: _ClientDriverError: connection refused"
    assert _NEEDLE not in cause


@pytest.mark.asyncio
async def test_a_failed_list_read_is_logged_once_with_its_class_and_cause(
    table_env, reader, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    reader.error = _DatabaseDownError("db down")
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_list(app, pilot)
        await _reload(app, pilot)

    (record,) = _logged(caplog)
    assert record.levelname == "WARNING"
    assert "_DatabaseDownError: db down" in record.getMessage()
    assert "tables" in record.getMessage()


@pytest.mark.asyncio
async def test_a_failed_list_read_that_a_newer_read_replaced_is_still_logged(
    table_env, reader, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_list(app, pilot)
        shown = view.status_text
        old = view._reads.start()
        view._reads.start()

        view._apply_list(_ListRead(old, exc=_DatabaseDownError("db down")))

        (record,) = _logged(caplog)
        assert "_DatabaseDownError: db down" in record.getMessage()
        assert view.status_text == shown


@pytest.mark.asyncio
async def test_a_failed_exact_count_is_logged_with_the_table_and_its_cause(
    table_env, monkeypatch, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    _patch_reader(monkeypatch, _CountFailsReader(_catalog()))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_list(app, pilot)

    records = _logged(caplog)
    assert records
    assert all(record.levelname == "WARNING" for record in records)
    message = next(
        r.getMessage() for r in records if "public.paper_orders" in r.getMessage()
    )
    assert "row count of public.paper_orders failed" in message
    assert "failed: ConnectionError" in message


@pytest.mark.asyncio
async def test_a_failed_page_read_is_logged_without_the_bound_values(
    table_env, grid_reader, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        grid_reader.error = _database_error()
        assert _NEEDLE in str(grid_reader.error)

        await _press(app, pilot, _NEXT)
        await _press(app, pilot, _GRID_RELOAD)

        (record,) = _logged(caplog)
        assert record.levelname == "WARNING"
        assert record.exc_info is None
        assert "public.bars" in record.getMessage()
        assert "OperationalError" in record.getMessage()
        assert "08006" in record.getMessage()
        assert _NEEDLE not in caplog.text
        assert (
            view.status_text
            == "Could not read public.bars (OperationalError). Press Reload."
        )


@pytest.mark.asyncio
async def test_a_failed_page_read_that_is_not_a_database_error_keeps_its_traceback(
    table_env, grid_reader, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        await _open_grid(app, pilot)
        grid_reader.error = _DatabaseDownError("db down")

        await _press(app, pilot, _NEXT)

        (record,) = _logged(caplog)
        assert record.exc_info is not None
        assert "public.bars" in record.getMessage()
        assert "_DatabaseDownError: db down" in record.getMessage()


@pytest.mark.asyncio
async def test_a_failed_page_read_that_a_newer_read_replaced_is_still_logged(
    table_env, grid_reader, caplog
) -> None:
    caplog.set_level("WARNING", logger=_VIEW_LOGGER)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view = await _open_grid(app, pilot)
        shown = view.status_text
        old = view._reads.start()
        view._reads.start()

        view.grid._apply_grid(
            _GridRead(old, TableRef("public", "bars"), exc=_DatabaseDownError("down"))
        )

        (record,) = _logged(caplog)
        assert "public.bars" in record.getMessage()
        assert view.status_text == shown
