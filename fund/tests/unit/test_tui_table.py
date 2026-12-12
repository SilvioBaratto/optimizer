"""The ``TABLE`` function's list screen: every table of the database, grouped by domain.

``TableView`` reads the list through ``fund.observe`` on a worker. The tests patch an
in-memory ``FakeTableReader`` in for ``fund.readers.table_browser_reader``, so no
database is needed, and run the shell under Textual's headless pilot over an empty
SQLite file that only supplies sessions. The reads are driven by hand: a test decides
when a read starts and when its answer arrives.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from _table_fakes import FakeTable, FakeTableReader, make_table
from _workspace_helpers import open_view
from portopt_db.table_browser import SMALL_TABLE_BYTES, ColumnKind, TableInfo, TableRef
from portopt_db.table_notes import TABLE_GROUPS
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``table_env``)
from textual.message import Message
from textual.pilot import Pilot
from textual.widgets import DataTable, Input

from fund.tui._views.table import TableView, _estimate_text, _size_text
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
    assert _estimate_text(rows) == text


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
    assert _size_text(size) == text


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
