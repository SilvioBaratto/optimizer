"""Exporting the rows of the TABLE grid's view to a CSV file.

The export runs on a worker, off the event loop, over pages read through the same
``FakeTableReader`` the grid uses. The tests point ``FUND_EXPORT_DIR`` at a temporary
directory and read the file back.
"""

from __future__ import annotations

import csv
import datetime as dt
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from decimal import Decimal
from pathlib import Path

import pytest
from _table_fakes import FakeTable, FakeTableReader
from _table_tool_helpers import (
    SERIES,
    SERIES_ID,
    filter_to_the_instrument,
    series_table,
)
from portopt_db.table_browser import (
    EXPORT_ROW_CAP,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TablePage,
    TableRef,
)
from test_tui_table import (
    _HIDDEN,
    _SIZE,
    _WAIT_SECONDS,
    _click_header,
    _disabled,
    _open_grid,
    _page_requests,
    _patch_reader,
    _press,
    _settle,
    _until,
)
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``table_env``)
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui._views.table import TableView
from fund.tui._views.table_export_job import (
    EXPORT_PAGE_SIZE,
    ExportRefusedError,
    export_file_name,
    export_message,
    export_pages,
    write_export,
)
from fund.tui.app import ShellApp
from fund.tui.table_export import ExportResult

_EXPORT = "#table-export"
_LOGGER = "fund.tui.views"
_TABLES_BUTTON = "#table-back"
_NEXT = "#table-next"
_SMALL = 40
_THREE_PAGES = 2 * EXPORT_PAGE_SIZE + 2_000
_JUST_OVER_THE_CAP = EXPORT_ROW_CAP + 1
_CAP_WAIT_SECONDS = 120.0
_POLL_SECONDS = 0.05
_VISIBLE_HEADER = ["instrument_id", "date", "close", "volume", "note"]
_SERIES_REF = TableRef("public", "series")
_SOON = dt.datetime(2026, 12, 12, 9, 5, 7)


@pytest.fixture
def table_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The directory exports are written to."""
    directory = tmp_path / "exports"
    monkeypatch.setenv("FUND_EXPORT_DIR", str(directory))
    return directory


def _written(directory: Path) -> list[Path]:
    return sorted(directory.iterdir()) if directory.exists() else []


def _read_csv(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def _exporting(view: TableView) -> bool:
    return view.grid._export.busy


async def _wait(
    pilot: Pilot, condition: Callable[[], bool], seconds: float = _WAIT_SECONDS
) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(_POLL_SECONDS)


async def _open_series(
    app: ShellApp,
    pilot: Pilot,
    monkeypatch: pytest.MonkeyPatch,
    table: FakeTable | None = None,
    reader: FakeTableReader | None = None,
) -> tuple[TableView, FakeTableReader]:
    fake = reader or FakeTableReader([table or series_table(_SMALL)])
    _patch_reader(monkeypatch, fake)
    view = await _open_grid(app, pilot, SERIES)
    return view, fake


async def _export(
    app: ShellApp, pilot: Pilot, view: TableView, *, seconds: float = _WAIT_SECONDS
) -> None:
    """Press ``Export CSV`` and wait until the export has ended, however it ended."""
    button = view.query_one(_EXPORT, Button)
    await pilot.click(_EXPORT)
    await app.workers.wait_for_complete()
    await _wait(pilot, lambda: not _exporting(view), seconds)
    await _settle(app, pilot)
    # A button ignores a click while its press effect lasts, so the next press of a
    # test would otherwise land on nothing.
    await _wait(pilot, lambda: not button.has_class("-active"))


@pytest.mark.asyncio
async def test_export_writes_the_visible_columns_only(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)
        # Showing the hidden columns must not put them in the file.
        await _press(app, pilot, _HIDDEN)
        assert view.grid_state is not None and view.grid_state.show_hidden is True

        await _export(app, pilot, view)

        (path,) = _written(exports)
        rows = _read_csv(path)
        assert rows[0] == _VISIBLE_HEADER
        assert "payload" not in rows[0]
        assert len(rows) == _SMALL + 1
        assert view.status_text == f"wrote {_SMALL} rows"
        # The real id, never the ticker the grid draws for it.
        assert {row[0] for row in rows[1:]} == {str(SERIES_ID)}


@pytest.mark.asyncio
async def test_export_follows_the_columns_chosen_in_table_order(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)
        assert view.grid_state is not None
        view.grid_state.chosen = ("volume", "date")

        await _export(app, pilot, view)

        (path,) = _written(exports)
        assert _read_csv(path)[0] == ["date", "volume"]


@pytest.mark.asyncio
async def test_a_hidden_column_stays_out_even_when_it_is_among_the_chosen(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)
        assert view.grid_state is not None
        view.grid_state.chosen = ("date", "payload")

        await _export(app, pilot, view)

        (path,) = _written(exports)
        assert _read_csv(path)[0] == ["date"]


@pytest.mark.asyncio
async def test_export_neutralises_formula_text_and_reports_the_count(
    table_env, monkeypatch, exports: Path
) -> None:
    notes = {0: "=SUM(1)", 1: "+1", 2: "-2", 3: "@x", 4: "ok, fine", 5: "\tx"}
    table = series_table(
        len(notes),
        note=lambda n: notes[n],
        close=lambda n: Decimal("-5.5") if n == 0 else Decimal(n),
    )
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, table)

        await _export(app, pilot, view)

        (path,) = _written(exports)
        by_note = {row[4]: row for row in _read_csv(path)[1:]}
        assert set(by_note) == {"'=SUM(1)", "'+1", "'-2", "'@x", "ok, fine", "'\tx"}
        # A number is a number: its sign is not read as a formula.
        assert by_note["'=SUM(1)"][2] == "-5.5"
        assert view.status_text == "wrote 6 rows"


@pytest.mark.asyncio
async def test_a_table_of_one_row_says_row_not_rows(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, series_table(1))

        await _export(app, pilot, view)

        assert view.status_text == "wrote 1 row"


@pytest.mark.asyncio
async def test_export_stops_at_the_cap_and_says_so(
    table_env, monkeypatch, exports: Path
) -> None:
    table = series_table(_JUST_OVER_THE_CAP)
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, table)

        await _export(app, pilot, view, seconds=_CAP_WAIT_SECONDS)

        (path,) = _written(exports)
        assert len(_read_csv(path)) == EXPORT_ROW_CAP + 1
        assert view.status_text == "wrote 100,000 rows (cut at 100,000)"


@pytest.mark.asyncio
async def test_a_table_that_fills_a_page_exactly_ends_on_the_empty_page_after_it(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(
            app, pilot, monkeypatch, series_table(EXPORT_PAGE_SIZE)
        )

        await _export(app, pilot, view)

        reads = [r for r in _page_requests(fake) if r.limit == EXPORT_PAGE_SIZE]
        assert len(reads) == 2
        assert view.status_text == f"wrote {EXPORT_PAGE_SIZE:,} rows"


@pytest.mark.asyncio
async def test_export_repeats_the_view_page_by_page(
    table_env, monkeypatch, exports: Path
) -> None:
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, fake = await _open_series(
            app, pilot, monkeypatch, series_table(_THREE_PAGES)
        )
        await filter_to_the_instrument(view, pilot, fake)
        await _click_header(app, pilot, view, "volume")
        await _press(app, pilot, _NEXT)
        assert view.grid_state is not None and view.grid_state.page_number == 2
        filters = view.grid_state.filters

        await _export(app, pilot, view)

        pages = [r for r in _page_requests(fake) if r.limit == EXPORT_PAGE_SIZE]
        assert len(pages) == 3
        # From the first row, whatever page the grid is on.
        assert pages[0].after is None
        assert pages[1].after is not None
        assert pages[2].after is not None
        assert pages[1].after != pages[2].after
        for page in pages:
            assert page.filters == filters
            assert (page.sort, page.direction) == ("volume", SortDirection.ASC)
            assert page.columns == tuple(_VISIBLE_HEADER)
        (path,) = _written(exports)
        volumes = [int(row[3]) for row in _read_csv(path)[1:]]
        assert volumes == sorted(volumes)
        assert len(volumes) == _THREE_PAGES == len(set(volumes))


class _ThreadNotingReader(FakeTableReader):
    """Records the thread each export page is read on."""

    def __init__(self, tables: Sequence[FakeTable]) -> None:
        super().__init__(tables)
        self.threads: list[int] = []

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        if request.limit == EXPORT_PAGE_SIZE:
            self.threads.append(threading.get_ident())
        return super().read_page(detail, request)


@pytest.mark.asyncio
async def test_export_reads_off_the_event_loop(
    table_env, monkeypatch, exports: Path
) -> None:
    noting = _ThreadNotingReader([series_table(_SMALL)])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=noting)
        loop_thread = threading.get_ident()

        await _export(app, pilot, view)

        assert noting.threads
        assert loop_thread not in noting.threads


class _FailingExportReader(FakeTableReader):
    """Serves the grid's pages and the first export page, then fails or refuses."""

    def __init__(
        self,
        tables: Sequence[FakeTable],
        *,
        error: Exception | None = None,
        refusal: tuple[Refusal, str] | None = None,
    ) -> None:
        super().__init__(tables)
        self.export_error = error
        self.export_refusal = refusal

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        if request.limit == EXPORT_PAGE_SIZE and request.after is not None:
            if self.export_error is not None:
                raise self.export_error
            if self.export_refusal is not None:
                refusal, text = self.export_refusal
                return TablePage((), (), None, refusal, text)
        return super().read_page(detail, request)


@pytest.mark.asyncio
async def test_export_failure_shows_a_message_and_writes_no_partial_file_name_as_done(
    table_env, monkeypatch, exports: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    failing = _FailingExportReader(
        [series_table(_THREE_PAGES)], error=ConnectionError("down: hunter2")
    )
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=failing)

        await _export(app, pilot, view)

        assert view.status_text == "export failed (ConnectionError)"
        # No finished-looking file, and no half-written one either.
        assert _written(exports) == []
        messages = [r.getMessage() for r in caplog.records if r.name == _LOGGER]
        assert messages == [
            f"table {SERIES} export failed: ConnectionError: down: hunter2"
        ]
        assert _disabled(view, _EXPORT) is False

        failing.export_error = None
        await _export(app, pilot, view)

        assert view.status_text == f"wrote {_THREE_PAGES:,} rows"
        assert len(_written(exports)) == 1


@pytest.mark.asyncio
async def test_a_refused_export_page_says_why_and_leaves_no_file(
    table_env, monkeypatch, exports: Path
) -> None:
    failing = _FailingExportReader(
        [series_table(_THREE_PAGES)],
        refusal=(Refusal.TIMED_OUT, "The read took too long."),
    )
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=failing)

        await _export(app, pilot, view)

        assert view.status_text == "The read took too long."
        assert _written(exports) == []


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_written_says_so_without_the_path(
    table_env, monkeypatch, tmp_path: Path
) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("in the way")
    monkeypatch.setenv("FUND_EXPORT_DIR", str(blocker / "exports"))
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch)

        await _export(app, pilot, view)

        assert view.status_text.startswith("export failed (")
        assert str(tmp_path) not in view.status_text


class _BlockedExportReader(FakeTableReader):
    """Answers the export's first page only when the test lets it."""

    def __init__(self, tables: Sequence[FakeTable]) -> None:
        super().__init__(tables)
        self.entered = threading.Event()
        self.release = threading.Event()

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        if request.limit == EXPORT_PAGE_SIZE:
            self.entered.set()
            assert self.release.wait(_WAIT_SECONDS), "the test never released the read"
        return super().read_page(detail, request)


@pytest.mark.asyncio
async def test_a_second_export_cannot_start_while_one_runs(
    table_env, monkeypatch, exports: Path
) -> None:
    slow = _BlockedExportReader([series_table(_SMALL)])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=slow)

        await pilot.click(_EXPORT)
        await _until(pilot, slow.entered.is_set)

        assert _disabled(view, _EXPORT) is True
        view.grid.action_export()
        await pilot.pause()
        slow.release.set()
        await _wait(pilot, lambda: not _exporting(view))
        await _settle(app, pilot)

        reads = [r for r in _page_requests(slow) if r.limit == EXPORT_PAGE_SIZE]
        assert len(reads) == 1
        assert len(_written(exports)) == 1
        assert _disabled(view, _EXPORT) is False


@pytest.mark.asyncio
async def test_an_export_that_ends_after_the_table_closed_does_not_speak_for_it(
    table_env, monkeypatch, exports: Path
) -> None:
    slow = _BlockedExportReader([series_table(_SMALL)])
    app = _make_shell(table_env)
    async with app.run_test(size=_SIZE) as pilot:
        view, _fake = await _open_series(app, pilot, monkeypatch, reader=slow)
        await pilot.click(_EXPORT)
        await _until(pilot, slow.entered.is_set)

        await pilot.click(_TABLES_BUTTON)
        slow.release.set()
        await _wait(pilot, lambda: not _exporting(view))
        await _settle(app, pilot)

        assert view.screen_name == "list"
        assert len(_written(exports)) == 1
        assert not view.grid.status_text.startswith("wrote")


def test_the_file_is_named_after_the_table_and_the_time() -> None:
    assert export_file_name(_SERIES_REF, _SOON) == (
        "table-public.series-20261212-090507.csv"
    )


def test_a_table_name_cannot_put_a_path_in_the_file_name() -> None:
    name = export_file_name(TableRef("public", "../../etc/pass wd"), _SOON)

    assert "/" not in name
    assert " " not in name


@pytest.mark.parametrize(
    ("rows", "capped", "text"),
    [
        (0, False, "wrote 0 rows"),
        (1, False, "wrote 1 row"),
        (1_234, False, "wrote 1,234 rows"),
        (EXPORT_ROW_CAP, True, "wrote 100,000 rows (cut at 100,000)"),
    ],
)
def test_the_message_counts_rows_and_names_a_cut(
    rows: int, capped: bool, text: str
) -> None:
    assert export_message(ExportResult(rows=rows, capped=capped)) == text


def _page(rows: int, cursor: tuple[object, ...] | None) -> TablePage:
    return TablePage(("n",), tuple((n,) for n in range(rows)), cursor)


def test_pages_are_followed_until_a_page_has_no_cursor() -> None:
    served = {None: _page(2, (1,)), (1,): _page(2, (2,)), (2,): _page(1, None)}
    asked: list[object] = []

    def read(request: PageRequest) -> TablePage:
        asked.append(request.after)
        return served[request.after]

    first = PageRequest(table=_SERIES_REF, columns=("n",))

    assert len(list(export_pages(read, first))) == 5
    assert asked == [None, (1,), (2,)]


def test_a_refused_page_stops_the_rows_with_its_reason() -> None:
    def read(request: PageRequest) -> TablePage:
        return TablePage((), (), None, Refusal.WOULD_SCAN, "it would scan")

    with pytest.raises(ExportRefusedError) as raised:
        list(export_pages(read, PageRequest(table=_SERIES_REF, columns=("n",))))

    assert raised.value.detail == "it would scan"
    assert raised.value.refusal is Refusal.WOULD_SCAN


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """An empty directory of its own, apart from what the suite keeps in tmp_path."""
    directory = tmp_path / "files"
    directory.mkdir()
    return directory


def test_a_file_appears_under_its_name_only_once_it_is_whole(folder: Path) -> None:
    target = folder / "out.csv"

    def rows() -> Iterator[tuple[int]]:
        yield (1,)
        assert not target.exists()
        yield (2,)

    result = write_export(target, ["n"], rows())

    assert result == ExportResult(rows=2, capped=False)
    assert _read_csv(target) == [["n"], ["1"], ["2"]]
    assert [p.name for p in folder.iterdir()] == ["out.csv"]


def test_a_failed_write_leaves_neither_file(folder: Path) -> None:
    target = folder / "out.csv"

    def rows() -> Iterator[tuple[int]]:
        yield (1,)
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        write_export(target, ["n"], rows())

    assert list(folder.iterdir()) == []
