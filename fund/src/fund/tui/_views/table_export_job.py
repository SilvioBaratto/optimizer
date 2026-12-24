"""Write the rows of the TABLE grid's view to a CSV file, off the event loop.

An export repeats the grid's request, with its filters and order but not its page, over
pages of :data:`EXPORT_PAGE_SIZE` rows until the table runs out or the cap is reached.
Only the columns the grid shows by default are written: a column hidden by default (a
payload, a free text) is never exported, whether or not ``Show hidden`` is on. The
instrument column keeps its real id, never the ticker the grid draws for it.

The file is written under a ``.part`` name and renamed once the last row is in, so a
refused page, a lost connection or a killed process never leaves a file that looks
finished.

:func:`export_pages`, :func:`write_export` and the message and name helpers are plain
functions over a page reader; :class:`ExportJob` is the worker glue. At module scope
this imports Textual, the stdlib, the standard-library-only ``portopt_db`` port,
``fund.observe`` (agent-stack-free) and the export modules, so ``import fund.tui.app``
stays light.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from portopt_db.table_browser import (
    EXPORT_ROW_CAP,
    PageRequest,
    Refusal,
    TableDetail,
    TablePage,
    TableRef,
)
from textual.widget import Widget

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_model import GridState
from fund.tui._views.table_reads import SessionScope
from fund.tui._views.table_tools import ToolButtons
from fund.tui.exports import export_path
from fund.tui.table_export import ExportResult, write_table_csv

__all__ = [
    "EXPORT_GROUP",
    "EXPORT_PAGE_SIZE",
    "ExportJob",
    "ExportRefusedError",
    "export_columns",
    "export_file_name",
    "export_message",
    "export_pages",
    "write_export",
]

EXPORT_GROUP = "table-export"
# The reader serves up to ``CHART_ROW_LIMIT`` rows a page; a page this size keeps one
# statement well inside its time limit and 100,000 rows to twenty reads.
EXPORT_PAGE_SIZE = 5_000
_PART_SUFFIX = ".part"
_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]")
_EXPORTING = "Exporting {table}…"
_FAILED = "export failed ({kind})"
_NOT_WRITTEN = "export failed"
_NO_COLUMNS = "there are no columns to export"


class ExportRefusedError(Exception):
    """The reader refused a page of the export.

    Attributes:
        refusal: Why the reader did not run the request.
        detail: The sentence the reader gave a user for it; it can name a column or a
            table but never a value, and is shown to the user, not logged.
    """

    def __init__(self, refusal: Refusal, detail: str) -> None:
        super().__init__(refusal.value)
        self.refusal = refusal
        self.detail = detail


def export_columns(state: GridState) -> tuple[str, ...]:
    """List the columns an export writes: the chosen ones that are not hidden.

    Args:
        state: What the grid shows of the table.

    Returns:
        The names in table order, which is the order of the file's columns.
    """
    chosen = set(state.chosen)
    return tuple(
        column.name
        for column in state.detail.columns
        if column.name in chosen and not column.hidden
    )


def export_file_name(ref: TableRef, moment: dt.datetime) -> str:
    """Name an export ``table-<schema>.<name>-<YYYYmmdd-HHMMSS>.csv``.

    Args:
        ref: The table exported.
        moment: When the export starts.

    Returns:
        A name that holds no path separator whatever the table is called.
    """
    safe = _UNSAFE_NAME_CHARS.sub("_", ref.qualified)
    return f"table-{safe}-{moment:%Y%m%d-%H%M%S}.csv"


def export_message(result: ExportResult) -> str:
    """Say what an export wrote: ``wrote 120 rows``, or that the table was cut.

    Args:
        result: What :func:`write_export` returned.
    """
    rows = "1 row" if result.rows == 1 else f"{result.rows:,} rows"
    cut = f" (cut at {EXPORT_ROW_CAP:,})" if result.capped else ""
    return f"wrote {rows}{cut}"


def export_pages(
    read: Callable[[PageRequest], TablePage], first: PageRequest
) -> Iterator[tuple[object, ...]]:
    """Yield the rows of a request page by page, following each page's cursor.

    Args:
        read: Reads one page of a request.
        first: The request for the first page, with no cursor.

    Yields:
        Each row in turn; the next page is read only once the last row of the one
        before has been taken.

    Raises:
        ExportRefusedError: The reader refused a page.
    """
    request = first
    while True:
        page = read(request)
        if page.refusal is not None:
            raise ExportRefusedError(page.refusal, page.detail)
        yield from page.rows
        if page.next_cursor is None:
            return
        request = replace(request, after=page.next_cursor)


def write_export(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> ExportResult:
    """Write the rows to ``path``, which only exists once the whole file is written.

    Args:
        path: The finished file's path.
        header: The column names.
        rows: The rows, read as they are written.

    Returns:
        How many rows were written and whether the table was cut at the cap.

    Raises:
        Exception: Whatever the rows or the file raise. The partial file is removed
            first.
    """
    unfinished = path.with_name(path.name + _PART_SUFFIX)
    try:
        result = write_table_csv(unfinished, header, rows)
        unfinished.replace(path)
    except BaseException:
        unfinished.unlink(missing_ok=True)
        raise
    return result


@dataclass(frozen=True)
class _ExportPlan:
    """Everything the worker needs to export one view.

    Attributes:
        detail: The table's description, which the reader takes with each request.
        columns: The columns to write.
        first: The request for the first page.
        name: The file's name.
    """

    detail: TableDetail
    columns: tuple[str, ...]
    first: PageRequest
    name: str


@dataclass(frozen=True)
class _ExportOutcome:
    """How an export ended.

    Attributes:
        ref: The table exported.
        message: What the user is told.
        exc: What the export raised, else ``None``.
    """

    ref: TableRef
    message: str
    exc: BaseException | None = None


class ExportJob:
    """Runs one export at a time on a worker and tells the grid how it ended.

    The ``Export CSV`` button is off from the start until the outcome arrives, whatever
    the grid shows by then, so two exports never write one file. The outcome is told to
    the user only while the table it belongs to is still the one open.
    """

    def __init__(
        self,
        host: Widget,
        session_scope: SessionScope,
        tools: ToolButtons,
        report: Callable[[str], None],
        current_table: Callable[[], TableRef | None],
    ) -> None:
        """Hold what an export needs.

        Args:
            host: The widget the worker runs on.
            session_scope: Opens a short-lived, read-only database session as a
                context manager; called on a worker thread, once for each page.
            tools: The toolbar buttons, which this turns off while it runs.
            report: Shows a line to the user.
            current_table: The table the grid shows now, or ``None``.
        """
        self._host = host
        self._session_scope = session_scope
        self._tools = tools
        self._report = report
        self._current_table = current_table
        self._busy = False
        self._failures = FailureLog("export")

    @property
    def busy(self) -> bool:
        """Whether an export is running; none can start until it ends."""
        return self._busy

    def start(self, state: GridState) -> None:
        """Export the rows ``state`` describes, unless an export is already running.

        Args:
            state: What the grid shows: its filters, order and chosen columns are the
                export's, its page is not.
        """
        if self._busy:
            return
        columns = export_columns(state)
        if not columns:
            self._report(_NO_COLUMNS)
            return
        ref = state.detail.info.ref
        first = replace(
            state.request(), columns=columns, after=None, limit=EXPORT_PAGE_SIZE
        )
        name = export_file_name(ref, dt.datetime.now())
        self._busy = True
        self._tools.set_busy(True)
        self._report(_EXPORTING.format(table=strip_control(ref.qualified)))
        plan = _ExportPlan(state.detail, columns, first, name)
        self._host.run_worker(
            partial(self._run, plan), thread=True, group=EXPORT_GROUP, exclusive=True
        )

    def _read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        with self._session_scope() as session:
            return observe.table_page(session, detail, request)

    def _run(self, plan: _ExportPlan) -> None:
        """Write the file on a worker and hand the outcome to the loop."""
        ref = plan.detail.info.ref
        rows = export_pages(partial(self._read_page, plan.detail), plan.first)
        try:
            result = write_export(export_path(plan.name), plan.columns, rows)
            outcome = _ExportOutcome(ref, export_message(result))
        except ExportRefusedError as refusal:
            message = strip_control(refusal.detail) or _NOT_WRITTEN
            outcome = _ExportOutcome(ref, message, refusal)
        except Exception as exc:  # any failure becomes a message, never a crash
            # The class alone: the message of a database error can carry connection
            # details, and a file error carries a path.
            outcome = _ExportOutcome(ref, _FAILED.format(kind=type(exc).__name__), exc)
        # The loop is gone once the app has exited while an export was still running.
        with suppress(RuntimeError):
            self._host.app.call_from_thread(self._finish, outcome)

    def _finish(self, outcome: _ExportOutcome) -> None:
        self._busy = False
        self._tools.set_busy(False)
        if outcome.exc is None:
            self._failures.clear()
        else:
            self._failures.record(outcome.ref, outcome.exc)
        # Another table's grid would show a line that is not about it.
        if self._current_table() == outcome.ref:
            self._report(outcome.message)
