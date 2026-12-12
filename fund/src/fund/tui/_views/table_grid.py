"""The grid screen of the TABLE function: one table's rows, a page at a time.

:class:`TableGrid` is the widget a host (``TableView``) shows in place of its list when
a table is opened. It reads the table's description and its pages through
``fund.observe`` on a worker, keeps what is on screen in a
:class:`~fund.tui._views.table_model.GridState` and draws it. It does not know about
the list. What it needs from its host is a :class:`ReadCounter` that the host shares
with its other reads, so that an answer the user has moved on from is dropped, and a
function that opens a read-only database session. What it tells its host is one
message, :class:`TableGrid.BackRequested`.

A page, a sort or the hidden columns is tried on a copy of the state and kept only once
the page has been read, so the screen and the state never disagree about what is shown.
Cells are drawn through ``fund.tui.table_format``, so text nobody here wrote shows
literally.

At module scope this imports Textual, Rich, the stdlib, the standard-library-only
``portopt_db`` port modules and the agent-stack-free ``fund.observe``, so ``import
fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, suppress
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, ClassVar

from portopt_db.table_browser import (
    ColumnKind,
    PageRequest,
    Refusal,
    SortDirection,
    TableInfo,
    TablePage,
    TableRef,
)
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, DataTable, Static

from fund import observe
from fund.tui._views.shell import _error_text, logger
from fund.tui._views.table_model import GridState
from fund.tui._views.table_text import UNKNOWN, clip, rows_text
from fund.tui.table_format import as_text, format_cell

__all__ = [
    "READ_GROUP",
    "ReadCounter",
    "SessionScope",
    "TableGrid",
    "failure_cause",
    "toolbar_button",
]

READ_GROUP = "table-read"
SessionScope = Callable[[], AbstractContextManager[Any]]

_TOOLBAR_ID = "table-grid-toolbar"
_HEADER_ID = "table-grid-header"
_STATUS_ID = "table-grid-status"
_GRID_ID = "table-grid"
_RELOAD_ID = "table-grid-reload"
_BACK_ID = "table-back"
_PREVIOUS_ID = "table-prev"
_NEXT_ID = "table-next"
_HIDDEN_ID = "table-hidden"

_CELL_CHARS = 40
_HIDDEN_CELL = "(hidden)"
_READING = "Reading {table}…"
_FAILED = "Could not read {table} ({kind}). Press Reload."
_NOT_READ = "The page could not be read."
_NO_ROWS = "no rows on this page"
_KEY_ORDER_NOTE = "Shown in key order. {reason}"
_BACK_LABEL = "← Tables"
_HIDDEN_LABELS = {False: "○ Show hidden", True: "● Show hidden"}
# The date order is the table's own choice, so a refusal of it is retried in key order;
# a refusal of an order the user picked is theirs to see.
_FALLBACK_REFUSALS = frozenset(
    {Refusal.WOULD_SCAN, Refusal.COLUMN_NOT_INDEXED, Refusal.NOT_SORTABLE}
)


class ReadCounter:
    """Numbers a view's reads so an answer older than the newest read can be told apart.

    A host shares one counter between all the screens it reads for. Starting a read, or
    closing a screen, makes every earlier answer stale; the answer of a read that was
    cancelled while its thread was still running is therefore dropped when it arrives.
    """

    def __init__(self) -> None:
        self._latest = 0

    @property
    def started(self) -> bool:
        """Whether any read has been started."""
        return self._latest > 0

    def start(self) -> int:
        """Number a new read, which makes every earlier one stale.

        Returns:
            The number to stamp on the read and to ask :meth:`is_current` about.
        """
        self._latest += 1
        return self._latest

    def is_current(self, request: int) -> bool:
        """Whether no read has started since ``request`` did."""
        return request == self._latest


def failure_cause(exc: BaseException) -> str:
    """Describe a failed read for the log: its class and cause, never a bound value.

    A database error's text ends with the statement and its bound parameters, which
    are the cursor of the page and the text a user typed into a filter. Of those only
    the driver's class and the SQLSTATE are kept; a failure with no SQLSTATE never
    reached a statement (a lost connection), so the driver's first line is safe to add.

    Args:
        exc: What the read raised.

    Returns:
        One line, ``Type: cause``.
    """
    driver = getattr(exc, "orig", None)
    if driver is None:
        return _error_text(exc)
    state = getattr(driver, "pgcode", None)
    if state:
        return f"{type(exc).__name__}: {type(driver).__name__} (sqlstate {state})"
    return f"{type(exc).__name__}: {_error_text(driver)}"


def _traceback_source(exc: BaseException) -> BaseException | None:
    # The last line of a database error's traceback is its full text, bound values
    # included, so only other failures (a bug in the reader, say) keep theirs.
    return None if getattr(exc, "orig", None) is not None else exc


def toolbar_button(label: str, button_id: str) -> Button:
    """Build a one-line toolbar button that does not take the keyboard when clicked.

    Args:
        label: The button's text.
        button_id: Its widget id.
    """
    button = Button(label, id=button_id, compact=True)
    # A click must not pull the keyboard out of the table.
    button.can_focus = False
    return button


def _rows_label(info: TableInfo, exact: int | None) -> str:
    """The grid header's size of the table: ``~33.0M rows`` or ``rows unknown``."""
    text = rows_text(info, exact)
    return "rows unknown" if text == UNKNOWN else f"{text} rows"


def _grid_header(ref: TableRef, state: GridState | None, exact: int | None) -> str:
    """The line above the grid: the table, its size, its order and the page."""
    if state is None:
        return ref.qualified
    parts = (
        ref.qualified,
        _rows_label(state.detail.info, exact),
        state.order_label(),
        f"page {state.page_number}",
    )
    return "  ".join(parts)


def _page_summary(page: TablePage, *, first_page: bool) -> str:
    """The status line for a served page: how many rows, and whether it is the last."""
    count = len(page.rows)
    if count == 0:
        return _NO_ROWS
    rows = "1 row" if count == 1 else f"{count} rows"
    last = page.next_cursor is None and not first_page
    return f"{rows}, last page" if last else rows


def _value_cell(value: object, kind: ColumnKind) -> Text:
    """One cell of the grid, clipped to fit and drawn literally."""
    cell = as_text(clip(format_cell(value, kind), _CELL_CHARS))
    if value is None:
        cell.style = "dim"
    elif kind is ColumnKind.NUMBER:
        cell.justify = "right"
    return cell


def _grid_rows(state: GridState, page: TablePage) -> list[tuple[Text, ...]]:
    """Build the grid's rows, one cell per header column.

    A column hidden by default has no value in the page, so its cells read
    ``(hidden)`` until the user shows it.
    """
    position = {name: index for index, name in enumerate(page.columns)}
    shown = [
        (name, state.column(name).kind, state.is_masked(name))
        for name in state.display_columns()
    ]
    return [
        tuple(
            Text(_HIDDEN_CELL, style="dim")
            if hidden
            else _value_cell(row[position[name]], kind)
            for name, kind, hidden in shown
        )
        for row in page.rows
    ]


def _default_order_refused(
    state: GridState, request: PageRequest, page: TablePage
) -> bool:
    """Whether the first page under the table's own date order was refused."""
    return (
        page.refusal in _FALLBACK_REFUSALS
        and state.is_default_order
        and request.sort is not None
        and request.after is None
    )


def _fetch_grid(
    session: Any, ref: TableRef, state: GridState | None
) -> tuple[GridState, TablePage, str]:
    """Read one page, describing the table first when there is no state yet.

    The state is the worker's own copy: when the date order is refused the page is read
    again in key order and the state is switched to it.

    Returns:
        The state the page belongs to, the page (refused or served) and, when the order
        fell back, the sentence that says why.
    """
    candidate = (
        GridState(observe.table_detail(session, ref)) if state is None else state
    )
    request = candidate.request()
    page = observe.table_page(session, candidate.detail, request)
    if not _default_order_refused(candidate, request, page):
        return candidate, page, ""
    key_order = replace(request, sort=None, direction=SortDirection.ASC)
    retry = observe.table_page(session, candidate.detail, key_order)
    if retry.refusal is not None:
        return candidate, retry, ""
    candidate.fall_back_to_key_order()
    return candidate, retry, _KEY_ORDER_NOTE.format(reason=page.detail or _NOT_READ)


@dataclass(frozen=True)
class _GridRead:
    """One read of a table's page, with its description when the table was just opened.

    Attributes:
        request: The number of the request that started the read.
        ref: The table read.
        state: The state the page belongs to; ``None`` when the read failed.
        page: The page, served or refused; ``None`` when the read failed.
        note: Why the table's own order was dropped for key order, else empty.
        exc: What the read raised, else ``None``.
    """

    request: int
    ref: TableRef
    state: GridState | None = None
    page: TablePage | None = None
    note: str = ""
    exc: BaseException | None = None


class TableGrid(Vertical):
    """One table's rows in a grid: fifty to a page, sortable, with hidden columns.

    ``open`` shows a table at once and reads its description and first page; the toolbar
    pages, toggles the hidden columns and reloads, and a click on a column header sorts.
    A refused page keeps the last one on screen with the reason, and a failed read keeps
    it with the class of the error, never its text, which can carry connection details.

    Attributes:
        ref: The table shown, or ``None`` before one is opened.
        state: What the grid shows of the table, or ``None`` until its description has
            been read.
        page: The page on screen, or ``None`` when none has been read.
        header_text: The line above the grid: table, size, order and page number.
        status_text: The line under it: how many rows, or why a page could not be shown.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
    ]

    DEFAULT_CSS = f"""
    TableGrid #{_TOOLBAR_ID} {{ height: 1; }}
    TableGrid #{_TOOLBAR_ID} Button {{ width: auto; min-width: 0; margin-right: 1; }}
    TableGrid #{_HEADER_ID} {{
        height: 1; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    TableGrid #{_STATUS_ID} {{
        height: 1; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    TableGrid #{_GRID_ID} {{ height: 1fr; }}
    """

    class BackRequested(Message):
        """The user pressed ``← Tables``; the host decides what to show instead."""

    def __init__(
        self, counter: ReadCounter, session_scope: SessionScope, **kwargs: Any
    ) -> None:
        """Build a grid that shows nothing until ``open`` is called.

        Args:
            counter: The counter the host shares with its other reads.
            session_scope: Opens a short-lived, read-only database session as a context
                manager; called on a worker thread.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self.ref: TableRef | None = None
        self.state: GridState | None = None
        self.page: TablePage | None = None
        self.header_text = ""
        self.status_text = ""
        self._counter = counter
        self._session_scope = session_scope
        self._exact_rows: int | None = None
        self._last_error: str | None = None

    def compose(self) -> ComposeResult:
        """Yield the toolbar, the header and status lines and the table."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button(_BACK_LABEL, _BACK_ID)
            yield toolbar_button("Previous", _PREVIOUS_ID)
            yield toolbar_button("Next", _NEXT_ID)
            yield toolbar_button(_HIDDEN_LABELS[False], _HIDDEN_ID)
            yield toolbar_button("Reload", _RELOAD_ID)
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_STATUS_ID, markup=False)
        yield DataTable[Text](id=_GRID_ID, cursor_type="row")

    def open(self, ref: TableRef, exact_rows: int | None) -> None:
        """Show ``ref`` and read its description and first page.

        Whatever was open before is forgotten, and an answer still on its way for it is
        dropped.

        Args:
            ref: The table to open, as listed.
            exact_rows: The count the list read exactly for a table the planner had no
                estimate for, or ``None``.
        """
        self.ref = ref
        self.state = None
        self.page = None
        self._exact_rows = exact_rows
        self._paint(ref)
        self._start_read(ref, None)

    def reset(self) -> None:
        """Forget the table; an answer still on its way for it is dropped."""
        self._counter.start()
        self.ref = None
        self.state = None
        self.page = None

    def focus_table(self) -> None:
        """Move focus into the table, so its keys act on it."""
        self.query_one(f"#{_GRID_ID}").focus()

    def action_reload(self) -> None:
        """Read the page on screen again, or open the table again if it never opened."""
        if self.state is not None:
            self._go_to(self.state.copy())
        elif self.ref is not None:
            self._start_read(self.ref, None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Run the toolbar button that was pressed."""
        actions = {
            _BACK_ID: self._back,
            _RELOAD_ID: self.action_reload,
            _PREVIOUS_ID: self._previous_page,
            _NEXT_ID: self._next_page,
            _HIDDEN_ID: self._toggle_hidden,
        }
        action = actions.get(event.button.id or "")
        if action is not None:
            event.stop()
            action()

    def on_data_table_header_selected(self, event: DataTable.HeaderSelected) -> None:
        """Sort by the clicked column, or say why the table cannot be sorted by it."""
        event.stop()
        state = self.state
        if state is None:
            return
        column = str(event.column_key.value)
        allowed, reason = state.can_sort(column)
        if not allowed:
            self._set_status(reason)
            return
        candidate = state.copy()
        candidate.toggle_sort(column)
        self._go_to(candidate)

    def _back(self) -> None:
        self.post_message(self.BackRequested())

    def _previous_page(self) -> None:
        if self.state is None:
            return
        candidate = self.state.copy()
        if candidate.back():
            self._go_to(candidate)

    def _next_page(self) -> None:
        state, page = self.state, self.page
        if state is None or page is None or page.next_cursor is None:
            return
        candidate = state.copy()
        candidate.advance(page)
        self._go_to(candidate)

    def _toggle_hidden(self) -> None:
        if self.state is None:
            return
        candidate = self.state.copy()
        candidate.show_hidden = not candidate.show_hidden
        self._go_to(candidate)

    def _go_to(self, state: GridState) -> None:
        """Read the page ``state`` describes; ``state`` is kept once it is read."""
        self._start_read(state.detail.info.ref, state)

    def _start_read(self, ref: TableRef, state: GridState | None) -> None:
        request = self._counter.start()
        self._set_status(_READING.format(table=ref.qualified))
        self.run_worker(
            partial(self._read, request, ref, state),
            thread=True,
            group=READ_GROUP,
            exclusive=True,
        )

    def _read(self, request: int, ref: TableRef, state: GridState | None) -> None:
        """Read a page on a worker and hand it to the loop.

        A failure is returned, not raised, so the grid can say what happened.
        """
        try:
            with self._session_scope() as session:
                served, page, note = _fetch_grid(session, ref, state)
            result = _GridRead(request, ref, served, page, note)
        except Exception as exc:  # any read failure becomes a message, never a crash
            result = _GridRead(request, ref, exc=exc)
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply_grid, result)

    def _apply_grid(self, result: _GridRead) -> None:
        """Take a finished page, unless the table was closed or another read started.

        A failed read is logged even then: it happened whoever is still looking.
        """
        if result.exc is not None:
            self._log_failure(result.ref, result.exc)
        if not self._counter.is_current(result.request):
            return
        if result.exc is not None:
            self._failed(result.ref, result.exc)
        elif result.state is not None and result.page is not None:
            self._last_error = None
            self._answered(result.state, result.page, result.note)

    def _log_failure(self, ref: TableRef, exc: BaseException) -> None:
        cause = failure_cause(exc)
        # A persistent fault would otherwise log the same traceback on every Reload.
        if self._last_error != cause:
            logger.warning(
                "table %s read failed: %s",
                ref.qualified,
                cause,
                exc_info=_traceback_source(exc),
            )
        self._last_error = cause

    def _failed(self, ref: TableRef, exc: BaseException) -> None:
        # The class alone: the message of a database error can carry connection details.
        kind = type(exc).__name__
        self._set_status(_FAILED.format(table=ref.qualified, kind=kind))

    def _answered(self, state: GridState, page: TablePage, note: str) -> None:
        ref = state.detail.info.ref
        if page.refusal is not None:
            self._set_status(page.detail or _NOT_READ)
            # A table just opened has nothing else on screen, so its header and columns
            # are drawn even though its first page was refused; Reload reads it again.
            if self.state is None:
                self.state = state
                self._paint(ref)
            return
        self.state = state
        self.page = page
        self._paint(ref)
        self._set_status(note or _page_summary(page, first_page=state.on_first_page))

    def _paint(self, ref: TableRef) -> None:
        state, page = self.state, self.page
        self.header_text = _grid_header(ref, state, self._exact_rows)
        self.query_one(f"#{_HEADER_ID}", Static).update(self.header_text)
        table = self.query_one(f"#{_GRID_ID}", DataTable)
        table.clear(columns=True)
        if state is not None:
            for name in state.display_columns():
                table.add_column(as_text(state.header_label(name)), key=name)
            if page is not None:
                for cells in _grid_rows(state, page):
                    table.add_row(*cells)
        self._sync_buttons(state, page)

    def _sync_buttons(self, state: GridState | None, page: TablePage | None) -> None:
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = (
            state is None or state.on_first_page
        )
        self.query_one(f"#{_NEXT_ID}", Button).disabled = (
            page is None or page.next_cursor is None
        )
        hidden = self.query_one(f"#{_HIDDEN_ID}", Button)
        hidden.disabled = state is None
        hidden.label = _HIDDEN_LABELS[state is not None and state.show_hidden]

    def _set_status(self, text: str) -> None:
        self.status_text = text
        self.query_one(f"#{_STATUS_ID}", Static).update(text)
