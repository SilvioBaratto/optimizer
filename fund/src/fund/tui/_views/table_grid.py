"""The grid screen of the TABLE function: one table's rows, a page at a time.

:class:`TableGrid` is the widget a host (``TableView``) shows in place of its list when
a table is opened. It reads the table's description and its pages through
``fund.observe`` on a worker, keeps what is on screen in a
:class:`~fund.tui._views.table_model.GridState` and draws it. It does not know about
the list. What it needs from its host is a :class:`ReadCounter` that the host shares
with its other reads, so that an answer the user has moved on from is dropped, and a
function that opens a read-only database session. What it tells its host is one
message, :class:`TableGrid.BackRequested`.

A page, a sort, a filter, the hidden columns or the columns chosen is tried on a copy of
the state and kept only once the page has been read, so the screen and the state never
disagree about what is shown, and a filter the reader refuses is dropped at once. Cells
are drawn through ``fund.tui.table_format``, so text nobody here wrote shows literally.
The filter row, the two dialogs, the instrument cells, the chart, the CSV export and the
date line are their own modules; this one reads, keeps the state and lays the parts out.

At module scope this imports Textual, Rich, the stdlib, the standard-library-only
``portopt_db`` port modules and the agent-stack-free ``fund.observe``, so ``import
fund.tui.app`` stays light.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, ClassVar

from portopt_db.table_browser import (
    ColumnFilter,
    FilterOp,
    PageRequest,
    Refusal,
    SortDirection,
    TableInfo,
    TablePage,
    TableRef,
)
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, DataTable, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.table_asof import AsOfReader, HeaderLine
from fund.tui._views.table_chart import ChartPane
from fund.tui._views.table_export_job import ExportJob
from fund.tui._views.table_failures import FailureLog, failure_cause
from fund.tui._views.table_filterbar import FilterBar
from fund.tui._views.table_instruments import InstrumentLabels, instrument_ids
from fund.tui._views.table_model import GridState
from fund.tui._views.table_reads import READ_GROUP, ReadCounter, SessionScope
from fund.tui._views.table_text import UNKNOWN, rows_text
from fund.tui._views.table_tools import CHART_ID, EXPORT_ID, OFF_CLASS, ToolButtons
from fund.tui._views.table_widgets import GridTable, toolbar_button

__all__ = [
    "READ_GROUP",
    "ReadCounter",
    "SessionScope",
    "TableGrid",
    "failure_cause",
]

_BODY_ID = "table-grid-body"
_TOOLBAR_ID = "table-grid-toolbar"
_HEADER_ID = "table-grid-header"
_STATUS_ID = "table-grid-status"
_GRID_ID = "table-grid"
_FILTERS_ID = "table-grid-filters"
_RELOAD_ID = "table-grid-reload"
_CHART_PANE_ID = "table-chart-pane"
_BACK_ID = "table-back"
_PREVIOUS_ID = "table-prev"
_NEXT_ID = "table-next"
_HIDDEN_ID = "table-hidden"

_READING = "Reading {table}…"
_FAILED = "Could not read {table} ({kind}). Press Reload."
_NOT_READ = "The page could not be read."
_NO_ROWS = "no rows on this page"
_EMPTY_TABLE = "This table has no rows."
_NO_MATCH = "No rows match the filters."
_NO_INSTRUMENT = "no instrument for {symbol}"
_KEY_ORDER_NOTE = "Shown in key order. {reason}"
_BACK_LABEL = "← Tables"
_HIDDEN_LABELS = {False: "○ Show hidden", True: "● Show hidden"}
# The date order is the table's own choice, so a refusal of it is retried in key order;
# a refusal of an order the user picked is theirs to see.
_FALLBACK_REFUSALS = frozenset(
    {Refusal.WOULD_SCAN, Refusal.COLUMN_NOT_INDEXED, Refusal.NOT_SORTABLE}
)


def _rows_label(info: TableInfo, exact: int | None) -> str:
    """The grid header's size of the table: ``~33.0M rows`` or ``rows unknown``."""
    text = rows_text(info, exact)
    return "rows unknown" if text == UNKNOWN else f"{text} rows"


def _header_parts(
    ref: TableRef, state: GridState | None, exact: int | None
) -> tuple[str, str]:
    """The line above the grid in two parts, with the table's date to go between.

    The first part is the table and its size, the second the page and its order. The
    page comes first because a narrow screen must never lose it.
    """
    if state is None:
        return ref.qualified, ""
    lead = f"{ref.qualified}  {_rows_label(state.detail.info, exact)}"
    return lead, f"page {state.page_number}  {state.order_label()}"


def _page_summary(page: TablePage, state: GridState) -> str:
    """The status line for a served page: how many rows, and whether it is the last.

    A first page with no rows says whether the table is empty or the filters leave
    nothing; a later empty page is only the end of the table.
    """
    count = len(page.rows)
    if count == 0:
        if not state.on_first_page:
            return _NO_ROWS
        return _NO_MATCH if state.filters else _EMPTY_TABLE
    rows = "1 row" if count == 1 else f"{count} rows"
    last = page.next_cursor is None and not state.on_first_page
    return f"{rows}, last page" if last else rows


def _failed_text(ref: TableRef, exc: BaseException) -> str:
    # The class alone: the message of a database error can carry connection details.
    return _FAILED.format(table=ref.qualified, kind=type(exc).__name__)


def _refusal_page(detail: str) -> TablePage:
    """A page that holds nothing and says why, for a request that was not run."""
    return TablePage(
        columns=(),
        rows=(),
        next_cursor=None,
        refusal=Refusal.BAD_VALUE,
        detail=detail,
    )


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


def _read_page(session: Any, state: GridState) -> tuple[TablePage, str]:
    """Read the page ``state`` describes, in key order if its date order is refused.

    ``state`` is the worker's own copy: when the date order is refused the page is read
    again in key order and the state is switched to it.

    Returns:
        The page (refused or served) and, when the order fell back, the sentence that
        says why.
    """
    request = state.request()
    page = observe.table_page(session, state.detail, request)
    if not _default_order_refused(state, request, page):
        return page, ""
    key_order = replace(request, sort=None, direction=SortDirection.ASC)
    retry = observe.table_page(session, state.detail, key_order)
    if retry.refusal is not None:
        return retry, ""
    state.fall_back_to_key_order()
    return retry, _KEY_ORDER_NOTE.format(reason=page.detail or _NOT_READ)


def _link_instrument(session: Any, state: GridState, symbol: str) -> TablePage | None:
    """Filter ``state`` to the instrument of ``symbol``.

    Returns:
        ``None`` once the filter is in place; a refusal that says there is no such
        instrument when the table has no instrument column or no instrument carries the
        symbol, in which case the state is left as it was.
    """
    column = state.detail.instrument_column
    identifier = (
        None if column is None else observe.table_instrument_id(session, symbol)
    )
    if column is None or identifier is None:
        return _refusal_page(_NO_INSTRUMENT.format(symbol=symbol))
    state.replace_filter(ColumnFilter(column, FilterOp.EQUALS, str(identifier)))
    return None


def _read_labels(session: Any, state: GridState, page: TablePage) -> InstrumentLabels:
    """Look up the tickers of the page and of its instrument filters in one batch."""
    ids = instrument_ids(state.detail, page, state.filters)
    if not ids:
        return InstrumentLabels()
    return InstrumentLabels(observe.table_instrument_labels(session, ids))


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
        labels: The tickers of the instrument ids on the page.
    """

    request: int
    ref: TableRef
    state: GridState | None = None
    page: TablePage | None = None
    note: str = ""
    exc: BaseException | None = None
    labels: InstrumentLabels = field(default_factory=InstrumentLabels)


def _fetch_grid(
    session: Any,
    request: int,
    ref: TableRef,
    state: GridState | None,
    symbol: str | None,
) -> _GridRead:
    """Read one page, describing the table first when there is no state yet.

    Args:
        session: The worker's read-only session.
        request: The number of the read, stamped on the result.
        ref: The table to read.
        state: The state to read the page of, or ``None`` for a table just opened.
        symbol: A ticker to filter the table by before reading, or ``None``.

    Returns:
        The result, holding the state it belongs to. A symbol that names no instrument
        comes back as a refused page, so the caller keeps its own state.
    """
    candidate = (
        GridState(observe.table_detail(session, ref)) if state is None else state
    )
    missing = None if symbol is None else _link_instrument(session, candidate, symbol)
    if missing is not None:
        return _GridRead(request, ref, candidate, missing)
    page, note = _read_page(session, candidate)
    labels = _read_labels(session, candidate, page)
    return _GridRead(request, ref, candidate, page, note, labels=labels)


class TableGrid(Vertical):
    """One table's rows in a grid: fifty to a page, sortable, filterable.

    ``open`` shows a table at once and reads its description and first page; the toolbar
    pages, toggles the hidden columns and reloads, a click on a column header sorts, and
    the filter row picks columns and filters. A refused page keeps the last one on
    screen with the reason, and a failed read keeps it with the class of the error,
    never its text, which can carry connection details.

    ``Chart`` replaces the grid, in the same panel, with a line chart of one numeric
    column against the date, and ``Export CSV`` writes the rows of the view to a file.
    The header also carries the date of the table's newest row, read once the first page
    is on screen.

    The keys, all hidden from the footer: ``n`` and ``p`` page, ``h`` shows or hides the
    hidden columns, ``f`` opens the filter dialog, ``c`` the column chooser, ``g`` the
    chart, ``e`` the export, ``r`` reloads and ``Escape`` goes back to the list, or from
    the chart to the grid.

    Attributes:
        ref: The table shown, or ``None`` before one is opened.
        state: What the grid shows of the table, or ``None`` until its description has
            been read.
        page: The page on screen, or ``None`` when none has been read.
        filter_bar: The row with the column and filter buttons, which the host tells the
            workspace's linked ticker.
        header: The line above the grid: table, size, page number, order and date.
        status_text: The line under the grid: how many rows, or why a page could not be
            shown.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("n", "next_page", "Next page", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
        Binding("h", "toggle_hidden", "Show hidden", show=False),
        Binding("f", "filter", "Filter", show=False),
        Binding("c", "columns", "Columns", show=False),
        Binding("g", "chart", "Chart", show=False),
        Binding("e", "export", "Export CSV", show=False),
        Binding("escape", "back", "Tables", show=False),
    ]

    DEFAULT_CSS = f"""
    TableGrid #{_BODY_ID} {{ height: 1fr; }}
    TableGrid #{_TOOLBAR_ID} {{ height: 1; }}
    TableGrid #{_TOOLBAR_ID} Button {{ width: auto; min-width: 0; margin-right: 1; }}
    TableGrid #{_TOOLBAR_ID} Button.{OFF_CLASS} {{ text-style: dim; }}
    TableGrid #{_HEADER_ID} {{ height: auto; text-style: bold; }}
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
        self.filter_bar = FilterBar(id=_FILTERS_ID)
        self.status_text = ""
        self._counter = counter
        self._session_scope = session_scope
        self._exact_rows: int | None = None
        self._labels = InstrumentLabels()
        self._failures = FailureLog()
        self.header = HeaderLine(id=_HEADER_ID)
        self._tools = ToolButtons()
        self._as_of = AsOfReader(self, session_scope, self.header)
        self._chart = ChartPane(
            counter,
            session_scope,
            self._set_status,
            self._show_chart,
            id=_CHART_PANE_ID,
        )
        self._export = ExportJob(
            self, session_scope, self._tools, self._set_status, lambda: self.ref
        )

    def compose(self) -> ComposeResult:
        """Yield the grid's parts, and the chart that takes their place when shown."""
        with Vertical(id=_BODY_ID):
            with Horizontal(id=_TOOLBAR_ID):
                yield toolbar_button(_BACK_LABEL, _BACK_ID)
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield toolbar_button(_HIDDEN_LABELS[False], _HIDDEN_ID)
                yield toolbar_button("Reload", _RELOAD_ID)
                yield self._tools.chart
                yield self._tools.export
            yield self.filter_bar
            yield self.header
            yield Static("", id=_STATUS_ID, markup=False)
            yield GridTable(id=_GRID_ID)
        yield self._chart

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
        self._labels = InstrumentLabels()
        self._exact_rows = exact_rows
        self._failures.clear()
        self._chart.close()
        self._as_of.clear()
        self._paint(ref)
        self._start_read(ref, None)

    def reset(self) -> None:
        """Forget the table; an answer still on its way for it is dropped."""
        self._counter.start()
        self.ref = None
        self.state = None
        self.page = None
        self._labels = InstrumentLabels()
        self._failures.clear()
        self._chart.close()
        self._as_of.clear()
        self._tools.sync(None)
        self.filter_bar.sync(None)

    def focus_table(self) -> None:
        """Move focus into the table, so its keys act on it."""
        self.query_one(f"#{_GRID_ID}").focus()

    def action_reload(self) -> None:
        """Read the page on screen again, or open the table again if it never opened."""
        if self.state is not None:
            self._go_to(self.state.copy())
        elif self.ref is not None:
            self._start_read(self.ref, None)

    def action_back(self) -> None:
        """Return from the chart to the grid, or ask the host to show the list."""
        if self._chart.is_open:
            self._chart.close()
            return
        self.post_message(self.BackRequested())

    def action_previous_page(self) -> None:
        """Read the page before this one, if there is one."""
        if self.state is None:
            return
        candidate = self.state.copy()
        if candidate.back():
            self._go_to(candidate)

    def action_next_page(self) -> None:
        """Read the page after this one, if this one was full."""
        state, page = self.state, self.page
        if state is None or page is None or page.next_cursor is None:
            return
        candidate = state.copy()
        candidate.advance(page)
        self._go_to(candidate)

    def action_toggle_hidden(self) -> None:
        """Show the columns hidden by default, or hide them again."""
        if self.state is None:
            return
        candidate = self.state.copy()
        candidate.show_hidden = not candidate.show_hidden
        self._go_to(candidate)

    def action_filter(self) -> None:
        """Open the dialog that adds a filter."""
        self.filter_bar.open_filter()

    def action_columns(self) -> None:
        """Open the dialog that chooses the columns shown."""
        self.filter_bar.open_columns()

    def action_chart(self) -> None:
        """Chart a numeric column against the date, or say why the table cannot be."""
        if self.state is None:
            return
        if self._tools.blockers:
            self._set_status(self._tools.why_not)
            return
        self._chart.open(self.state)

    def action_export(self) -> None:
        """Write the rows of the view, as filtered and sorted, to a CSV file."""
        if self.state is not None and not self._chart.is_open:
            self._export.start(self.state)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Run the toolbar button that was pressed."""
        actions = {
            _BACK_ID: self.action_back,
            _RELOAD_ID: self.action_reload,
            _PREVIOUS_ID: self.action_previous_page,
            _NEXT_ID: self.action_next_page,
            _HIDDEN_ID: self.action_toggle_hidden,
            CHART_ID: self.action_chart,
            EXPORT_ID: self.action_export,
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

    def on_filter_bar_edited(self, event: FilterBar.Edited) -> None:
        """Try a change of the state on a copy and read the page it describes."""
        event.stop()
        if self.state is None:
            return
        candidate = self.state.copy()
        event.edit(candidate)
        self._go_to(candidate)

    def on_filter_bar_instrument_requested(
        self, event: FilterBar.InstrumentRequested
    ) -> None:
        """Read the table filtered to the instrument of the linked ticker."""
        event.stop()
        if self.state is not None:
            ref = self.state.detail.info.ref
            self._start_read(ref, self.state.copy(), event.symbol)

    def _go_to(self, state: GridState) -> None:
        """Read the page ``state`` describes; ``state`` is kept once it is read."""
        self._start_read(state.detail.info.ref, state)

    def _start_read(
        self, ref: TableRef, state: GridState | None, symbol: str | None = None
    ) -> None:
        request = self._counter.start()
        self._set_status(_READING.format(table=ref.qualified))
        self.run_worker(
            partial(self._read, request, ref, state, symbol),
            thread=True,
            group=READ_GROUP,
            exclusive=True,
        )

    def _read(
        self, request: int, ref: TableRef, state: GridState | None, symbol: str | None
    ) -> None:
        """Read a page on a worker and hand it to the loop.

        A failure is returned, not raised, so the grid can say what happened.
        """
        try:
            with self._session_scope() as session:
                result = _fetch_grid(session, request, ref, state, symbol)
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
            self._failures.record(result.ref, result.exc)
        if not self._counter.is_current(result.request):
            return
        if result.exc is not None:
            self._set_status(_failed_text(result.ref, result.exc))
        elif result.state is not None and result.page is not None:
            self._failures.clear()
            self._answered(result.state, result.page, result.note, result.labels)

    def _answered(
        self, state: GridState, page: TablePage, note: str, labels: InstrumentLabels
    ) -> None:
        ref = state.detail.info.ref
        if page.refusal is not None:
            self._set_status(page.detail or _NOT_READ)
            # A table just opened has nothing else on screen, so its header and columns
            # are drawn even though its first page was refused; Reload reads it again.
            if self.state is None:
                self.state = state
                self._paint(ref)
                self._as_of.begin(state.detail)
            return
        opening = self.state is None
        self.state = state
        self.page = page
        self._labels = labels
        self._paint(ref)
        self._set_status(note or _page_summary(page, state))
        if opening:
            self._as_of.begin(state.detail)

    def _show_chart(self, shown: bool) -> None:
        """Swap the grid for the chart, or the chart for the grid."""
        self.query_one(f"#{_BODY_ID}").display = not shown
        self._chart.display = shown
        if shown:
            self._chart.chart_view.focus()
            return
        if self.state is not None and self.page is not None:
            # The chart's own reads wrote to the status line meanwhile.
            self._set_status(_page_summary(self.page, self.state))
        self.focus_table()

    def _paint(self, ref: TableRef) -> None:
        state, page = self.state, self.page
        self.header.show(*_header_parts(ref, state, self._exact_rows))
        self.query_one(f"#{_GRID_ID}", GridTable).show(state, page, self._labels)
        self.filter_bar.sync(state, self._labels)
        self._tools.sync(state)
        previous = self.query_one(f"#{_PREVIOUS_ID}", Button)
        previous.disabled = state is None or state.on_first_page
        following = self.query_one(f"#{_NEXT_ID}", Button)
        following.disabled = page is None or page.next_cursor is None
        hidden = self.query_one(f"#{_HIDDEN_ID}", Button)
        hidden.disabled = state is None
        hidden.label = _HIDDEN_LABELS[state is not None and state.show_hidden]

    def _set_status(self, text: str) -> None:
        # The text can carry a table or column name from the catalog, or a reason the
        # reader built from one.
        self.status_text = strip_control(text)
        self.query_one(f"#{_STATUS_ID}", Static).update(self.status_text)
