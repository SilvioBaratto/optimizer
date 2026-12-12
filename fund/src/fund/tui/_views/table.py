"""The TABLE view: every table of the database, and the rows of one table.

``TableView`` opens on a list with one row per table under a heading for its domain
group, in the order of ``portopt_db.table_notes.TABLE_GROUPS``. The list is read once
when the view is first shown, and again on ``Reload`` or ``r``, on a worker through
``fund.observe``; typing in the search box filters what was read and never reads again.
A row count that the planner could not estimate is counted exactly while the table is
small and shown as ``unknown`` otherwise, and an estimate always carries a ``~`` because
it is one.

Opening a table replaces the list, in the same panel, with a grid of its rows, fifty to
a page. A page, a sort or the hidden columns is tried on a copy of the grid's state and
kept only once the page has been read, so the screen and the state never disagree about
what is shown. Cells are drawn through ``fund.tui.table_format``, so text nobody here
wrote shows literally.

At module scope this imports Textual, Rich, the stdlib, the standard-library-only
``portopt_db`` port modules and the agent-stack-free ``fund.observe``, so ``import
fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, ClassVar, Literal

from portopt_db.table_browser import (
    ColumnKind,
    PageRequest,
    Refusal,
    SortDirection,
    TableInfo,
    TablePage,
    TableRef,
)
from portopt_db.table_notes import TABLE_GROUPS, UNMAPPED_NOTE
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widget import Widget
from textual.widgets import Button, DataTable, Input, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.shell import ShellView, _keep_cursor, logger
from fund.tui._views.table_model import GridState
from fund.tui.table_format import as_text, format_cell

__all__ = ["TableView"]

_LIST_ID = "table-list"
_SEARCH_ID = "table-search"
_RELOAD_ID = "table-reload"
_STATUS_ID = "table-status"
_TOOLBAR_ID = "table-toolbar"
_LIST_SCREEN_ID = "table-list-screen"
_GRID_SCREEN_ID = "table-grid-screen"
_GRID_ID = "table-grid"
_GRID_TOOLBAR_ID = "table-grid-toolbar"
_GRID_HEADER_ID = "table-grid-header"
_GRID_STATUS_ID = "table-grid-status"
_GRID_RELOAD_ID = "table-grid-reload"
_BACK_ID = "table-back"
_PREVIOUS_ID = "table-prev"
_NEXT_ID = "table-next"
_HIDDEN_ID = "table-hidden"
_READ_GROUP = "table-read"
_READ_SOURCE = "tables"
_GRID_SOURCE = "grid"
# A group heading shares the row keys with the tables; no table name starts like this
# because a qualified name begins with its schema.
_GROUP_KEY = "group:"

_COLUMNS = ("Table", "Rows", "Size", "Description")
_NAME_WIDTH = 32
_ROWS_WIDTH = 9
_SIZE_WIDTH = 8
# Each of the four columns carries one cell of padding on both sides, and a scrollbar
# may take two more columns.
_CELL_PADDING = 8
_SCROLLBAR = 2
_MIN_DESCRIPTION_CHARS = 12
_UNLIMITED_CHARS = 1_000
_ELLIPSIS = "…"

_THOUSAND = 1_000
_MILLION = 1_000_000
_KIBI = 1_024
_SIZE_UNITS = ("B", "kB", "MB", "GB", "TB")
_UNKNOWN = "unknown"

_SEARCH_HINT = "Search tables by name or description"
_READING = "Reading the tables…"
_FAILED = "Could not read the tables ({kind}). Press Reload."
_NO_TABLES = "no tables found"
_NO_MATCH = 'no table matches "{search}"'
_UNBROWSABLE = "{name} is not browsable"
_UNDESCRIBED = "{name} is not described yet, so it cannot be opened"

_GRID_CELL_CHARS = 40
_HIDDEN_CELL = "(hidden)"
_GRID_READING = "Reading {table}…"
_GRID_FAILED = "Could not read {table} ({kind}). Press Reload."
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


def _estimate_text(rows: int) -> str:
    """Spell a planner estimate as ``~33.0M``, ``~756k`` or ``~412``."""
    thousands = round(rows / _THOUSAND)
    if thousands >= _THOUSAND:
        return f"~{rows / _MILLION:.1f}M"
    if rows >= _THOUSAND:
        return f"~{thousands}k"
    return f"~{rows}"


def _rows_text(info: TableInfo, exact: int | None) -> str:
    """The Rows cell: the estimate, else the exact count, else ``unknown``."""
    if info.estimated_rows is not None and info.estimated_rows >= 0:
        return _estimate_text(info.estimated_rows)
    return _UNKNOWN if exact is None else f"{exact:,}"


def _size_text(size_bytes: int) -> str:
    """Spell a size on disk with binary units, as ``64 kB``, ``812 MB`` or ``10 GB``."""
    value = float(max(size_bytes, 0))
    unit = 0
    # Rounding first keeps 1023.9 kB from showing as ``1024 kB``.
    while round(value) >= _KIBI and unit < len(_SIZE_UNITS) - 1:
        value /= _KIBI
        unit += 1
    if value >= 10 or unit == 0:
        number = f"{value:.0f}"
    else:
        number = f"{value:.1f}".removesuffix(".0")
    return f"{number} {_SIZE_UNITS[unit]}"


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS


def _description_text(info: TableInfo) -> str:
    """The Description cell: the note, then why the table cannot be browsed."""
    text = info.description
    # The catalog's note for an unmapped table already says so.
    if not info.mapped and UNMAPPED_NOTE.description not in text:
        text += f" ({UNMAPPED_NOTE.description})"
    if not info.browsable:
        text += f" (not browsable: {info.reason or 'no reason given'})"
    return text


def _refusal_text(info: TableInfo) -> str | None:
    """Why the table cannot be opened, or ``None`` when it can."""
    name = info.ref.qualified
    if not info.browsable:
        return info.reason or _UNBROWSABLE.format(name=name)
    if not info.mapped:
        return _UNDESCRIBED.format(name=name)
    return None


def _tables_word(count: int) -> str:
    return f"{count} table" if count == 1 else f"{count} tables"


def _summary_text(shown: int, total: int, search: str) -> str:
    """The status line for a list on screen: how many tables, or why none."""
    if total == 0:
        return _NO_TABLES
    needle = strip_control(search.strip())
    if not needle:
        return _tables_word(total)
    if shown == 0:
        return _NO_MATCH.format(search=needle)
    return f"{shown} of {_tables_word(total)}"


def _grouped(tables: Iterable[TableInfo]) -> list[tuple[str, list[TableInfo]]]:
    """Group tables by domain: the notes' groups in their order, then any other."""
    by_group: dict[str, list[TableInfo]] = {}
    for info in tables:
        by_group.setdefault(info.group, []).append(info)
    known = [group for group in TABLE_GROUPS if group in by_group]
    other = [group for group in by_group if group not in TABLE_GROUPS]
    return [(group, by_group[group]) for group in (*known, *other)]


def _matches(info: TableInfo, needle: str) -> bool:
    name = info.ref.qualified.casefold()
    return needle in name or needle in info.description.casefold()


def _heading_cells(group: str) -> tuple[Text, ...]:
    # Text objects, not strings: a string cell is parsed as markup.
    return (Text(group, style="bold"), *(Text("") for _ in _COLUMNS[1:]))


def _table_cells(
    info: TableInfo, exact: int | None, description_chars: int
) -> tuple[Text, ...]:
    return (
        Text(info.ref.qualified),
        Text(_rows_text(info, exact), justify="right"),
        Text(_size_text(info.size_bytes), justify="right"),
        Text(_clip(_description_text(info), description_chars)),
    )


def _list_rows(
    tables: Iterable[TableInfo],
    counts: Mapping[TableRef, int | None],
    search: str,
    description_chars: int,
) -> list[tuple[str, tuple[Text, ...]]]:
    """Build the list's rows: a heading per group with a match, then its tables.

    Args:
        tables: Every table, grouped and ordered as the reader listed them.
        counts: The exact row counts read for tables that had no estimate.
        search: Text a table's qualified name or description must contain, ignoring
            case; empty keeps every table.
        description_chars: How many characters the Description cell may take.

    Returns:
        Each row's key (``group:<name>`` or the table's qualified name) and its cells.
    """
    needle = search.strip().casefold()
    rows: list[tuple[str, tuple[Text, ...]]] = []
    for group, members in _grouped(tables):
        shown = [info for info in members if _matches(info, needle)]
        if not shown:
            continue
        rows.append((f"{_GROUP_KEY}{group}", _heading_cells(group)))
        rows.extend(
            (
                info.ref.qualified,
                _table_cells(info, counts.get(info.ref), description_chars),
            )
            for info in shown
        )
    return rows


@dataclass(frozen=True)
class _ListRead:
    """One read of the table list.

    Attributes:
        request: The number of the request that started the read.
        tables: Every table, in the reader's order; empty when the read failed.
        counts: The exact row count of each table that had no estimate; ``None`` for a
            table that is too large to count or whose count failed.
        exc: What the read raised, else ``None``.
    """

    request: int
    tables: tuple[TableInfo, ...] = ()
    counts: Mapping[TableRef, int | None] = field(default_factory=dict)
    exc: BaseException | None = None


def _rows_label(info: TableInfo, exact: int | None) -> str:
    """The grid header's size of the table: ``~33.0M rows`` or ``rows unknown``."""
    text = _rows_text(info, exact)
    return "rows unknown" if text == _UNKNOWN else f"{text} rows"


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


def _page_summary(page: TablePage, page_number: int) -> str:
    """The status line for a served page: how many rows, and whether it is the last."""
    count = len(page.rows)
    if count == 0:
        return _NO_ROWS
    rows = "1 row" if count == 1 else f"{count} rows"
    last = page.next_cursor is None and page_number > 1
    return f"{rows}, last page" if last else rows


def _value_cell(value: object, kind: ColumnKind) -> Text:
    """One cell of the grid, clipped to fit and drawn literally."""
    cell = as_text(_clip(format_cell(value, kind), _GRID_CELL_CHARS))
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


def _toolbar_button(label: str, button_id: str) -> Button:
    button = Button(label, id=button_id, compact=True)
    # A click must not pull the keyboard out of the table.
    button.can_focus = False
    return button


class _TableList(DataTable[Text]):
    """The list of tables, where one click on a row picks it.

    A plain ``DataTable`` only moves its cursor on the first click and selects on a
    second one, which in a list the user came to choose from reads as a click that did
    nothing.
    """

    def on_click(self, event: events.Click) -> None:
        """Select the clicked row at once, and only once for a double click."""
        row = event.style.meta.get("row", -1)
        # The header and the empty area below the rows keep the table's own handling.
        if not 0 <= row < self.row_count:
            return
        event.prevent_default()
        event.stop()
        if event.chain > 1:
            return
        self.move_cursor(row=row)
        self.post_message(DataTable.RowSelected(self, row, self.ordered_rows[row].key))


class TableView(ShellView):
    """The tables of the database: a list that opens one, and a grid of that one's rows.

    The first refresh while the view is visible reads the list; no poll tick reads it
    again. A read that is answered after a newer one was started is dropped, and a
    failed read keeps what is on screen and says what class of error it was, never its
    text, which can carry connection details. Closing the grid counts as starting a
    read, so the answer for a table the user has left never lands.

    Attributes:
        tables: Every table the last successful read returned, in the reader's order.
        search: The text in the search box.
        screen_name: ``"list"`` while the list is shown, ``"grid"`` while a table is.
        status_text: The line under the search box or the grid's header: a count, a
            failure or why the table or the page asked for cannot be shown.
        header_text: The grid's header line: table, size, order and page number.
        symbol: The instrument the workspace is linked to, or ``None``.
        opened: The table the user last asked to open, or ``None``.
        grid_state: What the grid shows of the open table, or ``None`` until its
            description has been read.
        grid_page: The page on screen, or ``None`` when none has been read.
    """

    primary_focus: ClassVar[str | None] = f"#{_LIST_ID}"
    # No chip: the Reload button beside the search box is the visible control, and the
    # key only repeats it for a user whose hands are on the keyboard.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
    ]

    DEFAULT_CSS = f"""
    TableView #{_LIST_SCREEN_ID}, TableView #{_GRID_SCREEN_ID} {{ height: 1fr; }}
    TableView #{_GRID_SCREEN_ID} {{ display: none; }}
    TableView #{_TOOLBAR_ID} {{ height: 1; }}
    TableView #{_SEARCH_ID} {{ width: 1fr; }}
    TableView #{_RELOAD_ID} {{ width: auto; min-width: 8; }}
    TableView #{_STATUS_ID}, TableView #{_GRID_STATUS_ID} {{
        height: 1; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    TableView #{_LIST_ID}, TableView #{_GRID_ID} {{ height: 1fr; }}
    TableView #{_GRID_TOOLBAR_ID} {{ height: 1; }}
    TableView #{_GRID_TOOLBAR_ID} Button {{
        width: auto; min-width: 0; margin-right: 1;
    }}
    TableView #{_GRID_HEADER_ID} {{
        height: 1; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    """

    class OpenRequested(Message):
        """The user asked to open a table.

        Attributes:
            ref: The table to open.
        """

        def __init__(self, ref: TableRef) -> None:
            super().__init__()
            self.ref = ref

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.tables: tuple[TableInfo, ...] = ()
        self.search = ""
        self.screen_name: Literal["list", "grid"] = "list"
        self.status_text = ""
        self.header_text = ""
        self.symbol: str | None = None
        self.opened: TableRef | None = None
        self.grid_state: GridState | None = None
        self.grid_page: TablePage | None = None
        self._counts: Mapping[TableRef, int | None] = {}
        self._by_key: dict[str, TableInfo] = {}
        # Counts the reads started; an answer carrying an older number is stale.
        self._request = 0
        self._failure: str | None = None

    def compose(self) -> ComposeResult:
        """Yield the list screen and, hidden until a table opens, the grid screen."""
        with Vertical(id=_LIST_SCREEN_ID):
            yield from self._list_widgets()
        with Vertical(id=_GRID_SCREEN_ID):
            yield from self._grid_widgets()

    def _list_widgets(self) -> Iterator[Widget]:
        with Horizontal(id=_TOOLBAR_ID):
            yield Input(placeholder=_SEARCH_HINT, id=_SEARCH_ID, compact=True)
            yield _toolbar_button("Reload", _RELOAD_ID)
        yield Static("", id=_STATUS_ID, markup=False)
        yield _TableList(id=_LIST_ID, cursor_type="row")

    def _grid_widgets(self) -> Iterator[Widget]:
        with Horizontal(id=_GRID_TOOLBAR_ID):
            yield _toolbar_button(_BACK_LABEL, _BACK_ID)
            yield _toolbar_button("Previous", _PREVIOUS_ID)
            yield _toolbar_button("Next", _NEXT_ID)
            yield _toolbar_button(_HIDDEN_LABELS[False], _HIDDEN_ID)
            yield _toolbar_button("Reload", _GRID_RELOAD_ID)
        yield Static("", id=_GRID_HEADER_ID, markup=False)
        yield Static("", id=_GRID_STATUS_ID, markup=False)
        yield DataTable[Text](id=_GRID_ID, cursor_type="row")

    def on_mount(self) -> None:
        """Add the list's columns."""
        table = self.query_one(f"#{_LIST_ID}", DataTable)
        widths = (_NAME_WIDTH, _ROWS_WIDTH, _SIZE_WIDTH, None)
        for label, width in zip(_COLUMNS, widths, strict=True):
            table.add_column(label, width=width)

    def focus_primary(self) -> None:
        """Move focus into the table of the screen on show."""
        grid = self.screen_name == "grid"
        self.query_one(f"#{_GRID_ID if grid else _LIST_ID}").focus()

    def refresh_view(self) -> None:
        """Read the list on the first refresh; later poll ticks read nothing."""
        self.render_count += 1
        if self._request == 0:
            self._start_read()

    def set_ticker(self, symbol: str | None) -> None:
        """Remember the instrument the workspace is linked to, or none.

        Args:
            symbol: The instrument's Yahoo symbol, or ``None`` for none.
        """
        self.symbol = symbol or None

    def open_table(self, ref: TableRef) -> None:
        """Open ``ref`` in the grid, in place of the list.

        Reads the table's description and its first page on a worker; whatever was open
        before is forgotten, and an answer still on its way for it is dropped.

        Args:
            ref: The table to open, as listed.
        """
        self.opened = ref
        self.post_message(self.OpenRequested(ref))
        self.grid_state = None
        self.grid_page = None
        self._show_screen("grid")
        self._paint_grid(ref)
        self._start_grid_read(ref, None)

    def close_grid(self) -> None:
        """Return to the list as it was left, with its search and its cursor."""
        # A page still being read belongs to a table the user has left.
        self._request += 1
        self.grid_state = None
        self.grid_page = None
        self._show_screen("list")
        if self.tables:
            self._paint()
        else:
            self._start_read()

    def action_reload(self) -> None:
        """Read the list again, or the page on screen while a table is open."""
        if self.screen_name == "list":
            self._start_read()
        elif self.grid_state is None and self.opened is not None:
            self._start_grid_read(self.opened, None)
        elif self.grid_state is not None:
            self._go_to(self.grid_state.copy())

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Run the toolbar button that was pressed."""
        actions = {
            _RELOAD_ID: self.action_reload,
            _GRID_RELOAD_ID: self.action_reload,
            _BACK_ID: self.close_grid,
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
        if event.data_table.id != _GRID_ID:
            return
        event.stop()
        state = self.grid_state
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

    def _previous_page(self) -> None:
        if self.grid_state is None:
            return
        candidate = self.grid_state.copy()
        if candidate.back():
            self._go_to(candidate)

    def _next_page(self) -> None:
        state, page = self.grid_state, self.grid_page
        if state is None or page is None or page.next_cursor is None:
            return
        candidate = state.copy()
        candidate.advance(page)
        self._go_to(candidate)

    def _toggle_hidden(self) -> None:
        if self.grid_state is None:
            return
        candidate = self.grid_state.copy()
        candidate.show_hidden = not candidate.show_hidden
        self._go_to(candidate)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the list by what is typed, without reading anything."""
        if event.input.id != _SEARCH_ID:
            return
        event.stop()
        self.search = event.value
        # Before the first answer there is nothing to filter, and a repaint would
        # replace the reading note with "no tables found".
        if self.tables:
            self._paint()

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Open the selected table, or say why it cannot be opened."""
        if event.data_table.id != _LIST_ID:
            return
        event.stop()
        key = event.row_key.value
        info = None if key is None else self._by_key.get(key)
        # A group heading has no table behind it.
        if info is None:
            return
        refusal = _refusal_text(info)
        if refusal is None:
            self.open_table(info.ref)
        else:
            self._set_status(refusal)

    def on_resize(self, event: events.Resize) -> None:
        """Fit the descriptions to the new width."""
        # A repaint of the list would put its summary over the grid's status line.
        if self.tables and self.screen_name == "list":
            self._paint()

    def _start_read(self) -> None:
        self._request += 1
        self._set_status(_READING)
        self.run_worker(
            partial(self._read_list, self._request),
            thread=True,
            group=_READ_GROUP,
            exclusive=True,
        )

    def _read_list(self, request: int) -> None:
        """Read the list and the exact counts on a worker and hand them to the loop.

        A failure is returned, not raised, so the view can say what happened.
        """
        try:
            with self.read_session() as session:
                tables = tuple(observe.table_list(session))
            result = _ListRead(request, tables, self._read_counts(request, tables))
        except Exception as exc:  # any read failure becomes a message, never a crash
            result = _ListRead(request, exc=exc)
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply_list, result)

    def _read_counts(
        self, request: int, tables: tuple[TableInfo, ...]
    ) -> dict[TableRef, int | None]:
        counts: dict[TableRef, int | None] = {}
        for info in tables:
            if info.estimated_rows is not None:
                continue
            # A newer read has started, so this answer will be dropped.
            if request != self._request:
                break
            counts[info.ref] = self._read_count(info)
        return counts

    def _read_count(self, info: TableInfo) -> int | None:
        """Count one table in its own session; a failure leaves it ``unknown``."""
        try:
            with self.read_session() as session:
                return observe.table_row_count(session, info)
        except Exception as exc:  # one table's count must not lose the list
            logger.warning(
                "row count of %s failed (%s)", info.ref.qualified, type(exc).__name__
            )
            return None

    def _apply_list(self, result: _ListRead) -> None:
        """Take a finished read, unless a newer one was started meanwhile."""
        if result.request != self._request:
            return
        self.render_count += 1
        if result.exc is not None:
            self._read_failed(_READ_SOURCE, result.exc)
            # The class alone: the message of a database error can carry connection
            # details.
            kind = type(result.exc).__name__
            self._failure = _FAILED.format(kind=kind)
            self._set_status(self._failure)
            return
        self._read_recovered(_READ_SOURCE)
        self._failure = None
        self.tables = result.tables
        self._counts = result.counts
        self._by_key = {info.ref.qualified: info for info in result.tables}
        self._paint()

    def _description_chars(self) -> int:
        width = self.size.width
        # Before the first layout there is no width to fit to; the resize repaints.
        if width <= 0:
            return _UNLIMITED_CHARS
        fixed = _NAME_WIDTH + _ROWS_WIDTH + _SIZE_WIDTH + _CELL_PADDING + _SCROLLBAR
        return max(_MIN_DESCRIPTION_CHARS, width - fixed)

    def _paint(self) -> None:
        table = self.query_one(f"#{_LIST_ID}", DataTable)
        rows = _list_rows(
            self.tables, self._counts, self.search, self._description_chars()
        )
        # The search text scopes the cursor: a repaint of the same search holds the
        # row, a new search starts at the top.
        with _keep_cursor(table, self.search):
            table.clear()
            for key, cells in rows:
                table.add_row(*cells, key=key)
        shown = sum(1 for key, _cells in rows if not key.startswith(_GROUP_KEY))
        self._set_status(
            self._failure or _summary_text(shown, len(self.tables), self.search)
        )

    def _show_screen(self, name: Literal["list", "grid"]) -> None:
        # Only a user who was inside the view keeps the keyboard there; a table opened
        # for a panel that is not in front must not take focus from the one that is.
        refocus = self.has_focus_within
        self.screen_name = name
        self.query_one(f"#{_LIST_SCREEN_ID}").display = name == "list"
        self.query_one(f"#{_GRID_SCREEN_ID}").display = name == "grid"
        if refocus:
            self.call_after_refresh(self.focus_primary)

    def _go_to(self, state: GridState) -> None:
        """Read the page ``state`` describes; ``state`` is kept once it is read."""
        self._start_grid_read(state.detail.info.ref, state)

    def _start_grid_read(self, ref: TableRef, state: GridState | None) -> None:
        self._request += 1
        self._set_status(_GRID_READING.format(table=ref.qualified))
        self.run_worker(
            partial(self._read_grid, self._request, ref, state),
            thread=True,
            group=_READ_GROUP,
            exclusive=True,
        )

    def _read_grid(self, request: int, ref: TableRef, state: GridState | None) -> None:
        """Read a page on a worker and hand it to the loop.

        A failure is returned, not raised, so the view can say what happened.
        """
        try:
            with self.read_session() as session:
                served, page, note = _fetch_grid(session, ref, state)
            result = _GridRead(request, ref, served, page, note)
        except Exception as exc:  # any read failure becomes a message, never a crash
            result = _GridRead(request, ref, exc=exc)
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self.app.call_from_thread(self._apply_grid, result)

    def _apply_grid(self, result: _GridRead) -> None:
        """Take a finished page, unless the table was closed or another read started."""
        if result.request != self._request:
            return
        self.render_count += 1
        if result.exc is not None:
            self._grid_failed(result.ref, result.exc)
        elif result.state is not None and result.page is not None:
            self._read_recovered(_GRID_SOURCE)
            self._grid_answered(result.state, result.page, result.note)

    def _grid_failed(self, ref: TableRef, exc: BaseException) -> None:
        self._read_failed(_GRID_SOURCE, exc)
        # The class alone: the message of a database error can carry connection details.
        kind = type(exc).__name__
        self._set_status(_GRID_FAILED.format(table=ref.qualified, kind=kind))

    def _grid_answered(self, state: GridState, page: TablePage, note: str) -> None:
        ref = state.detail.info.ref
        if page.refusal is not None:
            self._set_status(page.detail or _NOT_READ)
            # A table just opened has nothing else on screen, so its header and columns
            # are drawn even though its first page was refused; Reload reads it again.
            if self.grid_state is None:
                self.grid_state = state
                self._paint_grid(ref)
            return
        self.grid_state = state
        self.grid_page = page
        self._paint_grid(ref)
        self._set_status(note or _page_summary(page, state.page_number))

    def _paint_grid(self, ref: TableRef) -> None:
        state, page = self.grid_state, self.grid_page
        self.header_text = _grid_header(ref, state, self._counts.get(ref))
        self.query_one(f"#{_GRID_HEADER_ID}", Static).update(self.header_text)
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
            state is None or state.page_number == 1
        )
        self.query_one(f"#{_NEXT_ID}", Button).disabled = (
            page is None or page.next_cursor is None
        )
        hidden = self.query_one(f"#{_HIDDEN_ID}", Button)
        hidden.disabled = state is None
        hidden.label = _HIDDEN_LABELS[state is not None and state.show_hidden]

    def _set_status(self, text: str) -> None:
        self.status_text = text
        target = _GRID_STATUS_ID if self.screen_name == "grid" else _STATUS_ID
        self.query_one(f"#{target}", Static).update(text)
