"""The TABLE view: every table of the database, and the rows of one table.

``TableView`` opens on a list with one row per table under a heading for its domain
group, in the order of ``portopt_db.table_notes.TABLE_GROUPS``. The list is read once
when the view is first shown, and again on ``Reload`` or ``r``, on a worker through
``fund.observe``; typing in the search box filters what was read and never reads again.
A row count that the planner could not estimate is counted exactly while the table is
small and shown as ``unknown`` otherwise, and an estimate always carries a ``~`` because
it is one.

Opening a table replaces the list, in the same panel, with a
:class:`~fund.tui._views.table_grid.TableGrid` of its rows. The view owns the switch
between the two screens and the list; everything about a table's rows lives in the grid.

At module scope this imports Textual, Rich, the stdlib, the standard-library-only
``portopt_db`` port modules and the agent-stack-free ``fund.observe``, so ``import
fund.tui.app`` stays light.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar, Literal

from portopt_db.table_browser import TableInfo, TablePage, TableRef
from portopt_db.table_notes import TABLE_GROUPS, UNMAPPED_NOTE
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import Button, DataTable, Input, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.shell import ShellView, _keep_cursor, logger
from fund.tui._views.table_failures import failure_cause
from fund.tui._views.table_grid import READ_GROUP, ReadCounter, TableGrid
from fund.tui._views.table_model import GridState
from fund.tui._views.table_text import clip, rows_text, size_text
from fund.tui._views.table_widgets import toolbar_button
from fund.tui.table_format import as_text

__all__ = ["TableView"]

_LIST_ID = "table-list"
_SEARCH_ID = "table-search"
_RELOAD_ID = "table-reload"
_STATUS_ID = "table-status"
_TOOLBAR_ID = "table-toolbar"
_LIST_SCREEN_ID = "table-list-screen"
_GRID_SCREEN_ID = "table-grid-screen"
_READ_SOURCE = "tables"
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
# ``Click.chain`` counts the clicks in a row; the first one selects, the rest repeat it.
_FIRST_CLICK = 1

_SEARCH_HINT = "Search tables by name or description"
_READING = "Reading the tables…"
_FAILED = "Could not read the tables ({kind}). Press Reload."
_NO_TABLES = "no tables found"
_NO_MATCH = 'no table matches "{search}"'
_UNBROWSABLE = "{name} is not browsable"
_UNDESCRIBED = "{name} is not described yet, so it cannot be opened"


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
    # The name and the reason come from the catalog and reach the status line.
    name = strip_control(info.ref.qualified)
    if not info.browsable:
        return strip_control(info.reason or "") or _UNBROWSABLE.format(name=name)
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


def _add_list_columns(table: DataTable[Text]) -> None:
    widths = (_NAME_WIDTH, _ROWS_WIDTH, _SIZE_WIDTH, None)
    for label, width in zip(_COLUMNS, widths, strict=True):
        table.add_column(label, width=width)


def _heading_cells(group: str) -> tuple[Text, ...]:
    # Text objects, not strings: a string cell is parsed as markup.
    return (Text(group, style="bold"), *(Text("") for _ in _COLUMNS[1:]))


def _table_cells(
    info: TableInfo, exact: int | None, description_chars: int
) -> tuple[Text, ...]:
    # The name and the description come from the catalog; ``as_text`` draws them
    # literally and without terminal escapes.
    return (
        as_text(info.ref.qualified),
        Text(rows_text(info, exact), justify="right"),
        Text(size_text(info.size_bytes), justify="right"),
        as_text(clip(_description_text(info), description_chars)),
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
        if event.chain > _FIRST_CLICK:
            return
        self.move_cursor(row=row)
        self.post_message(DataTable.RowSelected(self, row, self.ordered_rows[row].key))


class TableView(ShellView):
    """The tables of the database: a list that opens one, and a grid of that one's rows.

    The first refresh while the view is visible reads the list; no poll tick reads it
    again. A read that is answered after a newer one was started is dropped, and a
    failed read keeps the list on screen and says what class of error it was, never its
    text, which can carry connection details. The list and the grid share one read
    counter, so leaving the grid also drops the answer of a page still being read.

    Attributes:
        tables: Every table the last successful read returned, in the reader's order.
        search: The text in the search box.
        screen_name: ``"list"`` while the list is shown, ``"grid"`` while a table is.
        symbol: The instrument the workspace is linked to, or ``None``.
        opened: The table the user last asked to open, or ``None``.
        grid: The grid screen, which shows the table opened.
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
    TableView #{_STATUS_ID} {{
        height: 1; color: $text-muted; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    TableView #{_LIST_ID} {{ height: 1fr; }}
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
        self.symbol: str | None = None
        self.opened: TableRef | None = None
        self._list_status = ""
        self._counts: Mapping[TableRef, int | None] = {}
        self._by_key: dict[str, TableInfo] = {}
        # Numbers the reads of both screens; an older number marks an answer as stale.
        self._reads = ReadCounter()
        self._failure: str | None = None
        self.grid = TableGrid(self._reads, self.read_session, id=_GRID_SCREEN_ID)

    @property
    def status_text(self) -> str:
        """The status line of the screen shown: a count, a failure or a refusal."""
        return (
            self.grid.status_text if self.screen_name == "grid" else self._list_status
        )

    @property
    def header_text(self) -> str:
        """The grid's header line: table, size, order and page number."""
        return self.grid.header.text

    @property
    def grid_state(self) -> GridState | None:
        """What the grid shows of the open table, or ``None`` until it is described."""
        return self.grid.state

    @property
    def grid_page(self) -> TablePage | None:
        """The page on screen in the grid, or ``None`` when none has been read."""
        return self.grid.page

    def compose(self) -> ComposeResult:
        """Yield the list screen and, hidden until a table opens, the grid screen."""
        with Vertical(id=_LIST_SCREEN_ID):
            with Horizontal(id=_TOOLBAR_ID):
                yield Input(placeholder=_SEARCH_HINT, id=_SEARCH_ID, compact=True)
                yield toolbar_button("Reload", _RELOAD_ID)
            yield Static("", id=_STATUS_ID, markup=False)
            yield _TableList(id=_LIST_ID, cursor_type="row")
        yield self.grid

    def on_mount(self) -> None:
        """Add the list's columns, so the header shows while the tables are read."""
        _add_list_columns(self.query_one(f"#{_LIST_ID}", DataTable))

    def focus_primary(self) -> None:
        """Move focus into the table of the screen on show."""
        if self.screen_name == "grid":
            self.grid.focus_table()
        else:
            self.query_one(f"#{_LIST_ID}").focus()

    def refresh_view(self) -> None:
        """Read the list on the first refresh; later poll ticks read nothing."""
        self.render_count += 1
        if not self._reads.started:
            self._start_read()

    def set_ticker(self, symbol: str | None) -> None:
        """Remember the instrument the workspace is linked to, or none.

        Args:
            symbol: The instrument's Yahoo symbol, or ``None`` for none.
        """
        self.symbol = symbol or None
        self.grid.filter_bar.set_symbol(self.symbol)

    def open_table(self, ref: TableRef) -> None:
        """Open ``ref`` in the grid, in place of the list.

        Args:
            ref: The table to open, as listed.
        """
        self.opened = ref
        self.post_message(self.OpenRequested(ref))
        self._show_screen("grid")
        self.grid.open(ref, self._counts.get(ref))

    def action_reload(self) -> None:
        """Read the list again."""
        self._start_read()

    def on_table_grid_back_requested(self, event: TableGrid.BackRequested) -> None:
        """Return to the list as it was left, with its search and its cursor."""
        event.stop()
        self.grid.reset()
        self._show_screen("list")
        if self.tables:
            self._paint()
        else:
            self._start_read()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Read the list again when ``Reload`` is pressed."""
        if event.button.id == _RELOAD_ID:
            event.stop()
            self.action_reload()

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
        # The grid's rows bubble up here too, and have no table behind them.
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
        if self.tables:
            self._paint()

    def _start_read(self) -> None:
        request = self._reads.start()
        self._set_status(_READING)
        self.run_worker(
            partial(self._read_list, request),
            thread=True,
            group=READ_GROUP,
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
            if not self._reads.is_current(request):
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
                "row count of %s failed: %s", info.ref.qualified, failure_cause(exc)
            )
            return None

    def _apply_list(self, result: _ListRead) -> None:
        """Take a finished read, unless a newer one was started meanwhile.

        A failed read is logged even then: it happened whoever is still looking.
        """
        if result.exc is not None:
            self._read_failed(_READ_SOURCE, result.exc)
        if not self._reads.is_current(result.request):
            return
        self.render_count += 1
        if result.exc is not None:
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
            # An auto-width column never shrinks while it lives, so a description cut
            # to a narrower view would still scroll sideways.
            table.clear(columns=True)
            _add_list_columns(table)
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
        self.grid.display = name == "grid"
        if refocus:
            self.call_after_refresh(self.focus_primary)

    def _set_status(self, text: str) -> None:
        self._list_status = text
        self.query_one(f"#{_STATUS_ID}", Static).update(text)
