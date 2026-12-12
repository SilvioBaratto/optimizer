"""The TABLE view: every table of the database, listed by domain with its size.

``TableView`` shows one row per table under a heading for its domain group, in the order
of ``portopt_db.table_notes.TABLE_GROUPS``. The list is read once when the view is first
shown, and again on ``Reload`` or ``r``, on a worker through ``fund.observe``; typing in
the search box filters what was read and never reads again. A row count that the planner
could not estimate is counted exactly while the table is small and shown as ``unknown``
otherwise, and an estimate always carries a ``~`` because it is one.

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

from portopt_db.table_browser import TableInfo, TableRef
from portopt_db.table_notes import TABLE_GROUPS, UNMAPPED_NOTE
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Button, DataTable, Input, Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.shell import ShellView, _keep_cursor, logger

__all__ = ["TableView"]

_LIST_ID = "table-list"
_SEARCH_ID = "table-search"
_RELOAD_ID = "table-reload"
_STATUS_ID = "table-status"
_TOOLBAR_ID = "table-toolbar"
_READ_GROUP = "table-read"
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
    """The tables of the database: a grouped, searchable list that opens one table.

    The first refresh while the view is visible reads the list; no poll tick reads it
    again. A read that is answered after a newer one was started is dropped, and a
    failed read keeps the list on screen and says what class of error it was, never its
    text, which can carry connection details.

    Attributes:
        tables: Every table the last successful read returned, in the reader's order.
        search: The text in the search box.
        screen_name: ``"list"`` while the list is shown.
        status_text: The line under the search box: a count, a failure or why the table
            the user picked cannot be opened.
        symbol: The instrument the workspace is linked to, or ``None``.
        opened: The table the user last asked to open, or ``None``.
    """

    primary_focus: ClassVar[str | None] = f"#{_LIST_ID}"
    # No chip: the Reload button beside the search box is the visible control, and the
    # key only repeats it for a user whose hands are on the keyboard.
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
    ]

    DEFAULT_CSS = f"""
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
        self.status_text = ""
        self.symbol: str | None = None
        self.opened: TableRef | None = None
        self._counts: Mapping[TableRef, int | None] = {}
        self._by_key: dict[str, TableInfo] = {}
        # Counts the reads started; an answer carrying an older number is stale.
        self._request = 0
        self._failure: str | None = None

    def compose(self) -> ComposeResult:
        """Yield the search box with its Reload button, the status line and the list."""
        with Horizontal(id=_TOOLBAR_ID):
            yield Input(placeholder=_SEARCH_HINT, id=_SEARCH_ID, compact=True)
            reload_button = Button("Reload", id=_RELOAD_ID, compact=True)
            # A click must not pull the keyboard out of the list.
            reload_button.can_focus = False
            yield reload_button
        yield Static("", id=_STATUS_ID, markup=False)
        yield _TableList(id=_LIST_ID, cursor_type="row")

    def on_mount(self) -> None:
        """Add the list's columns."""
        table = self.query_one(f"#{_LIST_ID}", DataTable)
        widths = (_NAME_WIDTH, _ROWS_WIDTH, _SIZE_WIDTH, None)
        for label, width in zip(_COLUMNS, widths, strict=True):
            table.add_column(label, width=width)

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
        """Ask for ``ref`` to be opened.

        Args:
            ref: The table to open, as listed.
        """
        self.opened = ref
        self.post_message(self.OpenRequested(ref))

    def action_reload(self) -> None:
        """Read the list again."""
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

    def _set_status(self, text: str) -> None:
        self.status_text = text
        self.query_one(f"#{_STATUS_ID}", Static).update(text)
