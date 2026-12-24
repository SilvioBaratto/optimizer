"""The read port of the cockpit's table browser: its value types, limits and reader.

The browser lists the database's tables and pages through their rows without writing
anything. :class:`TableBrowserReader` is the port the cockpit types against;
``TableBrowserRepository`` implements it over the PostgreSQL catalog. This module
imports only the standard library, so a view can name the types and a test can fake the
reader without importing SQLAlchemy or a repository.

A table is *large* above :data:`LARGE_TABLE_ROWS` estimated rows, or, when the planner
has no estimate, above :data:`SMALL_TABLE_BYTES` on disk. On a large table the reader
refuses a filter or sort that no index serves, because answering it would scan the
table; :func:`operators_for` is the part of that rule a view can apply before it asks.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

LARGE_TABLE_ROWS = 1_000_000
# PostgreSQL reports sizes in binary megabytes, so the cut-off matches what
# ``pg_size_pretty`` shows next to the table.
SMALL_TABLE_BYTES = 50 * 1024 * 1024
PAGE_SIZE = 50
CHART_ROW_LIMIT = 5_000
EXPORT_ROW_CAP = 100_000
STATEMENT_TIMEOUT_MS = 5_000


class ColumnKind(str, Enum):
    """How the browser treats a column's values, whatever its PostgreSQL type."""

    TEXT = "text"
    NUMBER = "number"
    DATE = "date"
    TIMESTAMP = "timestamp"
    BOOLEAN = "boolean"
    UUID = "uuid"
    JSON = "json"
    BINARY = "binary"
    OTHER = "other"


class FilterOp(str, Enum):
    """A comparison a column filter can apply."""

    EQUALS = "equals"
    LESS = "less"
    LESS_EQUAL = "less_equal"
    GREATER = "greater"
    GREATER_EQUAL = "greater_equal"
    PREFIX = "prefix"
    CONTAINS = "contains"
    IS_NULL = "is_null"


class SortDirection(str, Enum):
    """The direction a page is ordered in."""

    ASC = "asc"
    DESC = "desc"


class Refusal(str, Enum):
    """Why the reader did not run a request, carried by the page it returns."""

    NOT_BROWSABLE = "not_browsable"
    COLUMN_NOT_INDEXED = "column_not_indexed"
    NOT_SORTABLE = "not_sortable"
    WOULD_SCAN = "would_scan"
    TIMED_OUT = "timed_out"
    BAD_VALUE = "bad_value"


@dataclass(frozen=True)
class TableRef:
    """The schema-qualified name of one table.

    A reference only names a table. ``describe_table`` accepts one only when it is in
    the catalog listing. ``read_page``, ``latest_value`` and ``exact_row_count`` take a
    ``TableDetail`` or ``TableInfo`` the caller already holds, trust that it came from
    the listing, and check one thing: that the schema is one the browser reads, so a
    hand-built reference cannot reach ``pg_catalog`` or another schema. The table name
    is not looked up again; it reaches SQL only as a quoted identifier, never as text
    spliced into a statement.

    Attributes:
        schema: The PostgreSQL schema, such as ``public`` or ``langgraph``.
        name: The table's name inside the schema.
    """

    schema: str
    name: str

    @property
    def qualified(self) -> str:
        """The ``schema.name`` form shown to the user and used as a map key."""
        return f"{self.schema}.{self.name}"


@dataclass(frozen=True)
class ColumnInfo:
    """One column of a table as the catalog describes it.

    Attributes:
        name: The column's name.
        type_name: The PostgreSQL type as ``format_type`` spells it.
        kind: How the browser treats the column's values.
        nullable: Whether the column accepts ``NULL``.
        indexed: Whether the column leads a valid, non-partial btree index, the only
            columns a large table can be filtered or sorted on.
        in_primary_key: Whether the column is part of the primary key.
        hidden: Whether the browser leaves the column out until the user asks for it
            (payloads and free text).
    """

    name: str
    type_name: str
    kind: ColumnKind
    nullable: bool
    indexed: bool
    in_primary_key: bool
    hidden: bool


@dataclass(frozen=True)
class TableInfo:
    """One row of the table list.

    Attributes:
        ref: The table's name.
        group: The domain group the list files the table under.
        description: A one-line description, or the unmapped notice.
        estimated_rows: The planner's row estimate, or ``None`` when the table was
            never analysed (never ``-1``).
        size_bytes: The table's total size on disk, indexes included.
        mapped: Whether the table has a curated entry in the table notes.
        browsable: Whether the reader can page the table.
        reason: Why the table is not browsable, ``None`` when it is.
    """

    ref: TableRef
    group: str
    description: str
    estimated_rows: int | None
    size_bytes: int
    mapped: bool
    browsable: bool
    reason: str | None

    @property
    def is_large(self) -> bool:
        """Whether the table is too big to answer a query no index serves.

        The row estimate decides when there is one; a table that was never analysed
        is judged by its size on disk instead, so it does not count as large by
        accident.
        """
        if self.estimated_rows is None:
            return self.size_bytes > SMALL_TABLE_BYTES
        return self.estimated_rows > LARGE_TABLE_ROWS


@dataclass(frozen=True)
class TableDetail:
    """A table's list entry together with its columns and keys.

    Attributes:
        info: The table's list entry.
        columns: Every column, in table order.
        primary_key: The primary key's column names in key order, ``()`` for none.
        unique_keys: Each valid, non-partial unique index's column names in key
            order, the primary key included.
        date_column: The column that holds the row's date, from the table notes.
        instrument_column: The column that holds an ``instruments.id``, from the
            table notes.
        daily: Whether the table gains a row on every trading day, from the table
            notes, so a latest date several days behind the price bars means stale
            data.
    """

    info: TableInfo
    columns: tuple[ColumnInfo, ...]
    primary_key: tuple[str, ...]
    unique_keys: tuple[tuple[str, ...], ...]
    date_column: str | None
    instrument_column: str | None
    daily: bool = False


@dataclass(frozen=True)
class ColumnFilter:
    """One condition on one column; a request combines its filters with AND.

    Attributes:
        column: The column the condition applies to.
        op: The comparison.
        value: The comparison's operand as typed by the user, converted by the reader
            to the column's kind; ``None`` for :attr:`FilterOp.IS_NULL`.
    """

    column: str
    op: FilterOp
    value: str | None


@dataclass(frozen=True)
class PageRequest:
    """One page of one table.

    Pages are keyed, never offset: ``after`` is the ``next_cursor`` of the page
    before.

    Attributes:
        table: The table to read.
        columns: The columns to return, in this order.
        filters: The conditions the rows must all meet.
        sort: The column to order by, or ``None`` for the primary key.
        direction: The order of ``sort``.
        after: The cursor of the previous page, or ``None`` for the first page.
        limit: The most rows to return.
    """

    table: TableRef
    columns: tuple[str, ...]
    filters: tuple[ColumnFilter, ...] = ()
    sort: str | None = None
    direction: SortDirection = SortDirection.ASC
    after: tuple[object, ...] | None = None
    limit: int = PAGE_SIZE


@dataclass(frozen=True)
class TablePage:
    """The answer to a :class:`PageRequest`.

    Attributes:
        columns: The returned columns, in the order of each row's cells.
        rows: The rows, empty on a refusal.
        next_cursor: The cursor to pass as ``after`` for the next page, or ``None``
            when this page was not full.
        refusal: Why the request was not run, ``None`` for a served page.
        detail: A sentence a user can read about the refusal, ``""`` when served.
    """

    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]
    next_cursor: tuple[object, ...] | None
    refusal: Refusal | None = None
    detail: str = ""


@dataclass(frozen=True)
class InstrumentLabel:
    """What an instrument id is shown as in a table cell.

    Attributes:
        ticker: The instrument's ticker.
        yfinance_ticker: Its Yahoo symbol, or ``None`` when it has none.
    """

    ticker: str
    yfinance_ticker: str | None


class UnknownTableError(ValueError):
    """A table reference that is not in the catalog listing."""


class UnknownColumnError(ValueError):
    """A column name that the table does not have."""


_ORDERED_COMPARISONS = (
    FilterOp.EQUALS,
    FilterOp.LESS,
    FilterOp.LESS_EQUAL,
    FilterOp.GREATER,
    FilterOp.GREATER_EQUAL,
    FilterOp.IS_NULL,
)
_EQUALITY_ONLY = (FilterOp.EQUALS, FilterOp.IS_NULL)

# Only what a btree index can serve: ``contains`` never can, and ``prefix`` needs an
# operator class the catalog does not report, so neither is offered on a large table.
_LARGE_TABLE_OPERATORS: dict[ColumnKind, tuple[FilterOp, ...]] = {
    ColumnKind.TEXT: _EQUALITY_ONLY,
    ColumnKind.NUMBER: _ORDERED_COMPARISONS,
    ColumnKind.DATE: _ORDERED_COMPARISONS,
    ColumnKind.TIMESTAMP: _ORDERED_COMPARISONS,
    ColumnKind.BOOLEAN: _EQUALITY_ONLY,
    ColumnKind.UUID: _EQUALITY_ONLY,
    ColumnKind.JSON: (),
    ColumnKind.BINARY: (),
    ColumnKind.OTHER: (),
}
_SMALL_TABLE_OPERATORS: dict[ColumnKind, tuple[FilterOp, ...]] = {
    **_LARGE_TABLE_OPERATORS,
    ColumnKind.TEXT: (
        FilterOp.EQUALS,
        FilterOp.PREFIX,
        FilterOp.CONTAINS,
        FilterOp.IS_NULL,
    ),
}


def operators_for(kind: ColumnKind, *, large: bool) -> tuple[FilterOp, ...]:
    """List the filter operators a column of one kind may be given.

    Args:
        kind: The column's kind.
        large: Whether the table is large. A large table is offered only the
            operators an index serves; a small one also gets text matching.

    Returns:
        The operators in the order a filter dialog lists them; empty for a kind that
        cannot be filtered (JSON, binary and unrecognised types).
    """
    return (_LARGE_TABLE_OPERATORS if large else _SMALL_TABLE_OPERATORS)[kind]


@runtime_checkable
class TableBrowserReader(Protocol):
    """Read-only access to the database's tables.

    Every operation reads inside a read-only transaction under a statement time
    limit. A request the reader will not run comes back as a :class:`TablePage` with a
    :class:`Refusal`; it is not raised.
    """

    def list_tables(self) -> list[TableInfo]:
        """List the browsable schemas' tables.

        Returns:
            One entry per table, grouped by domain group and then ordered by name.
        """
        ...

    def describe_table(self, ref: TableRef) -> TableDetail:
        """Read a table's columns and keys.

        Args:
            ref: The table to describe.

        Returns:
            The table's detail.

        Raises:
            UnknownTableError: If ``ref`` is not in the listing.
        """
        ...

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        """Read one page of a table.

        Args:
            detail: The detail the user is looking at; passing it spares a catalog
                read per page.
            request: The page to read.

        Returns:
            The page, or a page with a :class:`Refusal` and no rows when the request
            is not run: the table is not browsable, a column is not indexed on a
            large table or not sortable, the plan would scan, a value does not fit its
            column, or the time limit was hit.

        Raises:
            UnknownTableError: If the table is not in a schema the browser reads.
            UnknownColumnError: If the request names a column the table does not
                have.
        """
        ...

    def latest_value(
        self, detail: TableDetail, column: str
    ) -> dt.date | dt.datetime | None:
        """Read the newest value of a date or timestamp column.

        Args:
            detail: The table's detail.
            column: The column to read.

        Returns:
            The column's maximum, ignoring empty cells, or ``None`` when the table is
            empty, every cell is empty, or the column is not a visible date or timestamp
            the reader can read without a scan.

        Raises:
            UnknownTableError: If the table is not in a schema the browser reads.
            UnknownColumnError: If the table has no such column.
        """
        ...

    def exact_row_count(self, info: TableInfo) -> int:
        """Count a table's rows exactly.

        Args:
            info: The table to count.

        Returns:
            The number of rows.

        Raises:
            UnknownTableError: If the table is not in a schema the browser reads.
            ValueError: If the table is larger than :data:`SMALL_TABLE_BYTES`, where
                the count would scan it.
        """
        ...

    def instrument_labels(
        self, ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, InstrumentLabel]:
        """Look up the tickers of instrument ids.

        Args:
            ids: The instrument ids found in one page's cells, at most
                :data:`PAGE_SIZE` of them.

        Returns:
            A label per id that exists; an id with no instrument is absent.

        Raises:
            ValueError: If there are more than :data:`PAGE_SIZE` distinct ids.
        """
        ...


__all__ = [
    "CHART_ROW_LIMIT",
    "EXPORT_ROW_CAP",
    "LARGE_TABLE_ROWS",
    "PAGE_SIZE",
    "SMALL_TABLE_BYTES",
    "STATEMENT_TIMEOUT_MS",
    "ColumnFilter",
    "ColumnInfo",
    "ColumnKind",
    "FilterOp",
    "InstrumentLabel",
    "PageRequest",
    "Refusal",
    "SortDirection",
    "TableBrowserReader",
    "TableDetail",
    "TableInfo",
    "TablePage",
    "TableRef",
    "UnknownColumnError",
    "UnknownTableError",
    "operators_for",
]
