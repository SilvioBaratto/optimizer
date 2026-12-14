"""An in-memory table browser reader for the observe and cockpit tests.

:class:`FakeTableReader` implements the ``TableBrowserReader`` port over a few
:class:`FakeTable` objects whose rows are plain tuples, so a test needs no database.
It answers like the real reader where a view can tell the difference: pages are
ordered by key and continue from a real cursor, a refusal or a failure can be
configured, and every call is logged. It is deterministic: no clock, no randomness, and
rows come back in key order whatever order they were given in.

What it does not model: planner cost and the large-table index rules (the real reader
refuses a scan on a large table; the fake serves any request), time limits and
transactions.
"""

from __future__ import annotations

import datetime as dt
import operator
import uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    PAGE_SIZE,
    SMALL_TABLE_BYTES,
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    InstrumentLabel,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TableInfo,
    TablePage,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
    operators_for,
)

PRICE_HISTORY = TableRef("public", "price_history")
PRICE_INSTRUMENT_ID = uuid.UUID("aaaaaaaa-0000-0000-0000-00000000000a")

_DEFAULT_GROUP = "Test data"
_SMALL_TABLE_ROWS = 10
_SMALL_TABLE_BYTES = 8_192
_COMPARISONS: dict[FilterOp, Callable[[object, object], bool]] = {
    FilterOp.EQUALS: operator.eq,
    FilterOp.LESS: operator.lt,
    FilterOp.LESS_EQUAL: operator.le,
    FilterOp.GREATER: operator.gt,
    FilterOp.GREATER_EQUAL: operator.ge,
}
_DATE_KINDS = (ColumnKind.DATE, ColumnKind.TIMESTAMP)
_RowTest = Callable[[tuple[object, ...]], bool]


@dataclass(frozen=True)
class FakeTable:
    """One table of a :class:`FakeTableReader`.

    Attributes:
        detail: What ``describe_table`` returns for the table.
        rows: The rows, each holding one cell per column of ``detail`` in column order.
    """

    detail: TableDetail
    rows: tuple[tuple[object, ...], ...]


def make_table(
    schema: str,
    name: str,
    columns: Sequence[tuple[str, ColumnKind]],
    rows: Sequence[Sequence[object]],
    *,
    primary_key: Sequence[str],
    nullable: Collection[str] = (),
    hidden: Collection[str] = (),
    indexed: Collection[str] = (),
    estimated_rows: int | None = _SMALL_TABLE_ROWS,
    size_bytes: int = _SMALL_TABLE_BYTES,
    group: str = _DEFAULT_GROUP,
    description: str = "A test table.",
    browsable: bool = True,
    reason: str | None = None,
    date_column: str | None = None,
    instrument_column: str | None = None,
    daily: bool = False,
) -> FakeTable:
    """Build a table with the catalog facts a view reads.

    Args:
        schema: The table's schema.
        name: The table's name.
        columns: Each column's name and kind, in table order.
        rows: The rows; each holds one cell per column.
        primary_key: The primary key's column names in key order. The key's first
            column counts as indexed, as it does in the catalog.
        nullable: The columns that accept ``NULL``.
        hidden: The columns hidden by default.
        indexed: Further columns that lead an index.
        estimated_rows: The planner's estimate; ``None`` for a table never analysed.
        size_bytes: The table's size on disk.
        group: The domain group the list files the table under.
        description: The one-line description.
        browsable: Whether the table is listed as browsable.
        reason: Why it is not browsable.
        date_column: The column that holds the row's date.
        instrument_column: The column that holds an instrument id.
        daily: Whether the table gains a row on every trading day.

    Returns:
        The table, ready to hand to :class:`FakeTableReader`.
    """
    key = tuple(primary_key)
    leading = key[:1]
    described = tuple(
        ColumnInfo(
            name=column_name,
            type_name=kind.value,
            kind=kind,
            nullable=column_name in nullable,
            indexed=column_name in leading or column_name in indexed,
            in_primary_key=column_name in key,
            hidden=column_name in hidden,
        )
        for column_name, kind in columns
    )
    info = TableInfo(
        ref=TableRef(schema, name),
        group=group,
        description=description,
        estimated_rows=estimated_rows,
        size_bytes=size_bytes,
        mapped=True,
        browsable=browsable,
        reason=reason,
    )
    detail = TableDetail(
        info=info,
        columns=described,
        primary_key=key,
        unique_keys=(key,) if key else (),
        date_column=date_column,
        instrument_column=instrument_column,
        daily=daily,
    )
    return FakeTable(detail=detail, rows=tuple(tuple(row) for row in rows))


def price_history_table(latest: dt.date | None) -> FakeTable:
    """Build ``public.price_history`` with one bar, the newest the fake holds.

    Args:
        latest: The date of the bar; ``None`` for an empty table.

    Returns:
        The table, which :meth:`FakeTableReader.latest_value` reads the session date
        from.
    """
    rows = [] if latest is None else [(PRICE_INSTRUMENT_ID, latest)]
    return make_table(
        PRICE_HISTORY.schema,
        PRICE_HISTORY.name,
        [("instrument_id", ColumnKind.UUID), ("date", ColumnKind.DATE)],
        rows,
        primary_key=("instrument_id", "date"),
        indexed=("date",),
        date_column="date",
        instrument_column="instrument_id",
        daily=True,
    )


class FakeTableReader:
    """A ``TableBrowserReader`` over in-memory tables.

    Attributes:
        refusal: When set, every ``read_page`` returns a page with this refusal and
            message and no rows.
        error: When set, every method raises it after logging the call, so a test can
            stand in for a lost connection.
        calls: The calls made so far in order, each the method name and its arguments
            (``instrument_labels`` logs its ids as a tuple).
    """

    def __init__(
        self,
        tables: Sequence[FakeTable] = (),
        *,
        labels: Mapping[uuid.UUID, InstrumentLabel] | None = None,
        refusal: tuple[Refusal, str] | None = None,
        error: Exception | None = None,
    ) -> None:
        """Hold the tables and the answers the reader gives.

        Args:
            tables: The tables the reader knows.
            labels: The instrument labels ``instrument_labels`` knows.
            refusal: The refusal every ``read_page`` returns, or ``None`` to serve.
            error: The exception every method raises, or ``None``.
        """
        self._tables = {table.detail.info.ref: table for table in tables}
        self._labels = dict(labels or {})
        self.refusal = refusal
        self.error = error
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def list_tables(self) -> list[TableInfo]:
        """List the tables by group, then name, like the real reader."""
        self._enter("list_tables")
        infos = [table.detail.info for table in self._tables.values()]
        return sorted(infos, key=lambda info: (info.group, info.ref.name))

    def describe_table(self, ref: TableRef) -> TableDetail:
        """Return a table's detail.

        Raises:
            UnknownTableError: If the fake holds no such table.
        """
        self._enter("describe_table", ref)
        return self._table(ref).detail

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        """Serve one page, ordered by key and continued from ``request.after``.

        The cursor is the last row's sort value (when the request sorts) followed by its
        primary key, as the real reader builds it, and is ``None`` for a short page.
        Without a sort the order is the primary key ascending; with one, the sort column
        and then the key, in the request's direction. Filters combine with AND; text
        matching ignores case.

        Returns:
            The page, or an empty page with a refusal: the configured one, a table that
            is not browsable, a sort column that can be empty, or a filter value or
            operator that does not fit its column.

        Raises:
            UnknownTableError: If the request names another table than ``detail``, or
                the fake does not hold it.
            UnknownColumnError: If the request names a column the table lacks.
            ValueError: If the request is malformed (no column, a limit out of range, a
                cursor of the wrong length).
        """
        self._enter("read_page", detail, request)
        if self.refusal is not None:
            return _refused(request, *self.refusal)
        if request.table != detail.info.ref:
            raise UnknownTableError(request.table.qualified)
        return _serve(detail, self._table(detail.info.ref).rows, request)

    def latest_value(
        self, detail: TableDetail, column: str
    ) -> dt.date | dt.datetime | None:
        """Return a date column's newest non-empty value.

        Returns:
            The maximum, or ``None`` when the column is not a visible date or timestamp,
            is not indexed on a large table, or has no value.

        Raises:
            UnknownColumnError: If the table has no such column.
        """
        self._enter("latest_value", detail, column)
        table = self._table(detail.info.ref)
        position = _position(detail, _index_of(detail), column)
        described = detail.columns[position]
        if described.kind not in _DATE_KINDS or described.hidden:
            return None
        if detail.info.is_large and not described.indexed:
            return None
        values = [row[position] for row in table.rows if row[position] is not None]
        return max(values) if values else None  # type: ignore[type-var]

    def exact_row_count(self, info: TableInfo) -> int:
        """Count a table's rows.

        Raises:
            ValueError: If the table is larger than the size the real reader counts.
        """
        self._enter("exact_row_count", info)
        if info.size_bytes > SMALL_TABLE_BYTES:
            raise ValueError(f"{info.ref.qualified} is too large to count exactly")
        return len(self._table(info.ref).rows)

    def instrument_labels(
        self, ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, InstrumentLabel]:
        """Return a label per known id; an unknown id is absent.

        Raises:
            ValueError: If there are more than ``PAGE_SIZE`` distinct ids.
        """
        self._enter("instrument_labels", tuple(ids))
        wanted = tuple(dict.fromkeys(ids))
        if len(wanted) > PAGE_SIZE:
            raise ValueError(f"at most {PAGE_SIZE} instrument ids can be looked up")
        return {key: self._labels[key] for key in wanted if key in self._labels}

    def _enter(self, method: str, *arguments: object) -> None:
        self.calls.append((method, arguments))
        if self.error is not None:
            raise self.error

    def _table(self, ref: TableRef) -> FakeTable:
        try:
            return self._tables[ref]
        except KeyError:
            raise UnknownTableError(ref.qualified) from None


class _BadValueError(ValueError):
    """A filter the table's columns cannot take; turned into a refusal."""


def _refused(request: PageRequest, refusal: Refusal, detail: str) -> TablePage:
    return TablePage(
        columns=request.columns,
        rows=(),
        next_cursor=None,
        refusal=refusal,
        detail=detail,
    )


def _index_of(detail: TableDetail) -> dict[str, int]:
    return {column.name: position for position, column in enumerate(detail.columns)}


def _position(detail: TableDetail, index: Mapping[str, int], name: str) -> int:
    try:
        return index[name]
    except KeyError:
        raise UnknownColumnError(
            f"{detail.info.ref.qualified} has no column {name!r}"
        ) from None


def _serve(
    detail: TableDetail, rows: Sequence[tuple[object, ...]], request: PageRequest
) -> TablePage:
    if not 1 <= request.limit <= CHART_ROW_LIMIT:
        raise ValueError(f"limit must be between 1 and {CHART_ROW_LIMIT}")
    if not request.columns:
        raise ValueError("a page needs at least one column")
    index = _index_of(detail)
    shown = [_position(detail, index, name) for name in request.columns]
    unservable = _unservable(detail, index, request)
    if unservable is not None:
        return _refused(request, *unservable)
    try:
        tests = [_filter_test(detail, index, item) for item in request.filters]
    except _BadValueError as error:
        return _refused(request, Refusal.BAD_VALUE, str(error))
    matching = [row for row in rows if all(test(row) for test in tests)]
    page, cursor = _page(detail, index, matching, request)
    return TablePage(
        columns=request.columns,
        rows=tuple(tuple(row[position] for position in shown) for row in page),
        next_cursor=cursor,
    )


def _unservable(
    detail: TableDetail, index: Mapping[str, int], request: PageRequest
) -> tuple[Refusal, str] | None:
    if not detail.info.browsable or not detail.primary_key:
        reason = detail.info.reason or "it has no primary key to page by"
        return Refusal.NOT_BROWSABLE, f"{detail.info.ref.qualified}: {reason}"
    if request.sort is None:
        return None
    sort = detail.columns[_position(detail, index, request.sort)]
    if sort.nullable:
        return Refusal.NOT_SORTABLE, f"{sort.name} can be empty."
    return None


def _page(
    detail: TableDetail,
    index: Mapping[str, int],
    rows: Sequence[tuple[object, ...]],
    request: PageRequest,
) -> tuple[list[tuple[object, ...]], tuple[object, ...] | None]:
    sort = () if request.sort is None else (request.sort,)
    key_positions = [
        _position(detail, index, name) for name in (*sort, *detail.primary_key)
    ]

    def key_of(row: tuple[object, ...]) -> tuple[object, ...]:
        return tuple(row[position] for position in key_positions)

    descending = request.sort is not None and request.direction is SortDirection.DESC
    ordered = sorted(rows, key=key_of, reverse=descending)  # type: ignore[type-var]
    if request.after is not None:
        if len(request.after) != len(key_positions):
            raise ValueError(
                f"the cursor holds {len(request.after)} values but this order needs "
                f"{len(key_positions)}"
            )
        ordered = _after_cursor(ordered, key_of, tuple(request.after), descending)
    page = ordered[: request.limit]
    cursor = key_of(page[-1]) if len(page) == request.limit else None
    return page, cursor


def _after_cursor(
    ordered: Sequence[tuple[object, ...]],
    key_of: Callable[[tuple[object, ...]], tuple[object, ...]],
    after: tuple[object, ...],
    descending: bool,
) -> list[tuple[object, ...]]:
    if descending:
        return [row for row in ordered if key_of(row) < after]  # type: ignore[operator]
    return [row for row in ordered if key_of(row) > after]  # type: ignore[operator]


def _filter_test(
    detail: TableDetail, index: Mapping[str, int], condition: ColumnFilter
) -> _RowTest:
    position = _position(detail, index, condition.column)
    kind = detail.columns[position].kind
    if condition.op not in operators_for(kind, large=False):
        raise _BadValueError(f"{condition.column} cannot be filtered that way.")
    if condition.op is FilterOp.IS_NULL:
        return lambda row: row[position] is None
    if condition.value is None:
        raise _BadValueError(f"{condition.column} needs a value.")
    if condition.op in (FilterOp.PREFIX, FilterOp.CONTAINS):
        return _text_test(position, condition.op, condition.value.lower())
    operand = _coerce(kind, condition.value, condition.column)
    compare = _COMPARISONS[condition.op]
    return lambda row: (
        row[position] is not None and compare(_comparable(kind, row[position]), operand)
    )


def _text_test(position: int, op: FilterOp, needle: str) -> _RowTest:
    if op is FilterOp.PREFIX:
        return lambda row: str(row[position]).lower().startswith(needle)
    return lambda row: needle in str(row[position]).lower()


def _coerce(kind: ColumnKind, text: str, column: str) -> object:
    try:
        if kind is ColumnKind.NUMBER:
            return Decimal(text)
        if kind is ColumnKind.DATE:
            return dt.date.fromisoformat(text)
        if kind is ColumnKind.TIMESTAMP:
            return dt.datetime.fromisoformat(text)
        if kind is ColumnKind.UUID:
            return uuid.UUID(text)
        if kind is ColumnKind.BOOLEAN:
            return {"true": True, "false": False}[text.lower()]
    except (ValueError, ArithmeticError, KeyError):
        raise _BadValueError(f"The value does not fit {column}.") from None
    return text


def _comparable(kind: ColumnKind, cell: object) -> object:
    # A stored int or float must compare with the Decimal the filter value became.
    return Decimal(str(cell)) if kind is ColumnKind.NUMBER else cell
