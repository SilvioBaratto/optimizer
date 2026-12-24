"""Statement builders and value coercion for the table browser's pages.

Everything here is pure: it takes the :class:`~portopt_db.table_browser.TableDetail` the
user is looking at and a :class:`~portopt_db.table_browser.PageRequest`, and returns
either a refusal or a SQLAlchemy Core statement. A table or column name reaches the
statement only after it matches the detail, and every value is a bound parameter, so
nothing the user typed is ever spliced into SQL text.

Pages are keyed, never offset. The order is the sort column (when there is one) and then
the primary key, both in the requested direction, and ``after`` carries the last row's
values for those columns. With a sort the continuation is written as
``sort >= v AND (sort > v OR (key) > (k))`` rather than as one row-value comparison, so
an index on the sort column alone can bound the scan.
"""

from __future__ import annotations

import datetime as dt
import operator
import uuid
from collections.abc import Callable, Iterator, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

import sqlalchemy as sa
from sqlalchemy.sql.expression import ColumnClause
from sqlalchemy.sql.type_api import TypeEngine

from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    UnknownColumnError,
    UnknownTableError,
    operators_for,
)

# A comparison with a larger literal fails in the database (the largest ``float8`` is
# about 1e308) instead of matching nothing, so the value is refused before it is sent.
_MAX_DECIMAL_MAGNITUDE = 300

_SORTABLE_KINDS = frozenset(
    {
        ColumnKind.TEXT,
        ColumnKind.NUMBER,
        ColumnKind.DATE,
        ColumnKind.TIMESTAMP,
        ColumnKind.BOOLEAN,
        ColumnKind.UUID,
    }
)
_TEXT_MATCHES = frozenset({FilterOp.PREFIX, FilterOp.CONTAINS})

_COMPARISONS: dict[FilterOp, Callable[[Any, Any], Any]] = {
    FilterOp.EQUALS: operator.eq,
    FilterOp.LESS: operator.lt,
    FilterOp.LESS_EQUAL: operator.le,
    FilterOp.GREATER: operator.gt,
    FilterOp.GREATER_EQUAL: operator.ge,
}
# (strictly beyond the cursor, at or beyond it) for each direction.
_KEYSET_OPERATORS: dict[SortDirection, tuple[Callable[[Any, Any], Any], ...]] = {
    SortDirection.ASC: (operator.gt, operator.ge),
    SortDirection.DESC: (operator.lt, operator.le),
}

_SQL_TYPES: dict[ColumnKind, TypeEngine[Any]] = {
    ColumnKind.TEXT: sa.Text(),
    ColumnKind.NUMBER: sa.Numeric(),
    ColumnKind.DATE: sa.Date(),
    ColumnKind.BOOLEAN: sa.Boolean(),
    ColumnKind.UUID: sa.Uuid(),
}

_BOOLEAN_WORDS = {"true": True, "false": False}


class BadValue(ValueError):
    """A filter value that cannot be read as the column's kind.

    The message names what was expected and never repeats the value, so it is safe to
    show next to the column.
    """


def _parse_number(text: str) -> Decimal:
    value = Decimal(text)
    if not value.is_finite() or abs(value.adjusted()) > _MAX_DECIMAL_MAGNITUDE:
        raise ValueError(text)
    return value


def _parse_boolean(text: str) -> bool:
    word = text.strip().lower()
    if word not in _BOOLEAN_WORDS:
        raise ValueError(word)
    return _BOOLEAN_WORDS[word]


_PARSERS: dict[ColumnKind, Callable[[str], object]] = {
    ColumnKind.TEXT: str,
    ColumnKind.NUMBER: _parse_number,
    ColumnKind.DATE: lambda text: dt.date.fromisoformat(text.strip()),
    ColumnKind.TIMESTAMP: lambda text: dt.datetime.fromisoformat(text.strip()),
    ColumnKind.UUID: lambda text: uuid.UUID(text.strip()),
    ColumnKind.BOOLEAN: _parse_boolean,
}
_EXPECTED = {
    ColumnKind.TEXT: "text",
    ColumnKind.NUMBER: "a number",
    ColumnKind.DATE: "a date such as 2026-12-11",
    ColumnKind.TIMESTAMP: "a date and time such as 2026-12-11 14:30",
    ColumnKind.UUID: "a UUID",
    ColumnKind.BOOLEAN: "true or false",
}


def coerce_value(kind: ColumnKind, text: str) -> object:
    """Read a filter value, as typed by the user, as the column's kind.

    Args:
        kind: The kind of the column the value is compared with.
        text: The value as typed. Dates and times are ISO 8601, booleans are ``true``
            or ``false`` in any case, and text is returned as it is, whitespace
            included.

    Returns:
        A ``Decimal`` for a number, a ``date`` or ``datetime`` for a date or
        timestamp, a ``UUID``, a ``bool``, or the text itself.

    Raises:
        BadValue: If the text does not fit the kind, is not a finite number of a
            magnitude a database comparison accepts, contains a NUL character, or the
            kind (JSON, binary, other) cannot be filtered at all.
    """
    if "\x00" in text:
        raise BadValue("contains a character the database cannot store")
    parser = _PARSERS.get(kind)
    if parser is None:
        raise BadValue("cannot be filtered")
    try:
        return parser(text)
    except (ValueError, InvalidOperation):
        raise BadValue(f"expected {_EXPECTED[kind]}") from None


def _named_columns(detail: TableDetail, request: PageRequest) -> Iterator[str]:
    yield from request.columns
    yield from (condition.column for condition in request.filters)
    if request.sort is not None:
        yield request.sort
    yield from detail.primary_key


def _key_names(detail: TableDetail, request: PageRequest) -> tuple[str, ...]:
    if not detail.primary_key:
        raise ValueError(f"{detail.info.ref.qualified} has no primary key to page by")
    sort = () if request.sort is None else (request.sort,)
    return (*sort, *detail.primary_key)


def _check_cursor(detail: TableDetail, request: PageRequest) -> None:
    if request.after is None:
        return
    expected = len(detail.primary_key) + (request.sort is not None)
    if len(request.after) != expected:
        raise ValueError(
            f"the cursor holds {len(request.after)} values but this order needs "
            f"{expected}"
        )


def _check_shape(detail: TableDetail, request: PageRequest) -> dict[str, ColumnInfo]:
    """Reject a request that names something the detail does not describe.

    This is the one place a name is matched against the catalog, shared by the check
    and the builder so a caller that skips the check still cannot reach the SQL with an
    unknown table or column.
    """
    if request.table != detail.info.ref:
        raise UnknownTableError(
            f"{request.table.qualified!r} is not {detail.info.ref.qualified!r}"
        )
    if not 1 <= request.limit <= CHART_ROW_LIMIT:
        raise ValueError(f"limit must be between 1 and {CHART_ROW_LIMIT}")
    if not request.columns:
        raise ValueError("a page needs at least one column")
    by_name = {column.name: column for column in detail.columns}
    for name in _named_columns(detail, request):
        if name not in by_name:
            raise UnknownColumnError(
                f"{detail.info.ref.qualified} has no column {name!r}"
            )
    _check_cursor(detail, request)
    return by_name


def _browsable_refusal(detail: TableDetail) -> tuple[Refusal, str] | None:
    if detail.info.browsable and detail.primary_key:
        return None
    reason = detail.info.reason or "it has no primary key to page by"
    return (
        Refusal.NOT_BROWSABLE,
        f"{detail.info.ref.qualified} cannot be browsed: {reason}",
    )


def _sort_refusal(
    by_name: dict[str, ColumnInfo], request: PageRequest, *, large: bool
) -> tuple[Refusal, str] | None:
    if request.sort is None:
        return None
    column = by_name[request.sort]
    if column.kind not in _SORTABLE_KINDS:
        message = f"{column.name} is a {column.type_name} column and cannot be sorted."
        return Refusal.NOT_SORTABLE, message
    if column.nullable:
        message = (
            f"{column.name} can be empty, so its rows cannot be paged in its order."
        )
        return Refusal.NOT_SORTABLE, message
    if large and not column.indexed:
        message = (
            f"{column.name} has no index, so sorting a large table by it would scan "
            "the whole table."
        )
        return Refusal.COLUMN_NOT_INDEXED, message
    return None


def _operand(column: ColumnInfo, condition: ColumnFilter) -> object:
    if condition.value is None:
        raise BadValue("needs a value")
    kind = ColumnKind.TEXT if condition.op in _TEXT_MATCHES else column.kind
    return coerce_value(kind, condition.value)


def _value_refusal(
    column: ColumnInfo, condition: ColumnFilter
) -> tuple[Refusal, str] | None:
    if condition.op is FilterOp.IS_NULL:
        return None
    try:
        _operand(column, condition)
    except BadValue as error:
        return Refusal.BAD_VALUE, f"{column.name}: {error}"
    return None


def _large_table_refusal(
    column: ColumnInfo, condition: ColumnFilter
) -> tuple[Refusal, str] | None:
    if not column.indexed:
        message = (
            f"{column.name} has no index, so filtering a large table by it would "
            "scan the whole table."
        )
        return Refusal.COLUMN_NOT_INDEXED, message
    if condition.op not in operators_for(column.kind, large=True):
        message = (
            f"The '{condition.op.value}' filter on {column.name} cannot use an "
            "index, so a large table cannot answer it."
        )
        return Refusal.COLUMN_NOT_INDEXED, message
    return None


def _condition_refusal(
    column: ColumnInfo, condition: ColumnFilter, *, large: bool
) -> tuple[Refusal, str] | None:
    if condition.op not in operators_for(column.kind, large=False):
        message = (
            f"{column.name} is a {column.type_name} column and cannot be filtered "
            f"with '{condition.op.value}'."
        )
        return Refusal.BAD_VALUE, message
    if large:
        refusal = _large_table_refusal(column, condition)
        if refusal is not None:
            return refusal
    return _value_refusal(column, condition)


def _filter_refusal(
    by_name: dict[str, ColumnInfo], request: PageRequest, *, large: bool
) -> tuple[Refusal, str] | None:
    for condition in request.filters:
        refusal = _condition_refusal(by_name[condition.column], condition, large=large)
        if refusal is not None:
            return refusal
    return None


def check_request(
    detail: TableDetail, request: PageRequest, *, large: bool
) -> tuple[Refusal, str] | None:
    """Decide whether a request may run, before any statement is built.

    Args:
        detail: The table the user is looking at.
        request: The page asked for.
        large: Whether the table is large, so a filter or sort no index serves would
            scan it.

    Returns:
        ``None`` when the request may run, else the refusal and a sentence a user can
        read. ``NOT_BROWSABLE`` for a table the reader cannot page; ``NOT_SORTABLE``
        for a sort column that can be empty or has no order; ``COLUMN_NOT_INDEXED``
        for a filter or sort on a large table that no index serves, or a filter
        operator a large table cannot answer; ``BAD_VALUE`` for a value that does not
        fit its column or an operator that does not apply to the column's kind. A
        refusal never echoes the value typed.

    Raises:
        UnknownTableError: If the request names a table other than the detail's.
        UnknownColumnError: If a selected, filtered or sorted column is not in the
            table.
        ValueError: If ``limit`` is not between 1 and ``CHART_ROW_LIMIT``, no column is
            selected, or ``after`` does not match the order (a caller error, not
            something the user typed).
    """
    by_name = _check_shape(detail, request)
    return (
        _browsable_refusal(detail)
        or _sort_refusal(by_name, request, large=large)
        or _filter_refusal(by_name, request, large=large)
    )


def _bind_type(kind: ColumnKind, value: object) -> TypeEngine[Any] | None:
    if kind is ColumnKind.TIMESTAMP:
        # A naive value is sent as ``timestamp`` so a plain timestamp column is not
        # compared through a time-zone cast.
        aware = isinstance(value, dt.datetime) and value.tzinfo is not None
        return sa.DateTime(timezone=aware)
    return _SQL_TYPES.get(kind)


def _bind(column: ColumnInfo, value: object) -> sa.BindParameter[Any]:
    return sa.bindparam(
        column.name, value, type_=_bind_type(column.kind, value), unique=True
    )


def _column(name: str) -> ColumnClause[Any]:
    # Free-standing, so the SQL reads ``id`` rather than ``schema.table.id`` and the
    # type of the column never changes what comes back from the driver.
    return sa.column(name)


def _filter_condition(column: ColumnInfo, condition: ColumnFilter) -> Any:
    target = _column(column.name)
    if condition.op is FilterOp.IS_NULL:
        return target.is_(None)
    operand = _operand(column, condition)
    if condition.op is FilterOp.PREFIX:
        return target.istartswith(operand, autoescape=True)
    if condition.op is FilterOp.CONTAINS:
        return target.icontains(operand, autoescape=True)
    return _COMPARISONS[condition.op](target, _bind(column, operand))


def _where(by_name: dict[str, ColumnInfo], request: PageRequest) -> list[Any]:
    return [
        _filter_condition(by_name[condition.column], condition)
        for condition in request.filters
    ]


def _cursor_clause(
    by_name: dict[str, ColumnInfo], request: PageRequest, key_names: tuple[str, ...]
) -> Any | None:
    if request.after is None:
        return None
    columns = [_column(name) for name in key_names]
    binds = [
        _bind(by_name[name], value)
        for name, value in zip(key_names, request.after, strict=True)
    ]
    if request.sort is None:
        return operator.gt(sa.tuple_(*columns), sa.tuple_(*binds))
    beyond, at_or_beyond = _KEYSET_OPERATORS[request.direction]
    tail = beyond(sa.tuple_(*columns[1:]), sa.tuple_(*binds[1:]))
    return sa.and_(
        at_or_beyond(columns[0], binds[0]),
        sa.or_(beyond(columns[0], binds[0]), tail),
    )


def _order(request: PageRequest, key_names: tuple[str, ...]) -> list[Any]:
    descending = request.sort is not None and request.direction is SortDirection.DESC
    return [_column(name).desc() if descending else _column(name) for name in key_names]


def page_statement(detail: TableDetail, request: PageRequest) -> sa.Select[Any]:
    """Build the statement for one page of a table.

    The statement selects exactly ``request.columns``, filters with the request's
    conditions combined by AND, continues after ``request.after`` and returns at most
    ``request.limit`` rows. Without a sort the order is the primary key ascending
    (``direction`` is then ignored); with one it is the sort column and then the
    primary key, both in ``request.direction``. Every value, the limit included, is a
    bound parameter; ``LIKE`` wildcards in a prefix or contains filter match
    literally, and the match ignores case.

    Args:
        detail: The table the user is looking at.
        request: The page asked for. It should have passed :func:`check_request`; the
            names are matched against ``detail`` again here.

    Returns:
        The statement, ready to compile for PostgreSQL and execute.

    Raises:
        UnknownTableError: If the request names a table other than the detail's.
        UnknownColumnError: If a selected, filtered or sorted column is not in the
            table.
        BadValue: If a filter value does not fit its column.
        ValueError: If the table has no primary key, ``limit`` is out of range, no
            column is selected, or ``after`` does not match the order.
    """
    by_name = _check_shape(detail, request)
    key_names = _key_names(detail, request)
    ref = detail.info.ref
    conditions = _where(by_name, request)
    cursor = _cursor_clause(by_name, request, key_names)
    if cursor is not None:
        conditions.append(cursor)
    return (
        sa.select(*[_column(name) for name in request.columns])
        .select_from(sa.table(ref.name, schema=ref.schema))
        .where(*conditions)
        .order_by(*_order(request, key_names))
        .limit(request.limit)
    )


def next_cursor(
    detail: TableDetail, request: PageRequest, rows: Sequence[Sequence[object]]
) -> tuple[object, ...] | None:
    """Read the cursor of the page after one that was just fetched.

    Args:
        detail: The table the page came from.
        request: The request the page answered. Its ``columns`` must include the sort
            column and every primary-key column, because the cursor is read from the
            last row's cells.
        rows: The fetched rows, each in the order of ``request.columns``.

    Returns:
        The last row's sort value (when the request sorts) followed by its
        primary-key values, in the order :func:`page_statement` expects as ``after``;
        ``None`` when the page is not full, since then no row follows.

    Raises:
        ValueError: If the page is full and a cursor column is not among
            ``request.columns``, or the table has no primary key.
    """
    if len(rows) < request.limit:
        return None
    last = rows[-1]
    positions = [_position(request, name) for name in _key_names(detail, request)]
    return tuple(last[position] for position in positions)


def _position(request: PageRequest, name: str) -> int:
    try:
        return request.columns.index(name)
    except ValueError:
        raise ValueError(
            f"column {name!r} must be selected to build a cursor"
        ) from None
