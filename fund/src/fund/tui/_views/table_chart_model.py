"""The rules for charting one column of a table, with no widget and no database.

A table can be charted as one line over its date column only when each date has exactly
one value. :func:`chart_blockers` decides that from the table's description and the
filters in force, and says in plain sentences what is missing when it cannot.
:func:`chart_request` builds the read of the newest rows and :func:`chart_points` turns
the page that comes back into the dates and values to draw.

This imports only the standard library and ``portopt_db.table_browser``, itself
standard library only.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    PageRequest,
    SortDirection,
    TableDetail,
    TablePage,
)

__all__ = [
    "ChartPoints",
    "chart_blockers",
    "chart_columns",
    "chart_points",
    "chart_request",
]

_NO_DATE_COLUMN = "this table has no date column, so it cannot be charted"
_DATE_CAN_BE_EMPTY = (
    "the date column {name} can be empty, so the table cannot be charted"
)
_DATE_NOT_INDEXED = (
    "the date column {name} is not indexed, so the table cannot be charted"
)
_NO_NUMBER = "this table has no numeric column to chart"
_NO_KEY = "this table has no key that tells one row of a date from another"
_FILTER_FIRST = "filter {names} first"
_PAIR = 2


@dataclass(frozen=True)
class ChartPoints:
    """What a chart read holds once the rows that cannot be drawn are left out.

    Attributes:
        dates: The date of each point, oldest first.
        values: The value on each date, as a float, in the order of ``dates``.
        cut: ``True`` when the read stopped at its row limit, so older rows may exist
            that the chart does not show.
    """

    dates: tuple[dt.date, ...]
    values: tuple[float, ...]
    cut: bool


def _join(names: Sequence[str]) -> str:
    """Spell names as a list a person would say: ``a``, ``a and b``, ``a, b and c``."""
    if len(names) < _PAIR:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def chart_columns(detail: TableDetail) -> tuple[str, ...]:
    """List the columns of a table that can be charted against its date.

    A key column is left out because it names a series instead of measuring it, and so
    is a column hidden by default, whose values the browser does not read.

    Args:
        detail: The table's description.

    Returns:
        The numeric columns in table order; empty when there are none.
    """
    skipped = {detail.date_column, *detail.primary_key}
    return tuple(
        column.name
        for column in detail.columns
        if column.kind is ColumnKind.NUMBER
        and not column.hidden
        and column.name not in skipped
    )


def _date_problem(detail: TableDetail, date: ColumnInfo) -> str | None:
    """Why the table cannot be read newest first by ``date``, or ``None``."""
    # Keyset paging over NULLs is ambiguous, so the reader refuses a nullable order.
    if date.nullable:
        return _DATE_CAN_BE_EMPTY.format(name=date.name)
    # Only a large table is refused an order no index serves.
    if detail.info.is_large and not date.indexed:
        return _DATE_NOT_INDEXED.format(name=date.name)
    return None


def _key_problem(
    detail: TableDetail, date: str, filters: Sequence[ColumnFilter]
) -> str | None:
    """Why one date may still hold several rows, or ``None``.

    The filters pin a series when the columns they fix to one value, together with the
    date, hold one of the table's unique keys. A key without the date names one row,
    not a series, so it is not what the message asks the user to fill in.
    """
    keys = [key for key in (*detail.unique_keys, detail.primary_key) if key]
    if not keys:
        return _NO_KEY
    pinned = {item.column for item in filters if item.op is FilterOp.EQUALS} | {date}
    if any(pinned.issuperset(key) for key in keys):
        return None
    series = [key for key in keys if date in key] or keys
    missing = min(
        ([name for name in key if name not in pinned] for key in series),
        key=len,
    )
    return _FILTER_FIRST.format(names=_join(missing))


def chart_blockers(
    detail: TableDetail, filters: Sequence[ColumnFilter]
) -> tuple[str, ...]:
    """List what stops the table being charted as one value per date.

    Args:
        detail: The table's description.
        filters: The filters in force. Only an equality filter pins a column; a range
            or an empty-cell filter leaves several values for a date.

    Returns:
        One plain sentence per problem; empty when the table can be charted.
    """
    date = next((c for c in detail.columns if c.name == detail.date_column), None)
    if date is None:
        return (_NO_DATE_COLUMN,)
    problems = (
        _date_problem(detail, date),
        None if chart_columns(detail) else _NO_NUMBER,
        _key_problem(detail, date.name, filters),
    )
    return tuple(problem for problem in problems if problem is not None)


def chart_request(
    detail: TableDetail, filters: Sequence[ColumnFilter], column: str
) -> PageRequest:
    """Build the read of the newest rows of one column against the date.

    Args:
        detail: The table's description; it must have a date column.
        filters: The filters in force, which pick the series.
        column: The numeric column to chart.

    Returns:
        A request for at most :data:`CHART_ROW_LIMIT` rows, newest date first.

    Raises:
        ValueError: The table has no date column.
    """
    date = detail.date_column
    if date is None:
        raise ValueError(f"{detail.info.ref.qualified} has no date column")
    return PageRequest(
        table=detail.info.ref,
        columns=(date, column),
        filters=tuple(filters),
        sort=date,
        direction=SortDirection.DESC,
        limit=CHART_ROW_LIMIT,
    )


def _as_date(cell: object) -> dt.date | None:
    if isinstance(cell, dt.datetime):
        return cell.date()
    return cell if isinstance(cell, dt.date) else None


def _as_number(cell: object) -> float | None:
    # A boolean is an int to Python, but never a measurement.
    if isinstance(cell, bool) or not isinstance(cell, int | float | Decimal):
        return None
    try:
        number = float(cell)
    except OverflowError:
        return None
    return number if math.isfinite(number) else None


def chart_points(page: TablePage) -> ChartPoints:
    """Turn the page of a chart read into the points to draw.

    A row whose date or value is empty, or is not a date or a finite number, is left
    out: the date columns that qualify can still be empty or hold odd values, and a gap
    is better than a point nobody can place.

    Args:
        page: A served page of ``(date, value)`` rows, newest date first.

    Returns:
        The points oldest first, and whether the read was cut at its limit.
    """
    dates: list[dt.date] = []
    values: list[float] = []
    for row in reversed(page.rows):
        day, number = _as_date(row[0]), _as_number(row[1])
        if day is not None and number is not None:
            dates.append(day)
            values.append(number)
    return ChartPoints(tuple(dates), tuple(values), cut=page.next_cursor is not None)
