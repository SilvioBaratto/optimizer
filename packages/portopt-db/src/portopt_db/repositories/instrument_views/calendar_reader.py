"""The reader behind the CAL screen: the four market-wide calendars inside a date window.

:class:`CalendarReadRepository` implements :class:`~portopt_db.ports.CalendarReader` on
one SQLAlchemy session. The calendar tables name no instrument and keep every row ever
fetched, so each read is bounded by a date window of at most ``CALENDAR_MAX_DAYS`` days
and cut at ``CALENDAR_ROW_LIMIT`` rows, and both the rows and the aggregate ride the
table's date index. It writes nothing: every public method opens a read-only transaction
under a statement limit through :func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import InstrumentedAttribute, Session

from portopt_db.base import BaseModel
from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.calendars import (
    EarningsCalendar,
    EconomicEventCalendar,
    IpoCalendar,
    SplitCalendar,
)
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    CALENDAR_MAX_DAYS,
    CALENDAR_ROW_LIMIT,
    CalendarKind,
    CalendarRow,
    CalendarView,
    EarningsCalendarRow,
    EconomicCalendarRow,
    IpoCalendarRow,
    SplitCalendarRow,
)

_CalendarModelT = TypeVar("_CalendarModelT", bound=BaseModel)


@dataclass(frozen=True)
class _CalendarSource(Generic[_CalendarModelT]):
    """What the reader needs to know about one calendar table.

    Attributes:
        table: The ORM model of the calendar.
        date_column: The column the window filters and sorts on; it carries the
            table's date index.
        order_columns: The columns that complete the order within one date. Together
            with the date they are the table's unique key, so the rows kept under the
            limit are the same on every read.
        to_row: Maps one stored row to the result type of the calendar.
    """

    table: type[_CalendarModelT]
    date_column: sa.ColumnElement[dt.date]
    order_columns: tuple[sa.ColumnElement[str], ...]
    to_row: Callable[[_CalendarModelT], CalendarRow]


def _source(
    table: type[_CalendarModelT],
    date_column: InstrumentedAttribute[dt.date],
    order_columns: tuple[InstrumentedAttribute[str], ...],
    to_row: Callable[[_CalendarModelT], CalendarRow],
) -> _CalendarSource[_CalendarModelT]:
    # The mapped attributes are descriptors, so a dataclass field typed as one reads
    # back as the plain value to a type checker; their ``expression`` is the column.
    return _CalendarSource(
        table,
        date_column.expression,
        tuple(column.expression for column in order_columns),
        to_row,
    )


def _earnings_row(row: EarningsCalendar) -> CalendarRow:
    return EarningsCalendarRow(
        event_date=row.event_date,
        ticker=row.ticker,
        company=row.company_name,
        eps_estimate=to_decimal(row.eps_estimate),
        eps_actual=to_decimal(row.eps_actual),
        surprise_percent=to_decimal(row.eps_surprise_pct),
    )


def _ipo_row(row: IpoCalendar) -> CalendarRow:
    return IpoCalendarRow(
        ipo_date=row.ipo_date,
        ticker=row.ticker,
        company=row.company_name,
        exchange=row.exchange,
        currency=row.currency,
    )


def _split_row(row: SplitCalendar) -> CalendarRow:
    return SplitCalendarRow(
        split_date=row.split_date,
        ticker=row.ticker,
        company=row.company_name,
        ratio=row.ratio,
    )


def _economic_row(row: EconomicEventCalendar) -> CalendarRow:
    return EconomicCalendarRow(
        event_date=row.event_date,
        country=row.country,
        event=row.event,
        actual=row.actual,
        prior=row.prior,
    )


# The four sources have different row models, so the mapping is typed loosely here and
# each helper below is generic over the one source it is handed.
_SOURCES: dict[CalendarKind, _CalendarSource[Any]] = {
    CalendarKind.EARNINGS: _source(
        EarningsCalendar,
        EarningsCalendar.event_date,
        (EarningsCalendar.ticker,),
        _earnings_row,
    ),
    CalendarKind.IPO: _source(
        IpoCalendar, IpoCalendar.ipo_date, (IpoCalendar.ticker,), _ipo_row
    ),
    CalendarKind.SPLITS: _source(
        SplitCalendar, SplitCalendar.split_date, (SplitCalendar.ticker,), _split_row
    ),
    CalendarKind.ECONOMIC: _source(
        EconomicEventCalendar,
        EconomicEventCalendar.event_date,
        (EconomicEventCalendar.country, EconomicEventCalendar.event),
        _economic_row,
    ),
}


def _check_window(start: dt.date, end: dt.date) -> None:
    if end < start:
        raise ValueError(f"the window ends on {end}, before it starts on {start}")
    if (end - start).days > CALENDAR_MAX_DAYS:
        raise ValueError(
            f"the window from {start} to {end} spans more than {CALENDAR_MAX_DAYS} days"
        )


def _window_rows(
    session: Session,
    source: _CalendarSource[_CalendarModelT],
    start: dt.date,
    end: dt.date,
) -> tuple[CalendarRow, ...]:
    rows = session.execute(
        sa.select(source.table)
        .where(source.date_column.between(start, end))
        .order_by(source.date_column, *source.order_columns)
        .limit(CALENDAR_ROW_LIMIT)
    ).scalars()
    return tuple(source.to_row(row) for row in rows)


def _window_totals(
    session: Session,
    source: _CalendarSource[_CalendarModelT],
    start: dt.date,
    end: dt.date,
) -> tuple[int, dt.datetime | None]:
    # One aggregate over the window, never over the table: old rows are never deleted,
    # so the newest stamp of the whole table would scan everything the date index skips.
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(source.table.updated_at)).where(
            source.date_column.between(start, end)
        )
    ).one()
    return int(total), newest


class CalendarReadRepository:
    """Reads the market-wide calendars for the cockpit without ever writing.

    The repository holds no state beyond its session, so one instance serves a session
    for as long as the caller keeps it.
    """

    def __init__(self, session: Session) -> None:
        """Bind the reader to a session.

        Args:
            session: The session to read through. Each read makes its current
                transaction read-only; the caller owns its end.
        """
        self._session = session

    def calendar(
        self, kind: CalendarKind, start: dt.date, end: dt.date
    ) -> CalendarView:
        """Read the rows of one calendar inside a date window.

        Args:
            kind: Which of the four calendars to read.
            start: The first day of the window.
            end: The last day of the window, inclusive.

        Returns:
            The rows dated within ``[start, end]``, ordered by date and then by ticker
            (earnings, IPOs and splits) or by country and event (economic), cut at
            ``CALENDAR_ROW_LIMIT``; the exact count of the window's rows; and the
            newest ``updated_at`` among them, including those beyond the limit. A
            stored NULL is ``None`` and text is returned as stored. An empty window
            gets an empty tuple, a zero count and no stamp.

        Raises:
            ValueError: ``end`` is before ``start``, or ``end`` is more than
                ``CALENDAR_MAX_DAYS`` days after ``start``; no query has run.
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        _check_window(start, end)
        source = _SOURCES[kind]
        with reading(self._session, READ_TIMEOUT_MS):
            rows = _window_rows(self._session, source, start, end)
            total, updated_at = _window_totals(self._session, source, start, end)
            return CalendarView(
                kind=kind,
                start=start,
                end=end,
                rows=rows,
                total=total,
                updated_at=updated_at,
            )
