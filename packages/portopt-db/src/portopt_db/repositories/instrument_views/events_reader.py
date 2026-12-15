"""The reader behind the EVT screen: an instrument's earnings dates, dividends and splits.

:class:`EventsReadRepository` implements :class:`~portopt_db.ports.EventsReader` on one
SQLAlchemy session. The earnings dates are cut to the ones nearest today on each side,
and the dividends and splits to their newest rows, so the read stays small however long
the history. It writes nothing: every public method opens a read-only transaction under
a statement limit through :func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import Dividend as StoredDividend
from portopt_db.models.market_data.yfinance_data import EarningsDate, StockSplit
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    DIVIDEND_LIMIT,
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    SPLIT_LIMIT,
    Dividend,
    EarningsEvent,
    EventsView,
    Split,
)

# The three tables share ``instrument_id`` and ``updated_at`` but no base class, so a
# constrained variable keeps each query's row type exact instead of widening it.
_EventRowT = TypeVar("_EventRowT", EarningsDate, StoredDividend, StockSplit)


def _earnings_event(row: EarningsDate) -> EarningsEvent:
    return EarningsEvent(
        earnings_date=row.earnings_date,
        eps_estimate=to_decimal(row.eps_estimate),
        eps_actual=to_decimal(row.eps_actual),
        surprise_percent=to_decimal(row.surprise_percent),
    )


def _newest_past_earnings(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> list[EarningsDate]:
    return list(
        session.execute(
            sa.select(EarningsDate)
            .where(
                EarningsDate.instrument_id == instrument_id,
                EarningsDate.earnings_date <= today,
            )
            .order_by(EarningsDate.earnings_date.desc())
            .limit(EVENT_EARNINGS_PAST)
        ).scalars()
    )


def _nearest_upcoming_earnings(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> list[EarningsDate]:
    return list(
        session.execute(
            sa.select(EarningsDate)
            .where(
                EarningsDate.instrument_id == instrument_id,
                EarningsDate.earnings_date > today,
            )
            .order_by(EarningsDate.earnings_date)
            .limit(EVENT_EARNINGS_UPCOMING)
        ).scalars()
    )


def _earnings_around(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> tuple[EarningsEvent, ...]:
    # An event dated today is past, unlike the surprises read of the FA screen: this
    # screen lists what has happened up to now and what is still to come after it.
    past = _newest_past_earnings(session, instrument_id, today)
    upcoming = _nearest_upcoming_earnings(session, instrument_id, today)
    return tuple(_earnings_event(row) for row in [*reversed(past), *upcoming])


def _newest_dividends(
    session: Session, instrument_id: uuid.UUID
) -> tuple[Dividend, ...]:
    rows = session.execute(
        sa.select(StoredDividend)
        .where(StoredDividend.instrument_id == instrument_id)
        .order_by(StoredDividend.date.desc())
        .limit(DIVIDEND_LIMIT)
    ).scalars()
    return tuple(Dividend(row.date, to_decimal(row.amount)) for row in rows)


def _dividend_total(session: Session, instrument_id: uuid.UUID) -> int:
    return int(
        session.execute(
            sa.select(sa.func.count()).where(
                StoredDividend.instrument_id == instrument_id
            )
        ).scalar_one()
    )


def _newest_splits(session: Session, instrument_id: uuid.UUID) -> tuple[Split, ...]:
    rows = session.execute(
        sa.select(StockSplit)
        .where(StockSplit.instrument_id == instrument_id)
        .order_by(StockSplit.date.desc())
        .limit(SPLIT_LIMIT)
    ).scalars()
    return tuple(Split(row.date, to_decimal(row.ratio)) for row in rows)


def _newest_stamp(
    session: Session, table: type[_EventRowT], instrument_id: uuid.UUID
) -> dt.datetime | None:
    return session.execute(
        sa.select(sa.func.max(table.updated_at)).where(
            table.instrument_id == instrument_id
        )
    ).scalar_one()


def _newest_of_all_tables(
    session: Session, instrument_id: uuid.UUID
) -> dt.datetime | None:
    stamps = (
        _newest_stamp(session, EarningsDate, instrument_id),
        _newest_stamp(session, StoredDividend, instrument_id),
        _newest_stamp(session, StockSplit, instrument_id),
    )
    return max((stamp for stamp in stamps if stamp is not None), default=None)


class EventsReadRepository:
    """Reads one instrument's dated events for the cockpit without ever writing.

    The repository holds no state beyond its session and its clock, so one instance
    serves a session for as long as the caller keeps it.
    """

    def __init__(
        self, session: Session, *, today: Callable[[], dt.date] = dt.date.today
    ) -> None:
        """Bind the reader to a session and a clock.

        Args:
            session: The session to read through. Each read makes its current
                transaction read-only; the caller owns its end.
            today: Returns the date that splits past earnings events from upcoming
                ones. A callable rather than a date, so an instance kept across
                midnight does not go stale; tests pass a fixed date through it.
        """
        self._session = session
        self._today = today

    def events(self, instrument_id: uuid.UUID) -> EventsView:
        """Read the earnings dates, dividends and splits of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``EVENT_EARNINGS_PAST`` earnings dates on or before today and
            the next ``EVENT_EARNINGS_UPCOMING`` after it, together ascending by date;
            the newest ``DIVIDEND_LIMIT`` dividends and the newest ``SPLIT_LIMIT``
            splits, newest first; the uncapped count of stored dividends; and the
            newest ``updated_at`` of every row stored in the three tables, including
            those beyond the limits. A stored NULL is ``None``. An instrument with no
            row gets empty tuples, a zero count and no stamp.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            return EventsView(
                earnings=_earnings_around(session, instrument_id, self._today()),
                dividends=_newest_dividends(session, instrument_id),
                dividends_total=_dividend_total(session, instrument_id),
                splits=_newest_splits(session, instrument_id),
                updated_at=_newest_of_all_tables(session, instrument_id),
            )
