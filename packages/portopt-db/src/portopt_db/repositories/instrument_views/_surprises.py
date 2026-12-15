"""The earnings-surprise history and the earnings calendar of one instrument.

Both tables are keyed ``(instrument_id, date)`` by a unique index, so each statement
below is an index range read that stops at its limit: the newest quarters of
``earnings_history``, and the nearest ``earnings_dates`` on each side of today.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    EARNINGS_DATES_PER_SIDE,
    EARNINGS_HISTORY_QUARTERS,
    EarningsDateRow,
    SurpriseRow,
    SurprisesView,
)
from portopt_db.models.market_data.yfinance_data import EarningsDate, EarningsHistory
from portopt_db.repositories.instrument_views._values import to_decimal


def _history(session: Session, instrument_id: uuid.UUID) -> list[EarningsHistory]:
    return list(
        session.execute(
            sa.select(EarningsHistory)
            .where(EarningsHistory.instrument_id == instrument_id)
            .order_by(EarningsHistory.period_date.desc())
            .limit(EARNINGS_HISTORY_QUARTERS)
        ).scalars()
    )


def _nearest_dates(
    session: Session,
    instrument_id: uuid.UUID,
    side: sa.ColumnElement[bool],
    order: sa.UnaryExpression[dt.date],
) -> list[EarningsDate]:
    return list(
        session.execute(
            sa.select(EarningsDate)
            .where(EarningsDate.instrument_id == instrument_id, side)
            .order_by(order)
            .limit(EARNINGS_DATES_PER_SIDE)
        ).scalars()
    )


def _dates_around(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> list[EarningsDate]:
    # An event dated today is upcoming: a company reporting today has usually no actual
    # yet, and the screen tells the two apart by ``eps_actual`` anyway.
    upcoming = _nearest_dates(
        session,
        instrument_id,
        EarningsDate.earnings_date >= today,
        EarningsDate.earnings_date.asc(),
    )
    past = _nearest_dates(
        session,
        instrument_id,
        EarningsDate.earnings_date < today,
        EarningsDate.earnings_date.desc(),
    )
    return sorted([*upcoming, *past], key=lambda row: row.earnings_date, reverse=True)


def _surprise_row(row: EarningsHistory) -> SurpriseRow:
    return SurpriseRow(
        period_date=row.period_date,
        eps_estimate=to_decimal(row.eps_estimate),
        eps_actual=to_decimal(row.eps_actual),
        eps_difference=to_decimal(row.eps_difference),
        surprise_percent=to_decimal(row.surprise_percent),
    )


def _date_row(row: EarningsDate) -> EarningsDateRow:
    return EarningsDateRow(
        earnings_date=row.earnings_date,
        eps_estimate=to_decimal(row.eps_estimate),
        eps_actual=to_decimal(row.eps_actual),
        surprise_percent=to_decimal(row.surprise_percent),
    )


def read_surprises(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> SurprisesView:
    """Read the surprise history and the earnings calendar of one instrument.

    Args:
        session: A session whose transaction the caller has already made read-only.
        instrument_id: The instrument's primary key.
        today: The date that splits past events from upcoming ones.

    Returns:
        The newest ``EARNINGS_HISTORY_QUARTERS`` quarters, newest first; the nearest
        ``EARNINGS_DATES_PER_SIDE`` events before ``today`` and the nearest on or after
        it, together newest first; a stored NULL as ``None``; and the newest
        ``updated_at`` of the rows returned. Empty tuples and ``None`` for an
        instrument with no row in either table.
    """
    history = _history(session, instrument_id)
    dates = _dates_around(session, instrument_id, today)
    stamps: list[dt.datetime] = [row.updated_at for row in (*history, *dates)]
    return SurprisesView(
        history=tuple(_surprise_row(row) for row in history),
        dates=tuple(_date_row(row) for row in dates),
        updated_at=max(stamps, default=None),
    )
