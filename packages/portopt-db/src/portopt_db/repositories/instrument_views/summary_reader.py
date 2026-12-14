"""The reader behind the SEC hub screen: what is stored for one instrument.

:class:`SecuritySummaryReadRepository` implements
:class:`~portopt_db.ports.SecuritySummaryReader` on one SQLAlchemy session. It touches
fetch stamps, counts and the statement groups only, never a figure, and writes nothing:
every public method opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS, SecuritySummary
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction,
    AnalystPriceTarget,
    AnalystRecommendation,
    EarningsEstimate,
    EpsRevisions,
    EpsTrend,
    GrowthEstimate,
    RevenueEstimate,
    TickerProfile,
)
from portopt_db.repositories.instrument_views._statement_groups import (
    statement_groups,
)
from portopt_db.repositories.read_only import reading

_CURRENT_RATINGS_PERIOD = "0m"
_ESTIMATE_TABLES = (
    EarningsEstimate,
    RevenueEstimate,
    GrowthEstimate,
    EpsTrend,
    EpsRevisions,
)
_StampedTable = (
    type[TickerProfile]
    | type[AnalystPriceTarget]
    | type[AnalystRecommendation]
    | type[EarningsEstimate]
    | type[RevenueEstimate]
    | type[GrowthEstimate]
    | type[EpsTrend]
    | type[EpsRevisions]
)


def _newest_stamp(
    session: Session, table: _StampedTable, instrument_id: uuid.UUID
) -> dt.datetime | None:
    stamp: dt.datetime | None = session.execute(
        sa.select(sa.func.max(table.updated_at)).where(
            table.instrument_id == instrument_id
        )
    ).scalar_one()
    return stamp


def _newest_estimates_stamp(
    session: Session, instrument_id: uuid.UUID
) -> dt.datetime | None:
    stamps = (
        _newest_stamp(session, table, instrument_id) for table in _ESTIMATE_TABLES
    )
    return max((stamp for stamp in stamps if stamp is not None), default=None)


def _action_totals(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.date | None]:
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(AnalystAction.action_date)).where(
            AnalystAction.instrument_id == instrument_id
        )
    ).one()
    return int(total), newest


def _analyst_count(session: Session, instrument_id: uuid.UUID) -> int | None:
    counts = session.execute(
        sa.select(
            AnalystRecommendation.strong_buy,
            AnalystRecommendation.buy,
            AnalystRecommendation.hold,
            AnalystRecommendation.sell,
            AnalystRecommendation.strong_sell,
        ).where(
            AnalystRecommendation.instrument_id == instrument_id,
            AnalystRecommendation.period == _CURRENT_RATINGS_PERIOD,
        )
    ).first()
    # A snapshot whose five counts are all empty says nothing about coverage, so it is
    # reported as unknown instead of as zero analysts.
    if counts is None or all(count is None for count in counts):
        return None
    return sum(count or 0 for count in counts)


class SecuritySummaryReadRepository:
    """Summarises what is stored for one instrument without ever writing.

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

    def summary(self, instrument_id: uuid.UUID) -> SecuritySummary:
        """Summarise the data stored for an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The fetch stamps of each domain, the stored statement groups and the
            analyst counts; an instrument with nothing stored gets zero counts and
            ``None`` stamps and dates, never an exception. ``analyst_count`` is ``None``
            when there is no ``0m`` rating snapshot or all five of its counts are empty.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            actions_total, last_action = _action_totals(session, instrument_id)
            return SecuritySummary(
                profile_updated_at=_newest_stamp(session, TickerProfile, instrument_id),
                statements=tuple(statement_groups(session, instrument_id)),
                estimates_updated_at=_newest_estimates_stamp(session, instrument_id),
                analyst_count=_analyst_count(session, instrument_id),
                recommendations_updated_at=_newest_stamp(
                    session, AnalystRecommendation, instrument_id
                ),
                actions_total=actions_total,
                last_action=last_action,
                target_updated_at=_newest_stamp(
                    session, AnalystPriceTarget, instrument_id
                ),
            )
