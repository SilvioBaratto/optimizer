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
from collections.abc import Callable

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    CURRENT_RATINGS_PERIOD,
    READ_TIMEOUT_MS,
    SecuritySummary,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystPriceTarget,
    AnalystRecommendation,
    EarningsEstimate,
    EpsRevisions,
    EpsTrend,
    GrowthEstimate,
    RevenueEstimate,
    TickerProfile,
)
from portopt_db.repositories.instrument_views._analyst_actions import action_totals
from portopt_db.repositories.instrument_views._statement_groups import (
    statement_groups,
)
from portopt_db.repositories.instrument_views._stored_domains import (
    events_fields,
    filings_fields,
    fund_fields,
    holders_fields,
    insiders_fields,
    news_fields,
    options_fields,
)
from portopt_db.repositories.read_only import reading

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
            AnalystRecommendation.period == CURRENT_RATINGS_PERIOD,
        )
    ).first()
    # A snapshot whose five counts are all empty says nothing about coverage, so it is
    # reported as unknown instead of as zero analysts.
    if counts is None or all(count is None for count in counts):
        return None
    return sum(count or 0 for count in counts)


class SecuritySummaryReadRepository:
    """Summarises what is stored for one instrument without ever writing.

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
            today: Returns the date after which an earnings date counts as upcoming.
                A callable rather than a date, so an instance kept across midnight
                does not go stale; tests pass a fixed date through it.
        """
        self._session = session
        self._today = today

    def summary(self, instrument_id: uuid.UUID) -> SecuritySummary:
        """Summarise the data stored for an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The fetch stamps of each domain, the stored statement groups, the analyst
            counts and, for the holders, insiders, options, filings, news and events
            screens, the counts, newest dates and stamps of what each stores (no row
            list and no article body is read), then the listing's type and, for a
            fund, the count and stamps behind the HOLD and MIX screens; an instrument
            with nothing stored gets zero counts and ``None`` stamps and dates, never
            an exception. ``analyst_count`` is ``None`` when there is no ``0m`` rating
            snapshot or all five of its counts are empty. ``next_earnings`` is the
            first earnings date after today.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            actions_total, last_action = action_totals(session, instrument_id)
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
                **holders_fields(session, instrument_id),
                **insiders_fields(session, instrument_id),
                **options_fields(session, instrument_id),
                **filings_fields(session, instrument_id),
                **news_fields(session, instrument_id),
                **events_fields(session, instrument_id, self._today()),
                **fund_fields(session, instrument_id),
            )
