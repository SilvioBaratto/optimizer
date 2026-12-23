"""The reader behind the FX screen: the stored currency rates.

:class:`FxBoardReadRepository` implements :class:`~portopt_db.ports.FxBoardReader` on
one SQLAlchemy session. The pairs are whatever ``fx_rates`` holds, so a pair appears
once its first rate is stored, and each further statement names one pair and rides the
unique index on ``(base_currency, quote_currency, date)``. It writes nothing: every
public method opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    MONTH_BACK_DAYS,
    PAIR_LIMIT,
    SERIES_LIMIT,
    YEAR_BACK_DAYS,
    PairLevel,
    SeriesPoint,
)
from portopt_db.models.market_data.fx_rates import FxRate
from portopt_db.repositories.macro_views._series import (
    is_finite,
    points_of,
    standing_of,
    value_back,
)
from portopt_db.repositories.read_only import reading

if TYPE_CHECKING:
    from portopt_db.repositories.macro_views._series import DatedSelect


def _newest_first(base: str, quote: str) -> DatedSelect:
    return (
        sa.select(FxRate.date, FxRate.rate.label("value"), FxRate.updated_at)
        .where(
            FxRate.base_currency == base,
            FxRate.quote_currency == quote,
            is_finite(FxRate.rate),
        )
        .order_by(FxRate.date.desc())
    )


def _stored_pairs(session: Session) -> list[tuple[str, str]]:
    query = (
        sa.select(FxRate.base_currency, FxRate.quote_currency)
        .where(is_finite(FxRate.rate))
        .distinct()
        .order_by(FxRate.base_currency, FxRate.quote_currency)
        .limit(PAIR_LIMIT)
    )
    return [(base, quote) for base, quote in session.execute(query)]


def _pair(session: Session, base: str, quote: str) -> PairLevel | None:
    newest_first = _newest_first(base, quote)
    standing = standing_of(session, newest_first)
    if standing is None:
        return None
    month_ago, year_ago = (
        value_back(session, newest_first, FxRate.date, standing.date, days)
        for days in (MONTH_BACK_DAYS, YEAR_BACK_DAYS)
    )
    return PairLevel(
        base=base,
        quote=quote,
        rate=standing.latest,
        date=standing.date,
        day_ago=standing.previous,
        month_ago=month_ago,
        year_ago=year_ago,
        updated_at=standing.updated_at,
    )


class FxBoardReadRepository:
    """Reads the stored currency rates for the cockpit without ever writing.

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

    def pairs(self) -> tuple[PairLevel, ...]:
        """Read where each stored pair stands.

        A rate that is not finite is skipped, so a pair with no other rate is not
        listed.

        Returns:
            At most ``PAIR_LIMIT`` pairs, ordered by base then quote code.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            levels = (
                _pair(self._session, base, quote)
                for base, quote in _stored_pairs(self._session)
            )
            return tuple(level for level in levels if level is not None)

    def history(self, base: str, quote: str) -> tuple[SeriesPoint, ...]:
        """Read one pair's newest rates.

        Args:
            base: ISO-4217 code the rate is expressed in.
            quote: ISO-4217 code of the unit being priced.

        Returns:
            At most ``SERIES_LIMIT`` finite rates, oldest first; empty for a pair that
            has none.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`pairs`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            newest = _newest_first(base, quote).limit(SERIES_LIMIT)
            return points_of(self._session.execute(newest).all())[::-1]
