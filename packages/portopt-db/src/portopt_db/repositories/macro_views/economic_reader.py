"""The reader behind the ECO screen: the stored FRED series.

:class:`EconomicReadRepository` implements :class:`~portopt_db.ports.EconomicReader` on
one SQLAlchemy session. Each statement names one series and rides the unique index on
``(series_id, date)``. It writes nothing: every public method opens a read-only
transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    SERIES_LIMIT,
    YEAR_BACK_DAYS,
    SeriesLevel,
    SeriesPoint,
)
from portopt_db.models.macro.macro_regime import FredObservation
from portopt_db.repositories.macro_views._series import (
    is_finite,
    points_of,
    standing_of,
    value_back,
)
from portopt_db.repositories.read_only import reading

if TYPE_CHECKING:
    from portopt_db.repositories.macro_views._series import DatedSelect


def _newest_first(series_id: str) -> DatedSelect:
    return (
        sa.select(
            FredObservation.date, FredObservation.value, FredObservation.updated_at
        )
        .where(FredObservation.series_id == series_id, is_finite(FredObservation.value))
        .order_by(FredObservation.date.desc())
    )


def _level(session: Session, series_id: str) -> SeriesLevel | None:
    newest_first = _newest_first(series_id)
    standing = standing_of(session, newest_first)
    if standing is None:
        return None
    return SeriesLevel(
        series_id=series_id,
        latest=standing.latest,
        date=standing.date,
        previous=standing.previous,
        year_ago=value_back(
            session, newest_first, FredObservation.date, standing.date, YEAR_BACK_DAYS
        ),
        updated_at=standing.updated_at,
    )


class EconomicReadRepository:
    """Reads the stored economic series for the cockpit without ever writing.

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

    def levels(self, series_ids: Sequence[str]) -> tuple[SeriesLevel, ...]:
        """Read where each of the named series stands.

        A value that is missing or not finite is skipped, so ``latest`` is the newest
        real one and ``previous`` the real one before it.

        Args:
            series_ids: FRED identifiers, matched exactly.

        Returns:
            One level per series that has a value, in the order asked.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            levels = (_level(self._session, series_id) for series_id in series_ids)
            return tuple(level for level in levels if level is not None)

    def history(self, series_id: str) -> tuple[SeriesPoint, ...]:
        """Read one series' newest observations.

        Args:
            series_id: The FRED identifier, matched exactly.

        Returns:
            At most ``SERIES_LIMIT`` observations with a finite value, oldest first;
            empty for a series that has none.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`levels`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            newest = _newest_first(series_id).limit(SERIES_LIMIT)
            return points_of(self._session.execute(newest).all())[::-1]
