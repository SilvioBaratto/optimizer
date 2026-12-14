"""The reader behind the ANR screen's analyst panels: ratings, targets and actions.

:class:`AnalystRepository` implements :class:`~portopt_db.ports.AnalystReader` on one
SQLAlchemy session. ``analyst_recommendations`` and ``analyst_price_targets`` hold a
handful of rows per instrument, so they are read whole; ``analyst_actions`` grows with
every rating change and is cut to its newest rows, with a separate uncapped count so a
screen can say it shows the newest of many. It writes nothing: every public method
opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.

This is the read side for the cockpit; the ingestion-side repository of the same name
in ``repositories/market_data/analyst_repository.py`` writes these tables.
"""

from __future__ import annotations

import re
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    ANALYST_ACTION_LIMIT,
    READ_TIMEOUT_MS,
    AnalystAction,
    AnalystView,
    PriceTarget,
    RecommendationRow,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction as StoredAction,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystPriceTarget,
    AnalystRecommendation,
)
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading

_MONTH_OFFSET = re.compile(r"[+-]?[0-9]+m")
_KNOWN_LABEL, _UNKNOWN_LABEL = 0, 1


def _snapshot_key(row: AnalystRecommendation) -> tuple[int, int, str]:
    # Sorting the label as text would put ``-10m`` before ``-2m``. Yahoo's labels are
    # free text, so one that is not a month offset follows the known ones, by label,
    # instead of being dropped or ordered by the database.
    if _MONTH_OFFSET.fullmatch(row.period) is None:
        return (_UNKNOWN_LABEL, 0, row.period)
    return (_KNOWN_LABEL, -int(row.period.removesuffix("m")), row.period)


def _snapshots(
    session: Session, instrument_id: uuid.UUID
) -> list[AnalystRecommendation]:
    rows = (
        session.execute(
            sa.select(AnalystRecommendation).where(
                AnalystRecommendation.instrument_id == instrument_id
            )
        )
        .scalars()
        .all()
    )
    return sorted(rows, key=_snapshot_key)


def _recommendation_row(row: AnalystRecommendation) -> RecommendationRow:
    return RecommendationRow(
        period=row.period,
        strong_buy=row.strong_buy,
        buy=row.buy,
        hold=row.hold,
        sell=row.sell,
        strong_sell=row.strong_sell,
    )


def _price_target(session: Session, instrument_id: uuid.UUID) -> PriceTarget | None:
    row = session.execute(
        sa.select(AnalystPriceTarget).where(
            AnalystPriceTarget.instrument_id == instrument_id
        )
    ).scalar_one_or_none()
    if row is None:
        return None
    return PriceTarget(
        current=to_decimal(row.current),
        low=to_decimal(row.low),
        high=to_decimal(row.high),
        mean=to_decimal(row.mean),
        median=to_decimal(row.median),
        updated_at=row.updated_at,
    )


def _newest_actions(session: Session, instrument_id: uuid.UUID) -> list[StoredAction]:
    # ``to_grade`` completes the table's unique key, so the order, and with it which
    # rows survive the limit, is the same on every read.
    return list(
        session.execute(
            sa.select(StoredAction)
            .where(StoredAction.instrument_id == instrument_id)
            .order_by(
                StoredAction.action_date.desc(),
                StoredAction.firm,
                StoredAction.to_grade,
            )
            .limit(ANALYST_ACTION_LIMIT)
        ).scalars()
    )


def _action(row: StoredAction) -> AnalystAction:
    return AnalystAction(
        action_date=row.action_date,
        firm=row.firm,
        from_grade=row.from_grade,
        to_grade=row.to_grade,
        action=row.action,
    )


def _actions_total(session: Session, instrument_id: uuid.UUID) -> int:
    return int(
        session.execute(
            sa.select(sa.func.count()).where(
                StoredAction.instrument_id == instrument_id
            )
        ).scalar_one()
    )


class AnalystRepository:
    """Reads one instrument's analyst data for the cockpit without ever writing.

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

    def analysts(self, instrument_id: uuid.UUID) -> AnalystView:
        """Read the analyst data of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            Every stored rating snapshot ordered ``0m``, ``-1m``, ``-2m``, ``-3m`` and
            on by the signed month offset (a label that is not an offset follows, by
            label), the price targets or ``None``, the newest ``ANALYST_ACTION_LIMIT``
            rating changes by date, firm and grade, and the uncapped count of stored
            changes. A stored NULL is ``None``, and text is returned as stored, an
            empty string included. ``recommendations_updated_at`` is the newest
            ``updated_at`` among the snapshots. An instrument with no row has empty
            tuples, no target, a zero count and no stamp.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            session = self._session
            snapshots = _snapshots(session, instrument_id)
            return AnalystView(
                recommendations=tuple(_recommendation_row(row) for row in snapshots),
                target=_price_target(session, instrument_id),
                actions=tuple(
                    _action(row) for row in _newest_actions(session, instrument_id)
                ),
                actions_total=_actions_total(session, instrument_id),
                recommendations_updated_at=max(
                    (row.updated_at for row in snapshots), default=None
                ),
            )
