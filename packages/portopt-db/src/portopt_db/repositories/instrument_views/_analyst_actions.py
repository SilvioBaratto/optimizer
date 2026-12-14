"""How many rating changes one instrument has stored, shared by two readers.

The SEC hub (:class:`~portopt_db.repositories.instrument_views.summary_reader.SecuritySummaryReadRepository`)
and the ANR screen (:class:`~portopt_db.repositories.instrument_views.analyst_reader.AnalystReadRepository`)
both state how many rating changes exist. One function answers it so the two screens
cannot disagree about the count.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.models.market_data.yfinance_data import AnalystAction


def action_totals(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.date | None]:
    """Count the stored rating changes of an instrument and date the newest.

    Runs in the caller's transaction and opens none, so the caller makes it read-only
    and bounds it in time.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The uncapped number of ``analyst_actions`` rows and the newest ``action_date``;
        ``(0, None)`` for an instrument with no rating change.
    """
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(AnalystAction.action_date)).where(
            AnalystAction.instrument_id == instrument_id
        )
    ).one()
    return int(total), newest
