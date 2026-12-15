"""The five forward-estimate tables of one instrument, read for the ANR screen.

``earnings_estimate``, ``revenue_estimate``, ``growth_estimates``, ``eps_trend`` and
``eps_revisions`` share one grain, ``(instrument_id, period)``, and keep only the
newest fetch, so each read is one indexed select on ``instrument_id`` that returns a
handful of rows (four, or seven for the growth estimates). The tables hold no history
to bound.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    EpsRevisionRow,
    EpsTrendRow,
    EstimatesView,
    ForwardRow,
    GrowthRow,
)
from portopt_db.models.market_data.yfinance_data import (
    EarningsEstimate,
    EpsRevisions,
    EpsTrend,
    GrowthEstimate,
    RevenueEstimate,
)
from portopt_db.repositories.instrument_views._values import to_decimal

_PERIOD_ORDER = {
    label: position
    for position, label in enumerate(("0q", "+1q", "0y", "+1y", "+5y", "-5y", "LTG"))
}

_EstimateRow = TypeVar(
    "_EstimateRow",
    EarningsEstimate,
    RevenueEstimate,
    GrowthEstimate,
    EpsTrend,
    EpsRevisions,
)


def _period_key(row: _EstimateRow) -> tuple[int, str]:
    # Yahoo's labels are free text, so one the screen has no slot for sorts after the
    # known ones, by label, instead of being dropped or ordered by the database.
    return (_PERIOD_ORDER.get(row.period, len(_PERIOD_ORDER)), row.period)


def _rows_of(
    session: Session, model: type[_EstimateRow], instrument_id: uuid.UUID
) -> list[_EstimateRow]:
    rows = (
        session.execute(sa.select(model).where(model.instrument_id == instrument_id))
        .scalars()
        .all()
    )
    return sorted(rows, key=_period_key)


def _forward_row(
    row: EarningsEstimate | RevenueEstimate, year_ago: float | None
) -> ForwardRow:
    return ForwardRow(
        period=row.period,
        num_analysts=row.num_analysts,
        average=to_decimal(row.avg),
        low=to_decimal(row.low),
        high=to_decimal(row.high),
        year_ago=to_decimal(year_ago),
        growth=to_decimal(row.growth),
        currency=row.currency,
    )


def _growth_row(row: GrowthEstimate) -> GrowthRow:
    return GrowthRow(
        period=row.period,
        stock_trend=to_decimal(row.stock_trend),
        index_trend=to_decimal(row.index_trend),
    )


def _trend_row(row: EpsTrend) -> EpsTrendRow:
    return EpsTrendRow(
        period=row.period,
        current=to_decimal(row.current_estimate),
        days_ago_7=to_decimal(row.days_ago_7),
        days_ago_30=to_decimal(row.days_ago_30),
        days_ago_60=to_decimal(row.days_ago_60),
        days_ago_90=to_decimal(row.days_ago_90),
        currency=row.currency,
    )


def _revision_row(row: EpsRevisions) -> EpsRevisionRow:
    return EpsRevisionRow(
        period=row.period,
        up_7=row.up_last_7days,
        up_30=row.up_last_30days,
        down_7=row.down_last_7days,
        down_30=row.down_last_30days,
    )


def read_estimates(session: Session, instrument_id: uuid.UUID) -> EstimatesView:
    """Read the five forward-estimate tables of one instrument.

    Args:
        session: A session whose transaction the caller has already made read-only.
        instrument_id: The instrument's primary key.

    Returns:
        Each table's rows in the order ``0q``, ``+1q``, ``0y``, ``+1y``, ``+5y``,
        ``-5y``, ``LTG`` (a label outside that list follows, sorted by label), a
        stored NULL as ``None``, and the newest ``updated_at`` of all the rows read;
        empty tuples and ``None`` for an instrument with no row in any table.
    """
    earnings = _rows_of(session, EarningsEstimate, instrument_id)
    revenue = _rows_of(session, RevenueEstimate, instrument_id)
    growth = _rows_of(session, GrowthEstimate, instrument_id)
    trend = _rows_of(session, EpsTrend, instrument_id)
    revisions = _rows_of(session, EpsRevisions, instrument_id)
    stamps: list[dt.datetime] = [
        row.updated_at
        for rows in (earnings, revenue, growth, trend, revisions)
        for row in rows
    ]
    return EstimatesView(
        earnings=tuple(_forward_row(row, row.year_ago_eps) for row in earnings),
        revenue=tuple(_forward_row(row, row.year_ago_revenue) for row in revenue),
        growth=tuple(_growth_row(row) for row in growth),
        eps_trend=tuple(_trend_row(row) for row in trend),
        revisions=tuple(_revision_row(row) for row in revisions),
        updated_at=max(stamps, default=None),
    )
