"""Which statement groups one instrument has stored, shared by two readers.

The SEC hub (:class:`~portopt_db.repositories.instrument_views.summary_reader.SecuritySummaryReadRepository`)
and the FA screen both need to know which ``(statement, period kind)`` groups exist and
how fresh they are. One function answers it so the two screens cannot disagree about
what is stored.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import PeriodKind, StatementKind, StatementSummary
from portopt_db.models.market_data.yfinance_data import FinancialStatement

_KIND_ORDER = {kind: position for position, kind in enumerate(StatementKind)}
_PERIOD_ORDER = {kind: position for position, kind in enumerate(PeriodKind)}


def _groups_statement(
    instrument_id: uuid.UUID,
) -> sa.Select[str, str, int, dt.date, dt.datetime]:
    # Only types the screens know: the model's comment lists ``earnings`` too, but no code
    # writes it, and an unknown label could not be mapped to an enum member.
    return (
        sa.select(
            FinancialStatement.statement_type,
            FinancialStatement.period_type,
            sa.func.count(sa.distinct(FinancialStatement.period_date)).label("periods"),
            sa.func.max(FinancialStatement.period_date).label("newest"),
            sa.func.max(FinancialStatement.updated_at).label("fetched_at"),
        )
        .where(
            FinancialStatement.instrument_id == instrument_id,
            FinancialStatement.statement_type.in_(
                [kind.value for kind in StatementKind]
            ),
            FinancialStatement.period_type.in_([kind.value for kind in PeriodKind]),
        )
        .group_by(FinancialStatement.statement_type, FinancialStatement.period_type)
    )


def _summary_of(row: Any) -> StatementSummary:
    return StatementSummary(
        kind=StatementKind(row.statement_type),
        period_kind=PeriodKind(row.period_type),
        periods=row.periods,
        newest=row.newest,
        fetched_at=row.fetched_at,
    )


def _screen_order(summary: StatementSummary) -> tuple[int, int]:
    return _KIND_ORDER[summary.kind], _PERIOD_ORDER[summary.period_kind]


def statement_groups(
    session: Session, instrument_id: uuid.UUID
) -> list[StatementSummary]:
    """List the statement groups stored for an instrument, without their figures.

    One grouped query over ``financial_statements``. The caller owns the transaction, so
    it must already be read-only; this function does not begin one.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        One summary per stored ``(statement, period kind)`` pair, ordered income
        statement, balance sheet, cash flow, valuation measures and, within one
        statement, annual before quarterly before point in time. Empty when the
        instrument has no statements.
    """
    rows = session.execute(_groups_statement(instrument_id)).all()
    return sorted((_summary_of(row) for row in rows), key=_screen_order)
