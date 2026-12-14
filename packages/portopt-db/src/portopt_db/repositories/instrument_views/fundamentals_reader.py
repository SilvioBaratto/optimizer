"""The reader behind the FA and ANR screens: one instrument's stored fundamentals.

:class:`FundamentalsReadRepository` implements
:class:`~portopt_db.ports.FundamentalsReader` on one SQLAlchemy session. A statement
read is two statements keyed by ``instrument_id``, ``statement_type`` and
``period_type`` (the leading columns of the unique index of ``financial_statements``):
the distinct period dates to show, then the rows of those dates. The forward estimates
and the earnings surprises have their own tables, read by the sibling modules
``_estimates`` and ``_surprises``. It writes nothing: every public method opens a
read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable, Sequence
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    ANNUAL_PERIODS,
    QUARTERLY_PERIODS,
    READ_TIMEOUT_MS,
    VALUATION_QUARTER_ENDS,
    EstimatesView,
    PeriodKind,
    StatementKind,
    StatementRow,
    StatementSummary,
    StatementTable,
    SurprisesView,
)
from portopt_db.models.market_data.yfinance_data import FinancialStatement
from portopt_db.repositories.instrument_views._estimates import read_estimates
from portopt_db.repositories.instrument_views._statement_groups import (
    statement_groups,
)
from portopt_db.repositories.instrument_views._surprises import read_surprises
from portopt_db.repositories.instrument_views._values import to_decimal
from portopt_db.repositories.read_only import reading

_QUARTER_END_DAYS = ((3, 31), (6, 30), (9, 30), (12, 31))
_PERIOD_LIMITS = {
    PeriodKind.ANNUAL: ANNUAL_PERIODS,
    PeriodKind.QUARTERLY: QUARTERLY_PERIODS,
}


def _belongs_together(kind: StatementKind, period_kind: PeriodKind) -> bool:
    # Ingestion stores the valuation panel as point in time and nothing else as such.
    is_valuation = kind is StatementKind.VALUATION
    return is_valuation == (period_kind is PeriodKind.POINT_IN_TIME)


def _group_conditions(
    instrument_id: uuid.UUID, kind: StatementKind, period_kind: PeriodKind
) -> list[sa.ColumnElement[bool]]:
    return [
        FinancialStatement.instrument_id == instrument_id,
        FinancialStatement.statement_type == kind.value,
        FinancialStatement.period_type == period_kind.value,
    ]


def _newest_dates(
    session: Session, conditions: list[sa.ColumnElement[bool]], limit: int
) -> list[dt.date]:
    return list(
        session.execute(
            sa.select(FinancialStatement.period_date)
            .where(*conditions)
            .distinct()
            .order_by(FinancialStatement.period_date.desc())
            .limit(limit)
        ).scalars()
    )


def _is_calendar_quarter_end() -> sa.ColumnElement[bool]:
    month = sa.extract("month", FinancialStatement.period_date)
    day = sa.extract("day", FinancialStatement.period_date)
    return sa.or_(*(sa.and_(month == m, day == d) for m, d in _QUARTER_END_DAYS))


def _valuation_dates(
    session: Session, conditions: list[sa.ColumnElement[bool]]
) -> list[dt.date]:
    # ``correlate(None)``: the subquery reads the same table as the outer select, and
    # SQLAlchemy would otherwise correlate it to the outer row and leave it no FROM.
    newest_panel = (
        sa.select(sa.func.max(FinancialStatement.period_date))
        .where(*conditions)
        .correlate(None)
        .scalar_subquery()
    )
    # The newest panel is the first candidate whatever its date, so the limit leaves
    # room for it on top of the quarter-ends; when it is itself a quarter-end the
    # distinct dates list it once and the other eight follow.
    return list(
        session.execute(
            sa.select(FinancialStatement.period_date)
            .where(
                *conditions,
                sa.or_(
                    FinancialStatement.period_date == newest_panel,
                    _is_calendar_quarter_end(),
                ),
            )
            .distinct()
            .order_by(FinancialStatement.period_date.desc())
            .limit(VALUATION_QUARTER_ENDS + 1)
        ).scalars()
    )


def _period_dates(
    session: Session,
    instrument_id: uuid.UUID,
    kind: StatementKind,
    period_kind: PeriodKind,
) -> list[dt.date]:
    conditions = _group_conditions(instrument_id, kind, period_kind)
    if kind is StatementKind.VALUATION:
        return _valuation_dates(session, conditions)
    return _newest_dates(session, conditions, _PERIOD_LIMITS[period_kind])


def _cells(
    session: Session,
    instrument_id: uuid.UUID,
    kind: StatementKind,
    period_kind: PeriodKind,
    period_dates: list[dt.date],
) -> Sequence[Any]:
    return session.execute(
        sa.select(
            FinancialStatement.line_item,
            FinancialStatement.period_date,
            FinancialStatement.value,
            FinancialStatement.currency_code,
            FinancialStatement.updated_at,
        )
        .where(
            *_group_conditions(instrument_id, kind, period_kind),
            FinancialStatement.period_date.in_(period_dates),
        )
        .order_by(FinancialStatement.period_date.desc(), FinancialStatement.line_item)
    ).all()


def _statement_rows(
    cells: Sequence[Any], periods: tuple[dt.date, ...]
) -> tuple[StatementRow, ...]:
    values_by_item: dict[str, dict[dt.date, Any]] = {}
    for cell in cells:
        values_by_item.setdefault(cell.line_item, {})[cell.period_date] = to_decimal(
            cell.value
        )
    # Sorted here rather than in SQL so the order does not depend on the database's
    # collation.
    return tuple(
        StatementRow(
            line_item=item,
            values=tuple(values_by_item[item].get(period) for period in periods),
        )
        for item in sorted(values_by_item)
    )


def _newest_currency(cells: Sequence[Any], newest_period: dt.date) -> str | None:
    # The three statements and the valuation panel stamp one code on every row of a
    # group, so the newest period's first labelled row speaks for the table.
    return next(
        (
            cell.currency_code
            for cell in cells
            if cell.period_date == newest_period and cell.currency_code is not None
        ),
        None,
    )


def _build_table(
    kind: StatementKind,
    period_kind: PeriodKind,
    period_dates: list[dt.date],
    cells: Sequence[Any],
) -> StatementTable:
    periods = tuple(period_dates)
    return StatementTable(
        kind=kind,
        period_kind=period_kind,
        periods=periods,
        currency=_newest_currency(cells, periods[0]),
        fetched_at=max(cell.updated_at for cell in cells),
        rows=_statement_rows(cells, periods),
        current_date=periods[0] if kind is StatementKind.VALUATION else None,
    )


def _read_table(
    session: Session,
    instrument_id: uuid.UUID,
    kind: StatementKind,
    period_kind: PeriodKind,
) -> StatementTable | None:
    period_dates = _period_dates(session, instrument_id, kind, period_kind)
    if not period_dates:
        return None
    cells = _cells(session, instrument_id, kind, period_kind, period_dates)
    # Both statements share one transaction, but a sweep committing between them under
    # READ COMMITTED could still remove the rows; no rows is the same as no table.
    if not cells:
        return None
    return _build_table(kind, period_kind, period_dates, cells)


class FundamentalsReadRepository:
    """Reads one instrument's stored fundamentals for the cockpit without ever writing.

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

    def statement_summaries(self, instrument_id: uuid.UUID) -> list[StatementSummary]:
        """List which statement groups are stored for the instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            One entry per stored ``(kind, period kind)`` group with its period count
            and newest period date, in screen order; empty when nothing is stored, as
            for a fund.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            return statement_groups(self._session, instrument_id)

    def statement_table(
        self,
        instrument_id: uuid.UUID,
        kind: StatementKind,
        period_kind: PeriodKind,
    ) -> StatementTable | None:
        """Read the newest periods of one statement group.

        Args:
            instrument_id: The instrument's primary key.
            kind: The statement or the valuation panel.
            period_kind: ``ANNUAL`` or ``QUARTERLY`` for a statement, ``POINT_IN_TIME``
                for the valuation panel; any other pairing is not a group the
                ingestion writes.

        Returns:
            At most ``ANNUAL_PERIODS`` annual or ``QUARTERLY_PERIODS`` quarterly
            periods, newest first. For the valuation panel the newest weekly panel
            plus up to ``VALUATION_QUARTER_ENDS`` other panels dated at a calendar
            quarter-end, newest first, the older weekly panels left out. A value
            missing for a period is ``None``. ``None`` when no row matches or the pair
            does not belong together.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            if not _belongs_together(kind, period_kind):
                return None
            return _read_table(self._session, instrument_id, kind, period_kind)

    def estimates(self, instrument_id: uuid.UUID) -> EstimatesView:
        """Read the forward estimates of the instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The earnings, revenue, growth, EPS-trend and revision rows of the newest
            fetch, periods in the order ``0q``, ``+1q``, ``0y``, ``+1y`` and then
            ``+5y``, ``-5y``, ``LTG``, with the newest ``updated_at`` among them. A
            table the instrument has no row in is an empty tuple, and an instrument
            with none at all has ``updated_at`` ``None``.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            return read_estimates(self._session, instrument_id)

    def surprises(self, instrument_id: uuid.UUID) -> SurprisesView:
        """Read the earnings-surprise history and the earnings calendar.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``EARNINGS_HISTORY_QUARTERS`` reported quarters, and the
            ``EARNINGS_DATES_PER_SIDE`` nearest earnings dates before today and the
            same number on or after it, each list newest first. An upcoming date has
            no actual. Empty tuples and no ``updated_at`` when the instrument has no
            row.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            return read_surprises(self._session, instrument_id, self._today())
