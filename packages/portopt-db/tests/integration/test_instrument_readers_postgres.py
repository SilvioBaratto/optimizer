"""The instrument-screen readers against a real PostgreSQL server.

What matters here cannot be faked: the read-only transaction and the statement limit are
server settings, and whether a read walks an index or scans a table is the planner's
answer on the real schema. One stock is seeded in the test's rolled-back transaction
before any reader runs, because the first reader call makes that transaction read-only.
The statement limit the readers use is fixed at ``READ_TIMEOUT_MS`` (five seconds), so
the cancel path is proved on the shared ``reading`` helper with a limit of one
millisecond rather than by waiting five seconds on a reader.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from psycopg2 import errors as pg_errors
from sqlalchemy import event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    ANALYST_ACTION_LIMIT,
    READ_TIMEOUT_MS,
    PeriodKind,
    StatementKind,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction,
    AnalystPriceTarget,
    AnalystRecommendation,
    EarningsDate,
    EarningsEstimate,
    EarningsHistory,
    EpsRevisions,
    EpsTrend,
    FinancialStatement,
    GrowthEstimate,
    RevenueEstimate,
    SharesOutstanding,
    TickerProfile,
    TickerProfileExtra,
)
from portopt_db.models.universe.universe import Exchange, Instrument
from portopt_db.repositories.instrument_views.analyst_reader import (
    AnalystReadRepository,
)
from portopt_db.repositories.instrument_views.fundamentals_reader import (
    FundamentalsReadRepository,
)
from portopt_db.repositories.instrument_views.profile_reader import (
    ProfileReadRepository,
)
from portopt_db.repositories.instrument_views.summary_reader import (
    SecuritySummaryReadRepository,
)
from portopt_db.repositories.market_data.yfinance_repository import YFinanceRepository
from portopt_db.repositories.read_only import reading

pytestmark = pytest.mark.integration

_SYMBOL = "ZZIV.TEST"
_TODAY = dt.date(2026, 12, 14)
# The stamps are timestamptz columns, which PostgreSQL returns with a UTC offset.
_STAMP = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)
_ACTIONS_STORED = 250
_FIRST_ACTION_DAY = dt.date(2026, 1, 1)
_READ_ONLY_SQLSTATE = "25006"
# The tables that grow with every fetch; a scan of one of them is what the limits and
# the indexes exist to prevent.
_GROWING_TABLES = ("financial_statements", "shares_outstanding", "analyst_actions")
_SEEDED_GROUPS = {
    (StatementKind.INCOME, PeriodKind.ANNUAL): 2,
    (StatementKind.INCOME, PeriodKind.QUARTERLY): 2,
    (StatementKind.BALANCE, PeriodKind.ANNUAL): 1,
    (StatementKind.CASH_FLOW, PeriodKind.ANNUAL): 1,
    (StatementKind.VALUATION, PeriodKind.POINT_IN_TIME): 2,
}
_WEEKLY_PANEL = dt.date(2026, 12, 12)
_QUARTER_END = dt.date(2026, 9, 30)


def _statement(
    instrument: Instrument,
    group: tuple[StatementKind, PeriodKind],
    period_date: dt.date,
    line_item: str,
) -> FinancialStatement:
    kind, period_kind = group
    return FinancialStatement(
        instrument_id=instrument.id,
        statement_type=kind.value,
        period_type=period_kind.value,
        period_date=period_date,
        line_item=line_item,
        value=1000.0,
        currency_code="USD",
        updated_at=_STAMP,
    )


def _statements(instrument: Instrument) -> list[FinancialStatement]:
    dates = {
        (StatementKind.INCOME, PeriodKind.ANNUAL): [
            dt.date(2025, 12, 31),
            dt.date(2024, 12, 31),
        ],
        (StatementKind.INCOME, PeriodKind.QUARTERLY): [
            _QUARTER_END,
            dt.date(2026, 6, 30),
        ],
        (StatementKind.BALANCE, PeriodKind.ANNUAL): [dt.date(2025, 12, 31)],
        (StatementKind.CASH_FLOW, PeriodKind.ANNUAL): [dt.date(2025, 12, 31)],
        (StatementKind.VALUATION, PeriodKind.POINT_IN_TIME): [
            _WEEKLY_PANEL,
            _QUARTER_END,
        ],
    }
    return [
        _statement(instrument, group, period_date, line_item)
        for group, group_dates in dates.items()
        for period_date in group_dates
        for line_item in ("Total Revenue", "Net Income")
    ]


def _profile_rows(instrument: Instrument) -> list[object]:
    return [
        TickerProfile(
            instrument_id=instrument.id,
            symbol=_SYMBOL,
            long_name="Zeta Instruments Inc.",
            currency="USD",
            sector="Technology",
            current_price=198.5,
            market_cap=3_000_000_000,
            updated_at=_STAMP,
        ),
        TickerProfileExtra(
            instrument_id=instrument.id, shares_short=1_000, overall_risk=5
        ),
        SharesOutstanding(
            instrument_id=instrument.id, date=dt.date(2026, 12, 1), shares=1_000_000
        ),
        SharesOutstanding(
            instrument_id=instrument.id, date=dt.date(2025, 12, 1), shares=900_000
        ),
    ]


def _estimate_rows(instrument: Instrument) -> list[object]:
    return [
        EarningsEstimate(
            instrument_id=instrument.id,
            period="0q",
            num_analysts=20,
            avg=2.5,
            currency="USD",
            updated_at=_STAMP,
        ),
        RevenueEstimate(
            instrument_id=instrument.id,
            period="0q",
            num_analysts=18,
            avg=1_500_000_000.0,
            currency="USD",
            updated_at=_STAMP,
        ),
        GrowthEstimate(
            instrument_id=instrument.id,
            period="0q",
            stock_trend=0.12,
            index_trend=0.08,
            updated_at=_STAMP,
        ),
        EpsTrend(
            instrument_id=instrument.id,
            period="0q",
            current_estimate=2.5,
            days_ago_7=2.4,
            currency="USD",
            updated_at=_STAMP,
        ),
        EpsRevisions(
            instrument_id=instrument.id,
            period="0q",
            up_last_7days=3,
            down_last_7days=1,
            currency="USD",
            updated_at=_STAMP,
        ),
    ]


def _earnings_rows(instrument: Instrument) -> list[object]:
    return [
        *(
            EarningsHistory(
                instrument_id=instrument.id,
                period_date=period_date,
                eps_estimate=1.5,
                eps_actual=1.6,
                updated_at=_STAMP,
            )
            for period_date in (dt.date(2026, 9, 30), dt.date(2026, 6, 30))
        ),
        EarningsDate(
            instrument_id=instrument.id,
            earnings_date=dt.date(2026, 10, 30),
            eps_estimate=1.5,
            eps_actual=1.6,
            updated_at=_STAMP,
        ),
        EarningsDate(
            instrument_id=instrument.id,
            earnings_date=dt.date(2027, 2, 1),
            eps_estimate=1.7,
            updated_at=_STAMP,
        ),
    ]


def _analyst_rows(instrument: Instrument) -> list[object]:
    return [
        AnalystRecommendation(
            instrument_id=instrument.id,
            period="0m",
            strong_buy=10,
            buy=15,
            hold=5,
            sell=0,
            strong_sell=0,
            updated_at=_STAMP,
        ),
        AnalystRecommendation(
            instrument_id=instrument.id,
            period="-1m",
            strong_buy=9,
            buy=14,
            hold=6,
            sell=1,
            strong_sell=0,
            updated_at=_STAMP,
        ),
        AnalystPriceTarget(
            instrument_id=instrument.id,
            current=198.5,
            low=150.0,
            high=250.0,
            mean=210.0,
            median=205.0,
            updated_at=_STAMP,
        ),
        *(
            AnalystAction(
                instrument_id=instrument.id,
                action_date=_FIRST_ACTION_DAY + dt.timedelta(days=day),
                firm=f"Firm {day}",
                to_grade="Buy",
            )
            for day in range(_ACTIONS_STORED)
        ),
    ]


def _seed_stock(session: Session) -> Instrument:
    exchange = get_or_create_exchange(session, "ZZ instrument views")
    instrument = add_and_flush(
        session,
        Instrument(
            ticker="ZZIV",
            short_name="ZZIV",
            name="Zeta Instruments",
            exchange=exchange,
            yfinance_ticker=_SYMBOL,
            instrument_type="STOCK",
            currency_code="USD",
        ),
    )
    session.add_all(
        [
            *_profile_rows(instrument),
            *_statements(instrument),
            *_estimate_rows(instrument),
            *_earnings_rows(instrument),
            *_analyst_rows(instrument),
        ]
    )
    session.flush()
    return instrument


@pytest.fixture
def stock(pg_session: Session) -> Instrument:
    """The seeded stock; the transaction is still writable until a reader runs."""
    return _seed_stock(pg_session)


def _fundamentals(session: Session) -> FundamentalsReadRepository:
    return FundamentalsReadRepository(session, today=lambda: _TODAY)


def _read_everything(session: Session, instrument: Instrument) -> None:
    ProfileReadRepository(session).profile(instrument.id)
    ProfileReadRepository(session).quote_currency(instrument.id)
    fundamentals = _fundamentals(session)
    fundamentals.statement_summaries(instrument.id)
    for kind, period_kind in _SEEDED_GROUPS:
        fundamentals.statement_table(instrument.id, kind, period_kind)
    fundamentals.estimates(instrument.id)
    fundamentals.surprises(instrument.id)
    AnalystReadRepository(session).analysts(instrument.id)
    SecuritySummaryReadRepository(session).summary(instrument.id)


def test_the_profile_reader_returns_the_seeded_profile(
    pg_session: Session, stock: Instrument
) -> None:
    reader = ProfileReadRepository(pg_session)

    profile = reader.profile(stock.id)

    assert profile is not None
    assert profile.name == "Zeta Instruments Inc."
    assert profile.symbol == _SYMBOL
    assert profile.currency == "USD"
    assert profile.price == Decimal("198.5")
    assert profile.short_shares == 1_000
    assert profile.overall_risk == 5
    assert profile.shares == 1_000_000
    assert profile.shares_year_ago == 900_000
    assert profile.last_fiscal_year_end == dt.date(2025, 12, 31)
    assert reader.quote_currency(stock.id) == "USD"


def test_the_fundamentals_reader_returns_every_statement_group(
    pg_session: Session, stock: Instrument
) -> None:
    reader = _fundamentals(pg_session)

    summaries = reader.statement_summaries(stock.id)

    assert {(row.kind, row.period_kind): row.periods for row in summaries} == (
        _SEEDED_GROUPS
    )
    for (kind, period_kind), periods in _SEEDED_GROUPS.items():
        table = reader.statement_table(stock.id, kind, period_kind)
        assert table is not None
        assert len(table.periods) == periods
        assert table.currency == "USD"
        assert [row.line_item for row in table.rows] == ["Net Income", "Total Revenue"]
    valuation = reader.statement_table(
        stock.id, StatementKind.VALUATION, PeriodKind.POINT_IN_TIME
    )
    assert valuation is not None
    assert valuation.current_date == _WEEKLY_PANEL
    assert valuation.periods == (_WEEKLY_PANEL, _QUARTER_END)


def test_the_fundamentals_reader_returns_the_five_estimate_tables_and_earnings(
    pg_session: Session, stock: Instrument
) -> None:
    reader = _fundamentals(pg_session)

    estimates = reader.estimates(stock.id)
    surprises = reader.surprises(stock.id)

    for table in (
        estimates.earnings,
        estimates.revenue,
        estimates.growth,
        estimates.eps_trend,
        estimates.revisions,
    ):
        assert [row.period for row in table] == ["0q"]
    assert estimates.updated_at == _STAMP
    assert [row.period_date for row in surprises.history] == [
        dt.date(2026, 9, 30),
        dt.date(2026, 6, 30),
    ]
    assert [row.earnings_date for row in surprises.dates] == [
        dt.date(2027, 2, 1),
        dt.date(2026, 10, 30),
    ]
    assert [row.eps_actual is None for row in surprises.dates] == [True, False]


def test_the_analyst_reader_caps_the_actions_and_counts_all_of_them(
    pg_session: Session, stock: Instrument
) -> None:
    view = AnalystReadRepository(pg_session).analysts(stock.id)

    assert [row.period for row in view.recommendations] == ["0m", "-1m"]
    assert view.target is not None
    assert view.target.mean == Decimal("210")
    assert len(view.actions) == ANALYST_ACTION_LIMIT
    assert view.actions_total == _ACTIONS_STORED
    newest = _FIRST_ACTION_DAY + dt.timedelta(days=_ACTIONS_STORED - 1)
    assert view.actions[0].action_date == newest
    assert view.recommendations_updated_at == _STAMP


def test_the_summary_reader_counts_every_domain(
    pg_session: Session, stock: Instrument
) -> None:
    summary = SecuritySummaryReadRepository(pg_session).summary(stock.id)

    assert summary.profile_updated_at == _STAMP
    assert {(row.kind, row.period_kind) for row in summary.statements} == set(
        _SEEDED_GROUPS
    )
    assert summary.estimates_updated_at == _STAMP
    assert summary.analyst_count == 30
    assert summary.recommendations_updated_at == _STAMP
    assert summary.actions_total == _ACTIONS_STORED
    assert summary.last_action == _FIRST_ACTION_DAY + dt.timedelta(
        days=_ACTIONS_STORED - 1
    )
    assert summary.target_updated_at == _STAMP


_READS: dict[str, Callable[[Session, uuid.UUID], object]] = {
    "profile": lambda session, id_: ProfileReadRepository(session).profile(id_),
    "quote_currency": lambda session, id_: ProfileReadRepository(
        session
    ).quote_currency(id_),
    "statement_summaries": lambda session, id_: _fundamentals(
        session
    ).statement_summaries(id_),
    "statement_table": lambda session, id_: _fundamentals(session).statement_table(
        id_, StatementKind.INCOME, PeriodKind.ANNUAL
    ),
    "estimates": lambda session, id_: _fundamentals(session).estimates(id_),
    "surprises": lambda session, id_: _fundamentals(session).surprises(id_),
    "analysts": lambda session, id_: AnalystReadRepository(session).analysts(id_),
    "summary": lambda session, id_: SecuritySummaryReadRepository(session).summary(id_),
}


@pytest.mark.parametrize("read", _READS.values(), ids=list(_READS))
def test_after_any_read_the_server_refuses_a_write_in_the_same_session(
    pg_session: Session, stock: Instrument, read: Callable[..., object]
) -> None:
    """The server answers a write with SQLSTATE 25006 whatever the role may do."""
    read(pg_session, stock.id)

    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)
    assert getattr(refused.value.orig, "pgcode", None) == _READ_ONLY_SQLSTATE


def test_a_write_is_refused_when_the_symbol_lookup_selected_first(
    pg_engine: Engine,
) -> None:
    """The cockpit looks the symbol up, then reads: the read-only mark must still take
    on a top-level transaction that has already run a SELECT, and its statement limit
    must end with that transaction."""
    with Session(pg_engine) as session:
        assert YFinanceRepository(session).instrument_for("ZZNONE.TEST") is None

        ProfileReadRepository(session).quote_currency(uuid.uuid4())

        limit = session.execute(text("SHOW statement_timeout")).scalar_one()
        session.add(Exchange(name="zz written after the lookup"))
        with pytest.raises(DBAPIError) as refused:
            session.flush()
        session.rollback()
        limit_after = session.execute(text("SHOW statement_timeout")).scalar_one()

    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)
    assert limit == f"{READ_TIMEOUT_MS // 1000}s"
    assert limit_after == "0"


def test_the_statement_limit_cancels_a_slow_statement(pg_session: Session) -> None:
    """The readers fix their limit at ``READ_TIMEOUT_MS``, so the cancel path is proved
    on the shared ``reading`` helper with a one-millisecond limit: the server cancels
    the sleep (SQLSTATE 57014), the helper rolls the session back and re-raises, and
    the session can be used for the next read."""
    with pytest.raises(OperationalError) as cancelled:
        with reading(pg_session, 1):
            pg_session.execute(text("SELECT pg_sleep(1)"))

    assert isinstance(cancelled.value.orig, pg_errors.QueryCanceled)
    assert pg_session.execute(text("SELECT 1")).scalar_one() == 1


@contextmanager
def _captured_statements(connection: Connection) -> Iterator[list[tuple[str, Any]]]:
    """Collect every statement sent over ``connection`` with its parameters."""
    seen: list[tuple[str, Any]] = []

    def record(
        _connection: Connection,
        _cursor: object,
        statement: str,
        parameters: Any,
        _context: object,
        _executemany: bool,
    ) -> None:
        seen.append((statement, parameters))

    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


def test_no_read_scans_a_growing_table(
    pg_session: Session, pg_connection: Connection, stock: Instrument
) -> None:
    """With sequential scans switched off a plan only shows ``Seq Scan`` for a table no
    index can serve, which a 250-row table would otherwise hide from the planner."""
    with _captured_statements(pg_connection) as statements:
        _read_everything(pg_session, stock)
    touching = [
        (statement, parameters)
        for statement, parameters in statements
        if any(table in statement for table in _GROWING_TABLES)
    ]
    pg_connection.exec_driver_sql("SET LOCAL enable_seqscan = off")

    plans = {
        statement: "\n".join(
            row[0]
            for row in pg_connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
        )
        for statement, parameters in touching
    }

    assert {
        table
        for table in _GROWING_TABLES
        if any(table in statement for statement in plans)
    } == set(_GROWING_TABLES)
    scans = {statement: plan for statement, plan in plans.items() if "Seq Scan" in plan}
    assert not scans, scans
