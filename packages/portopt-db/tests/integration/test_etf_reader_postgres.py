"""The ETF reader against a real PostgreSQL server.

What matters here cannot be faked: the read-only transaction and the statement limit are
server settings, ``NULL`` sorts first on a descending PostgreSQL sort unless the reader
says otherwise, and whether a read walks an index is the planner's answer on the real
schema. One fund with every part stored is seeded in the test's rolled-back transaction
before the first read, because that read makes the transaction read-only.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from psycopg2 import errors as pg_errors
from sqlalchemy import event, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.etf_metadata import (
    ETFAssetClass,
    ETFBondHoldings,
    ETFBondRating,
    ETFEquityHoldings,
    ETFFundOperations,
    ETFHolding,
    ETFMetadata,
    ETFSectorWeight,
)
from portopt_db.models.universe.universe import Exchange, Instrument
from portopt_db.repositories.instrument_views.etf_reader import EtfReadRepository
from portopt_db.repositories.instrument_views.summary_reader import (
    SecuritySummaryReadRepository,
)

pytestmark = pytest.mark.integration

_AS_OF = dt.date(2026, 12, 12)
_OLDER = dt.date(2026, 12, 5)
_HELD = "ZZHELD.TEST"
_STATEMENT_LIMIT = f"{READ_TIMEOUT_MS // 1000}s"
_READS = ("instrument_type", "holdings", "mix", "facts")


def _instrument(session: Session, symbol: str, instrument_type: str) -> Instrument:
    ticker = symbol.split(".")[0]
    return add_and_flush(
        session,
        Instrument(
            ticker=ticker,
            short_name=ticker,
            exchange=get_or_create_exchange(session, "ZZ ETF data"),
            yfinance_ticker=symbol,
            instrument_type=instrument_type,
            currency_code="USD",
        ),
    )


def _holding_rows(fund: uuid.UUID) -> list[Any]:
    return [
        ETFHolding(
            instrument_id=fund, as_of=as_of, holding_symbol=symbol, weight=weight
        )
        for as_of, symbol, weight in (
            (_OLDER, "ZZGONE.TEST", 0.5),
            (_AS_OF, "ZZNULL.TEST", None),
            (_AS_OF, _HELD, 0.07),
        )
    ]


def _mix_rows(fund: uuid.UUID) -> list[Any]:
    key: dict[str, Any] = {"instrument_id": fund, "as_of": _AS_OF}
    return [
        ETFAssetClass(**key, stock_pct=0.6, bond_pct=0.4),
        ETFSectorWeight(**key, sector="technology", weight=None),
        ETFSectorWeight(**key, sector="energy", weight=0.1),
        ETFEquityHoldings(**key, price_to_earnings=21.5),
        ETFBondHoldings(**key, duration=6.1, maturity=8.4),
        ETFBondRating(**key, rating="aaa", weight=0.7),
    ]


def _fact_rows(fund: uuid.UUID) -> list[Any]:
    return [
        ETFMetadata(instrument_id=fund, aum=1_000_000, base_currency="USD"),
        ETFFundOperations(
            instrument_id=fund, as_of=_AS_OF, annual_holdings_turnover=0.07
        ),
    ]


@pytest.fixture
def fund(pg_session: Session) -> Instrument:
    """A fund with every part stored and one holding that is in the universe."""
    etf = _instrument(pg_session, "ZZETF.TEST", "ETF")
    _instrument(pg_session, _HELD, "STOCK")
    pg_session.add_all(
        [*_holding_rows(etf.id), *_mix_rows(etf.id), *_fact_rows(etf.id)]
    )
    pg_session.flush()
    return etf


def _read_all(session: Session, instrument_id: uuid.UUID) -> dict[str, Any]:
    reader = EtfReadRepository(session)
    return {name: getattr(reader, name)(instrument_id) for name in _READS}


def test_the_four_reads_answer_and_leave_the_transaction_read_only(
    pg_session: Session, fund: Instrument
) -> None:
    """The server answers a write with SQLSTATE 25006 whatever the role may do."""
    answers = _read_all(pg_session, fund.id)

    limit = pg_session.execute(text("SHOW statement_timeout")).scalar_one()
    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    assert answers["instrument_type"] == "ETF"
    assert [(row.symbol, row.known) for row in answers["holdings"].rows] == [
        (_HELD, True),
        ("ZZNULL.TEST", False),
    ]
    assert [row.label for row in answers["mix"].sectors.rows] == [
        "energy",
        "technology",
    ]
    assert answers["mix"].bonds.maturity == 8.4
    assert answers["facts"].turnover == 0.07
    assert limit == _STATEMENT_LIMIT
    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)


@contextmanager
def _captured_statements(connection: Connection) -> Iterator[list[tuple[str, Any]]]:
    """Collect every statement sent over ``connection`` with its parameters."""
    seen: list[tuple[str, Any]] = []

    def record(
        _connection: Any,
        _cursor: Any,
        statement: str,
        parameters: Any,
        *_rest: Any,
    ) -> None:
        seen.append((statement, parameters))

    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


def _plans(connection: Connection, statements: list[tuple[str, Any]]) -> list[str]:
    """Explain each statement that reads a table, with sequential scans switched off."""
    # The other statements are the transaction's own settings, which name no table.
    selects = [
        (statement, parameters)
        for statement, parameters in statements
        if "FROM" in statement.split()
    ]
    connection.exec_driver_sql("SET LOCAL enable_seqscan = off")
    return [
        "\n".join(
            row[0]
            for row in connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
        )
        for statement, parameters in selects
    ]


def test_no_read_scans_a_table(
    pg_session: Session, pg_connection: Connection, fund: Instrument
) -> None:
    """With sequential scans switched off a plan only shows ``Seq Scan`` for a table no
    index can serve, which a few seeded rows would otherwise hide from the planner."""
    with _captured_statements(pg_connection) as statements:
        _read_all(pg_session, fund.id)

    plans = _plans(pg_connection, statements)

    assert plans
    assert [plan for plan in plans if "Seq Scan" in plan] == []


def test_the_hub_summary_dates_a_funds_holdings_and_mix_by_index(
    pg_session: Session, pg_connection: Connection, fund: Instrument
) -> None:
    with _captured_statements(pg_connection) as statements:
        summary = SecuritySummaryReadRepository(pg_session).summary(fund.id)

    plans = _plans(
        pg_connection,
        [(statement, given) for statement, given in statements if "etf_" in statement],
    )

    assert (summary.instrument_type, summary.holdings_count) == ("ETF", 2)
    assert summary.holdings_updated_at is not None
    assert summary.mix_updated_at is not None
    assert plans
    assert [plan for plan in plans if "Seq Scan" in plan] == []
