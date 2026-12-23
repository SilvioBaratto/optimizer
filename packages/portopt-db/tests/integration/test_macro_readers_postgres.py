"""The macro readers against a real PostgreSQL server.

What matters here cannot be faked: the read-only transaction and the statement limit are
server settings, and whether a read walks an index is the planner's answer on the real
schema. A series and a currency pair are seeded in the test's rolled-back transaction
before the first read, because that read makes the transaction read-only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import pytest
from psycopg2 import errors as pg_errors
from sqlalchemy import event, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import MONTH_BACK_DAYS, YEAR_BACK_DAYS
from portopt_db.models.macro.macro_regime import (
    FredObservation,
    MacroNews,
    MacroNewsTheme,
)
from portopt_db.models.market_data.fx_rates import FxRate
from portopt_db.models.market_data.market_structure import (
    SectorIndustry,
    SectorSnapshot,
    SectorTopCompany,
)
from portopt_db.models.market_data.market_summary import MarketSummary
from portopt_db.models.universe.universe import Exchange, Instrument
from portopt_db.repositories.macro_views.economic_reader import (
    EconomicReadRepository,
)
from portopt_db.repositories.macro_views.fx_board_reader import FxBoardReadRepository
from portopt_db.repositories.macro_views.macro_news_reader import (
    MacroNewsReadRepository,
)
from portopt_db.repositories.macro_views.market_board_reader import (
    MarketBoardReadRepository,
)

pytestmark = pytest.mark.integration

_LATEST = dt.date(2026, 12, 11)
_YEAR_AGO = dt.date(2025, 12, 1)
_SERIES = "ZZSERIES"
_BASE, _QUOTE = "ZZA", "ZZB"
_STATEMENT_LIMIT = f"{READ_TIMEOUT_MS // 1000}s"


@pytest.fixture
def seeded(pg_session: Session) -> None:
    """One series and one pair, each with a value now and one over a year back."""
    pg_session.add_all(
        [
            FredObservation(series_id=_SERIES, date=date, value=value)
            for date, value in ((_LATEST, 4.3), (_YEAR_AGO, 3.9))
        ]
    )
    pg_session.add_all(
        [
            FxRate(
                base_currency=_BASE,
                quote_currency=_QUOTE,
                date=date,
                rate=Decimal(rate),
            )
            for date, rate in ((_LATEST, "1.1545"), (_YEAR_AGO, "1.2"))
        ]
    )
    pg_session.flush()


@pytest.fixture
def seeded_non_finite(pg_session: Session, seeded: None) -> None:
    """Non-finite rows where the latest, previous and look-back reads would land.

    ``fx_rates.rate`` is a constrained ``numeric``, which holds ``NaN`` but no
    infinity.
    """
    newest, next_newest = (_LATEST + dt.timedelta(days=ahead) for ahead in (2, 1))
    month_back = _LATEST - dt.timedelta(days=MONTH_BACK_DAYS)
    year_back = _LATEST - dt.timedelta(days=YEAR_BACK_DAYS)
    pg_session.add_all(
        [
            FredObservation(series_id=_SERIES, date=date, value=float(value))
            for date, value in (
                (newest, "nan"),
                (next_newest, "inf"),
                (year_back, "nan"),
                (year_back - dt.timedelta(days=1), "-inf"),
            )
        ]
    )
    pg_session.add_all(
        [
            FxRate(
                base_currency=_BASE,
                quote_currency=_QUOTE,
                date=date,
                rate=Decimal("NaN"),
            )
            for date in (newest, next_newest, month_back, year_back)
        ]
    )
    pg_session.flush()


def test_nan_and_infinity_are_passed_over_by_every_read(
    pg_session: Session, seeded_non_finite: None
) -> None:
    """PostgreSQL sorts ``NaN`` above every number, unlike a Python comparison."""
    answers = _read_all(pg_session)

    (level,) = answers["levels"]
    (pair,) = [pair for pair in answers["pairs"] if pair.base == _BASE]
    assert (level.date, level.latest, level.previous, level.year_ago) == (
        _LATEST,
        4.3,
        3.9,
        3.9,
    )
    assert (pair.date, pair.rate, pair.day_ago, pair.month_ago, pair.year_ago) == (
        _LATEST,
        1.1545,
        1.2,
        1.2,
        1.2,
    )
    assert [point.value for point in answers["economic_history"]] == [3.9, 4.3]
    assert [point.value for point in answers["fx_history"]] == [1.2, 1.1545]


def _read_all(session: Session) -> dict[str, Any]:
    economic = EconomicReadRepository(session)
    board = FxBoardReadRepository(session)
    return {
        "levels": economic.levels([_SERIES]),
        "economic_history": economic.history(_SERIES),
        "pairs": board.pairs(),
        "fx_history": board.history(_BASE, _QUOTE),
    }


def test_the_four_reads_answer_and_leave_the_transaction_read_only(
    pg_session: Session, seeded: None
) -> None:
    """The server answers a write with SQLSTATE 25006 whatever the role may do."""
    answers = _read_all(pg_session)

    limit = pg_session.execute(text("SHOW statement_timeout")).scalar_one()
    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    (level,) = answers["levels"]
    (pair,) = [pair for pair in answers["pairs"] if pair.base == _BASE]
    assert (level.latest, level.year_ago, level.updated_at is not None) == (
        4.3,
        3.9,
        True,
    )
    assert (pair.rate, pair.day_ago, pair.year_ago) == (1.1545, 1.2, 1.2)
    assert [point.value for point in answers["economic_history"]] == [3.9, 4.3]
    assert [point.value for point in answers["fx_history"]] == [1.2, 1.1545]
    assert limit == _STATEMENT_LIMIT
    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)


_MARKET, _SECTOR, _REGION, _LISTED = "ZZMKT", "zz-sector", "ZZ", "ZZLISTED"


@pytest.fixture
def seeded_market(pg_session: Session) -> None:
    """One market over two days and one sector with a company and an industry.

    The newest quote's price and one company's weight are ``NaN``, which a constrained
    ``numeric`` holds and PostgreSQL sorts above every number.
    """
    listing = Instrument(
        ticker=_LISTED,
        short_name=_LISTED,
        yfinance_ticker=_LISTED,
        exchange=Exchange(name="zz exchange"),
    )
    pg_session.add(listing)
    pg_session.add_all(
        [
            MarketSummary(
                market=_MARKET,
                symbol="ZZ1",
                as_of=day,
                price=price,
                change_percent=Decimal("1.25"),
            )
            for day, price in ((_LATEST, Decimal("NaN")), (_YEAR_AGO, Decimal("2")))
        ]
    )
    pg_session.add(
        SectorSnapshot(
            sector_key=_SECTOR,
            region=_REGION,
            as_of=_LATEST,
            market_weight=Decimal("0.3"),
        )
    )
    pg_session.add(
        SectorIndustry(
            sector_key=_SECTOR,
            region=_REGION,
            as_of=_LATEST,
            industry_key="zz-industry",
        )
    )
    pg_session.add_all(
        [
            SectorTopCompany(
                sector_key=_SECTOR,
                region=_REGION,
                as_of=_LATEST,
                symbol=symbol,
                weight=Decimal(weight),
            )
            for symbol, weight in (("ZZNAN", "NaN"), (_LISTED, "0.4"))
        ]
    )
    pg_session.flush()


def _read_market(session: Session) -> dict[str, Any]:
    board = MarketBoardReadRepository(session)
    return {
        "quotes": board.quotes(),
        "sectors": board.sectors(_REGION),
        "detail": board.sector_detail(_SECTOR, _REGION),
    }


def test_the_market_reads_answer_and_leave_the_transaction_read_only(
    pg_session: Session, seeded_market: None
) -> None:
    answers = _read_market(pg_session)

    limit = pg_session.execute(text("SHOW statement_timeout")).scalar_one()
    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    (quote,) = [row for row in answers["quotes"].rows if row.market == _MARKET]
    (sector,) = answers["sectors"].rows
    detail = answers["detail"]
    assert (quote.as_of, quote.price, quote.change_percent) == (_LATEST, None, 1.25)
    assert (sector.name, sector.market_weight) == (_SECTOR, 0.3)
    assert detail.industries == ("zz-industry",)
    assert [(row.symbol, row.weight, row.known) for row in detail.companies] == [
        (_LISTED, 0.4, True),
        ("ZZNAN", None, False),
    ]
    assert limit == _STATEMENT_LIMIT
    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)


def test_no_market_read_scans_a_table(
    pg_session: Session, pg_connection: Connection, seeded_market: None
) -> None:
    with _captured_statements(pg_connection) as statements:
        _read_market(pg_session)

    assert _plans_without_seqscan(pg_connection, statements) == []


_THEME = "zz_theme"


def test_the_news_reads_answer_and_leave_the_transaction_read_only(
    pg_session: Session,
) -> None:
    article = MacroNews(
        news_id="zz-news",
        title="ZZ title",
        publish_time=dt.datetime(2199, 1, 1, tzinfo=dt.timezone.utc),
        full_content=" ",
        snippet="ZZ snippet",
        theme_entries=[MacroNewsTheme(theme=_THEME)],
    )
    pg_session.add(article)
    pg_session.flush()
    reader = MacroNewsReadRepository(pg_session)

    feed = reader.headlines(_THEME)
    everything = reader.headlines(None)
    body = reader.body(article.id)
    limit = pg_session.execute(text("SHOW statement_timeout")).scalar_one()
    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    assert [(row.title, row.themes) for row in feed.articles] == [
        ("ZZ title", (_THEME,))
    ]
    assert (feed.total, everything.articles[0].news_id) == (1, article.id)
    assert body == "ZZ snippet"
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


def test_no_read_scans_a_table(
    pg_session: Session, pg_connection: Connection, seeded: None
) -> None:
    """With sequential scans switched off a plan only shows ``Seq Scan`` for a table no
    index can serve, which a few seeded rows would otherwise hide from the planner."""
    with _captured_statements(pg_connection) as statements:
        _read_all(pg_session)

    assert _plans_without_seqscan(pg_connection, statements) == []


def _plans_without_seqscan(
    connection: Connection, statements: list[tuple[str, Any]]
) -> list[str]:
    """Explain every read with sequential scans off and return the plans that scan."""
    # The other statements are the transaction's own settings, which name no table.
    selects = [given for given in statements if "FROM" in given[0].split()]
    assert selects
    connection.exec_driver_sql("SET LOCAL enable_seqscan = off")
    plans = [
        "\n".join(
            row[0]
            for row in connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
        )
        for statement, parameters in selects
    ]
    return [plan for plan in plans if "Seq Scan" in plan]
