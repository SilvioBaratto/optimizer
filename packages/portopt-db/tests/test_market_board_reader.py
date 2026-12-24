"""Tests for ``MarketBoardReadRepository``, the reader behind the MKTS screen.

The reader returns the newest quote snapshot of each market, the newest sector rollup of
a region and, for one sector, its industries and largest companies. It runs on the
in-memory SQLite database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, cast

import pytest
import sqlalchemy as sa
from _fixtures import get_or_create_exchange
from _reader_probes import FailingSession, captured_sql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    COMPANY_LIMIT,
    MARKET_ORDER,
    QUOTE_LIMIT,
    CompanyRow,
    QuoteBoard,
    QuoteRow,
    SectorBoard,
    SectorDetail,
    SectorRow,
)
from portopt_db.models.market_data.market_structure import (
    SectorIndustry,
    SectorSnapshot,
    SectorTopCompany,
)
from portopt_db.models.market_data.market_summary import MarketSummary
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import MarketBoardReader
from portopt_db.repositories import read_only
from portopt_db.repositories.macro_views.market_board_reader import (
    MarketBoardReadRepository,
)

_NEWEST = dt.date(2026, 12, 12)
_OLDER = dt.date(2026, 12, 5)
_FETCHED = dt.datetime(2026, 12, 12, 4, 0)
_INFINITE = float("inf")
_READS = (
    ("quotes", ()),
    ("sectors", ("US",)),
    ("sector_detail", ("technology", "US")),
)


def _insert(session: Session, model: type, *rows: dict[str, Any]) -> None:
    session.execute(
        sa.insert(model),
        [{"id": uuid.uuid4(), "updated_at": _FETCHED, **row} for row in rows],
    )


def _quote(market: str, symbol: str, **figures: Any) -> dict[str, Any]:
    return {
        "market": market,
        "symbol": symbol,
        "as_of": _NEWEST,
        "short_name": f"{symbol} name",
        "price": 100.5,
        "change": 1.25,
        "change_percent": 1.25,
        "market_state": "CLOSED",
        **figures,
    }


def _sector(key: str, **figures: Any) -> dict[str, Any]:
    return {
        "sector_key": key,
        "region": "US",
        "as_of": _NEWEST,
        "name": key.title(),
        "market_weight": 0.25,
        "companies_count": 700,
        **figures,
    }


def _company(symbol: str, weight: float | None, **fields: Any) -> dict[str, Any]:
    return {
        "sector_key": "technology",
        "region": "US",
        "as_of": _NEWEST,
        "symbol": symbol,
        "name": f"{symbol} Inc.",
        "weight": weight,
        "rating": "Buy",
        **fields,
    }


def _industry(key: str, name: str | None, **fields: Any) -> dict[str, Any]:
    return {
        "sector_key": "technology",
        "region": "US",
        "as_of": _NEWEST,
        "industry_key": key,
        "industry_name": name,
        **fields,
    }


def _listing(session: Session, symbol: str) -> None:
    exchange = get_or_create_exchange(session, "Test Exchange")
    session.add(
        Instrument(
            ticker=symbol,
            short_name=symbol,
            yfinance_ticker=symbol,
            exchange=exchange,
        )
    )
    session.flush()


def _reader(session: Session) -> MarketBoardReadRepository:
    return MarketBoardReadRepository(session)


def test_repository_implements_the_market_board_port(db_session: Session) -> None:
    assert isinstance(MarketBoardReadRepository(db_session), MarketBoardReader)


def test_each_market_shows_its_newest_snapshot(db_session: Session) -> None:
    _insert(
        db_session,
        MarketSummary,
        _quote("US", "^GSPC", price=7000.0),
        _quote("US", "^GSPC", as_of=_OLDER, price=6000.0),
        _quote("US", "^OLD", as_of=_OLDER),
        _quote("GB", "^FTSE", as_of=_OLDER, price=9000.0),
    )

    board = _reader(db_session).quotes()

    assert [(row.market, row.symbol, row.price, row.as_of) for row in board.rows] == [
        ("US", "^GSPC", 7000.0, _NEWEST),
        ("GB", "^FTSE", 9000.0, _OLDER),
    ]
    assert (board.as_of, board.updated_at) == (_NEWEST, _FETCHED)


def test_a_quote_carries_every_stored_field(db_session: Session) -> None:
    _insert(db_session, MarketSummary, _quote("US", "^GSPC"))

    (row,) = _reader(db_session).quotes().rows

    assert row == QuoteRow(
        "US",
        "^GSPC",
        "^GSPC name",
        100.5,
        1.25,
        1.25,
        "CLOSED",
        _NEWEST,
        _FETCHED,
    )


def test_markets_come_in_the_fixed_order_and_an_unknown_one_last(
    db_session: Session,
) -> None:
    stored = ["ZZZ", *reversed(MARKET_ORDER)]
    _insert(db_session, MarketSummary, *[_quote(name, "X") for name in stored])

    markets = [row.market for row in _reader(db_session).quotes().rows]

    assert markets == [*MARKET_ORDER, "ZZZ"]


def test_a_missing_or_non_finite_figure_keeps_the_quote_and_reads_none(
    db_session: Session,
) -> None:
    _insert(
        db_session,
        MarketSummary,
        _quote("US", "A", price=_INFINITE, change=None, change_percent=-_INFINITE),
    )

    (row,) = _reader(db_session).quotes().rows

    assert (row.price, row.change, row.change_percent) == (None, None, None)
    assert row.name == "A name"


def test_the_quotes_are_bounded(db_session: Session) -> None:
    extra = 3
    _insert(
        db_session,
        MarketSummary,
        *[_quote("US", f"S{number:04d}") for number in range(QUOTE_LIMIT + extra)],
    )

    assert len(_reader(db_session).quotes().rows) == QUOTE_LIMIT


def test_no_stored_quote_gives_an_empty_board(db_session: Session) -> None:
    assert _reader(db_session).quotes() == QuoteBoard((), None, None)


def test_each_sector_of_the_region_shows_its_newest_snapshot(
    db_session: Session,
) -> None:
    _insert(
        db_session,
        SectorSnapshot,
        _sector("technology", market_weight=0.3),
        _sector("technology", as_of=_OLDER, market_weight=0.9),
        _sector("energy", as_of=_OLDER, market_weight=0.04),
        _sector("utilities", region="GB"),
    )

    board = _reader(db_session).sectors("US")

    assert board.rows == (
        SectorRow("technology", "Technology", 0.3, 700, _NEWEST, _FETCHED),
        SectorRow("energy", "Energy", 0.04, 700, _OLDER, _FETCHED),
    )
    assert (board.region, board.as_of, board.updated_at) == ("US", _NEWEST, _FETCHED)


def test_sectors_without_a_weight_follow_the_weighted_ones_by_name(
    db_session: Session,
) -> None:
    _insert(
        db_session,
        SectorSnapshot,
        _sector("energy", market_weight=_INFINITE),
        _sector("utilities", market_weight=None, companies_count=None),
        _sector("healthcare", market_weight=0.1),
        _sector("basic-materials", market_weight=None, name=None),
    )

    rows = _reader(db_session).sectors("US").rows

    assert [(row.sector_key, row.name, row.market_weight) for row in rows] == [
        ("healthcare", "Healthcare", 0.1),
        ("basic-materials", "basic-materials", None),
        ("energy", "Energy", None),
        ("utilities", "Utilities", None),
    ]


def test_a_region_with_no_sector_gives_an_empty_board(db_session: Session) -> None:
    assert _reader(db_session).sectors("IT") == SectorBoard("IT", (), None, None)


def test_a_sector_lists_its_industries_and_companies_of_the_newest_snapshot(
    db_session: Session,
) -> None:
    _insert(
        db_session,
        SectorSnapshot,
        _sector("technology"),
        _sector("technology", as_of=_OLDER),
    )
    _insert(
        db_session,
        SectorIndustry,
        _industry("zz-unnamed", None),
        _industry("software", "Software"),
        _industry("old", "Old", as_of=_OLDER),
        _industry("gb", "Elsewhere", region="GB"),
    )
    _insert(
        db_session,
        SectorTopCompany,
        _company("BBB", 0.1),
        _company("AAA", 0.4),
        _company("OLD", 0.9, as_of=_OLDER),
    )
    _listing(db_session, "AAA")

    detail = _reader(db_session).sector_detail("technology", "US")

    assert detail == SectorDetail(
        "technology",
        "US",
        ("Software", "zz-unnamed"),
        (
            CompanyRow("AAA", "AAA Inc.", 0.4, "Buy", True),
            CompanyRow("BBB", "BBB Inc.", 0.1, "Buy", False),
        ),
        _NEWEST,
    )


def test_a_company_without_a_finite_weight_comes_last(db_session: Session) -> None:
    _insert(db_session, SectorSnapshot, _sector("technology"))
    _insert(
        db_session,
        SectorTopCompany,
        _company("INF", _INFINITE),
        _company("NIL", None),
        _company("TOP", 0.5),
    )

    companies = _reader(db_session).sector_detail("technology", "US").companies

    assert [(row.symbol, row.weight) for row in companies] == [
        ("TOP", 0.5),
        ("INF", None),
        ("NIL", None),
    ]


def test_a_non_finite_weight_takes_no_place_from_a_finite_one(
    db_session: Session,
) -> None:
    _insert(db_session, SectorSnapshot, _sector("technology"))
    _insert(
        db_session,
        SectorTopCompany,
        _company("AAAA", _INFINITE),
        *[_company(f"C{number:04d}", 0.001) for number in range(COMPANY_LIMIT)],
    )

    companies = _reader(db_session).sector_detail("technology", "US").companies

    assert len(companies) == COMPANY_LIMIT
    assert "AAAA" not in [row.symbol for row in companies]


def test_a_sector_that_is_not_stored_has_nothing(db_session: Session) -> None:
    detail = _reader(db_session).sector_detail("technology", "US")

    assert detail == SectorDetail("technology", "US", (), (), None)


def test_every_statement_has_a_limit(db_session: Session) -> None:
    _insert(db_session, MarketSummary, _quote("US", "^GSPC"))
    _insert(db_session, SectorSnapshot, _sector("technology"))
    _insert(db_session, SectorTopCompany, _company("AAA", 0.4))

    with captured_sql(db_session) as statements:
        for name, arguments in _READS:
            getattr(_reader(db_session), name)(*arguments)

    assert statements
    assert [sql for sql in statements if "LIMIT" not in sql] == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    for name, arguments in _READS:
        getattr(_reader(db_session), name)(*arguments)

    assert calls == [(db_session, READ_TIMEOUT_MS)] * len(_READS)


@pytest.mark.parametrize(("name", "arguments"), _READS)
def test_a_database_error_rolls_the_session_back_and_propagates(
    name: str, arguments: tuple[object, ...]
) -> None:
    session = FailingSession()
    repository = MarketBoardReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, name)(*arguments)

    assert session.rollbacks == 1
