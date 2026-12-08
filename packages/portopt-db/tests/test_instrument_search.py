"""Tests for ``UniverseRepository.search_instruments``, the cockpit's instrument search.

The search ranks an exact ticker, then a ticker prefix, then a ticker that contains the
text, then a name that contains it, and orders inside a rank by ticker, then by Yahoo
symbol. A hit is one listing, the Yahoo symbol or, without one, the ticker. These tests
pin that order, the literal handling of ``LIKE`` wildcards, the one-hit-per-listing
rule and the cases where the database must not be touched at all.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from unittest.mock import MagicMock

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import InstrumentHit, InstrumentSearchReader
from portopt_db.repositories.universe.universe_repository import UniverseRepository


def _listing(
    session: Session,
    ticker: str,
    *,
    name: str | None = None,
    exchange: str = "NASDAQ",
    instrument_type: str | None = "STOCK",
    delisted_at: dt.date | None = None,
    yfinance_ticker: str | None = None,
) -> Instrument:
    return add_and_flush(
        session,
        Instrument(
            ticker=ticker,
            short_name=ticker,
            name=name,
            instrument_type=instrument_type,
            delisted_at=delisted_at,
            yfinance_ticker=yfinance_ticker,
            exchange=get_or_create_exchange(session, exchange),
        ),
    )


def _tickers(hits: list[InstrumentHit]) -> list[str]:
    return [hit.ticker for hit in hits]


def test_ticker_prefix_ranks_first(db_session: Session) -> None:
    """A prefix of the ticker beats a ticker or name that only contains the text."""
    _listing(db_session, "ENVX", name="Enovix Corp")
    _listing(db_session, "AMNV", name="Amnv Holdings")
    _listing(db_session, "NVDL", name="GraniteShares 2x Long NVDA")
    _listing(db_session, "NVDA", name="NVIDIA Corp")
    _listing(db_session, "ZZZZ", name="Convention Services")

    hits = UniverseRepository(db_session).search_instruments("nv")

    assert _tickers(hits) == ["NVDA", "NVDL", "AMNV", "ENVX", "ZZZZ"]
    assert all(type(hit) is InstrumentHit for hit in hits)
    with pytest.raises(dataclasses.FrozenInstanceError):
        hits[0].ticker = "OTHER"  # type: ignore[misc]


def test_exact_ticker_ranks_before_a_prefix_hit(db_session: Session) -> None:
    """An exact ticker comes first even when a prefix hit sorts before it by ticker."""
    _listing(db_session, "NVA", name="Prefix hit")
    _listing(db_session, "nv", name="Exact hit")

    hits = UniverseRepository(db_session).search_instruments("NV")

    assert _tickers(hits) == ["nv", "NVA"]


def test_name_contains_matches_case_insensitively(db_session: Session) -> None:
    """The text is looked up inside the name whatever the case on either side."""
    _listing(db_session, "VUSA", name="Vanguard S&P 500 UCITS ETF")
    _listing(db_session, "OTHR", name="Something else")
    repository = UniverseRepository(db_session)

    assert _tickers(repository.search_instruments("vANGUARD s&p")) == ["VUSA"]
    assert _tickers(repository.search_instruments("vusa")) == ["VUSA"]


def test_wildcards_in_the_query_are_literal(db_session: Session) -> None:
    """``%``, ``_`` and the escape character match themselves and nothing else."""
    _listing(db_session, "AB", name="Plain")
    _listing(db_session, "A_B", name="Underscore")
    _listing(db_session, "A%B", name="Percent")
    _listing(db_session, "A\\B", name="Backslash")
    _listing(db_session, "FUND", name="100% Equity Fund")
    repository = UniverseRepository(db_session)

    assert _tickers(repository.search_instruments("a_b")) == ["A_B"]
    assert _tickers(repository.search_instruments("a%b")) == ["A%B"]
    assert _tickers(repository.search_instruments("a\\b")) == ["A\\B"]
    assert _tickers(repository.search_instruments("%")) == ["A%B", "FUND"]
    assert _tickers(repository.search_instruments("100%")) == ["FUND"]
    assert _tickers(repository.search_instruments("_")) == ["A_B"]


def test_limit_and_empty_query(db_session: Session) -> None:
    """The result is capped at ``limit``; an empty or blank query finds nothing."""
    for ticker in ("AAA1", "AAA2", "AAA3"):
        _listing(db_session, ticker)
    repository = UniverseRepository(db_session)

    assert _tickers(repository.search_instruments("aaa", limit=2)) == ["AAA1", "AAA2"]
    assert len(repository.search_instruments("aaa")) == 3
    assert repository.search_instruments("") == []
    assert repository.search_instruments("   \t ") == []


@pytest.mark.parametrize(
    ("query", "limit"), [("", 8), (" \n ", 8), ("\x00\x07", 8), ("nv", 0), ("nv", -3)]
)
def test_a_search_that_cannot_match_never_reaches_the_database(
    query: str, limit: int
) -> None:
    """An empty, blank or zero-limit search returns ``[]`` before using the session."""
    session = MagicMock(spec=Session)

    assert UniverseRepository(session).search_instruments(query, limit=limit) == []

    assert session.mock_calls == []


def test_rows_of_one_ticker_without_a_yahoo_symbol_are_one_hit(
    db_session: Session,
) -> None:
    """Rows of one ticker without a Yahoo symbol are one hit, not several."""
    _listing(db_session, "NVDA", name="NVIDIA Corp", exchange="NASDAQ")
    _listing(db_session, "NVDA", name="NVIDIA Corp", exchange="Deutsche Boerse Xetra")
    _listing(db_session, "NVDL", name="Long NVDA")
    _listing(db_session, "NVDS", name="Short NVDA")

    hits = UniverseRepository(db_session).search_instruments("nvd", limit=3)

    assert _tickers(hits) == ["NVDA", "NVDL", "NVDS"]
    assert hits[0].exchange == "Deutsche Boerse Xetra"


def test_hit_carries_the_yahoo_symbol(db_session: Session) -> None:
    """The hit names the symbol Yahoo knows the listing by, not only the ticker."""
    _listing(
        db_session,
        "IBCI",
        name="iShares Treasury Bond 7-10yr",
        exchange="LSE",
        yfinance_ticker="IBCI.L",
    )

    hits = UniverseRepository(db_session).search_instruments("ibci")

    assert [(hit.ticker, hit.yfinance_ticker, hit.exchange) for hit in hits] == [
        ("IBCI", "IBCI.L", "LSE")
    ]


def test_one_hit_per_listing_when_a_ticker_sits_on_two_venues(
    db_session: Session,
) -> None:
    """One ticker on two venues is two listings, each with its own symbol and venue."""
    _listing(
        db_session, "ENI", name="Eni SpA", exchange="Milan", yfinance_ticker="ENI.MI"
    )
    _listing(
        db_session,
        "ENI",
        name="Eni SpA",
        exchange="Frankfurt",
        yfinance_ticker="ENI.F",
    )

    hits = UniverseRepository(db_session).search_instruments("eni")

    assert [(hit.ticker, hit.yfinance_ticker, hit.exchange) for hit in hits] == [
        ("ENI", "ENI.F", "Frankfurt"),
        ("ENI", "ENI.MI", "Milan"),
    ]


def test_two_rows_with_one_yahoo_symbol_give_one_hit(db_session: Session) -> None:
    """Rows that share a Yahoo symbol are one listing; the first venue by name stands."""
    _listing(
        db_session, "ENI", name="Eni SpA", exchange="Milan", yfinance_ticker="ENI.MI"
    )
    _listing(
        db_session,
        "ENI",
        name="Eni SpA",
        exchange="Borsa Italiana",
        yfinance_ticker="ENI.MI",
    )

    hits = UniverseRepository(db_session).search_instruments("eni")

    assert [(hit.yfinance_ticker, hit.exchange) for hit in hits] == [
        ("ENI.MI", "Borsa Italiana")
    ]


def test_a_row_without_a_yahoo_symbol_appears_once_with_none(
    db_session: Session,
) -> None:
    """Two rows of one ticker with no symbol are one listing, and its symbol is None."""
    _listing(db_session, "ABC", name="Abc Corp", exchange="Milan")
    _listing(db_session, "ABC", name="Abc Corp", exchange="Frankfurt")

    hits = UniverseRepository(db_session).search_instruments("abc")

    assert len(hits) == 1
    assert hits[0].yfinance_ticker is None
    assert hits[0].exchange == "Frankfurt"


def test_a_listing_without_a_symbol_sorts_before_one_with_a_symbol(
    db_session: Session,
) -> None:
    """Inside one ticker the order is the same on SQLite and PostgreSQL."""
    _listing(db_session, "ENI", exchange="Milan", yfinance_ticker="ENI.MI")
    _listing(db_session, "ENI", exchange="Frankfurt")

    hits = UniverseRepository(db_session).search_instruments("eni")

    assert [hit.yfinance_ticker for hit in hits] == [None, "ENI.MI"]


def test_limit_counts_listings(db_session: Session) -> None:
    """The limit applies to listings, so one ticker on three venues fills it alone."""
    for exchange, symbol in (
        ("Milan", "ENI.MI"),
        ("Frankfurt", "ENI.F"),
        ("Xetra", "ENI.DE"),
    ):
        _listing(db_session, "ENI", exchange=exchange, yfinance_ticker=symbol)

    hits = UniverseRepository(db_session).search_instruments("eni", limit=2)

    assert [hit.yfinance_ticker for hit in hits] == ["ENI.DE", "ENI.F"]


def test_only_active_listings_are_searched(db_session: Session) -> None:
    """A delisted row is neither returned nor allowed to shadow the live row."""
    _listing(db_session, "OLD", name="Gone Corp", delisted_at=dt.date(2020, 1, 1))
    _listing(
        db_session,
        "NVDA",
        name="NVIDIA Corp",
        exchange="AAA Delisted Venue",
        delisted_at=dt.date(2021, 1, 1),
    )
    _listing(db_session, "NVDA", name="NVIDIA Corp", exchange="NASDAQ")
    repository = UniverseRepository(db_session)

    hits = repository.search_instruments("nv")

    assert repository.search_instruments("old") == []
    assert [(hit.ticker, hit.exchange) for hit in hits] == [("NVDA", "NASDAQ")]


def test_an_overlong_query_is_clipped_to_64_characters(db_session: Session) -> None:
    """Only the first 64 characters of the text are used."""
    _listing(db_session, "A" * 64, name="Long ticker")

    hits = UniverseRepository(db_session).search_instruments("a" * 500)

    assert _tickers(hits) == ["A" * 64]


def test_control_characters_are_removed_from_the_query(db_session: Session) -> None:
    """A control character is dropped, so the rest of the text still matches."""
    _listing(db_session, "NVDA", name="NVIDIA Corp")

    hits = UniverseRepository(db_session).search_instruments("n\x00v\x07d\x1fa\n")

    assert _tickers(hits) == ["NVDA"]


def test_the_query_is_a_bound_parameter(db_session: Session) -> None:
    """SQL in the query is text to look for, not a statement."""
    _listing(db_session, "NVDA", name="NVIDIA Corp")
    repository = UniverseRepository(db_session)

    assert repository.search_instruments("x'; DROP TABLE instruments; --") == []
    assert repository.search_instruments("' OR '1'='1") == []
    stored = db_session.execute(select(func.count()).select_from(Instrument))
    assert stored.scalar_one() == 1


def test_a_hit_carries_the_stored_text_and_a_missing_exchange_is_none(
    db_session: Session,
) -> None:
    """The hit copies the row; a row without a venue has no exchange or type."""
    _listing(
        db_session,
        "VUSA",
        name="Vanguard S&P 500",
        exchange="LSE",
        instrument_type="ETF",
    )
    add_and_flush(
        db_session,
        Instrument(
            ticker="VUSB",
            short_name="Vusb short",
            name=None,
            instrument_type=None,
            exchange_id=uuid.uuid4(),
        ),
    )

    hits = UniverseRepository(db_session).search_instruments("vus")

    assert hits == [
        InstrumentHit(
            ticker="VUSA",
            name="Vanguard S&P 500",
            exchange="LSE",
            instrument_type="ETF",
        ),
        InstrumentHit(
            ticker="VUSB", name="Vusb short", exchange=None, instrument_type=""
        ),
    ]


def test_postgres_transactions_are_marked_read_only() -> None:
    """On PostgreSQL the search asks the database to refuse writes before it reads."""
    session = MagicMock(spec=Session)
    session.get_bind.return_value.dialect.name = "postgresql"
    session.execute.return_value.all.return_value = []

    UniverseRepository(session).search_instruments("nv")

    first, second = (call.args[0] for call in session.execute.call_args_list)
    assert str(first) == "SET TRANSACTION READ ONLY"
    assert "instruments" in str(second)


def test_the_repository_satisfies_the_search_port(db_session: Session) -> None:
    """The repository is an ``InstrumentSearchReader`` as ``fund`` composes it."""
    assert isinstance(UniverseRepository(db_session), InstrumentSearchReader)
