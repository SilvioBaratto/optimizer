"""``fund.observe_lab``: the read behind the LIST, CORR, EST and VIEWS screens.

Every test reads built SQLite data: a saved list's names, the holdings or a candidate
of the newest run, with the prices and the stored facts of each name.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from typing import Any

import pytest
from portopt_db.models.market_data.yfinance_data import TickerProfile
from sqlalchemy.orm import Session
from test_observe_analysis import _book_of, _closes, _listing, _mandate, _run
from test_prices_tool import _seed_fx

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import AnalysisSource
from fund.audit.repository import AgentRunRepository
from fund.lab_measures import list_rows
from fund.lab_types import LabSource
from fund.observe import candidate_set
from fund.observe_lab import lab_book

_TODAY = dt.date(2024, 3, 29)
_BANKS = LabSource(list_name="banks")


def _record_constraints(
    session: Session,
    portfolio_id: uuid.UUID,
    constraint_set: dict[str, Any] | None,
) -> None:
    """Record a newer candidate set, under ``constraint_set``, on the newest run."""
    repository = AgentRunRepository(session)
    run = repository.list_runs_for_portfolio(portfolio_id, limit=1)[0]
    stored = candidate_set(session, run.id)
    assert stored is not None
    repository.append_candidate_set(
        run.id,
        constraint_set=constraint_set,
        payload=stored.model_dump(mode="json"),
    )


def test_a_list_needs_no_portfolio_and_is_read_in_eur(db_session) -> None:
    _listing(db_session, "AAA", _closes(30)).name = "Alpha Bank"
    closes = _closes(30)
    _listing(db_session, "BBB", closes, unit="CHF")
    _seed_fx(db_session, "CHF", dict.fromkeys(closes, 2.0))

    book = lab_book(
        db_session,
        _BANKS,
        portfolio_id=None,
        tickers=["BBB", "AAA", "BBB"],
        today=_TODAY,
    )

    assert book.source == _BANKS
    assert book.tickers == ("BBB", "AAA")
    assert (book.base_currency, book.asof) == ("EUR", _TODAY)
    assert (book.run_asof, book.candidate_method, book.left_out) == (None, None, ())
    assert book.prices["BBB"].iloc[-1] == pytest.approx(closes[_TODAY] * 2.0)
    assert book.names == {"AAA": "Alpha Bank"}
    assert book.currencies == {"AAA": "EUR", "BBB": "CHF"}


def test_a_list_is_read_in_the_selected_portfolios_currency(db_session) -> None:
    portfolio_id = uuid.uuid4()
    closes = _closes(30)
    _listing(db_session, "BBB", closes, unit="CHF")
    _mandate(db_session, portfolio_id, base_currency="CHF")

    book = lab_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["BBB"], today=_TODAY
    )

    assert book.base_currency == "CHF"
    assert book.prices["BBB"].iloc[-1] == pytest.approx(closes[_TODAY])


def test_holdings_carry_weights_and_a_list_carries_none(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30))
    _book_of(db_session, portfolio_id, {"AAA": 600.0}, filled=dt.date(2024, 3, 25))

    held = lab_book(
        db_session,
        LabSource(AnalysisSource.HOLDINGS),
        portfolio_id=portfolio_id,
        tickers=["IGNORED"],
        today=_TODAY,
    )
    listed = lab_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["AAA"], today=_TODAY
    )

    assert held.tickers == ("AAA",)
    assert held.weights is not None
    assert set(held.weights) == {"AAA"}
    assert (held.run_asof, held.candidate_method) == (None, None)
    assert listed.weights is None


@pytest.mark.parametrize("source", [AnalysisSource.HOLDINGS, AnalysisSource.HRP])
def test_holdings_and_candidates_need_a_portfolio(
    db_session, source: AnalysisSource
) -> None:
    with pytest.raises(ValueError, match="needs a portfolio"):
        lab_book(db_session, LabSource(source), portfolio_id=None, today=_TODAY)


@pytest.mark.parametrize(
    ("analysis", "list_name"), [(None, None), (AnalysisSource.HRP, "banks")]
)
def test_a_source_is_either_an_analysis_source_or_a_list(
    analysis: AnalysisSource | None, list_name: str | None
) -> None:
    with pytest.raises(ValueError, match="either"):
        LabSource(analysis, list_name)


def test_a_candidate_carries_the_runs_estimator(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30))
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.7, "NOPE": 0.3})
    _record_constraints(db_session, portfolio_id, {"moments_estimator": "empirical"})
    # The newest set is the one the candidates are read from.
    _record_constraints(db_session, portfolio_id, {"moments_estimator": "ew"})

    book = lab_book(
        db_session,
        LabSource(AnalysisSource.HRP),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )

    assert book.candidate_method == "ew"
    assert book.run_asof == _TODAY
    assert book.weights == {"AAA": 0.7, "NOPE": 0.3}
    assert book.tickers == ("AAA", "NOPE")
    assert book.left_out == (("NOPE", LeftOutReason.NO_PRICES),)


@pytest.mark.parametrize("constraint_set", [None, {}, {"moments_estimator": None}])
def test_without_a_recorded_one_it_is_none(
    db_session, constraint_set: dict[str, Any] | None
) -> None:
    portfolio_id = uuid.uuid4()
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})
    _record_constraints(db_session, portfolio_id, constraint_set)

    book = lab_book(
        db_session,
        LabSource(AnalysisSource.MIN_RISK),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )

    assert book.candidate_method is None


def test_a_candidate_without_a_run_is_an_empty_book(db_session) -> None:
    book = lab_book(
        db_session,
        LabSource(AnalysisSource.HRP),
        portfolio_id=uuid.uuid4(),
        today=_TODAY,
    )

    assert (book.tickers, book.weights, book.asof) == ((), {}, None)
    assert (book.run_asof, book.candidate_method) == (None, None)
    assert list_rows(book, window="max", periods=252) == ()


def test_a_name_no_listing_carries_is_told_apart_from_a_delisted_one(
    db_session,
) -> None:
    _listing(db_session, "OLD", _closes(30), delisted_at=dt.date(2024, 3, 1))

    book = lab_book(
        db_session,
        _BANKS,
        portfolio_id=None,
        tickers=["OLD", "NOPE"],
        today=_TODAY,
    )

    assert book.unlisted == {"NOPE"}


def test_a_fund_has_no_sector(db_session) -> None:
    for ticker in ("STOCK", "FUND", "BARE"):
        instrument = _listing(db_session, ticker, _closes(30))
        if ticker != "BARE":
            db_session.add(
                TickerProfile(instrument_id=instrument.id, sector="Consumer Cyclical")
            )
        if ticker == "FUND":
            instrument.instrument_type = "ETF"
    db_session.flush()

    book = lab_book(
        db_session,
        _BANKS,
        portfolio_id=None,
        tickers=["STOCK", "FUND", "BARE"],
        today=_TODAY,
    )

    assert book.sectors == {"STOCK": "Consumer Cyclical"}


def test_a_delisted_name_is_listed_with_its_reason(db_session) -> None:
    _listing(db_session, "AAA", _closes(30))
    _listing(db_session, "GONE", _closes(30), delisted_at=_TODAY).name = "Gone Corp"
    book = lab_book(
        db_session,
        _BANKS,
        portfolio_id=None,
        tickers=["GONE", "NOPE", "AAA"],
        today=_TODAY,
    )

    gone, never, usable = list_rows(book, window="max", periods=252)

    assert (gone.name, gone.currency, gone.reason) == (
        "Gone Corp",
        "EUR",
        LeftOutReason.DELISTED,
    )
    assert (never.name, never.currency, never.reason) == (
        None,
        None,
        LeftOutReason.NO_PRICES,
    )
    assert (gone.first, gone.annual_return, never.first) == (None, None, None)
    assert usable.reason is None
    assert usable.annual_return is not None


def test_importing_observe_lab_loads_no_skfolio_and_no_agent_stack() -> None:
    code = textwrap.dedent(
        """
        import sys
        import fund.observe_lab
        banned = ("skfolio", "optimizer", "deepagents", "langgraph", "langchain")
        loaded = [name for name in banned if name in sys.modules]
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)  # noqa: S603
