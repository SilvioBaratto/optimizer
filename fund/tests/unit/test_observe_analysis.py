"""``fund.observe_analysis``: the reads behind the RISK and PORT screens.

Every test reads built SQLite data. ``analysis_sources`` says what can be analysed,
``analysis_book`` reads one source's weights, prices, benchmark and stored facts, and
``analysis_figures`` computes from that book without the database.
"""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from portopt_db.models.market_data.etf_metadata import ETFSectorWeight
from portopt_db.models.market_data.yfinance_data import TickerProfile
from sqlalchemy.orm import Session
from test_prices_tool import _seed_instrument, _seed_prices

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import (
    NOT_KNOWN_LABEL,
    AnalysisSource,
    BenchmarkNote,
    EarnedByGrouping,
    HoldingFacts,
    MadeOfGrouping,
    Period,
    SourceNote,
)
from fund.audit.mandate_repository import MandateRepository
from fund.audit.nav_history_repository import NavHistoryRepository
from fund.audit.orders_repository import OrderRepository
from fund.audit.positions_repository import PositionRepository
from fund.audit.repository import AgentRunRepository
from fund.observe_analysis import analysis_book, analysis_figures, analysis_sources
from fund.performance import FxCoverageError
from fund.schemas.candidates import (
    CANDIDATE_IDS,
    Candidate,
    CandidateMetrics,
    CandidateSet,
    ConstraintCheck,
)
from fund.schemas.mandate import PortfolioMandate, RunTriggers

_TODAY = dt.date(2024, 3, 29)
_NOTHING_DROPPED: frozenset[str] = frozenset()


def _closes(days: int, *, end: dt.date = _TODAY) -> dict[dt.date, float]:
    """Return ``days`` weekday closes ending on ``end`` that go up and down."""
    calendar = pd.bdate_range(end=end, periods=days)
    return {day.date(): 100.0 + position % 5 for position, day in enumerate(calendar)}


def _listing(
    session: Session,
    ticker: str,
    closes: Mapping[dt.date, float],
    *,
    unit: str = "EUR",
    delisted_at: dt.date | None = None,
) -> Any:
    instrument = _seed_instrument(session, ticker, delisted_at=delisted_at)
    instrument.currency_code = unit
    _seed_prices(session, instrument, dict(closes), price_unit=unit)
    return instrument


def _mandate(
    session: Session,
    portfolio_id: uuid.UUID,
    *,
    benchmark: str | None = None,
    base_currency: str = "EUR",
) -> None:
    MandateRepository(session).upsert(
        PortfolioMandate(
            portfolio_id=str(portfolio_id),
            capital=Decimal("1000"),
            base_currency=base_currency,
            drift_l1_threshold=0.15,
            triggers=RunTriggers(cron=True, drift=False),
            benchmark=benchmark,
        )
    )


def _book_of(
    session: Session,
    portfolio_id: uuid.UUID,
    lines: Mapping[str, float],
    *,
    filled: dt.date,
) -> None:
    """Record a paper ticket of 1000 and the positions it was built to."""
    notional = 1000.0
    weights = {ticker: amount / notional for ticker, amount in lines.items()}
    OrderRepository(session).create(
        portfolio_id=portfolio_id,
        asof=filled,
        weights_hash="built",
        weights=weights,
        fill_date=filled,
        lines=[
            {"ticker": ticker, "notional": amount} for ticker, amount in lines.items()
        ],
        notional=notional,
        total_commission=0.0,
        total_slippage_cost=0.0,
    )
    PositionRepository(session).set_holdings(
        portfolio_id,
        [{"ticker": ticker, "weight": weight} for ticker, weight in weights.items()],
        asof=filled,
    )


def _navs(
    session: Session, portfolio_id: uuid.UUID, navs: Mapping[dt.date, float]
) -> None:
    NavHistoryRepository(session).upsert_navs(
        [
            {"portfolio_id": portfolio_id, "date": day, "nav": nav}
            for day, nav in navs.items()
        ]
    )


def _candidate(
    candidate_id: str,
    weights: Mapping[str, float],
    *,
    breach: str | None = None,
) -> Candidate:
    metrics = CandidateMetrics(
        annualized_volatility=0.1,
        cvar_95=0.02,
        largest_position=1.0,
        n_positions=len(weights),
        turnover=1.0,
    )
    return Candidate(
        candidate_id=candidate_id,
        label=candidate_id,
        settings={},
        feasible=breach is None,
        weights=dict(weights),
        metrics=metrics if weights else None,
        constraint_check=ConstraintCheck(passed=True) if breach is None else None,
        breaches=() if breach is None else ({"type": breach},),
    )


def _run(
    session: Session,
    portfolio_id: uuid.UUID,
    asof: dt.date,
    weights: Mapping[str, float] | None = None,
    **overrides: Candidate,
) -> None:
    """Record a run; with ``weights``, one that stores a set of four candidates."""
    repository = AgentRunRepository(session)
    run = repository.create_run(
        portfolio_id=portfolio_id,
        asof=asof,
        seed=1,
        universe=[],
        optimizer_config={},
    )
    run.created_at = dt.datetime.combine(asof, dt.time(), tzinfo=dt.UTC)
    session.flush()
    if weights is None:
        return
    candidates = CandidateSet(
        asof=asof,
        universe=tuple(weights),
        n_observations=90,
        periods_per_year=252,
        candidates=tuple(
            overrides.get(candidate_id) or _candidate(candidate_id, weights)
            for candidate_id in CANDIDATE_IDS
        ),
    )
    repository.append_candidate_set(
        run.id, constraint_set=None, payload=candidates.model_dump(mode="json")
    )


# --- sources ------------------------------------------------------------------


def test_an_empty_portfolio_has_no_available_source(db_session) -> None:
    options = analysis_sources(db_session, uuid.uuid4())

    assert [option.source for option in options] == [
        "holdings",
        "hrp",
        "mean_risk",
        "min_risk",
        "risk_parity",
    ]
    assert [option.label for option in options] == [
        "Holdings",
        "HRP",
        "Mean-risk",
        "Min variance",
        "Risk parity",
    ]
    assert not any(option.available for option in options)
    assert [option.note for option in options] == [
        SourceNote.NO_HOLDINGS,
        *[SourceNote.NO_RUN] * 4,
    ]


@pytest.mark.parametrize("source", ["holdings", "hrp"])
def test_a_source_with_nothing_gives_an_empty_book(db_session, source: str) -> None:
    book = analysis_book(db_session, uuid.uuid4(), source, today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert (book.weights, book.value, book.run_asof, book.asof) == (
        {},
        None,
        None,
        None,
    )
    assert (book.left_out, book.facts) == ((), {})
    assert (analysis.risk, analysis.behaviour) == (None, None)


@pytest.mark.parametrize(
    ("label", "name"),
    [
        ("Consumer Cyclical", "Consumer Cyclical"),
        ("consumer_cyclical", "Consumer Cyclical"),
        ("realestate", "Real Estate"),
        ("Real Estate", "Real Estate"),
        ("Conglomerates", None),
    ],
)
def test_a_sector_is_named_as_company_profiles_spell_it(
    label: str, name: str | None
) -> None:
    from fund.tools.universe import yahoo_sector_name

    assert yahoo_sector_name(label) == name


def test_candidates_come_from_the_newest_run_with_a_set(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _run(db_session, portfolio_id, dt.date(2024, 1, 5), {"OLD": 1.0})
    newest_with_set = dt.date(2024, 2, 5)
    _run(
        db_session,
        portfolio_id,
        newest_with_set,
        {"AAA": 0.5, "BBB": 0.3, "ZERO": 0.0},
    )
    _run(db_session, portfolio_id, dt.date(2024, 3, 5))

    book = analysis_book(db_session, portfolio_id, AnalysisSource.HRP, today=_TODAY)

    assert book.source is AnalysisSource.HRP
    assert book.run_asof == newest_with_set
    assert book.weights == {"AAA": 0.5, "BBB": 0.3}
    assert [ticker for ticker, _ in book.left_out] == ["AAA", "BBB"]
    assert book.value is None
    assert not book.weights_as_bought
    candidates = analysis_sources(db_session, portfolio_id)[1:]
    assert all(option.available and option.note is None for option in candidates)


def test_a_candidate_without_weights_is_unavailable_with_its_reason(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _run(
        db_session,
        portfolio_id,
        dt.date(2024, 3, 5),
        {"AAA": 1.0},
        hrp=_candidate("hrp", {}, breach="solver_failed"),
        mean_risk=_candidate("mean_risk", {"AAA": 1.0}, breach="max_weight"),
    )

    _, hrp, mean_risk, min_risk, _ = analysis_sources(db_session, portfolio_id)

    assert (hrp.available, hrp.note) == (False, SourceNote.NO_WEIGHTS)
    assert hrp.breaches == ("solver_failed",)
    assert (mean_risk.available, mean_risk.note) == (True, SourceNote.BREAKS_LIMIT)
    assert mean_risk.breaches == ("max_weight",)
    assert (min_risk.available, min_risk.note, min_risk.breaches) == (True, None, ())


# --- holdings -----------------------------------------------------------------


def test_holdings_include_cash_and_the_whole_book_value(db_session) -> None:
    portfolio_id = uuid.uuid4()
    filled = dt.date(2024, 3, 25)
    closes = {day: 100.0 if day <= filled else 200.0 for day in _closes(30)}
    _listing(db_session, "AAA", closes)
    _book_of(db_session, portfolio_id, {"AAA": 600.0}, filled=filled)
    _navs(
        db_session,
        portfolio_id,
        {dt.date(2024, 3, 27): 1590.0, dt.date(2024, 3, 28): 1610.0},
    )

    book = analysis_book(db_session, portfolio_id, "holdings", today=_TODAY)

    # 6 shares at 200 beside 400 of cash, not the 60% the book was built to.
    assert book.weights == pytest.approx({"AAA": 0.75})
    assert book.value == pytest.approx(1610.0)
    assert not book.weights_as_bought
    assert (book.base_currency, book.run_asof, book.asof) == ("EUR", None, _TODAY)
    holdings = analysis_sources(db_session, portfolio_id)[0]
    assert (holdings.available, holdings.note) == (True, None)


@pytest.mark.parametrize("unit", [None, "CHF"], ids=["unpriced", "no_fx_rate"])
def test_an_unmarkable_book_uses_weights_as_bought_without_an_amount(
    db_session, unit: str | None
) -> None:
    portfolio_id = uuid.uuid4()
    filled = dt.date(2024, 3, 25)
    _listing(db_session, "AAA", _closes(30))
    if unit is not None:
        _listing(db_session, "BBB", _closes(30), unit=unit)
    _book_of(db_session, portfolio_id, {"AAA": 600.0, "BBB": 200.0}, filled=filled)
    _navs(db_session, portfolio_id, {dt.date(2024, 3, 28): 1010.0})

    book = analysis_book(db_session, portfolio_id, "holdings", today=_TODAY)

    assert book.weights == pytest.approx({"AAA": 0.6, "BBB": 0.2})
    assert book.weights_as_bought
    assert book.value is None


def test_a_marked_book_without_a_stored_nav_has_no_amount(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30))
    _book_of(db_session, portfolio_id, {"AAA": 600.0}, filled=dt.date(2024, 3, 25))

    book = analysis_book(db_session, portfolio_id, "holdings", today=_TODAY)

    assert not book.weights_as_bought
    assert book.value is None


# --- what is left out ---------------------------------------------------------


def test_a_candidate_ticker_without_prices_is_left_out(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30))
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.6, "NOPE": 0.4})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert book.left_out == (("NOPE", LeftOutReason.NO_PRICES),)
    assert list(book.prices.columns) == ["AAA"]
    assert analysis.weights == pytest.approx({"AAA": 1.0})
    assert analysis.risk is not None
    assert analysis.behaviour is not None


def test_no_priced_holding_gives_every_reason_and_no_figures(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "GONE", _closes(30), delisted_at=_TODAY)
    _run(db_session, portfolio_id, _TODAY, {"GONE": 0.5, "NOPE": 0.5})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert book.left_out == (
        ("GONE", LeftOutReason.DELISTED),
        ("NOPE", LeftOutReason.NO_PRICES),
    )
    assert book.asof is None
    assert analysis.period == Period(None, None, 0, (), ())
    assert analysis.weights == {}
    assert (analysis.risk, analysis.behaviour) == (None, None)
    assert (analysis.made_of, analysis.earned_by) == ({}, {})


def test_under_20_shared_days_there_are_no_figures_but_the_limiter_is_named(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(60))
    _listing(db_session, "BBB", _closes(20))
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.5, "BBB": 0.3})
    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)

    short = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)
    without = analysis_figures(book, window="max", dropped=frozenset({"BBB"}))

    assert short.period.days == 19
    assert short.period.limiters == ("BBB",)
    assert short.weights == pytest.approx({"AAA": 0.5, "BBB": 0.3})
    assert (short.risk, short.behaviour) == (None, None)
    assert (short.made_of, short.earned_by) == ({}, {})
    assert without.period.dropped == ("BBB",)
    assert without.weights == pytest.approx({"AAA": 0.8})
    assert without.risk is not None
    assert without.behaviour is not None


def test_20_shared_days_are_enough_for_figures(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(21))
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})
    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)

    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert analysis.period.days == 20
    assert analysis.risk is not None
    assert analysis.behaviour is not None


# --- figures ------------------------------------------------------------------


def test_every_grouping_is_computed_at_once_and_volatility_is_the_default(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(160))
    _listing(db_session, "BBB", {day: price**2 for day, price in _closes(160).items()})
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.5, "BBB": 0.5})
    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)

    by_default = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)
    chosen = analysis_figures(
        book,
        window="max",
        dropped=_NOTHING_DROPPED,
        measure="volatility",
        rolling="volatility",
    )

    assert set(by_default.made_of) == set(MadeOfGrouping)
    assert set(by_default.earned_by) == set(EarnedByGrouping)
    assert by_default.risk == chosen.risk
    assert by_default.behaviour == chosen.behaviour
    assert by_default.behaviour is not None
    assert by_default.behaviour.rolling


# --- benchmark ----------------------------------------------------------------


def test_the_benchmark_is_read_apart_from_the_holdings_and_compared(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    holdings_end = _TODAY - dt.timedelta(days=28)
    own = _closes(60, end=holdings_end)
    _listing(db_session, "AAA", own)
    # The same closes as the holding, then four more weeks of its own.
    _listing(db_session, "BENCH", own | _closes(20))
    _mandate(db_session, portfolio_id, benchmark="bench")
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert (book.benchmark, book.benchmark_note) == ("BENCH", None)
    assert book.benchmark_prices is not None
    assert list(book.prices.columns) == ["AAA"]
    assert book.asof == holdings_end
    assert analysis.behaviour is not None
    assert analysis.behaviour.beta == pytest.approx(1.0)
    assert analysis.behaviour.tracking_error == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("base_currency", ["EUR", "XYZ"])
def test_a_benchmark_without_a_rate_is_noted_and_left_off(
    db_session, base_currency: str
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30), unit=base_currency)
    _listing(db_session, "SMI", _closes(30), unit="CHF")
    _mandate(db_session, portfolio_id, benchmark="SMI", base_currency=base_currency)
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert book.base_currency == base_currency
    assert (book.benchmark, book.benchmark_note) == ("SMI", BenchmarkNote.NO_FX)
    assert book.benchmark_prices is None
    assert list(book.prices.columns) == ["AAA"]
    assert analysis.behaviour is not None
    assert analysis.behaviour.beta is None
    assert analysis.behaviour.benchmark_growth == ()


def test_a_base_currency_that_cannot_be_converted_to_raises(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30), unit="CHF")
    _mandate(db_session, portfolio_id, base_currency="XYZ")
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})

    with pytest.raises(FxCoverageError):
        analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)


@pytest.mark.parametrize(
    ("benchmark", "note"),
    [
        (None, BenchmarkNote.NOT_SET),
        ("NOPE", BenchmarkNote.NO_PRICES),
        ("GONE", BenchmarkNote.DELISTED),
    ],
)
def test_a_missing_benchmark_says_why(
    db_session, benchmark: str | None, note: BenchmarkNote
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "GONE", _closes(30), delisted_at=_TODAY)
    _mandate(db_session, portfolio_id, benchmark=benchmark)

    book = analysis_book(db_session, portfolio_id, "holdings", today=_TODAY)

    assert (book.benchmark, book.benchmark_note) == (benchmark, note)
    assert book.benchmark_prices is None


# --- what is stored about the holdings ----------------------------------------


def test_stock_and_fund_sectors_share_one_vocabulary(db_session) -> None:
    portfolio_id = uuid.uuid4()
    stock = _listing(db_session, "AAA", _closes(30))
    db_session.add(TickerProfile(instrument_id=stock.id, sector="Consumer Cyclical"))
    fund = _listing(db_session, "FUND", _closes(30))
    fund.instrument_type = "ETF"
    db_session.add_all(
        ETFSectorWeight(
            instrument_id=fund.id, as_of=_TODAY, sector=sector, weight=weight
        )
        for sector, weight in (("consumer_cyclical", 0.5), ("realestate", 0.25))
    )
    db_session.flush()
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.5, "FUND": 0.5})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)
    analysis = analysis_figures(book, window="max", dropped=_NOTHING_DROPPED)

    assert book.facts["AAA"] == HoldingFacts(
        "equity", (("Consumer Cyclical", 1.0),), False, "EUR"
    )
    assert book.facts["FUND"].estimated
    assert dict(book.facts["FUND"].sector_weights) == pytest.approx(
        {"Consumer Cyclical": 0.5, "Real Estate": 0.25}
    )
    sectors = {row.label: row.weight for row in analysis.made_of[MadeOfGrouping.SECTOR]}
    assert sectors == pytest.approx(
        {"Consumer Cyclical": 0.75, "Real Estate": 0.125, NOT_KNOWN_LABEL: 0.125}
    )


def test_a_holding_with_nothing_stored_has_empty_facts(db_session) -> None:
    portfolio_id = uuid.uuid4()
    fund = _listing(db_session, "FUND", _closes(30))
    fund.instrument_type = "ETF"
    db_session.flush()
    _run(db_session, portfolio_id, _TODAY, {"FUND": 0.5, "NOPE": 0.5})

    book = analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)

    assert book.facts == {"FUND": HoldingFacts("equity", (), False, "EUR")}


# --- what is logged ------------------------------------------------------------


def _fx_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The warnings that carry the FX error they report."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.exc_info is not None
        and isinstance(record.exc_info[1], FxCoverageError)
    ]


def test_a_book_that_cannot_be_marked_is_logged_with_its_cause(
    db_session, caplog
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30))
    _listing(db_session, "BBB", _closes(30), unit="CHF")
    lines = {"AAA": 600.0, "BBB": 200.0}
    _book_of(db_session, portfolio_id, lines, filled=dt.date(2024, 3, 25))

    analysis_book(db_session, portfolio_id, "holdings", today=_TODAY)

    assert any(str(portfolio_id) in message for message in _fx_warnings(caplog))


def test_a_benchmark_that_cannot_be_converted_is_logged_with_its_cause(
    db_session, caplog
) -> None:
    portfolio_id = uuid.uuid4()
    _listing(db_session, "AAA", _closes(30), unit="XYZ")
    _listing(db_session, "SMI", _closes(30), unit="CHF")
    _mandate(db_session, portfolio_id, benchmark="SMI", base_currency="XYZ")
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0})

    analysis_book(db_session, portfolio_id, "hrp", today=_TODAY)

    assert any("SMI" in message for message in _fx_warnings(caplog))


def test_importing_the_module_loads_no_skfolio_and_no_agent_stack() -> None:
    code = textwrap.dedent(
        """
        import sys
        import fund.observe_analysis
        banned = ("skfolio", "optimizer", "deepagents", "langgraph", "langchain")
        loaded = [name for name in banned if name in sys.modules]
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)  # noqa: S603
