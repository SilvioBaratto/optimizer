"""``fund.observe_optimise``: the read behind the OPT and FRONT screens.

Every test reads built SQLite data: the names of a source, the header portfolio's
profile, mandate and benchmark, and what a sector limit counts for each name. The later
tests cut what was read into the inputs the rows are fitted on.
"""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
import sys
import textwrap
import uuid
from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from _fund_fakes import make_constraint_set
from portopt_db.models.market_data.etf_metadata import ETFSectorWeight
from portopt_db.models.market_data.yfinance_data import TickerProfile
from sqlalchemy.orm import Session
from test_observe_analysis import _book_of, _closes, _listing, _mandate, _run

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import AnalysisSource
from fund.audit.mandate_repository import MandateRepository
from fund.audit.mifid_repository import MifidProfileRepository
from fund.lab_opt_figures import row_result
from fund.lab_optimise import opt_inputs
from fund.lab_types import LabSource, Relation, Subject, View, ViewKind
from fund.observe_lab import lab_book
from fund.observe_optimise import optimiser_book
from fund.opt_types import Optimiser, OptRow
from fund.periods import periods_per_year
from fund.schemas.constraint_set import EsgPolicy, UniverseFilters
from fund.schemas.enums import GicsSector
from fund.schemas.mandate import PortfolioMandate, RunTriggers

_TODAY = dt.date(2024, 3, 29)
_NOTHING_DROPPED: frozenset[str] = frozenset()
_BANKS = LabSource(list_name="banks")


def _listings(session: Session, *tickers: str, days: int = 30) -> None:
    for ticker in tickers:
        _listing(session, ticker, _closes(days))


def _save_profile(
    session: Session, portfolio_id: uuid.UUID, constraint_set: dict[str, Any]
) -> None:
    MifidProfileRepository(session).add_version(
        portfolio_id=portfolio_id,
        questionnaire={},
        constraint_set=constraint_set,
        suitability={},
        store_key="active",
    )


def _allow(session: Session, portfolio_id: uuid.UUID, *tickers: str) -> None:
    MandateRepository(session).upsert(
        PortfolioMandate(
            portfolio_id=str(portfolio_id),
            capital=Decimal("1000"),
            base_currency="EUR",
            drift_l1_threshold=0.15,
            triggers=RunTriggers(cron=True, drift=False),
            eligible_tickers=tickers,
        )
    )


def _fund(session: Session, ticker: str, sectors: dict[str, float]) -> None:
    instrument = _listing(session, ticker, _closes(30))
    instrument.instrument_type = "ETF"
    session.add_all(
        ETFSectorWeight(
            instrument_id=instrument.id, as_of=_TODAY, sector=sector, weight=weight
        )
        for sector, weight in sectors.items()
    )
    session.flush()


def _company(session: Session, ticker: str, sector: str) -> None:
    instrument = _listing(session, ticker, _closes(30))
    session.add(TickerProfile(instrument_id=instrument.id, sector=sector))
    session.flush()


# --- names --------------------------------------------------------------------


def test_a_candidate_source_reads_the_runs_universe(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA", "BBB", "CCC")
    # A name the candidate gave no weight is still one the run chose among.
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.7, "BBB": 0.3, "CCC": 0.0})
    source = LabSource(AnalysisSource.HRP)

    read = optimiser_book(
        db_session,
        source,
        portfolio_id=portfolio_id,
        tickers=["IGNORED"],
        today=_TODAY,
    )
    others = lab_book(db_session, source, portfolio_id=portfolio_id, today=_TODAY)

    assert read.book.tickers == ("AAA", "BBB", "CCC")
    assert list(read.book.prices.columns) == ["AAA", "BBB", "CCC"]
    assert read.book.weights == {"AAA": 0.7, "BBB": 0.3}
    assert (read.universe_size, read.book.run_asof) == (3, _TODAY)
    # The other lab screens keep to the names the candidate holds.
    assert others.tickers == ("AAA", "BBB")


def test_a_candidate_source_without_a_run_has_no_names(db_session) -> None:
    read = optimiser_book(
        db_session,
        LabSource(AnalysisSource.MIN_RISK),
        portfolio_id=uuid.uuid4(),
        today=_TODAY,
    )

    assert (read.book.tickers, read.universe_size) == ((), None)


def test_holdings_and_lists_read_their_own_names(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA", "BBB")
    _book_of(db_session, portfolio_id, {"AAA": 600.0}, filled=dt.date(2024, 3, 25))
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.5, "BBB": 0.5})

    held = optimiser_book(
        db_session,
        LabSource(AnalysisSource.HOLDINGS),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )
    listed = optimiser_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["BBB"], today=_TODAY
    )

    assert (held.book.tickers, listed.book.tickers) == (("AAA",), ("BBB",))
    assert listed.book.weights is None
    assert (held.universe_size, listed.universe_size) == (None, None)


def test_a_delisted_name_in_the_universe_is_left_out_with_its_reason(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA")
    _listing(db_session, "GONE", _closes(30), delisted_at=_TODAY)
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0, "GONE": 0.0, "NOPE": 0.0})

    read = optimiser_book(
        db_session,
        LabSource(AnalysisSource.HRP),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )

    assert read.book.left_out == (
        ("GONE", LeftOutReason.DELISTED),
        ("NOPE", LeftOutReason.NO_PRICES),
    )
    assert list(read.book.prices.columns) == ["AAA"]
    assert read.universe_size == 3


# --- profile, barred names, benchmark -----------------------------------------


def test_without_a_portfolio_there_is_no_profile_and_eur(db_session) -> None:
    _listings(db_session, "AAA")

    read = optimiser_book(
        db_session, _BANKS, portfolio_id=None, tickers=["AAA"], today=_TODAY
    )

    assert (read.constraint_set, read.profile_note) == (None, None)
    assert (read.book.base_currency, read.barred) == ("EUR", frozenset())
    assert (read.benchmark_prices, read.universe_size) == (None, None)


def test_a_portfolios_profile_and_benchmark_are_read(db_session) -> None:
    portfolio_id = uuid.uuid4()
    closes = _closes(30)
    _listings(db_session, "AAA")
    _listing(db_session, "BENCH", closes)
    _mandate(db_session, portfolio_id, benchmark="BENCH")
    profile = make_constraint_set(portfolio_id)
    _save_profile(db_session, portfolio_id, profile.model_dump(mode="json"))

    read = optimiser_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["AAA"], today=_TODAY
    )

    assert (read.constraint_set, read.profile_note) == (profile, None)
    assert read.benchmark_prices is not None
    assert read.benchmark_prices.iloc[-1] == pytest.approx(closes[_TODAY])
    assert read.barred == frozenset()


def test_an_unreadable_profile_is_said_and_ignored(db_session, caplog) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA")
    _save_profile(db_session, portfolio_id, {"portfolio_id": str(portfolio_id)})

    with caplog.at_level(logging.WARNING, logger="fund.observe_optimise"):
        read = optimiser_book(
            db_session, _BANKS, portfolio_id=portfolio_id, tickers=["AAA"], today=_TODAY
        )

    assert read.constraint_set is None
    assert read.profile_note == (
        "The saved profile cannot be read, so its limits are not applied."
    )
    assert read.book.tickers == ("AAA",)
    assert str(portfolio_id) in caplog.text


def test_names_outside_the_eligible_list_are_barred_and_stay(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA", "BBB")
    _allow(db_session, portfolio_id, "AAA")

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=portfolio_id,
        tickers=["AAA", "BBB"],
        today=_TODAY,
    )

    assert read.barred == {"BBB"}
    assert list(read.book.prices.columns) == ["AAA", "BBB"]


def test_an_eligible_name_in_an_excluded_sector_is_barred(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _company(db_session, "OIL", "Energy")
    _company(db_session, "CHIP", "Technology")
    _allow(db_session, portfolio_id, "OIL", "CHIP")
    excluding = make_constraint_set(portfolio_id).model_copy(
        update={"esg": EsgPolicy(exclusions=(GicsSector.ENERGY,))}
    )
    _save_profile(db_session, portfolio_id, excluding.model_dump(mode="json"))

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=portfolio_id,
        tickers=["OIL", "CHIP"],
        today=_TODAY,
    )

    assert read.barred == {"OIL"}


def _exclude_energy(session: Session, portfolio_id: uuid.UUID) -> None:
    excluding = make_constraint_set(portfolio_id).model_copy(
        update={"esg": EsgPolicy(exclusions=(GicsSector.ENERGY,))}
    )
    _save_profile(session, portfolio_id, excluding.model_dump(mode="json"))


def test_an_exclusion_without_an_eligible_list_marks_that_sector_only(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _company(db_session, "OIL", "Energy")
    _company(db_session, "CHIP", "Technology")
    _mandate(db_session, portfolio_id)
    _exclude_energy(db_session, portfolio_id)

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=portfolio_id,
        tickers=["OIL", "CHIP"],
        today=_TODAY,
    )

    assert read.barred == {"OIL"}
    assert list(read.book.prices.columns) == ["OIL", "CHIP"]


def test_an_exclusion_judges_a_fund_by_its_sector_weights(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _fund(db_session, "CLEAN", {"technology": 1.0})
    _fund(db_session, "OILY", {"energy": 0.4, "technology": 0.6})
    # Without weights nothing shows the fund is clean, as for an eligible one.
    _fund(db_session, "BARE", {})
    _exclude_energy(db_session, portfolio_id)

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=portfolio_id,
        tickers=["CLEAN", "OILY", "BARE"],
        today=_TODAY,
    )

    assert read.barred == {"OILY", "BARE"}


def test_a_restriction_without_an_eligible_list_marks_the_complex_name(
    db_session,
) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "PLAIN")
    _listing(db_session, "NOTE", _closes(30)).instrument_type = "ETC"
    restricted = make_constraint_set(portfolio_id).model_copy(
        update={"universe_filters": UniverseFilters(no_complex=True)}
    )
    _save_profile(db_session, portfolio_id, restricted.model_dump(mode="json"))

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=portfolio_id,
        tickers=["PLAIN", "NOTE"],
        today=_TODAY,
    )

    assert read.barred == {"NOTE"}


def test_a_source_without_names_bars_none(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _exclude_energy(db_session, portfolio_id)

    read = optimiser_book(db_session, _BANKS, portfolio_id=portfolio_id, today=_TODAY)

    assert read.barred == frozenset()


# --- sectors ------------------------------------------------------------------


def test_a_fund_without_sector_data_is_named(db_session) -> None:
    _company(db_session, "AAA", "Consumer Cyclical")
    _fund(db_session, "FUND", {"consumer_cyclical": 0.5, "realestate": 0.25})
    _fund(db_session, "BARE", {})
    # A company without a stored sector is no fund to name.
    _listings(db_session, "PLAIN")

    read = optimiser_book(
        db_session,
        _BANKS,
        portfolio_id=None,
        tickers=["AAA", "FUND", "BARE", "PLAIN"],
        today=_TODAY,
    )

    # The fund's unreported quarter counts in no sector.
    assert read.sector_split == {
        "AAA": {"Consumer Cyclical": 1.0},
        "FUND": {"Consumer Cyclical": 0.5, "Real Estate": 0.25},
    }
    assert read.without_sectors == ("BARE",)


# --- inputs -------------------------------------------------------------------


def test_inputs_use_the_shared_period_without_the_left_out_names(db_session) -> None:
    portfolio_id = uuid.uuid4()
    for ticker, days in (("AAA", 60), ("BBB", 40), ("CCC", 60), ("BENCH", 60)):
        _listings(db_session, ticker, days=days)
    _mandate(db_session, portfolio_id, benchmark="BENCH")
    _run(db_session, portfolio_id, _TODAY, {"AAA": 0.5, "BBB": 0.3, "CCC": 0.1})
    read = optimiser_book(
        db_session,
        LabSource(AnalysisSource.HRP),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )
    view = View(ViewKind.RETURN, Subject("AAA"), Relation.IS, 0.05)

    inputs, period = opt_inputs(
        read, window="max", dropped=frozenset({"BBB"}), views=(view,)
    )

    assert list(inputs.returns.columns) == ["AAA", "CCC"]
    assert (period.days, period.dropped, len(inputs.returns)) == (59, ("BBB",), 59)
    # The left-out weight goes to the rest and the cash share stays.
    assert inputs.current == pytest.approx({"AAA": 0.75, "CCC": 0.15})
    assert inputs.periods == periods_per_year(inputs.returns.index)
    assert inputs.prices is not None
    assert list(inputs.prices.columns) == ["AAA", "CCC"]
    assert inputs.benchmark is not None
    assert inputs.benchmark.index.equals(inputs.returns.index)
    assert inputs.views == (view,)
    assert inputs.sector_split is read.sector_split
    assert inputs.sectors is read.book.sectors
    assert (inputs.constraint_set, inputs.candidate_method) == (None, None)


def test_a_list_has_no_current_weights_and_no_benchmark(db_session) -> None:
    _listings(db_session, "AAA", "BBB")
    read = optimiser_book(
        db_session, _BANKS, portfolio_id=None, tickers=["AAA", "BBB"], today=_TODAY
    )

    inputs, _ = opt_inputs(read, window="max", dropped=_NOTHING_DROPPED, views=())

    assert (inputs.current, inputs.benchmark) == (None, None)


def test_with_no_weighted_name_kept_there_are_no_current_weights(db_session) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA", "BBB")
    _run(db_session, portfolio_id, _TODAY, {"AAA": 1.0, "BBB": 0.0})
    read = optimiser_book(
        db_session,
        LabSource(AnalysisSource.HRP),
        portfolio_id=portfolio_id,
        today=_TODAY,
    )

    inputs, _ = opt_inputs(read, window="max", dropped=frozenset({"AAA"}), views=())

    assert inputs.current is None


def test_a_source_without_prices_gives_empty_inputs(db_session) -> None:
    read = optimiser_book(
        db_session, _BANKS, portfolio_id=None, tickers=["NOPE"], today=_TODAY
    )

    inputs, period = opt_inputs(read, window="1y", dropped=_NOTHING_DROPPED, views=())

    assert (period.days, period.end) == (0, None)
    assert inputs.returns.empty
    assert (inputs.benchmark, inputs.current) == (None, None)


def test_the_inputs_carry_each_names_closes_over_the_window(db_session) -> None:
    for ticker in ("AAA", "BBB", "CCC"):
        _listings(db_session, ticker, days=600)
    _listings(db_session, "NEW", days=60)
    names = ["AAA", "BBB", "CCC", "NEW"]
    read = optimiser_book(
        db_session, _BANKS, portfolio_id=None, tickers=names, today=_TODAY
    )

    whole, _ = opt_inputs(read, window="max", dropped=_NOTHING_DROPPED, views=())
    year, period = opt_inputs(read, window="1y", dropped=_NOTHING_DROPPED, views=())

    assert whole.prices is not None
    assert year.prices is not None
    # Each name keeps its own history, not only the days all names share.
    assert dict(whole.prices.count()) == {"AAA": 600, "BBB": 600, "CCC": 600, "NEW": 60}
    assert year.prices.index[0] >= pd.Timestamp(period.end) - pd.Timedelta(days=365)
    assert year.prices["AAA"].count() < 600
    equal = OptRow(Optimiser.EQUAL_WEIGHT, "Equal weight")
    result = row_result(equal, whole, barred=frozenset())
    assert result.reason is not None
    assert "NEW has only 60 priced days" in result.reason


def test_a_holiday_of_the_benchmarks_market_is_a_flat_day(db_session) -> None:
    portfolio_id = uuid.uuid4()
    calendar = sorted(_closes(30))
    holiday = calendar[10]
    bench = {day: 100.0 + position for position, day in enumerate(calendar)}
    del bench[holiday], bench[_TODAY]
    _listings(db_session, "AAA")
    _listing(db_session, "BENCH", bench)
    _mandate(db_session, portfolio_id, benchmark="BENCH")
    read = optimiser_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["AAA"], today=_TODAY
    )

    inputs, _ = opt_inputs(read, window="max", dropped=_NOTHING_DROPPED, views=())

    assert inputs.benchmark is not None
    assert inputs.benchmark.index.equals(inputs.returns.index)
    assert not inputs.benchmark.isna().any()
    assert inputs.benchmark[pd.Timestamp(holiday)] == 0.0
    assert inputs.benchmark[pd.Timestamp(_TODAY)] == 0.0
    # The day after the holiday carries the whole move since the day before it.
    across = bench[calendar[11]] / bench[calendar[9]] - 1.0
    assert inputs.benchmark[pd.Timestamp(calendar[11])] == pytest.approx(across)


@pytest.mark.parametrize(
    "bench",
    [_closes(10), _closes(40, end=_TODAY - dt.timedelta(days=14))],
    ids=["starts_late", "stopped"],
)
def test_a_benchmark_that_does_not_cover_the_period_gives_no_returns(
    db_session, bench: dict[dt.date, float]
) -> None:
    portfolio_id = uuid.uuid4()
    _listings(db_session, "AAA")
    _listing(db_session, "BENCH", bench)
    _mandate(db_session, portfolio_id, benchmark="BENCH")
    read = optimiser_book(
        db_session, _BANKS, portfolio_id=portfolio_id, tickers=["AAA"], today=_TODAY
    )

    inputs, _ = opt_inputs(read, window="max", dropped=_NOTHING_DROPPED, views=())

    assert read.benchmark_prices is not None
    assert inputs.benchmark is None


def test_importing_observe_optimise_loads_no_skfolio_and_no_agent_stack() -> None:
    code = textwrap.dedent(
        """
        import sys
        import fund.observe_optimise
        banned = ("skfolio", "optimizer", "deepagents", "langgraph", "langchain")
        loaded = [name for name in banned if name in sys.modules]
        assert not loaded, loaded
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)  # noqa: S603
