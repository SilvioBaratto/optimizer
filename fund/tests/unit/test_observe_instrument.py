"""Tests for the ``observe`` reads that feed the DES, FA, ANR and SEC screens.

Each read resolves a Yahoo symbol through the ``fund.readers`` price port, reads one
view through the matching reader port and wraps the answer with a status, so the tests
replace the ``fund.readers`` factories with the in-memory fakes of
``_instrument_fakes`` and check the four statuses of every function. A last group runs
the real readers on the SQLite test database to prove the composition.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from _instrument_fakes import (
    FakeAnalystReader,
    FakeFundamentalsReader,
    FakeInstrumentWorld,
    FakePriceReader,
    FakeProfileReader,
    FakeSecuritySummaryReader,
    make_analysts,
    make_empty_summary,
    make_estimates,
    make_forward_row,
    make_profile,
    make_statement_summary,
    make_statement_table,
    make_summary,
    make_surprise_row,
    make_surprises,
    make_target,
)
from portopt_db.instrument_views import (
    EarningsDateRow,
    EpsRevisionRow,
    EpsTrendRow,
    GrowthRow,
    PeriodKind,
    StatementKind,
)
from portopt_db.models import Exchange, Instrument, TickerProfile
from portopt_db.models.market_data.etf_metadata import ETFHolding
from portopt_db.ports import (
    AnalystReader,
    FundamentalsReader,
    PriceReader,
    ProfileReader,
    SecuritySummaryReader,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fund import observe, readers

_SESSION = object()
_DAY = dt.date(2026, 12, 11)
_DELISTED_ON = dt.date(2025, 3, 1)
_LOOKUP = "instrument_for"
_NO_TREND_FIGURES = (None, None, None, None, None, None)


@dataclass(frozen=True)
class Subject:
    """One observe function and how to give it stored data.

    Attributes:
        name: The function's name, for the test id.
        call: Calls the function for a symbol with ``_SESSION``.
        store: Puts a non-empty answer for the instrument into the world and returns
            what ``InstrumentRead.view`` must then hold.
        reader_method: The reader method the function reads through.
    """

    name: str
    call: Callable[[str], observe.InstrumentRead[Any]]
    store: Callable[[FakeInstrumentWorld, uuid.UUID], object]
    reader_method: str


def _store_summary(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    world.summaries[instrument_id] = summary = make_summary()
    return summary


def _store_profile(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    world.profiles[instrument_id] = profile = make_profile()
    return profile


def _store_overview(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    groups = [
        make_statement_summary(),
        make_statement_summary(period_kind=PeriodKind.QUARTERLY),
    ]
    world.statement_summaries[instrument_id] = groups
    return tuple(groups)


def _store_statement(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    table = make_statement_table()
    group = (instrument_id, StatementKind.INCOME, PeriodKind.ANNUAL)
    world.statement_tables[group] = table
    return table


def _store_estimates(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    world.estimates[instrument_id] = estimates = make_estimates()
    return estimates


def _store_surprises(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    world.surprises[instrument_id] = surprises = make_surprises()
    return surprises


def _store_analysts(world: FakeInstrumentWorld, instrument_id: uuid.UUID) -> object:
    world.analysts[instrument_id] = analysts = make_analysts()
    return analysts


_SUBJECTS = (
    Subject(
        "security_summary",
        lambda symbol: observe.security_summary(_SESSION, symbol),
        _store_summary,
        "summary",
    ),
    Subject(
        "instrument_profile",
        lambda symbol: observe.instrument_profile(_SESSION, symbol),
        _store_profile,
        "profile",
    ),
    Subject(
        "statement_overview",
        lambda symbol: observe.statement_overview(_SESSION, symbol),
        _store_overview,
        "statement_summaries",
    ),
    Subject(
        "instrument_statement",
        lambda symbol: observe.instrument_statement(
            _SESSION, symbol, StatementKind.INCOME, PeriodKind.ANNUAL
        ),
        _store_statement,
        "statement_table",
    ),
    Subject(
        "instrument_estimates",
        lambda symbol: observe.instrument_estimates(_SESSION, symbol),
        _store_estimates,
        "estimates",
    ),
    Subject(
        "instrument_surprises",
        lambda symbol: observe.instrument_surprises(_SESSION, symbol),
        _store_surprises,
        "surprises",
    ),
    Subject(
        "instrument_analysts",
        lambda symbol: observe.instrument_analysts(_SESSION, symbol),
        _store_analysts,
        "analysts",
    ),
)

every_function = pytest.mark.parametrize(
    "subject", _SUBJECTS, ids=[subject.name for subject in _SUBJECTS]
)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeInstrumentWorld:
    """A world whose fakes stand in for the ``fund.readers`` factories."""
    fake_world = FakeInstrumentWorld()
    fake_world.install(monkeypatch)
    return fake_world


@every_function
def test_stored_data_is_ok_with_the_name_and_quote_currency(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL", name="Apple", currency="USD")
    expected = subject.store(world, instrument.id)

    result = subject.call("AAPL")

    assert result.status is observe.InstrumentStatus.OK
    assert result.symbol == "AAPL"
    assert result.quote_currency == "USD"
    assert result.delisted_at is None
    assert result.view == expected
    assert result.name in {"Apple", "Apple Inc."}


@every_function
def test_an_unknown_symbol_is_no_instrument_and_reads_nothing_else(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    result = subject.call("NOPE")

    assert result == observe.InstrumentRead(
        symbol="NOPE",
        status=observe.InstrumentStatus.NO_INSTRUMENT,
        name=None,
        quote_currency=None,
        delisted_at=None,
        view=None,
    )
    assert world.calls == [_LOOKUP]


@every_function
def test_a_lower_case_symbol_is_unknown_and_never_reaches_the_readers(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    result = subject.call("aapl")

    assert result.status is observe.InstrumentStatus.NO_INSTRUMENT
    assert result.view is None
    assert result.symbol == "aapl"
    assert world.calls == [_LOOKUP]


@every_function
def test_a_listing_with_nothing_stored_is_no_data_with_its_name_and_currency(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    world.add_instrument("AAPL", name="Apple", currency="GBp")

    result = subject.call("AAPL")

    assert result.status is observe.InstrumentStatus.NO_DATA
    assert result.view is None
    assert result.name == "Apple"
    assert result.quote_currency == "GBp"


@every_function
def test_a_delisted_listing_still_returns_what_is_stored(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("OLD", delisted_at=_DELISTED_ON)
    expected = subject.store(world, instrument.id)

    result = subject.call("OLD")

    assert result.status is observe.InstrumentStatus.DELISTED
    assert result.delisted_at == _DELISTED_ON
    assert result.view == expected
    assert result.quote_currency == "USD"


@every_function
def test_a_delisted_listing_with_nothing_stored_is_delisted_without_data(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    world.add_instrument("OLD", delisted_at=_DELISTED_ON)

    result = subject.call("OLD")

    assert result.status is observe.InstrumentStatus.DELISTED
    assert result.view is None
    assert result.delisted_at == _DELISTED_ON


@every_function
def test_a_missing_profile_currency_is_none_not_a_failure(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("FUND", currency=None)
    subject.store(world, instrument.id)

    result = subject.call("FUND")

    assert result.status is observe.InstrumentStatus.OK
    assert result.quote_currency is None


@every_function
def test_a_read_error_propagates_unchanged(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    world.add_instrument("AAPL")
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[subject.reader_method] = failure

    with pytest.raises(OperationalError) as caught:
        subject.call("AAPL")

    assert caught.value is failure


@every_function
def test_a_failing_symbol_lookup_propagates_unchanged(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[_LOOKUP] = failure

    with pytest.raises(OperationalError) as caught:
        subject.call("AAPL")

    assert caught.value is failure


@every_function
def test_every_reader_is_built_over_the_callers_session(
    world: FakeInstrumentWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    subject.call("AAPL")

    assert world.sessions
    assert all(session is _SESSION for session in world.sessions)


def test_the_profile_name_wins_over_the_listing_name(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL", name="Apple")
    world.profiles[instrument.id] = make_profile(name="Apple Inc.")

    assert observe.instrument_profile(_SESSION, "AAPL").name == "Apple Inc."


def test_a_profile_without_a_name_keeps_the_listing_name(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL", name="Apple")
    world.profiles[instrument.id] = make_profile(name=None)

    assert observe.instrument_profile(_SESSION, "AAPL").name == "Apple"


def test_a_statement_group_is_looked_up_by_kind_and_period_kind(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    _store_statement(world, instrument.id)

    quarterly = observe.instrument_statement(
        _SESSION, "AAPL", StatementKind.INCOME, PeriodKind.QUARTERLY
    )
    balance = observe.instrument_statement(
        _SESSION, "AAPL", StatementKind.BALANCE, PeriodKind.ANNUAL
    )

    assert quarterly.status is observe.InstrumentStatus.NO_DATA
    assert balance.status is observe.InstrumentStatus.NO_DATA


@pytest.mark.parametrize(
    "stored",
    [
        {"profile_updated_at": dt.datetime(2026, 12, 12, 7, 0)},
        {"statements": (make_statement_summary(),)},
        {"estimates_updated_at": dt.datetime(2026, 12, 12, 7, 0)},
        {"analyst_count": 12},
        {"recommendations_updated_at": dt.datetime(2026, 12, 12, 7, 0)},
        {"actions_total": 3},
        {"target_updated_at": dt.datetime(2026, 12, 12, 7, 0)},
    ],
    ids=[
        "profile",
        "statements",
        "estimates",
        "analyst_count",
        "recommendations",
        "actions",
        "target",
    ],
)
def test_a_summary_with_any_one_domain_stored_is_ok(
    world: FakeInstrumentWorld, stored: dict[str, Any]
) -> None:
    instrument = world.add_instrument("AAPL")
    world.summaries[instrument.id] = dataclasses.replace(make_empty_summary(), **stored)

    assert observe.security_summary(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.OK
    )


_STORED_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_STORED_DAY = dt.date(2026, 12, 12)


@pytest.mark.parametrize(
    "stored",
    [
        {"holders_updated_at": _STORED_STAMP},
        {"insiders_updated_at": _STORED_STAMP},
        {"insider_transactions": 4},
        {"options_as_of": _STORED_DAY},
        {"options_expiries": 2},
        {"filings_total": 7},
        {"filings_newest": _STORED_DAY},
        {"news_total": 5},
        {"news_fetched_at": _STORED_STAMP},
        {"news_newest": _STORED_STAMP},
        {"events_updated_at": _STORED_STAMP},
        {"dividends_total": 3},
        {"next_earnings": _STORED_DAY},
        {"holdings_count": 10},
        {"holdings_updated_at": _STORED_STAMP},
        {"mix_updated_at": _STORED_STAMP},
    ],
    ids=lambda stored: next(iter(stored)),
)
def test_a_listing_with_only_one_stored_data_domain_still_shows_the_hub(
    world: FakeInstrumentWorld, stored: dict[str, Any]
) -> None:
    instrument = world.add_instrument("AAPL")
    world.summaries[instrument.id] = dataclasses.replace(make_empty_summary(), **stored)

    summary_read = observe.security_summary(_SESSION, "AAPL")

    assert summary_read.status is observe.InstrumentStatus.OK
    assert summary_read.view is not None


def test_a_summary_of_nothing_stored_is_no_data(world: FakeInstrumentWorld) -> None:
    instrument = world.add_instrument("AAPL")
    world.summaries[instrument.id] = make_empty_summary()

    result = observe.security_summary(_SESSION, "AAPL")

    assert result.status is observe.InstrumentStatus.NO_DATA
    assert result.view is None


def test_the_type_of_a_listing_is_not_stored_data(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    world.summaries[instrument.id] = dataclasses.replace(
        make_empty_summary(), instrument_type="STOCK"
    )

    result = observe.security_summary(_SESSION, "AAPL")

    assert result.status is observe.InstrumentStatus.NO_DATA


def test_an_etf_with_only_holdings_is_not_no_data(db_session: Session) -> None:
    fund = _listing(db_session, "CSPX.L", name="iShares Core S&P 500")
    fund.instrument_type = "ETF"
    db_session.add(ETFHolding(instrument_id=fund.id, as_of=_DAY, holding_symbol="AAPL"))
    db_session.flush()

    result = observe.security_summary(db_session, "CSPX.L")

    assert result.status is observe.InstrumentStatus.OK
    assert result.view is not None
    assert (result.view.instrument_type, result.view.holdings_count) == ("ETF", 1)


@pytest.mark.parametrize(
    "stored",
    [
        {"earnings": (make_forward_row(),)},
        {"revenue": (make_forward_row(),)},
        {"growth": (GrowthRow("0y", Decimal("0.12"), Decimal("0.08")),)},
        {"eps_trend": (EpsTrendRow("0y", *_NO_TREND_FIGURES),)},
        {"revisions": (EpsRevisionRow("0y", 1, 2, 0, 0),)},
    ],
    ids=["earnings", "revenue", "growth", "eps_trend", "revisions"],
)
def test_estimates_with_any_one_table_stored_are_ok(
    world: FakeInstrumentWorld, stored: dict[str, Any]
) -> None:
    instrument = world.add_instrument("AAPL")
    empty: dict[str, Any] = {
        "earnings": (),
        "revenue": (),
        "growth": (),
        "eps_trend": (),
        "revisions": (),
    }
    world.estimates[instrument.id] = make_estimates(**{**empty, **stored})

    assert observe.instrument_estimates(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.OK
    )


def test_estimates_with_every_table_empty_are_no_data_even_with_a_stamp(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    world.estimates[instrument.id] = make_estimates(earnings=())

    result = observe.instrument_estimates(_SESSION, "AAPL")

    assert result.status is observe.InstrumentStatus.NO_DATA
    assert result.view is None


@pytest.mark.parametrize(
    "stored",
    [
        {"history": (make_surprise_row(),), "dates": ()},
        {"history": (), "dates": (EarningsDateRow(_DAY, Decimal("1.5"), None, None),)},
    ],
    ids=["history_only", "dates_only"],
)
def test_surprises_with_either_list_stored_are_ok(
    world: FakeInstrumentWorld, stored: dict[str, Any]
) -> None:
    instrument = world.add_instrument("AAPL")
    world.surprises[instrument.id] = make_surprises(**stored)

    assert observe.instrument_surprises(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.OK
    )


def test_surprises_with_both_lists_empty_are_no_data(
    world: FakeInstrumentWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    world.surprises[instrument.id] = make_surprises(history=(), dates=())

    assert observe.instrument_surprises(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.NO_DATA
    )


@pytest.mark.parametrize(
    "stored",
    [
        {"recommendations": make_analysts().recommendations},
        {"target": make_target()},
        {"actions": make_analysts().actions, "actions_total": 1},
    ],
    ids=["ratings_only", "target_only", "actions_only"],
)
def test_analysts_with_any_one_part_stored_are_ok(
    world: FakeInstrumentWorld, stored: dict[str, Any]
) -> None:
    instrument = world.add_instrument("AAPL")
    world.analysts[instrument.id] = make_analysts(
        **{"recommendations": (), "target": None, "actions": (), **stored}
    )

    assert observe.instrument_analysts(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.OK
    )


def test_a_stock_with_no_analyst_rows_is_no_data(world: FakeInstrumentWorld) -> None:
    instrument = world.add_instrument("AAPL")
    world.analysts[instrument.id] = make_analysts(
        recommendations=(), target=None, actions=(), actions_total=0
    )

    result = observe.instrument_analysts(_SESSION, "AAPL")

    assert result.status is observe.InstrumentStatus.NO_DATA
    assert result.view is None


def test_an_etf_has_a_profile_but_no_statements(world: FakeInstrumentWorld) -> None:
    instrument = world.add_instrument("SPY", name="SPDR S&P 500")
    world.profiles[instrument.id] = make_profile(instrument_type="ETF", sector=None)

    assert observe.instrument_profile(_SESSION, "SPY").status is (
        observe.InstrumentStatus.OK
    )
    assert observe.statement_overview(_SESSION, "SPY").status is (
        observe.InstrumentStatus.NO_DATA
    )


def test_the_fakes_implement_the_reader_ports(world: FakeInstrumentWorld) -> None:
    assert isinstance(FakePriceReader(world), PriceReader)
    assert isinstance(FakeProfileReader(world), ProfileReader)
    assert isinstance(FakeFundamentalsReader(world), FundamentalsReader)
    assert isinstance(FakeAnalystReader(world), AnalystReader)
    assert isinstance(FakeSecuritySummaryReader(world), SecuritySummaryReader)


def _loaded_modules_after(statement: str) -> set[str]:
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        print("\\n".join(sorted(sys.modules)))
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(result.stdout.split())


@pytest.mark.parametrize("statement", ["import fund.observe", "import fund.readers"])
def test_importing_does_not_load_the_instrument_view_repositories(
    statement: str,
) -> None:
    loaded = _loaded_modules_after(statement)

    assert not any(
        name.startswith("portopt_db.repositories.instrument_views") for name in loaded
    )


def test_calling_a_read_loads_the_repository_it_needs() -> None:
    loaded = _loaded_modules_after(
        "import fund.readers; fund.readers.analyst_reader(None)"
    )

    assert "portopt_db.repositories.instrument_views.analyst_reader" in loaded


def test_the_new_names_are_exported() -> None:
    for name in (
        "InstrumentRead",
        "InstrumentStatus",
        "instrument_analysts",
        "instrument_estimates",
        "instrument_profile",
        "instrument_statement",
        "instrument_surprises",
        "security_summary",
        "statement_overview",
    ):
        assert name in observe.__all__
    for name in (
        "analyst_reader",
        "fundamentals_reader",
        "profile_reader",
        "security_summary_reader",
    ):
        assert name in readers.__all__


def test_the_factories_return_the_read_only_repositories(db_session: Session) -> None:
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

    assert isinstance(readers.profile_reader(db_session), ProfileReadRepository)
    assert isinstance(
        readers.fundamentals_reader(db_session), FundamentalsReadRepository
    )
    assert isinstance(readers.analyst_reader(db_session), AnalystReadRepository)
    assert isinstance(
        readers.security_summary_reader(db_session), SecuritySummaryReadRepository
    )


def _listing(db_session: Session, symbol: str, *, name: str) -> Instrument:
    exchange = Exchange(name=f"EX-{symbol}-{uuid.uuid4().hex[:6]}")
    db_session.add(exchange)
    db_session.flush()
    instrument = Instrument(
        ticker=symbol,
        short_name=symbol,
        name=name,
        exchange=exchange,
        yfinance_ticker=symbol,
    )
    db_session.add(instrument)
    db_session.flush()
    return instrument


def test_the_real_readers_compose_for_a_fund_with_a_profile_only(
    db_session: Session,
) -> None:
    instrument = _listing(db_session, "VWRL.L", name="Vanguard FTSE All-World")
    db_session.add(
        TickerProfile(
            instrument_id=instrument.id,
            symbol="VWRL.L",
            long_name="Vanguard FTSE All-World UCITS ETF",
            currency="GBp",
        )
    )
    db_session.flush()

    profile = observe.instrument_profile(db_session, "VWRL.L")
    overview = observe.statement_overview(db_session, "VWRL.L")
    analysts = observe.instrument_analysts(db_session, "VWRL.L")
    summary = observe.security_summary(db_session, "VWRL.L")

    assert profile.status is observe.InstrumentStatus.OK
    assert profile.quote_currency == "GBp"
    assert profile.name == "Vanguard FTSE All-World UCITS ETF"
    assert overview.status is observe.InstrumentStatus.NO_DATA
    assert analysts.status is observe.InstrumentStatus.NO_DATA
    assert summary.status is observe.InstrumentStatus.OK
    assert summary.view is not None
    assert summary.view.profile_updated_at is not None
    assert observe.instrument_profile(db_session, "vwrl.l").status is (
        observe.InstrumentStatus.NO_INSTRUMENT
    )
