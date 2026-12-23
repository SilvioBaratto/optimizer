"""Tests for the ``observe`` reads of the ETF screens: HOLD, MIX and the DES facts.

Each read resolves a Yahoo symbol through the ``fund.readers`` price port, asks the ETF
port what kind of instrument it is and reads the content only for an ETF, so the tests
replace the ``fund.readers`` factories with the in-memory fakes of ``_etf_fakes``. A
last group runs the real reader on the SQLite test database to prove the composition.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
from _etf_fakes import (
    FakeEtfReader,
    FakeEtfWorld,
    make_facts,
    make_holdings,
    make_mix,
)
from portopt_db.models import Exchange, Instrument
from portopt_db.models.market_data.etf_metadata import ETFHolding
from portopt_db.ports import EtfReader
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fund import observe, observe_etf, readers

_SESSION = object()
_DELISTED_ON = dt.date(2025, 3, 1)
_LOOKUP = "instrument_for"


@dataclass(frozen=True)
class Subject:
    """One ETF read and how to give it stored content.

    Attributes:
        name: The function's name, for the test id.
        call: Calls the function for a symbol with ``_SESSION``.
        store: Puts content for the instrument into the world and returns it.
        reader_method: The reader method the content comes through.
    """

    name: str
    call: Callable[[str], observe.InstrumentRead[Any]]
    store: Callable[[FakeEtfWorld, uuid.UUID], object]
    reader_method: str


def _store_holdings(world: FakeEtfWorld, instrument_id: uuid.UUID) -> object:
    world.holdings[instrument_id] = content = make_holdings()
    return content


def _store_mix(world: FakeEtfWorld, instrument_id: uuid.UUID) -> object:
    world.mixes[instrument_id] = content = make_mix()
    return content


def _store_facts(world: FakeEtfWorld, instrument_id: uuid.UUID) -> object:
    world.facts[instrument_id] = content = make_facts()
    return content


_SUBJECTS = (
    Subject(
        "instrument_holdings",
        lambda symbol: observe.instrument_holdings(_SESSION, symbol),
        _store_holdings,
        "holdings",
    ),
    Subject(
        "instrument_mix",
        lambda symbol: observe.instrument_mix(_SESSION, symbol),
        _store_mix,
        "mix",
    ),
    Subject(
        "instrument_facts",
        lambda symbol: observe.instrument_facts(_SESSION, symbol),
        _store_facts,
        "facts",
    ),
)

every_read = pytest.mark.parametrize(
    "subject", _SUBJECTS, ids=[subject.name for subject in _SUBJECTS]
)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeEtfWorld:
    """A world whose fakes stand in for the ``fund.readers`` factories."""
    fake_world = FakeEtfWorld()
    fake_world.install(monkeypatch)
    return fake_world


def _add_etf(world: FakeEtfWorld, symbol: str = "VWRL.L", **listing: Any) -> uuid.UUID:
    instrument = world.add_instrument(symbol, name="Vanguard All-World", **listing)
    world.kinds[instrument.id] = "ETF"
    return instrument.id


def test_holdings_of_an_etf_carry_its_type_and_rows(world: FakeEtfWorld) -> None:
    fund = _add_etf(world)
    world.holdings[fund] = make_holdings()

    answer = observe.instrument_holdings(_SESSION, "VWRL.L")

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.name == "Vanguard All-World"
    assert answer.view == observe.EtfRead("ETF", make_holdings())
    assert answer.view is not None and answer.view.linked_other is None


@every_read
def test_an_etf_read_carries_the_stored_content(
    world: FakeEtfWorld, subject: Subject
) -> None:
    content = subject.store(world, _add_etf(world))

    answer = subject.call("VWRL.L")

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.view is not None and answer.view.content == content
    assert world.calls == [
        _LOOKUP,
        "instrument_type",
        subject.reader_method,
        "quote_currency",
    ]


@every_read
def test_a_share_has_no_content_and_reads_none(
    world: FakeEtfWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    answer = subject.call("AAPL")

    assert answer.status is observe.InstrumentStatus.NO_DATA
    assert answer.view == observe.EtfRead("STOCK", None)
    assert subject.reader_method not in world.calls


@every_read
def test_an_etf_with_nothing_stored_keeps_its_type(
    world: FakeEtfWorld, subject: Subject
) -> None:
    _add_etf(world)

    answer = subject.call("VWRL.L")

    assert answer.status is observe.InstrumentStatus.NO_DATA
    assert answer.view == observe.EtfRead("ETF", None)


@every_read
def test_an_unknown_symbol_is_no_instrument(
    world: FakeEtfWorld, subject: Subject
) -> None:
    answer = subject.call("NOPE")

    assert answer.status is observe.InstrumentStatus.NO_INSTRUMENT
    assert answer.view is None
    assert world.calls == [_LOOKUP]


@every_read
def test_a_delisted_etf_still_returns_what_is_stored(
    world: FakeEtfWorld, subject: Subject
) -> None:
    content = subject.store(world, _add_etf(world, delisted_at=_DELISTED_ON))

    answer = subject.call("VWRL.L")

    assert answer.status is observe.InstrumentStatus.DELISTED
    assert answer.delisted_at == _DELISTED_ON
    assert answer.view is not None and answer.view.content == content


@every_read
def test_a_read_error_propagates_unchanged(
    world: FakeEtfWorld, subject: Subject
) -> None:
    _add_etf(world)
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[subject.reader_method] = failure

    with pytest.raises(OperationalError) as caught:
        subject.call("VWRL.L")

    assert caught.value is failure


def test_the_fake_implements_the_reader_port(world: FakeEtfWorld) -> None:
    assert isinstance(FakeEtfReader(world), EtfReader)


@pytest.mark.parametrize(
    "name",
    ["EtfRead", "instrument_facts", "instrument_holdings", "instrument_mix"],
)
def test_the_new_names_are_exported_from_observe(name: str) -> None:
    assert name in observe.__all__
    assert name in observe_etf.__all__
    assert getattr(observe, name) is getattr(observe_etf, name)


def test_the_factory_is_exported_from_readers() -> None:
    assert "etf_reader" in readers.__all__


def _loaded_modules_after(statement: str) -> set[str]:
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        print("\\n".join(sorted(sys.modules)))
        """
    )
    probe_run = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(probe_run.stdout.split())


def test_importing_the_etf_reads_loads_no_database_layer() -> None:
    loaded = _loaded_modules_after("import fund.observe_etf")

    assert not {"sqlalchemy", "fund.readers"} & loaded
    assert not any(name.startswith("portopt_db.repositories") for name in loaded)


def test_calling_the_factory_loads_the_repository_it_needs() -> None:
    loaded = _loaded_modules_after("import fund.readers; fund.readers.etf_reader(None)")

    assert "portopt_db.repositories.instrument_views.etf_reader" in loaded


def test_the_real_reader_composes_for_a_fund_with_one_holding(
    db_session: Session,
) -> None:
    exchange = Exchange(name=f"EX-ETF-{uuid.uuid4().hex[:6]}")
    fund = Instrument(
        ticker="ZZETF",
        short_name="ZZETF",
        exchange=exchange,
        yfinance_ticker="ZZETF",
        instrument_type="ETF",
    )
    db_session.add_all([exchange, fund])
    db_session.flush()
    db_session.add(
        ETFHolding(
            instrument_id=fund.id,
            as_of=dt.date(2026, 12, 11),
            holding_symbol="ZZETF",
            weight=0.05,
        )
    )
    db_session.flush()

    holdings = observe.instrument_holdings(db_session, "ZZETF")
    facts = observe.instrument_facts(db_session, "ZZETF")

    assert holdings.status is observe.InstrumentStatus.OK
    assert holdings.view is not None and holdings.view.content is not None
    assert [row.known for row in holdings.view.content.rows] == [True]
    assert facts.status is observe.InstrumentStatus.NO_DATA
    assert facts.view == observe.EtfRead("ETF", None)
