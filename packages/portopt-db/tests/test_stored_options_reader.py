"""Tests for ``OptionsReadRepository``, the reader behind the OMON options screen.

The reader finds an instrument's newest snapshot, lists its expiries with contract
counts and returns the contracts of the nearest expiry; one more read returns the
contracts of a chosen expiry, cut at a fixed limit. It runs on the in-memory SQLite
database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import OptionContract as StoredContract
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import OptionsReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.options_reader import (
    OptionsReadRepository,
)
from portopt_db.stored_views import (
    OPTIONS_EXPIRY_LIMIT,
    ExpiryCount,
    OptionContract,
    OptionsExpiryView,
    OptionsView,
)

_AS_OF = dt.date(2026, 12, 10)
_EXPIRY = dt.date(2026, 12, 18)
_SEEDED_EXPIRIES = 24
_SEEDED_STRIKES = OPTIONS_EXPIRY_LIMIT // 2 + 25
_BASE_STRIKE = 100


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _contract(
    instrument: Instrument,
    expiry: dt.date,
    strike: int | Decimal,
    option_type: str = "call",
    *,
    as_of: dt.date = _AS_OF,
    **fields: object,
) -> StoredContract:
    symbol = f"{expiry:%y%m%d}-{option_type}-{strike}-{as_of:%y%m%d}"
    fields.setdefault("contract_symbol", symbol)
    return StoredContract(
        instrument_id=instrument.id,
        as_of=as_of,
        expiry=expiry,
        option_type=option_type,
        strike=strike,
        **fields,
    )


def _pair(instrument: Instrument, expiry: dt.date) -> list[StoredContract]:
    """Build one call and one put at the base strike of ``expiry``."""
    return [
        _contract(instrument, expiry, _BASE_STRIKE, "call"),
        _contract(instrument, expiry, _BASE_STRIKE, "put"),
    ]


def _ladder(
    instrument: Instrument, expiry: dt.date, strikes: int
) -> list[StoredContract]:
    """Build a put and a call at each of ``strikes`` consecutive strikes."""
    return [
        _contract(instrument, expiry, _BASE_STRIKE + step, option_type)
        for step in range(strikes)
        for option_type in ("put", "call")
    ]


def _seed(session: Session, *rows: StoredContract) -> None:
    session.add_all(rows)
    session.flush()


def _read(session: Session, instrument: Instrument) -> OptionsView:
    return OptionsReadRepository(session).options(instrument.id)


def _read_expiry(
    session: Session,
    instrument: Instrument,
    expiry: dt.date = _EXPIRY,
    as_of: dt.date = _AS_OF,
) -> OptionsExpiryView:
    return OptionsReadRepository(session).expiry(instrument.id, as_of, expiry)


def _expiries(offsets: list[int]) -> list[dt.date]:
    """Return the dates ``offsets`` days from the snapshot date."""
    return [_AS_OF + dt.timedelta(days=offset) for offset in offsets]


def test_repository_implements_the_options_port(db_session: Session) -> None:
    assert isinstance(OptionsReadRepository(db_session), OptionsReader)


def test_an_instrument_with_no_options_gets_the_empty_view(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == OptionsView(None, (), None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    view = OptionsReadRepository(db_session).options(uuid.uuid4())

    assert view == OptionsView(None, (), None)


def test_the_first_expiry_is_the_nearest_one_on_or_after_the_snapshot_date(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    before, nearest, later = _expiries([-6, 8, 15])
    _seed(
        db_session,
        *_pair(instrument, before),
        *_pair(instrument, later),
        *_pair(instrument, nearest),
    )

    view = _read(db_session, instrument)

    assert view.as_of == _AS_OF
    assert [entry.expiry for entry in view.expiries] == [before, nearest, later]
    assert view.first is not None
    assert view.first.expiry == nearest
    assert view.first.as_of == _AS_OF


def test_an_expiry_on_the_snapshot_date_counts_as_on_or_after(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    (earlier,) = _expiries([-3])
    _seed(
        db_session,
        *_pair(instrument, earlier),
        *_pair(instrument, _AS_OF),
        *_pair(instrument, _EXPIRY),
    )

    view = _read(db_session, instrument)

    assert view.first is not None
    assert view.first.expiry == _AS_OF


def test_when_every_expiry_has_passed_the_first_is_the_smallest(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    oldest, middle, newest = _expiries([-20, -10, -2])
    _seed(
        db_session,
        *_pair(instrument, newest),
        *_pair(instrument, oldest),
        *_pair(instrument, middle),
    )

    view = _read(db_session, instrument)

    assert view.first is not None
    assert view.first.expiry == oldest


def test_many_expiries_are_all_listed_but_only_the_nearest_holds_contracts(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    dates = _expiries([7 * (week + 1) for week in range(_SEEDED_EXPIRIES)])
    _seed(
        db_session,
        *[contract for date in reversed(dates) for contract in _pair(instrument, date)],
    )

    view = _read(db_session, instrument)

    assert view.expiries == tuple(ExpiryCount(date, 2) for date in dates)
    assert view.first is not None
    assert view.first.expiry == dates[0]
    assert len(view.first.contracts) == 2


def test_only_the_newest_snapshot_is_listed(db_session: Session) -> None:
    instrument = _instrument(db_session)
    older = _AS_OF - dt.timedelta(days=7)
    (stale_expiry,) = _expiries([2])
    _seed(
        db_session,
        _contract(instrument, stale_expiry, _BASE_STRIKE, as_of=older),
        _contract(instrument, stale_expiry, _BASE_STRIKE + 5, as_of=older),
        *_pair(instrument, _EXPIRY),
    )

    view = _read(db_session, instrument)

    assert view.as_of == _AS_OF
    assert view.expiries == (ExpiryCount(_EXPIRY, 2),)
    assert view.first is not None
    assert {contract.contract_symbol for contract in view.first.contracts} == {
        f"{_EXPIRY:%y%m%d}-call-{_BASE_STRIKE}-{_AS_OF:%y%m%d}",
        f"{_EXPIRY:%y%m%d}-put-{_BASE_STRIKE}-{_AS_OF:%y%m%d}",
    }


def test_the_expiry_count_is_uncapped_while_the_first_expiry_is_cut(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_ladder(instrument, _EXPIRY, _SEEDED_STRIKES))

    view = _read(db_session, instrument)

    assert view.expiries == (ExpiryCount(_EXPIRY, 2 * _SEEDED_STRIKES),)
    assert view.first is not None
    assert len(view.first.contracts) == OPTIONS_EXPIRY_LIMIT == 1_000


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, *_pair(other, _EXPIRY))

    assert _read(db_session, mine) == OptionsView(None, (), None)


def test_two_instruments_each_read_their_own_snapshot(db_session: Session) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    (soon,) = _expiries([3])
    newer = _AS_OF + dt.timedelta(days=1)
    _seed(
        db_session,
        *_pair(first, _EXPIRY),
        _contract(second, soon, _BASE_STRIKE, as_of=newer),
    )

    assert _read(db_session, first).as_of == _AS_OF
    assert _read(db_session, second).as_of == newer


def test_the_contracts_of_an_expiry_are_ordered_by_strike_then_type(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _contract(instrument, _EXPIRY, 110, "put"),
        _contract(instrument, _EXPIRY, 100, "put"),
        _contract(instrument, _EXPIRY, 110, "call"),
        _contract(instrument, _EXPIRY, 100, "call"),
    )

    view = _read_expiry(db_session, instrument)

    assert [(row.strike, row.option_type) for row in view.contracts] == [
        (Decimal(100), "call"),
        (Decimal(100), "put"),
        (Decimal(110), "call"),
        (Decimal(110), "put"),
    ]
    assert (view.as_of, view.expiry) == (_AS_OF, _EXPIRY)


def test_contracts_that_share_strike_and_type_are_ordered_by_symbol(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _contract(instrument, _EXPIRY, 100, contract_symbol="AAPL2B"),
        _contract(instrument, _EXPIRY, 100, contract_symbol="AAPL1A"),
    )

    view = _read_expiry(db_session, instrument)

    assert [row.contract_symbol for row in view.contracts] == ["AAPL1A", "AAPL2B"]


def test_a_chosen_expiry_is_cut_at_the_limit_keeping_the_lowest_strikes(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_ladder(instrument, _EXPIRY, _SEEDED_STRIKES))

    view = _read_expiry(db_session, instrument)

    assert len(view.contracts) == OPTIONS_EXPIRY_LIMIT
    assert view.contracts[0].strike == Decimal(_BASE_STRIKE)
    last_kept_strike = _BASE_STRIKE + OPTIONS_EXPIRY_LIMIT // 2 - 1
    assert view.contracts[-1].strike == Decimal(last_kept_strike)
    assert view.contracts[-1].option_type == "put"


@pytest.mark.parametrize(
    ("strikes", "returned"),
    [
        pytest.param(
            OPTIONS_EXPIRY_LIMIT // 2 - 1,
            OPTIONS_EXPIRY_LIMIT - 2,
            id="one-strike-below-the-limit",
        ),
        pytest.param(
            OPTIONS_EXPIRY_LIMIT // 2, OPTIONS_EXPIRY_LIMIT, id="at-the-limit"
        ),
        pytest.param(
            OPTIONS_EXPIRY_LIMIT // 2 + 1,
            OPTIONS_EXPIRY_LIMIT,
            id="one-strike-above-the-limit",
        ),
    ],
)
def test_the_expiry_limit_boundary_is_exact(
    db_session: Session, strikes: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_ladder(instrument, _EXPIRY, strikes))

    assert len(_read_expiry(db_session, instrument).contracts) == returned


def test_a_chosen_expiry_ignores_other_snapshots_expiries_and_instruments(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    older = _AS_OF - dt.timedelta(days=7)
    (another_expiry,) = _expiries([14])
    _seed(
        db_session,
        _contract(instrument, _EXPIRY, 100),
        _contract(instrument, _EXPIRY, 101, as_of=older),
        _contract(instrument, another_expiry, 102),
        _contract(other, _EXPIRY, 103),
    )

    view = _read_expiry(db_session, instrument)

    assert [row.strike for row in view.contracts] == [Decimal(100)]


def test_a_chosen_expiry_with_nothing_stored_is_an_empty_view(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read_expiry(db_session, instrument) == OptionsExpiryView(
        _AS_OF, _EXPIRY, ()
    )


def test_a_contract_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _contract(
            instrument,
            _EXPIRY,
            Decimal("102.5"),
            "put",
            bid=Decimal("1.25"),
            ask=Decimal("1.35"),
            last_price=Decimal("1.3"),
            volume=420,
            open_interest=1_500,
            implied_volatility=Decimal("13.875"),
            in_the_money=True,
            contract_symbol="AAPL261218P00102500",
        ),
    )

    (row,) = _read_expiry(db_session, instrument).contracts

    assert row == OptionContract(
        strike=Decimal("102.5"),
        option_type="put",
        bid=Decimal("1.25"),
        ask=Decimal("1.35"),
        last_price=Decimal("1.3"),
        volume=420,
        open_interest=1_500,
        implied_volatility=Decimal("13.875"),
        in_the_money=True,
        contract_symbol="AAPL261218P00102500",
    )


def test_a_contract_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _contract(instrument, _EXPIRY, 100))

    (row,) = _read_expiry(db_session, instrument).contracts

    assert (row.bid, row.ask, row.last_price) == (None, None, None)
    assert (row.volume, row.open_interest) == (None, None)
    assert (row.implied_volatility, row.in_the_money) == (None, None)


def test_the_listing_read_returns_the_same_contracts_as_the_expiry_read(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _contract(instrument, _EXPIRY, 100, bid=Decimal("2.5"), in_the_money=False),
    )

    first = _read(db_session, instrument).first

    assert first is not None
    assert first == _read_expiry(db_session, instrument)
    assert first.contracts[0].bid == Decimal("2.5")
    assert first.contracts[0].in_the_money is False


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )
    repository = OptionsReadRepository(db_session)

    repository.options(uuid.uuid4())
    repository.expiry(uuid.uuid4(), _AS_OF, _EXPIRY)

    assert calls == [(db_session, READ_TIMEOUT_MS)] * 2


class _FailingSession:
    """A session whose every statement fails like a lost connection."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    def rollback(self) -> None:
        self.rollbacks += 1


def test_a_database_error_in_the_listing_rolls_back_and_propagates() -> None:
    session = _FailingSession()

    with pytest.raises(OperationalError):
        OptionsReadRepository(cast(Session, session)).options(uuid.uuid4())

    assert session.rollbacks == 1


def test_a_database_error_in_the_expiry_read_rolls_back_and_propagates() -> None:
    session = _FailingSession()

    with pytest.raises(OperationalError):
        OptionsReadRepository(cast(Session, session)).expiry(
            uuid.uuid4(), _AS_OF, _EXPIRY
        )

    assert session.rollbacks == 1
