"""Tests for ``observe.price_series`` and ``observe.benchmark_symbol``.

The reads feed the GP price chart: one listing's stored daily bars, oldest first, and
the benchmark symbol of a portfolio's mandate. Bars live in ``price_history`` and the
lookup goes through the ``fund.readers`` price port.
"""

from __future__ import annotations

import uuid
from datetime import date, timedelta
from decimal import Decimal

import pytest
from portopt_db.models import Exchange, Instrument, PriceHistory
from sqlalchemy.orm import Session

from fund import observe
from fund.audit.mandate_repository import MandateRepository
from fund.schemas.mandate import PortfolioMandate, RunTriggers

# Letter-bearing ids: an all-digit hex id is stored as REAL by the SQLite test engine.
_PID_WITH_BENCHMARK = uuid.UUID("bbbb1111-2222-3333-4444-555566667777")
_PID_WITHOUT_BENCHMARK = uuid.UUID("bbbb2222-2222-3333-4444-555566667777")
_PID_EMPTY_BENCHMARK = uuid.UUID("bbbb3333-2222-3333-4444-555566667777")
_PID_UNMANDATED = uuid.UUID("bbbb4444-2222-3333-4444-555566667777")

_TODAY = date(2026, 12, 7)


def _listing(
    db_session: Session,
    symbol: str = "AAPL",
    *,
    name: str | None = "Apple Inc",
    delisted_at: date | None = None,
) -> Instrument:
    exchange = Exchange(name=f"EX-{symbol}-{uuid.uuid4().hex[:6]}")
    db_session.add(exchange)
    db_session.flush()
    instrument = Instrument(
        ticker=symbol,
        short_name=symbol,
        name=name,
        exchange=exchange,
        yfinance_ticker=symbol,
        delisted_at=delisted_at,
    )
    db_session.add(instrument)
    db_session.flush()
    return instrument


def _bar(
    instrument: Instrument,
    day: date,
    close: str | None,
    *,
    open_: str | None = None,
    high: str | None = None,
    low: str | None = None,
    volume: int | None = None,
    price_unit: str | None = "USD",
) -> PriceHistory:
    def _decimal(value: str | None) -> Decimal | None:
        return None if value is None else Decimal(value)

    return PriceHistory(
        instrument_id=instrument.id,
        date=day,
        open=_decimal(open_),
        high=_decimal(high),
        low=_decimal(low),
        close=_decimal(close),
        volume=volume,
        price_unit=price_unit,
    )


def _mandate(portfolio_id: uuid.UUID, benchmark: str | None) -> PortfolioMandate:
    return PortfolioMandate(
        portfolio_id=str(portfolio_id),
        capital=Decimal("250000"),
        base_currency="EUR",
        drift_l1_threshold=0.15,
        triggers=RunTriggers(cron=True, drift=False),
        benchmark=benchmark,
    )


def test_price_series_returns_ascending_bars_with_unit_and_asof(
    db_session: Session,
) -> None:
    instrument = _listing(db_session)
    db_session.add_all(
        [
            _bar(
                instrument,
                date(2026, 12, 3),
                "12",
                open_="11",
                high="13",
                low="10",
                volume=300,
            ),
            _bar(
                instrument,
                date(2026, 12, 1),
                "10",
                open_="9",
                high="11",
                low="8",
                volume=100,
            ),
            _bar(
                instrument,
                date(2026, 12, 2),
                "11",
                open_="10",
                high="12",
                low="9",
                volume=200,
            ),
        ]
    )
    db_session.flush()

    series = observe.price_series(db_session, "AAPL", today=_TODAY)

    assert series.symbol == "AAPL"
    assert series.name == "Apple Inc"
    assert series.status == "ok"
    assert series.price_unit == "USD"
    assert series.asof == date(2026, 12, 3)
    assert series.dates == (date(2026, 12, 1), date(2026, 12, 2), date(2026, 12, 3))
    assert series.open == (9.0, 10.0, 11.0)
    assert series.high == (11.0, 12.0, 13.0)
    assert series.low == (8.0, 9.0, 10.0)
    assert series.close == (10.0, 11.0, 12.0)
    assert series.volume == (100, 200, 300)


def test_unknown_symbol_is_no_instrument(db_session: Session) -> None:
    series = observe.price_series(db_session, "NOPE", today=_TODAY)

    assert series.symbol == "NOPE"
    assert series.status == "no_instrument"
    assert series.name is None
    assert series.price_unit is None
    assert series.asof is None
    assert series.dates == ()
    assert series.close == ()


def test_instrument_without_bars_is_no_bars(db_session: Session) -> None:
    _listing(db_session)

    series = observe.price_series(db_session, "AAPL", today=_TODAY)

    assert series.status == "no_bars"
    assert series.name == "Apple Inc"
    assert series.asof is None
    assert series.dates == ()


def test_delisted_listing_keeps_its_bars_and_says_so(db_session: Session) -> None:
    instrument = _listing(db_session, "OLDCO", delisted_at=date(2026, 6, 1))
    db_session.add_all(
        [
            _bar(instrument, date(2026, 5, 29), "4"),
            _bar(instrument, date(2026, 6, 1), "3"),
        ]
    )
    db_session.flush()

    series = observe.price_series(db_session, "OLDCO", today=_TODAY)

    assert series.status == "delisted"
    assert series.dates == (date(2026, 5, 29), date(2026, 6, 1))
    assert series.close == (4.0, 3.0)
    assert series.asof == date(2026, 6, 1)


def test_delisted_listing_without_bars_in_the_window_is_still_delisted(
    db_session: Session,
) -> None:
    instrument = _listing(db_session, "ANCIENT", delisted_at=date(2015, 1, 1))
    db_session.add(_bar(instrument, date(2015, 1, 1), "2"))
    db_session.flush()

    series = observe.price_series(db_session, "ANCIENT", years=5, today=_TODAY)

    assert series.status == "delisted"
    assert series.dates == ()


def test_incomplete_bars_keep_none_not_zero(db_session: Session) -> None:
    instrument = _listing(db_session)
    db_session.add_all(
        [
            _bar(instrument, date(2026, 12, 1), "10", volume=None),
            _bar(instrument, date(2026, 12, 2), None, open_="10", high="12", low="9"),
        ]
    )
    db_session.flush()

    series = observe.price_series(db_session, "AAPL", today=_TODAY)

    assert series.open == (None, 10.0)
    assert series.high == (None, 12.0)
    assert series.low == (None, 9.0)
    assert series.close == (10.0, None)
    assert series.volume == (None, None)


def test_minor_unit_is_kept_as_stored(db_session: Session) -> None:
    instrument = _listing(db_session, "VOD.L", name="Vodafone")
    db_session.add_all(
        [
            _bar(instrument, date(2026, 12, 1), "1234.5", price_unit="GBp"),
            _bar(instrument, date(2026, 12, 2), "1250", price_unit="GBp"),
        ]
    )
    db_session.flush()

    series = observe.price_series(db_session, "VOD.L", today=_TODAY)

    assert series.price_unit == "GBp"
    assert series.close == (1234.5, 1250.0)


def test_price_unit_is_the_most_common_one_and_a_tie_goes_to_the_newest(
    db_session: Session,
) -> None:
    instrument = _listing(db_session)
    db_session.add_all(
        [
            _bar(instrument, date(2026, 12, 1), "10", price_unit=None),
            _bar(instrument, date(2026, 12, 2), "10", price_unit="GBP"),
            _bar(instrument, date(2026, 12, 3), "10", price_unit="GBp"),
        ]
    )
    db_session.flush()

    assert observe.price_series(db_session, "AAPL", today=_TODAY).price_unit == "GBp"

    db_session.add(_bar(instrument, date(2026, 12, 4), "10", price_unit="GBP"))
    db_session.flush()

    assert observe.price_series(db_session, "AAPL", today=_TODAY).price_unit == "GBP"


def test_years_none_reads_everything_and_years_5_cuts_older_bars(
    db_session: Session,
) -> None:
    instrument = _listing(db_session)
    on_the_edge = date(2021, 12, 7)
    db_session.add_all(
        [
            _bar(instrument, date(2019, 3, 1), "1"),
            _bar(instrument, on_the_edge - timedelta(days=1), "2"),
            _bar(instrument, on_the_edge, "3"),
            _bar(instrument, date(2026, 12, 4), "4"),
        ]
    )
    db_session.flush()

    five_years = observe.price_series(db_session, "AAPL", years=5, today=_TODAY)
    everything = observe.price_series(db_session, "AAPL", years=None, today=_TODAY)
    default = observe.price_series(db_session, "AAPL", today=_TODAY)

    assert five_years.close == (3.0, 4.0)
    assert default.close == five_years.close
    assert everything.close == (1.0, 2.0, 3.0, 4.0)


def test_leap_day_today_still_reaches_five_years_back(db_session: Session) -> None:
    instrument = _listing(db_session)
    db_session.add_all(
        [
            _bar(instrument, date(2023, 2, 27), "1"),
            _bar(instrument, date(2023, 2, 28), "2"),
        ]
    )
    db_session.flush()

    series = observe.price_series(db_session, "AAPL", years=5, today=date(2028, 2, 29))

    assert series.close == (2.0,)


def test_a_bar_dated_after_today_is_not_cut(db_session: Session) -> None:
    # An exchange east of the machine's date stamps its newest bar a day ahead.
    instrument = _listing(db_session, "7203.T", name="Toyota")
    db_session.add(_bar(instrument, _TODAY + timedelta(days=1), "5", price_unit="JPY"))
    db_session.flush()

    series = observe.price_series(db_session, "7203.T", today=_TODAY)

    assert series.dates == (_TODAY + timedelta(days=1),)


def test_years_below_one_is_refused(db_session: Session) -> None:
    with pytest.raises(ValueError, match="years"):
        observe.price_series(db_session, "AAPL", years=0, today=_TODAY)


def test_symbol_lookup_case_is_exactly_as_stored(db_session: Session) -> None:
    instrument = _listing(db_session, "AAPL")
    db_session.add(_bar(instrument, date(2026, 12, 1), "10"))
    db_session.flush()

    assert observe.price_series(db_session, "AAPL", today=_TODAY).status == "ok"
    assert (
        observe.price_series(db_session, "aapl", today=_TODAY).status == "no_instrument"
    )


def test_benchmark_symbol_reads_the_mandate_and_is_none_without_one(
    db_session: Session,
) -> None:
    repository = MandateRepository(db_session)
    repository.upsert(_mandate(_PID_WITH_BENCHMARK, "^STOXX50E"))
    repository.upsert(_mandate(_PID_WITHOUT_BENCHMARK, None))
    repository.upsert(_mandate(_PID_EMPTY_BENCHMARK, ""))

    assert observe.benchmark_symbol(db_session, _PID_WITH_BENCHMARK) == "^STOXX50E"
    assert observe.benchmark_symbol(db_session, _PID_WITHOUT_BENCHMARK) is None
    assert observe.benchmark_symbol(db_session, _PID_EMPTY_BENCHMARK) is None
    assert observe.benchmark_symbol(db_session, _PID_UNMANDATED) is None
