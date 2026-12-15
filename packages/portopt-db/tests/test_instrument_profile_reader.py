"""Tests for ``ProfileReadRepository``, the reader behind the description screen.

The repository runs on the in-memory SQLite database of the unit suite. What only a
server can show (the read-only transaction, the statement limit) is covered by
``test_read_only_helper.py`` for the helper and by ``tests/integration`` for the real
database; here the reads, the mapping from stored columns to ``ProfileView`` and the
bounded share-count and fiscal-year lookups are pinned.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS, ProfileView
from portopt_db.models.market_data.yfinance_data import (
    FinancialStatement,
    SharesOutstanding,
    TickerProfile,
    TickerProfileExtra,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import ProfileReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.profile_reader import (
    ProfileReadRepository,
)

_FETCHED = dt.datetime(2026, 12, 12, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    instrument = seed_universe(session, ticker=ticker).instrument
    instrument.instrument_type = "STOCK"
    session.flush()
    return instrument


def _profile(instrument: Instrument, **overrides: Any) -> TickerProfile:
    return TickerProfile(instrument_id=instrument.id, **overrides)


def _full_profile(instrument: Instrument) -> TickerProfile:
    return _profile(
        instrument,
        symbol="AAPL",
        short_name="Apple",
        long_name="Apple Inc.",
        # The legacy value differs on purpose: the instrument's own ISIN is the one used.
        isin="LEGACY",
        exchange="NMS",
        quote_type="EQUITY",
        currency="USD",
        sector="Technology",
        industry="Consumer Electronics",
        country="United States",
        website="https://www.apple.com",
        long_business_summary="Designs phones.",
        market_cap=3_000_000_000_000,
        enterprise_value=3_100_000_000_000,
        current_price=198.5,
        fifty_two_week_low=120.25,
        fifty_two_week_high=210.75,
        trailing_pe=31.5,
        forward_pe=28.25,
        price_to_book=45.5,
        beta=1.25,
        dividend_yield=0.0031,
        ex_dividend_date=dt.date(2026, 11, 7),
        gross_margins=0.45,
        operating_margins=0.3,
        profit_margins=0.25,
        full_time_employees=150_000,
        updated_at=_FETCHED,
    )


def _full_extras(instrument: Instrument) -> TickerProfileExtra:
    return TickerProfileExtra(
        instrument_id=instrument.id,
        shares_short=100_000_000,
        short_ratio=2.5,
        held_percent_insiders=0.0007,
        held_percent_institutions=0.62,
        audit_risk=6,
        board_risk=1,
        compensation_risk=10,
        shareholder_rights_risk=1,
        overall_risk=5,
    )


def _shares(
    session: Session, instrument: Instrument, date: dt.date, shares: int | None
) -> None:
    add_and_flush(
        session,
        SharesOutstanding(instrument_id=instrument.id, date=date, shares=shares),
    )


def _statement(
    instrument: Instrument,
    kind: str,
    period: str,
    period_date: dt.date,
    line_item: str = "Total Revenue",
) -> FinancialStatement:
    return FinancialStatement(
        instrument_id=instrument.id,
        statement_type=kind,
        period_type=period,
        period_date=period_date,
        line_item=line_item,
        value=1.0,
        currency_code="USD",
    )


def _blank_view(**overrides: Any) -> ProfileView:
    fields: dict[str, Any] = dict.fromkeys(ProfileView.__dataclass_fields__)
    fields.update(overrides)
    return ProfileView(**fields)


def test_repository_implements_the_profile_port(db_session: Session) -> None:
    assert isinstance(ProfileReadRepository(db_session), ProfileReader)


def test_profile_is_none_when_the_instrument_has_no_profile_row(
    db_session: Session,
) -> None:
    """An instrument with no profile still has a listing; that is not an error."""
    instrument = _instrument(db_session)

    assert ProfileReadRepository(db_session).profile(instrument.id) is None


def test_profile_is_none_for_an_unknown_instrument(db_session: Session) -> None:
    assert ProfileReadRepository(db_session).profile(uuid.uuid4()) is None


def test_profile_maps_every_field_of_the_profile_extras_and_instrument(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    instrument.isin = "US0378331005"
    add_and_flush(db_session, _full_profile(instrument))
    add_and_flush(db_session, _full_extras(instrument))
    _shares(db_session, instrument, dt.date(2026, 11, 28), 15_000_000_000)
    _shares(db_session, instrument, dt.date(2025, 11, 28), 15_500_000_000)
    db_session.add(
        _statement(instrument, "income_statement", "annual", dt.date(2025, 9, 27))
    )
    db_session.flush()

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view == ProfileView(
        name="Apple Inc.",
        symbol="AAPL",
        isin="US0378331005",
        instrument_type="STOCK",
        exchange="NMS",
        country="United States",
        sector="Technology",
        industry="Consumer Electronics",
        employees=150_000,
        website="https://www.apple.com",
        currency="USD",
        summary="Designs phones.",
        market_cap=Decimal(3_000_000_000_000),
        enterprise_value=Decimal(3_100_000_000_000),
        price=Decimal("198.5"),
        week52_low=Decimal("120.25"),
        week52_high=Decimal("210.75"),
        trailing_pe=Decimal("31.5"),
        forward_pe=Decimal("28.25"),
        price_to_book=Decimal("45.5"),
        beta=Decimal("1.25"),
        dividend_yield=Decimal("0.0031"),
        ex_dividend_date=dt.date(2026, 11, 7),
        gross_margin=Decimal("0.45"),
        operating_margin=Decimal("0.3"),
        profit_margin=Decimal("0.25"),
        shares=15_000_000_000,
        shares_date=dt.date(2026, 11, 28),
        shares_year_ago=15_500_000_000,
        last_fiscal_year_end=dt.date(2025, 9, 27),
        short_shares=100_000_000,
        short_ratio=Decimal("2.5"),
        insider_percent=Decimal("0.0007"),
        institution_percent=Decimal("0.62"),
        overall_risk=5,
        audit_risk=6,
        board_risk=1,
        compensation_risk=10,
        shareholder_rights_risk=1,
        updated_at=_FETCHED,
    )


def test_isin_is_none_when_the_instrument_has_none(db_session: Session) -> None:
    """The profile's legacy ISIN is never used as a fallback."""
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument, isin="LEGACY"))

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.isin is None


def test_a_profile_without_extras_leaves_the_extra_fields_empty(
    db_session: Session,
) -> None:
    """A fund has a profile but Yahoo gives it no governance or short-interest data."""
    instrument = _instrument(db_session, "VWCE")
    instrument.instrument_type = "ETF"
    add_and_flush(
        db_session,
        _profile(instrument, long_name="Vanguard FTSE All-World", updated_at=_FETCHED),
    )

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view == _blank_view(
        name="Vanguard FTSE All-World", instrument_type="ETF", updated_at=_FETCHED
    )


def test_a_non_finite_stored_float_becomes_none(db_session: Session) -> None:
    """The screen must never meet ``inf`` or ``nan``; an unusable figure is absent."""
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument, beta=float("inf"), trailing_pe=2.0))

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.beta is None
    assert view.trailing_pe == Decimal("2.0")


def test_another_instruments_rows_are_never_mixed_in(db_session: Session) -> None:
    mine = _instrument(db_session, "AAPL")
    other = _instrument(db_session, "MSFT")
    add_and_flush(db_session, _profile(mine, long_name="Mine"))
    add_and_flush(db_session, _profile(other, long_name="Other"))
    add_and_flush(db_session, _full_extras(other))
    _shares(db_session, other, dt.date(2026, 11, 28), 1)
    db_session.add(
        _statement(other, "income_statement", "annual", dt.date(2025, 12, 31))
    )
    db_session.flush()

    view = ProfileReadRepository(db_session).profile(mine.id)

    assert view is not None
    assert view.name == "Mine"
    assert view.overall_risk is None
    assert view.shares is None
    assert view.last_fiscal_year_end is None


def test_shares_are_none_without_any_stored_count(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert (view.shares, view.shares_date, view.shares_year_ago) == (None, None, None)


def test_shares_report_the_newest_count_and_its_date(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))
    _shares(db_session, instrument, dt.date(2026, 3, 1), 900)
    _shares(db_session, instrument, dt.date(2026, 11, 28), 1_000)
    _shares(db_session, instrument, dt.date(2026, 6, 1), 950)

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert (view.shares, view.shares_date) == (1_000, dt.date(2026, 11, 28))


@pytest.mark.parametrize(
    ("earlier_rows", "expected"),
    [
        pytest.param(
            [(dt.date(2025, 11, 28), 800), (dt.date(2024, 11, 28), 700)],
            800,
            id="the-row-exactly-a-year-earlier",
        ),
        pytest.param(
            [(dt.date(2025, 6, 1), 400), (dt.date(2025, 12, 3), 480)],
            480,
            id="a-later-row-is-nearer-than-an-earlier-one",
        ),
        pytest.param(
            [(dt.date(2025, 11, 20), 470), (dt.date(2026, 3, 1), 500)],
            470,
            id="an-earlier-row-is-nearer-than-a-later-one",
        ),
        pytest.param(
            [(dt.date(2025, 11, 25), 460), (dt.date(2025, 11, 30), 470)],
            470,
            id="the-nearest-of-two-rows-around-the-date",
        ),
    ],
)
def test_shares_year_ago_is_the_row_nearest_twelve_months_earlier(
    db_session: Session,
    earlier_rows: list[tuple[dt.date, int]],
    expected: int,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))
    _shares(db_session, instrument, dt.date(2026, 11, 28), 1_000)
    for date, count in earlier_rows:
        _shares(db_session, instrument, date, count)

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.shares_year_ago == expected


@pytest.mark.parametrize(
    "earlier_rows",
    [
        pytest.param([], id="a-single-row"),
        pytest.param([(dt.date(2026, 5, 28), 900)], id="half-a-year-of-history"),
        pytest.param(
            [(dt.date(2025, 12, 2), 950), (dt.date(2026, 5, 28), 900)],
            id="history-a-few-days-short-of-a-year",
        ),
    ],
)
def test_shares_year_ago_is_none_when_the_history_is_shorter_than_a_year(
    db_session: Session, earlier_rows: list[tuple[dt.date, int]]
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))
    _shares(db_session, instrument, dt.date(2026, 11, 28), 1_000)
    for date, count in earlier_rows:
        _shares(db_session, instrument, date, count)

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.shares_year_ago is None


def test_shares_year_ago_handles_a_leap_day(db_session: Session) -> None:
    """29 February has no counterpart a year earlier; the 28th is used."""
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))
    _shares(db_session, instrument, dt.date(2028, 2, 29), 1_000)
    _shares(db_session, instrument, dt.date(2027, 2, 28), 800)

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.shares_year_ago == 800


def test_last_fiscal_year_end_is_the_newest_annual_income_statement_date(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))
    db_session.add_all(
        [
            _statement(instrument, "income_statement", "annual", dt.date(2024, 9, 28)),
            _statement(instrument, "income_statement", "annual", dt.date(2025, 9, 27)),
            # Newer than the annual rows, but a quarter is not a fiscal year.
            _statement(
                instrument, "income_statement", "quarterly", dt.date(2026, 9, 26)
            ),
            _statement(instrument, "balance_sheet", "annual", dt.date(2026, 9, 26)),
            _statement(
                instrument, "valuation_measures", "point_in_time", dt.date(2026, 12, 12)
            ),
        ]
    )
    db_session.flush()

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.last_fiscal_year_end == dt.date(2025, 9, 27)


def test_last_fiscal_year_end_is_none_without_statements(db_session: Session) -> None:
    """A fund has a profile but reports no statements."""
    instrument = _instrument(db_session)
    add_and_flush(db_session, _profile(instrument))

    view = ProfileReadRepository(db_session).profile(instrument.id)

    assert view is not None
    assert view.last_fiscal_year_end is None


def test_quote_currency_returns_the_stored_code_as_yahoo_spells_it(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session, "VOD")
    add_and_flush(db_session, _profile(instrument, currency="GBp"))

    assert ProfileReadRepository(db_session).quote_currency(instrument.id) == "GBp"


def test_quote_currency_is_none_without_a_profile_or_a_currency(
    db_session: Session,
) -> None:
    without_profile = _instrument(db_session, "AAPL")
    without_currency = _instrument(db_session, "MSFT")
    add_and_flush(db_session, _profile(without_currency))
    repository = ProfileReadRepository(db_session)

    assert repository.quote_currency(without_profile.id) is None
    assert repository.quote_currency(without_currency.id) is None
    assert repository.quote_currency(uuid.uuid4()) is None


@pytest.mark.parametrize("method", ["profile", "quote_currency"])
def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    getattr(ProfileReadRepository(db_session), method)(uuid.uuid4())

    assert calls == [(db_session, READ_TIMEOUT_MS)]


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


@pytest.mark.parametrize("method", ["profile", "quote_currency"])
def test_a_database_error_rolls_the_session_back_and_propagates(method: str) -> None:
    session = _FailingSession()
    repository = ProfileReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, method)(uuid.uuid4())

    assert session.rollbacks == 1
