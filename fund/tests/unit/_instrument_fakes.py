"""In-memory instrument-screen readers for the observe and cockpit tests.

:class:`FakeInstrumentWorld` holds a few listings and what is stored for them, and hands
out one fake of each reader port (``PriceReader``, ``ProfileReader``,
``FundamentalsReader``, ``AnalystReader`` and ``SecuritySummaryReader``) that answers
from it, so a test needs no database. A reader answers as the real one does when nothing
is stored: ``None`` for a missing profile or statement, empty lists and views otherwise.
:meth:`FakeInstrumentWorld.install` swaps the ``fund.readers`` factories for the fakes.

What it does not model: the read-only transaction, the statement limit and the bounds
the real readers put on a read; it serves whatever it was given.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

import pytest
from portopt_db.instrument_views import (
    AnalystAction,
    AnalystView,
    EstimatesView,
    ForwardRow,
    PeriodKind,
    PriceTarget,
    ProfileView,
    RecommendationRow,
    SecuritySummary,
    StatementKind,
    StatementRow,
    StatementSummary,
    StatementTable,
    SurpriseRow,
    SurprisesView,
)
from portopt_db.ports import InstrumentSummary, PriceBar, ProfileSummary

from fund import readers

_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_DAY = dt.date(2026, 12, 11)

_PROFILE_DEFAULTS: dict[str, Any] = {
    "name": "Apple Inc.",
    "symbol": "AAPL",
    "isin": "US0378331005",
    "instrument_type": "STOCK",
    "exchange": "NMS",
    "country": "United States",
    "sector": "Technology",
    "industry": "Consumer Electronics",
    "employees": 150_000,
    "website": "https://www.apple.com",
    "currency": "USD",
    "summary": "Designs phones.",
    "market_cap": Decimal("3000000000000"),
    "enterprise_value": Decimal("3100000000000"),
    "price": Decimal("198.5"),
    "week52_low": Decimal("120.25"),
    "week52_high": Decimal("210.75"),
    "trailing_pe": Decimal("31.5"),
    "forward_pe": Decimal("28.25"),
    "price_to_book": Decimal("45.5"),
    "beta": Decimal("1.25"),
    "dividend_yield": Decimal("0.0031"),
    "ex_dividend_date": dt.date(2026, 11, 7),
    "gross_margin": Decimal("0.45"),
    "operating_margin": Decimal("0.3"),
    "profit_margin": Decimal("0.25"),
    "shares": 15_000_000_000,
    "shares_date": _DAY,
    "shares_year_ago": 15_500_000_000,
    "last_fiscal_year_end": dt.date(2026, 9, 27),
    "short_shares": 100_000_000,
    "short_ratio": Decimal("2.5"),
    "insider_percent": Decimal("0.0007"),
    "institution_percent": Decimal("0.62"),
    "overall_risk": 5,
    "audit_risk": 6,
    "board_risk": 1,
    "compensation_risk": 10,
    "shareholder_rights_risk": 1,
    "updated_at": _STAMP,
}


def make_profile(**overrides: Any) -> ProfileView:
    """Build a fully populated profile; ``overrides`` replace single fields.

    Args:
        **overrides: ``ProfileView`` field values that differ from the defaults, a
            ``None`` among them for a field the profile lacks.

    Returns:
        The profile.

    Raises:
        TypeError: An override names no ``ProfileView`` field.
    """
    return ProfileView(**{**_PROFILE_DEFAULTS, **overrides})


def make_statement_summary(**overrides: Any) -> StatementSummary:
    """Build the entry for one stored statement group; ``overrides`` replace fields.

    Args:
        **overrides: ``StatementSummary`` field values that differ from the defaults
            (annual income statement, four periods).

    Returns:
        The entry.
    """
    fields: dict[str, Any] = {
        "kind": StatementKind.INCOME,
        "period_kind": PeriodKind.ANNUAL,
        "periods": 4,
        "newest": dt.date(2026, 9, 27),
        "fetched_at": _STAMP,
    }
    return StatementSummary(**{**fields, **overrides})


def make_summary(**overrides: Any) -> SecuritySummary:
    """Build a security summary with every domain stored; ``overrides`` replace fields.

    Args:
        **overrides: ``SecuritySummary`` field values that differ from the defaults.

    Returns:
        The summary.
    """
    fields: dict[str, Any] = {
        "profile_updated_at": _STAMP,
        "statements": (make_statement_summary(),),
        "estimates_updated_at": _STAMP,
        "analyst_count": 30,
        "recommendations_updated_at": _STAMP,
        "actions_total": 250,
        "last_action": _DAY,
        "target_updated_at": _STAMP,
    }
    return SecuritySummary(**{**fields, **overrides})


def make_empty_summary() -> SecuritySummary:
    """Build the summary the real reader gives an instrument with nothing stored."""
    return SecuritySummary(
        profile_updated_at=None,
        statements=(),
        estimates_updated_at=None,
        analyst_count=None,
        recommendations_updated_at=None,
        actions_total=0,
        last_action=None,
        target_updated_at=None,
    )


def make_stored_summary(**overrides: Any) -> SecuritySummary:
    """Build a summary with the six stored-data domains stored as well as the 3b ones.

    Args:
        **overrides: ``SecuritySummary`` field values that differ from the defaults.

    Returns:
        :func:`make_summary` with holders, insiders, options, filings, news and events
        stored, every stamp at 2026-12-12 07:00 and the newest article a day older.
    """
    stored_domains: dict[str, Any] = {
        "holders_updated_at": _STAMP,
        "insiders_updated_at": _STAMP,
        "insider_transactions": 187,
        "options_as_of": dt.date(2026, 12, 12),
        "options_expiries": 24,
        "filings_total": 310,
        "filings_newest": dt.date(2026, 12, 9),
        "news_total": 262,
        "news_fetched_at": _STAMP,
        "news_newest": dt.datetime(2026, 12, 11, 18, 30, tzinfo=dt.timezone.utc),
        "events_updated_at": _STAMP,
        "dividends_total": 93,
        "next_earnings": dt.date(2027, 1, 28),
    }
    return make_summary(**{**stored_domains, **overrides})


def make_statement_table(**overrides: Any) -> StatementTable:
    """Build an annual income statement of two periods; ``overrides`` replace fields.

    Args:
        **overrides: ``StatementTable`` field values that differ from the defaults.

    Returns:
        The table.
    """
    fields: dict[str, Any] = {
        "kind": StatementKind.INCOME,
        "period_kind": PeriodKind.ANNUAL,
        "periods": (dt.date(2026, 9, 27), dt.date(2025, 9, 28)),
        "currency": "USD",
        "fetched_at": _STAMP,
        "rows": (
            StatementRow("Total Revenue", (Decimal("400"), Decimal("380"))),
            StatementRow("Net Income", (Decimal("100"), None)),
        ),
        "current_date": None,
    }
    return StatementTable(**{**fields, **overrides})


def make_forward_row(period: str = "0q", **overrides: Any) -> ForwardRow:
    """Build one forward consensus row; ``overrides`` replace fields.

    Args:
        period: The relative period label.
        **overrides: ``ForwardRow`` field values that differ from the defaults.

    Returns:
        The row.
    """
    fields: dict[str, Any] = {
        "period": period,
        "num_analysts": 20,
        "average": Decimal("2.5"),
        "low": Decimal("2.0"),
        "high": Decimal("3.0"),
        "year_ago": Decimal("2.0"),
        "growth": Decimal("0.25"),
        "currency": "USD",
    }
    return ForwardRow(**{**fields, **overrides})


def make_estimates(**overrides: Any) -> EstimatesView:
    """Build forward estimates with one earnings row; ``overrides`` replace fields.

    Args:
        **overrides: ``EstimatesView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "earnings": (make_forward_row(),),
        "revenue": (),
        "growth": (),
        "eps_trend": (),
        "revisions": (),
        "updated_at": _STAMP,
    }
    return EstimatesView(**{**fields, **overrides})


def make_empty_estimates() -> EstimatesView:
    """Build the view the real reader gives an instrument with no estimates."""
    return EstimatesView(
        earnings=(),
        revenue=(),
        growth=(),
        eps_trend=(),
        revisions=(),
        updated_at=None,
    )


def make_surprise_row() -> SurpriseRow:
    """Build one reported quarter with a 6.67 percent-point beat."""
    return SurpriseRow(
        period_date=dt.date(2026, 9, 30),
        eps_estimate=Decimal("1.5"),
        eps_actual=Decimal("1.6"),
        eps_difference=Decimal("0.1"),
        surprise_percent=Decimal("6.67"),
    )


def make_surprises(**overrides: Any) -> SurprisesView:
    """Build surprises with one reported quarter; ``overrides`` replace fields.

    Args:
        **overrides: ``SurprisesView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "history": (make_surprise_row(),),
        "dates": (),
        "updated_at": _STAMP,
    }
    return SurprisesView(**{**fields, **overrides})


def make_empty_surprises() -> SurprisesView:
    """Build the view the real reader gives an instrument with no earnings rows."""
    return SurprisesView(history=(), dates=(), updated_at=None)


def make_target() -> PriceTarget:
    """Build price targets around a current price of 198.5."""
    return PriceTarget(
        current=Decimal("198.5"),
        low=Decimal("150"),
        high=Decimal("250"),
        mean=Decimal("210"),
        median=Decimal("205"),
        updated_at=_STAMP,
    )


def make_analysts(**overrides: Any) -> AnalystView:
    """Build analyst data with a rating, a target and one action; ``overrides`` replace.

    Args:
        **overrides: ``AnalystView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "recommendations": (RecommendationRow("0m", 10, 15, 5, 0, 0),),
        "target": make_target(),
        "actions": (AnalystAction(_DAY, "Some Bank", "Hold", "Buy", "up"),),
        "actions_total": 1,
        "recommendations_updated_at": _STAMP,
    }
    return AnalystView(**{**fields, **overrides})


def make_empty_analysts() -> AnalystView:
    """Build the view the real reader gives an instrument with no analyst rows."""
    return AnalystView(
        recommendations=(),
        target=None,
        actions=(),
        actions_total=0,
        recommendations_updated_at=None,
    )


class FakeInstrumentWorld:
    """Listings and what is stored for them, plus a fake of each reader port.

    Fill the dictionaries keyed by the ``id`` that :meth:`add_instrument` returns; an
    instrument without an entry reads as empty.

    Attributes:
        instruments: The listings by exact symbol.
        quote_currencies: The profile currency by instrument id.
        profiles: The stored profile by instrument id.
        summaries: The security summary by instrument id.
        statement_summaries: The stored statement groups by instrument id.
        statement_tables: A statement group by instrument id, kind and period kind.
        estimates: The forward estimates by instrument id.
        surprises: The earnings surprises and dates by instrument id.
        analysts: The analyst data by instrument id.
        errors: An exception to raise from a reader method, by method name; it is
            raised after the call is logged.
        calls: The reader methods called so far, in order, by name.
        sessions: The session each factory was asked for, in order.
    """

    def __init__(self) -> None:
        """Start with no listings and nothing stored."""
        self.instruments: dict[str, InstrumentSummary] = {}
        self.quote_currencies: dict[uuid.UUID, str | None] = {}
        self.profiles: dict[uuid.UUID, ProfileView] = {}
        self.summaries: dict[uuid.UUID, SecuritySummary] = {}
        self.statement_summaries: dict[uuid.UUID, list[StatementSummary]] = {}
        self.statement_tables: dict[
            tuple[uuid.UUID, StatementKind, PeriodKind], StatementTable
        ] = {}
        self.estimates: dict[uuid.UUID, EstimatesView] = {}
        self.surprises: dict[uuid.UUID, SurprisesView] = {}
        self.analysts: dict[uuid.UUID, AnalystView] = {}
        self.errors: dict[str, Exception] = {}
        self.calls: list[str] = []
        self.sessions: list[Any] = []

    def add_instrument(
        self,
        symbol: str,
        *,
        name: str | None = "Apple",
        delisted_at: dt.date | None = None,
        currency: str | None = "USD",
    ) -> InstrumentSummary:
        """Add a listing under ``symbol``.

        Args:
            symbol: The Yahoo symbol, matched exactly and case-sensitively.
            name: The listing's stored name.
            delisted_at: The delisting date, or ``None`` for an active listing.
            currency: The currency the profile quotes in, or ``None`` for none.

        Returns:
            The listing as the price reader returns it.
        """
        instrument = InstrumentSummary(
            id=uuid.UUID(int=len(self.instruments) + 1),
            name=name,
            instrument_type="STOCK",
            currency_code=currency,
            delisted_at=delisted_at,
        )
        self.instruments[symbol] = instrument
        self.quote_currencies[instrument.id] = currency
        return instrument

    def record(self, method: str) -> None:
        """Log a reader call and raise the exception configured for it, if any.

        Args:
            method: The name of the reader method that was called.

        Raises:
            Exception: The one set in :attr:`errors` for ``method``.
        """
        self.calls.append(method)
        if method in self.errors:
            raise self.errors[method]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the ``fund.readers`` factories hand out this world's fakes.

        Args:
            monkeypatch: The test's patcher, which restores the factories afterwards.
        """
        for name, fake in (
            ("price_reader", FakePriceReader),
            ("profile_reader", FakeProfileReader),
            ("fundamentals_reader", FakeFundamentalsReader),
            ("analyst_reader", FakeAnalystReader),
            ("security_summary_reader", FakeSecuritySummaryReader),
        ):
            monkeypatch.setattr(readers, name, self._factory(fake))

    def _factory(self, fake: type[Any]) -> Any:
        def build(session: Any) -> Any:
            self.sessions.append(session)
            return fake(self)

        return build


class FakePriceReader:
    """A ``PriceReader`` that finds listings by exact symbol and holds no bars."""

    def __init__(self, world: FakeInstrumentWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def instrument_for(self, yfinance_ticker: str) -> InstrumentSummary | None:
        """Return the listing under exactly ``yfinance_ticker``, or ``None``."""
        self._world.record("instrument_for")
        return self._world.instruments.get(yfinance_ticker)

    def profile_for(self, instrument_id: uuid.UUID) -> ProfileSummary | None:
        """Return no profile summary: the screens read the full profile instead."""
        self._world.record("profile_for")
        return None

    def price_bars_for(
        self,
        instrument_id: uuid.UUID,
        start_date: dt.date | None = None,
        end_date: dt.date | None = None,
        limit: int | None = None,
        ascending: bool = False,
    ) -> list[PriceBar]:
        """Return no bars."""
        self._world.record("price_bars_for")
        return []

    def newest_close_dates(self, start: dt.date, end: dt.date) -> list[dt.date]:
        """Return no dates."""
        self._world.record("newest_close_dates")
        return []


class FakeProfileReader:
    """A ``ProfileReader`` over the world's profiles and quote currencies."""

    def __init__(self, world: FakeInstrumentWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def profile(self, instrument_id: uuid.UUID) -> ProfileView | None:
        """Return the stored profile, or ``None``."""
        self._world.record("profile")
        return self._world.profiles.get(instrument_id)

    def quote_currency(self, instrument_id: uuid.UUID) -> str | None:
        """Return the profile currency, or ``None``."""
        self._world.record("quote_currency")
        return self._world.quote_currencies.get(instrument_id)


class FakeFundamentalsReader:
    """A ``FundamentalsReader`` over the world's statements, estimates and surprises."""

    def __init__(self, world: FakeInstrumentWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def statement_summaries(self, instrument_id: uuid.UUID) -> list[StatementSummary]:
        """Return the stored statement groups; empty when none."""
        self._world.record("statement_summaries")
        return list(self._world.statement_summaries.get(instrument_id, []))

    def statement_table(
        self,
        instrument_id: uuid.UUID,
        kind: StatementKind,
        period_kind: PeriodKind,
    ) -> StatementTable | None:
        """Return the stored group of exactly this kind and period kind, or ``None``."""
        self._world.record("statement_table")
        return self._world.statement_tables.get((instrument_id, kind, period_kind))

    def estimates(self, instrument_id: uuid.UUID) -> EstimatesView:
        """Return the stored estimates; the empty view when none."""
        self._world.record("estimates")
        return self._world.estimates.get(instrument_id, make_empty_estimates())

    def surprises(self, instrument_id: uuid.UUID) -> SurprisesView:
        """Return the stored surprises; the empty view when none."""
        self._world.record("surprises")
        return self._world.surprises.get(instrument_id, make_empty_surprises())


class FakeAnalystReader:
    """An ``AnalystReader`` over the world's analyst data."""

    def __init__(self, world: FakeInstrumentWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def analysts(self, instrument_id: uuid.UUID) -> AnalystView:
        """Return the stored analyst data; the empty view when none."""
        self._world.record("analysts")
        return self._world.analysts.get(instrument_id, make_empty_analysts())


class FakeSecuritySummaryReader:
    """A ``SecuritySummaryReader`` over the world's summaries."""

    def __init__(self, world: FakeInstrumentWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def summary(self, instrument_id: uuid.UUID) -> SecuritySummary:
        """Return the stored summary; the one of an empty instrument when none."""
        self._world.record("summary")
        return self._world.summaries.get(instrument_id, make_empty_summary())
