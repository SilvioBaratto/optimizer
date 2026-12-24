"""In-memory ETF reader for the observe and cockpit tests.

:class:`FakeEtfWorld` extends :class:`_stored_fakes.FakeStoredWorld` with a fake of the
``EtfReader`` port, so a test needs no database. The reader answers as the real one does
when nothing is stored: ``None``. :meth:`FakeEtfWorld.install` swaps the
``fund.readers`` factory for the fake.

What it does not model: the read-only transaction, the statement limit, the row caps and
the ordering of the real reader; it serves whatever it was given.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
from _stored_fakes import FakeStoredWorld
from portopt_db.etf_views import (
    BondProfile,
    EtfFacts,
    HoldingRow,
    HoldingsView,
    MixView,
    ValuationRatios,
    WeightRow,
    WeightSection,
)

from fund import readers

_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_DAY = dt.date(2026, 12, 11)


def make_holdings(**overrides: Any) -> HoldingsView:
    """Build a snapshot of one holding in the universe and one outside it.

    Args:
        **overrides: ``HoldingsView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "rows": (
            HoldingRow("AAPL", "Apple Inc.", 0.07, known=True),
            HoldingRow("NESN.SW", "Nestle SA", 0.05, known=False),
        ),
        "as_of": _DAY,
        "updated_at": _STAMP,
    }
    return HoldingsView(**{**fields, **overrides})


def make_mix(**overrides: Any) -> MixView:
    """Build a mix with all five parts stored.

    Args:
        **overrides: ``MixView`` field values that differ from the defaults, ``None``
            among them for a part the fund lacks.

    Returns:
        The view.
    """
    assets = (WeightRow("stock", 0.99), WeightRow("cash", 0.01))
    sectors = (
        WeightRow("technology", 0.3),
        WeightRow("financial_services", 0.15),
    )
    ratings = (WeightRow("aaa", 0.6), WeightRow("aa", 0.4))
    fields: dict[str, Any] = {
        "assets": WeightSection(assets, _DAY),
        "sectors": WeightSection(sectors, _DAY),
        "valuation": ValuationRatios(25.1, 4.2, 2.9, 18.3, _DAY),
        "bonds": BondProfile(6.1, 8.4, _DAY),
        "ratings": WeightSection(ratings, _DAY),
    }
    return MixView(**{**fields, **overrides})


def make_facts(**overrides: Any) -> EtfFacts:
    """Build fully populated fund facts.

    Args:
        **overrides: ``EtfFacts`` field values that differ from the defaults.

    Returns:
        The facts.
    """
    fields: dict[str, Any] = {
        "fund_family": "Vanguard",
        "category": "Global Large-Cap Blend",
        "legal_type": "Exchange Traded Fund",
        "expense_ratio": 0.0022,
        "total_assets": 15_000_000_000.0,
        "net_asset_value": 110.25,
        "turnover": 0.07,
        "currency": "USD",
        "description": "Tracks an index.",
        "as_of": _DAY,
    }
    return EtfFacts(**{**fields, **overrides})


class FakeEtfWorld(FakeStoredWorld):
    """Listings and what is stored for them, plus a fake of the ETF port.

    Fill the dictionaries keyed by the ``id`` that :meth:`add_instrument` returns; an
    instrument without an entry reads as having nothing stored.

    Attributes:
        kinds: The instrument type by instrument id, for a listing that is not the
            ``STOCK`` :meth:`add_instrument` makes.
        holdings: The newest holdings snapshot by instrument id.
        mixes: The mix by instrument id.
        facts: The fund facts by instrument id.
    """

    def __init__(self) -> None:
        """Start with no listings and nothing stored."""
        super().__init__()
        self.kinds: dict[uuid.UUID, str | None] = {}
        self.holdings: dict[uuid.UUID, HoldingsView] = {}
        self.mixes: dict[uuid.UUID, MixView] = {}
        self.facts: dict[uuid.UUID, EtfFacts] = {}

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the ``fund.readers`` factories hand out this world's fakes.

        Args:
            monkeypatch: The test's patcher, which restores the factories afterwards.
        """
        super().install(monkeypatch)
        monkeypatch.setattr(readers, "etf_reader", self._factory(FakeEtfReader))


class FakeEtfReader:
    """An ``EtfReader`` over the world's fund data."""

    def __init__(self, world: FakeEtfWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def instrument_type(self, instrument_id: uuid.UUID) -> str | None:
        """Return the type set for the id, else the listing's own."""
        self._world.record("instrument_type")
        listed = {
            listing.id: listing.instrument_type
            for listing in self._world.instruments.values()
        }
        return self._world.kinds.get(instrument_id, listed.get(instrument_id))

    def holdings(self, instrument_id: uuid.UUID) -> HoldingsView | None:
        """Return the stored snapshot, or ``None``."""
        self._world.record("holdings")
        return self._world.holdings.get(instrument_id)

    def mix(self, instrument_id: uuid.UUID) -> MixView | None:
        """Return the stored mix, or ``None``."""
        self._world.record("mix")
        return self._world.mixes.get(instrument_id)

    def facts(self, instrument_id: uuid.UUID) -> EtfFacts | None:
        """Return the stored facts, or ``None``."""
        self._world.record("facts")
        return self._world.facts.get(instrument_id)
