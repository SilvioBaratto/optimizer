"""Composition point for the ``portopt_db`` read ports.

Each factory wraps a session in the repository that implements a port and returns
it typed as that port, so a module that reads through a port depends on the
protocol, not on the repository class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from portopt_db.repositories.market_data.fx_rates_repository import FxRatesRepository
from portopt_db.repositories.market_data.yfinance_repository import YFinanceRepository
from portopt_db.repositories.universe.universe_repository import UniverseRepository

if TYPE_CHECKING:
    from portopt_db.ports import (
        FxRateReader,
        InstrumentSearchReader,
        PriceReader,
        UniverseReader,
    )
    from portopt_db.table_browser import TableBrowserReader
    from sqlalchemy.orm import Session


def price_reader(session: Session) -> PriceReader:
    """Return the instrument, profile and price-bar reader over ``session``.

    Args:
        session: The open ``portopt_db`` session the reader queries.
    """
    return YFinanceRepository(session)


def fx_rate_reader(session: Session) -> FxRateReader:
    """Return the FX-rate reader over ``session``.

    Args:
        session: The open ``portopt_db`` session the reader queries.
    """
    return FxRatesRepository(session)


def universe_reader(session: Session) -> UniverseReader:
    """Return the instrument classification reader.

    Args:
        session: The open ``portopt_db`` session the reader queries.
    """
    return UniverseRepository(session)


def instrument_search_reader(session: Session) -> InstrumentSearchReader:
    """Return the instrument search by ticker or name.

    Args:
        session: The open ``portopt_db`` session the reader queries. A search marks
            its transaction read-only on PostgreSQL, so pass a session opened for
            reading.
    """
    return UniverseRepository(session)


def table_browser_reader(session: Session) -> TableBrowserReader:
    """Return the table browser's read-only reader over ``session``.

    Args:
        session: The open ``portopt_db`` session the reader queries. Each call marks the
            session's current transaction read-only until it ends, so pass a short-lived
            session opened for reading, never one a writer shares.
    """
    # Imported here so ``import fund.readers`` (and through it every module that reads
    # a price) does not load the catalog and query-builder modules the reader needs.
    from portopt_db.repositories.catalog.table_browser_repository import (
        TableBrowserRepository,
    )

    return TableBrowserRepository(session)


__all__ = [
    "fx_rate_reader",
    "instrument_search_reader",
    "price_reader",
    "table_browser_reader",
    "universe_reader",
]
