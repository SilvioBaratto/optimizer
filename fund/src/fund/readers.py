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
        AnalystReader,
        CalendarReader,
        EconomicReader,
        EtfReader,
        EventsReader,
        FilingsReader,
        FundamentalsReader,
        FxBoardReader,
        FxRateReader,
        HoldersReader,
        InsidersReader,
        InstrumentSearchReader,
        MacroNewsReader,
        MarketBoardReader,
        NewsReader,
        OptionsReader,
        PriceReader,
        ProfileReader,
        SecuritySummaryReader,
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


def profile_reader(session: Session) -> ProfileReader:
    """Return the read-only profile reader behind the description screen.

    Args:
        session: The open ``portopt_db`` session the reader queries. Each read marks
            the session's current transaction read-only until it ends, so pass a
            short-lived session opened for reading, never one a writer shares.
    """
    # Imported here so the instrument-screen repositories load only when a screen
    # reads, not with ``import fund.readers``.
    from portopt_db.repositories.instrument_views.profile_reader import (
        ProfileReadRepository,
    )

    return ProfileReadRepository(session)


def fundamentals_reader(session: Session) -> FundamentalsReader:
    """Return the read-only statement, estimate and surprise reader of the FA screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.fundamentals_reader import (
        FundamentalsReadRepository,
    )

    return FundamentalsReadRepository(session)


def analyst_reader(session: Session) -> AnalystReader:
    """Return the read-only analyst ratings, targets and actions reader.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.analyst_reader import (
        AnalystReadRepository,
    )

    return AnalystReadRepository(session)


def security_summary_reader(session: Session) -> SecuritySummaryReader:
    """Return the read-only summary of what is stored for one instrument.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.summary_reader import (
        SecuritySummaryReadRepository,
    )

    return SecuritySummaryReadRepository(session)


def holders_reader(session: Session) -> HoldersReader:
    """Return the read-only holders reader behind the HDS screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.holders_reader import (
        HoldersReadRepository,
    )

    return HoldersReadRepository(session)


def insiders_reader(session: Session) -> InsidersReader:
    """Return the read-only insider summary, roster and transactions reader.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.insiders_reader import (
        InsidersReadRepository,
    )

    return InsidersReadRepository(session)


def options_reader(session: Session) -> OptionsReader:
    """Return the read-only options snapshot reader behind the OMON screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.options_reader import (
        OptionsReadRepository,
    )

    return OptionsReadRepository(session)


def filings_reader(session: Session) -> FilingsReader:
    """Return the read-only SEC filings reader behind the FIL screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.filings_reader import (
        FilingsReadRepository,
    )

    return FilingsReadRepository(session)


def news_reader(session: Session) -> NewsReader:
    """Return the read-only news feed and article reader behind the N screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.news_reader import NewsReadRepository

    return NewsReadRepository(session)


def events_reader(session: Session) -> EventsReader:
    """Return the read-only earnings, dividends and splits reader of the EVT screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.events_reader import (
        EventsReadRepository,
    )

    return EventsReadRepository(session)


def calendar_reader(session: Session) -> CalendarReader:
    """Return the read-only reader of the four market-wide calendars, for CAL.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.calendar_reader import (
        CalendarReadRepository,
    )

    return CalendarReadRepository(session)


def etf_reader(session: Session) -> EtfReader:
    """Return the read-only fund composition and facts reader of the ETF screens.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.instrument_views.etf_reader import EtfReadRepository

    return EtfReadRepository(session)


def economic_reader(session: Session) -> EconomicReader:
    """Return the read-only economic series reader behind the ECO screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.macro_views.economic_reader import (
        EconomicReadRepository,
    )

    return EconomicReadRepository(session)


def fx_board_reader(session: Session) -> FxBoardReader:
    """Return the read-only currency pair reader behind the FX screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.macro_views.fx_board_reader import (
        FxBoardReadRepository,
    )

    return FxBoardReadRepository(session)


def market_board_reader(session: Session) -> MarketBoardReader:
    """Return the read-only quote and sector reader behind the MKTS screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.macro_views.market_board_reader import (
        MarketBoardReadRepository,
    )

    return MarketBoardReadRepository(session)


def macro_news_reader(session: Session) -> MacroNewsReader:
    """Return the read-only macro news reader behind the TOP screen.

    Args:
        session: The open ``portopt_db`` session the reader queries; read-only for the
            rest of its transaction, as for :func:`profile_reader`.
    """
    from portopt_db.repositories.macro_views.macro_news_reader import (
        MacroNewsReadRepository,
    )

    return MacroNewsReadRepository(session)


__all__ = [
    "analyst_reader",
    "calendar_reader",
    "economic_reader",
    "etf_reader",
    "events_reader",
    "filings_reader",
    "fundamentals_reader",
    "fx_board_reader",
    "fx_rate_reader",
    "holders_reader",
    "insiders_reader",
    "instrument_search_reader",
    "macro_news_reader",
    "market_board_reader",
    "news_reader",
    "options_reader",
    "price_reader",
    "profile_reader",
    "security_summary_reader",
    "table_browser_reader",
    "universe_reader",
]
