"""Read ports over the repositories, returning DTOs instead of ORM entities.

Each protocol holds the reads ``fund`` runs through one repository, and each
method returns builtins or a frozen dataclass from this module. ``YFinanceRepository``
implements :class:`PriceReader`, ``FxRatesRepository`` :class:`FxRateReader` and
``UniverseRepository`` both :class:`UniverseReader` and
:class:`InstrumentSearchReader`; ``tests/test_ports.py`` holds them to the same
signatures. The four instrument-screen ports (:class:`ProfileReader`,
:class:`FundamentalsReader`, :class:`AnalystReader` and :class:`SecuritySummaryReader`)
return the frozen dataclasses of :mod:`portopt_db.instrument_views`, which carries the
units. The seven stored-data ports (:class:`HoldersReader`, :class:`InsidersReader`,
:class:`OptionsReader`, :class:`FilingsReader`, :class:`NewsReader`,
:class:`EventsReader` and :class:`CalendarReader`) return those of
:mod:`portopt_db.stored_views`, the ETF port (:class:`EtfReader`) those of
:mod:`portopt_db.etf_views`, and the macro ports (:class:`EconomicReader`,
:class:`FxBoardReader`, :class:`MarketBoardReader` and :class:`MacroNewsReader`) those
of :mod:`portopt_db.macro_views`. The module imports only the standard library and those
four siblings, so a consumer can type against a port without importing a repository.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from portopt_db.etf_views import EtfFacts, HoldingsView, MixView
from portopt_db.instrument_views import (
    AnalystView,
    EstimatesView,
    PeriodKind,
    ProfileView,
    SecuritySummary,
    StatementKind,
    StatementSummary,
    StatementTable,
    SurprisesView,
)
from portopt_db.macro_views import (
    MacroNewsFeed,
    PairLevel,
    QuoteBoard,
    SectorBoard,
    SectorDetail,
    SeriesLevel,
    SeriesPoint,
)
from portopt_db.stored_views import (
    CalendarKind,
    CalendarView,
    EventsView,
    FilingsView,
    HoldersView,
    InsidersView,
    NewsArticle,
    NewsFeed,
    OptionsExpiryView,
    OptionsView,
)


@dataclass(frozen=True)
class InstrumentSummary:
    """The ``instruments`` columns that identify and classify one listing.

    Attributes:
        id: The instrument's primary key, which the other ``PriceReader`` methods
            take.
        name: ``instruments.name`` as stored, or ``None``.
        instrument_type: ``instruments.instrument_type`` as stored, or ``None``.
        currency_code: ``instruments.currency_code`` as stored, or ``None``.
        delisted_at: ``instruments.delisted_at`` as stored, or ``None`` for a listing
            not marked delisted.
    """

    id: uuid.UUID
    name: str | None
    instrument_type: str | None
    currency_code: str | None
    delisted_at: dt.date | None


@dataclass(frozen=True)
class ProfileSummary:
    """The ``ticker_profiles`` columns that classify an instrument.

    Attributes:
        sector: ``ticker_profiles.sector`` (Yahoo's label) as stored, or ``None``.
        long_name: ``ticker_profiles.long_name`` as stored, or ``None``.
    """

    sector: str | None
    long_name: str | None


@dataclass(frozen=True)
class PriceBar:
    """One stored daily ``price_history`` row.

    The price columns stay in ``price_unit``, which can be a minor unit such as
    ``GBp``.

    Attributes:
        date: Trading date of the bar.
        open: Opening price, or ``None``.
        high: Highest price, or ``None``.
        low: Lowest price, or ``None``.
        close: Closing price, or ``None``.
        volume: Traded volume, or ``None``.
        dividends: Dividend recorded on this date, or ``None``.
        stock_splits: Split ratio recorded on this date, or ``None``.
        capital_gains: Fund capital-gain distribution recorded on this date, or
            ``None``.
        price_unit: Currency or minor unit the prices are quoted in, or ``None``.
    """

    date: dt.date
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: int | None
    dividends: float | None
    stock_splits: float | None
    capital_gains: float | None
    price_unit: str | None


@dataclass(frozen=True)
class InstrumentClass:
    """The ``instruments`` columns that classify one listing of a Yahoo symbol.

    Attributes:
        yfinance_ticker: The Yahoo symbol the row carries.
        id: The row's primary key.
        instrument_type: ``instruments.instrument_type`` as stored, or ``None``.
        asset_class: ``instruments.asset_class`` as stored.
        fi_subclass: ``instruments.fi_subclass`` as stored, or ``None``.
    """

    yfinance_ticker: str
    id: uuid.UUID
    instrument_type: str | None
    asset_class: str
    fi_subclass: str | None


@dataclass(frozen=True)
class FxRatePoint:
    """One daily rate, expressed in the base currency the caller asked for.

    Attributes:
        quote_currency: ISO-4217 code of the foreign unit being priced.
        date: Calendar date the rate applies to.
        rate: Base-currency units per one unit of ``quote_currency``.
    """

    quote_currency: str
    date: dt.date
    rate: float


@dataclass(frozen=True)
class InstrumentHit:
    """One listing an interactive search found.

    Attributes:
        ticker: ``instruments.ticker`` as stored, the exchange-native symbol.
        name: ``instruments.name`` as stored; the abbreviated ``short_name`` when the
            row has no full name.
        exchange: Name of the exchange the listing sits on, or ``None`` when the row
            has no exchange.
        instrument_type: ``instruments.instrument_type`` as stored, or an empty string
            when none is recorded.
        yfinance_ticker: ``instruments.yfinance_ticker`` as stored, the symbol Yahoo
            knows the listing by, or ``None`` when the row has none. It tells apart the
            listings of one ticker on different venues.
    """

    ticker: str
    name: str
    exchange: str | None
    instrument_type: str
    yfinance_ticker: str | None = None


@runtime_checkable
class PriceReader(Protocol):
    """Instrument, profile and daily-bar reads.

    Each read is keyed by Yahoo symbol or by instrument, except
    :meth:`newest_close_dates`, which spans every instrument.
    """

    def instrument_for(self, yfinance_ticker: str) -> InstrumentSummary | None:
        """Return the instrument listed under ``yfinance_ticker``.

        Args:
            yfinance_ticker: The Yahoo Finance symbol to look up.

        Returns:
            The listing's summary, an active listing chosen over a delisted one, or
            ``None`` when no instrument carries the symbol.
        """
        ...

    def profile_for(self, instrument_id: uuid.UUID) -> ProfileSummary | None:
        """Return the stored profile of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The profile's summary, or ``None`` when none is stored.
        """
        ...

    def price_bars_for(
        self,
        instrument_id: uuid.UUID,
        start_date: dt.date | None = None,
        end_date: dt.date | None = None,
        limit: int | None = None,
        ascending: bool = False,
    ) -> list[PriceBar]:
        """Return an instrument's stored daily bars within a date window.

        Args:
            instrument_id: The instrument's primary key.
            start_date: Inclusive lower bound; ``None`` leaves it open.
            end_date: Inclusive upper bound; ``None`` leaves it open.
            limit: Keep at most this many bars from the front of the order; ``None``
                keeps every bar in the window.
            ascending: Order the bars oldest first instead of newest first.

        Returns:
            The bars in the requested order; empty when none is stored.
        """
        ...

    def newest_close_dates(self, start: dt.date, end: dt.date) -> list[dt.date]:
        """Return each instrument's newest bar date with a close inside a window.

        Args:
            start: Inclusive lower bound on the bar date.
            end: Inclusive upper bound on the bar date.

        Returns:
            One date per instrument with a non-NULL close in the window, in no
            guaranteed order; empty when no instrument has one.
        """
        ...


@runtime_checkable
class FxRateReader(Protocol):
    """Daily FX-rate reads for one base currency."""

    def rates_for(
        self,
        base: str,
        quotes: Sequence[str] | None = None,
        start: dt.date | None = None,
        end: dt.date | None = None,
    ) -> list[FxRatePoint]:
        """Return the stored rates expressed in ``base``.

        Args:
            base: Base currency the rates are expressed in.
            quotes: Restrict to these quote currencies; ``None`` returns all.
            start: Inclusive lower date bound; ``None`` leaves it open.
            end: Inclusive upper date bound; ``None`` leaves it open.

        Returns:
            The rates ordered by quote currency, then date; empty when none matches.
        """
        ...


@runtime_checkable
class UniverseReader(Protocol):
    """Reads of the instrument universe: the classification of listings."""

    def instrument_classes_for(self, tickers: Collection[str]) -> list[InstrumentClass]:
        """Return the classification of every row that carries one of ``tickers``.

        A symbol that moved venues leaves a delisted row beside its live one, so a
        symbol can have several entries.

        Args:
            tickers: Yahoo symbols to look up; an empty collection matches no row.

        Returns:
            One entry per matching row, sorted by these keys in turn: not delisted
            before delisted, newer ``delisted_at`` first, newer ``created_at``
            first, then ``ticker`` and ``id``; empty when no row matches.
        """
        ...


@runtime_checkable
class InstrumentSearchReader(Protocol):
    """Search of the tradable universe by ticker or name, for a person typing."""

    def search_instruments(self, query: str, *, limit: int = 8) -> list[InstrumentHit]:
        """Return the active instruments whose ticker or name matches ``query``.

        The match is case-insensitive and ``%`` and ``_`` in ``query`` are literal
        characters. A listing is active when ``instruments.delisted_at`` is ``NULL``, and
        a delisted listing is never returned.

        Args:
            query: Text to look for. Control characters are dropped and only its first
                64 characters are used.
            limit: Most hits to return.

        Returns:
            One hit per listing, where a listing is the Yahoo symbol or, for a row
            without one, the ticker; the hit names the exchange that sorts first by
            name among the rows of its listing. An exact ticker comes before a ticker
            prefix before a ticker that contains the text before a name that contains
            it, and inside one of those groups the order is by ticker, then by Yahoo
            symbol with a missing one first; at most ``limit`` hits. Empty when
            ``query`` has no character left after the cleaning or ``limit`` is below 1.
        """
        ...


@runtime_checkable
class ProfileReader(Protocol):
    """Read-only access to one instrument's stored profile, for the DES screen.

    The reads run inside a read-only transaction under a statement time limit of
    :data:`portopt_db.instrument_views.READ_TIMEOUT_MS`.
    """

    def profile(self, instrument_id: uuid.UUID) -> ProfileView | None:
        """Return the instrument's latest stored profile.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The profile with its extras, share counts and last fiscal year end, or
            ``None`` when the instrument has no ``ticker_profiles`` row (an instrument
            with no profile still has a listing).
        """
        ...

    def quote_currency(self, instrument_id: uuid.UUID) -> str | None:
        """Return the currency the instrument's quote fields are in.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            ``ticker_profiles.currency`` as Yahoo spells it, ``GBp`` (pence) included,
            or ``None`` when there is no profile or it has no currency. It labels the
            price targets, which carry no currency of their own.
        """
        ...


@runtime_checkable
class FundamentalsReader(Protocol):
    """Read-only access to one instrument's statements, estimates and surprises.

    Every read is bounded by the limits of :mod:`portopt_db.instrument_views` and runs
    inside a read-only transaction under a statement time limit.
    """

    def statement_summaries(self, instrument_id: uuid.UUID) -> list[StatementSummary]:
        """List which statement groups are stored for the instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            One entry per stored ``(kind, period kind)`` group with its period count
            and newest period date; empty when nothing is stored, as for a fund.
        """
        ...

    def statement_table(
        self,
        instrument_id: uuid.UUID,
        kind: StatementKind,
        period_kind: PeriodKind,
    ) -> StatementTable | None:
        """Read the newest periods of one statement group.

        Args:
            instrument_id: The instrument's primary key.
            kind: The statement or the valuation panel.
            period_kind: ``ANNUAL`` or ``QUARTERLY`` for a statement, ``POINT_IN_TIME``
                for the valuation panel. A pair the ingestion never writes finds no
                rows.

        Returns:
            At most ``ANNUAL_PERIODS`` annual or ``QUARTERLY_PERIODS`` quarterly
            periods, newest first; for the valuation panel the newest weekly panel plus
            up to ``VALUATION_QUARTER_ENDS`` calendar quarter-end panels. ``None`` when
            no row matches.
        """
        ...

    def estimates(self, instrument_id: uuid.UUID) -> EstimatesView:
        """Read the forward estimates.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The earnings, revenue, growth, EPS-trend and revision rows, periods in the
            order ``0q``, ``+1q``, ``0y``, ``+1y`` and then ``+5y``, ``-5y``, ``LTG``;
            empty tuples and no stamp when the instrument has none.
        """
        ...

    def surprises(self, instrument_id: uuid.UUID) -> SurprisesView:
        """Read the earnings-surprise history and the earnings calendar.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``EARNINGS_HISTORY_QUARTERS`` reported quarters and up to
            ``EARNINGS_DATES_PER_SIDE`` earnings dates on each side of today, each list
            newest first; empty when the instrument has none.
        """
        ...


@runtime_checkable
class AnalystReader(Protocol):
    """Read-only access to one instrument's analyst ratings, targets and actions.

    The reads run inside a read-only transaction under a statement time limit.
    """

    def analysts(self, instrument_id: uuid.UUID) -> AnalystView:
        """Read the analyst data of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The rating snapshots ordered ``0m``, ``-1m``, ``-2m``, ``-3m``, the price
            targets or ``None``, the newest ``ANALYST_ACTION_LIMIT`` rating changes and
            the uncapped count of stored ones; empty tuples, no target and a zero count
            when the instrument has none.
        """
        ...


@runtime_checkable
class SecuritySummaryReader(Protocol):
    """Read-only summary of what is stored for one instrument, for the SEC screen.

    The read touches stamps and counts only, never a figure, and runs inside a
    read-only transaction under a statement time limit.
    """

    def summary(self, instrument_id: uuid.UUID) -> SecuritySummary:
        """Summarise the data stored for an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The fetch stamps of each domain, the stored statement groups and the
            analyst counts; an instrument with nothing stored gets zero counts and
            ``None`` stamps and dates, never an exception.
        """
        ...


@runtime_checkable
class HoldersReader(Protocol):
    """Read-only access to one instrument's holders, for the HDS screen.

    The read is bounded by :data:`portopt_db.stored_views.HOLDER_LIMIT` and runs inside
    a read-only transaction under a statement time limit.
    """

    def holders(self, instrument_id: uuid.UUID) -> HoldersView:
        """Read the stored holders of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The ownership breakdown or ``None``, and the institutional and fund holders
            each largest ``shares`` first and cut at ``HOLDER_LIMIT``; ``None``, empty
            tuples and no stamp when the instrument has none.
        """
        ...


@runtime_checkable
class InsidersReader(Protocol):
    """Read-only access to one instrument's insiders, for the INS screen.

    The read is bounded by the roster and transaction limits of
    :mod:`portopt_db.stored_views` and runs inside a read-only transaction under a
    statement time limit.
    """

    def insiders(self, instrument_id: uuid.UUID) -> InsidersView:
        """Read the insider summary, roster and transactions of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The six-month summary or ``None``, the roster newest transaction first cut
            at ``ROSTER_LIMIT``, the newest ``INSIDER_TRANSACTION_LIMIT`` transactions
            and the uncapped count of stored ones; ``None``, empty tuples, a zero count
            and no stamp when the instrument has none.
        """
        ...


@runtime_checkable
class OptionsReader(Protocol):
    """Read-only access to one instrument's options snapshot, for the OMON screen.

    A snapshot can hold about 3,000 contracts, so the reads are split: one for the
    expiry list with the nearest expiry, one for the contracts of a chosen expiry. Both
    run inside a read-only transaction under a statement time limit.
    """

    def options(self, instrument_id: uuid.UUID) -> OptionsView:
        """Read the newest options snapshot of an instrument, without the whole chain.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The snapshot date, every expiry of it with its contract count and the
            contracts of the nearest expiry on or after the snapshot date (the smallest
            expiry when none is later); ``OptionsView(None, (), None)`` when the
            instrument has no options.
        """
        ...

    def expiry(
        self, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
    ) -> OptionsExpiryView:
        """Read the contracts of one expiry of one snapshot.

        Args:
            instrument_id: The instrument's primary key.
            as_of: The snapshot date, ``OptionsView.as_of``.
            expiry: The expiry date, one of ``OptionsView.expiries``.

        Returns:
            The contracts ordered by strike, then type, cut at
            ``OPTIONS_EXPIRY_LIMIT``; an empty tuple when no row matches.
        """
        ...


@runtime_checkable
class FilingsReader(Protocol):
    """Read-only access to one instrument's SEC filings, for the FIL screen.

    The read is bounded by :data:`portopt_db.stored_views.FILINGS_LIMIT` and runs inside
    a read-only transaction under a statement time limit.
    """

    def filings(self, instrument_id: uuid.UUID) -> FilingsView:
        """Read the stored SEC filings of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``FILINGS_LIMIT`` filings by date, the uncapped total and the
            count per form type, the most frequent first; empty tuples, a zero total
            and no stamp when the instrument has none.
        """
        ...


@runtime_checkable
class NewsReader(Protocol):
    """Read-only access to one instrument's news, for the N screen.

    The feed read leaves the article bodies out; the body of one article, and the other
    instruments that carry it, are read when it is selected. Both run inside a
    read-only transaction under a statement time limit.
    """

    def news(self, instrument_id: uuid.UUID) -> NewsFeed:
        """Read the newest articles of an instrument, without their bodies.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``NEWS_LIMIT`` articles by publish time, the uncapped total, the
            fetch stamp and the newest publish time; an empty tuple, a zero total and
            no stamps when the instrument has none.
        """
        ...

    def article(self, instrument_id: uuid.UUID, news_uuid: str) -> NewsArticle | None:
        """Read the body of one article and the other instruments that carry it.

        Args:
            instrument_id: The instrument's primary key.
            news_uuid: Yahoo's article id, ``NewsItem.news_uuid``.

        Returns:
            The body, ``None`` inside the result when none is stored, and the other
            instruments carrying the same article within ``SIBLING_WINDOW_HOURS`` hours
            of its publish time, at most ``SIBLING_LIMIT``, with the uncapped count; no
            sibling when the article has no publish time. ``None`` when the instrument
            has no article with that id.
        """
        ...


@runtime_checkable
class EventsReader(Protocol):
    """Read-only access to one instrument's dated events, for the EVT screen.

    The read is bounded by the earnings, dividend and split limits of
    :mod:`portopt_db.stored_views` and runs inside a read-only transaction under a
    statement time limit.
    """

    def events(self, instrument_id: uuid.UUID) -> EventsView:
        """Read the earnings dates, dividends and splits of an instrument.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``EVENT_EARNINGS_PAST`` earnings dates on or before today and
            the next ``EVENT_EARNINGS_UPCOMING`` after it, ascending; the newest
            ``DIVIDEND_LIMIT`` dividends with the uncapped count; the newest
            ``SPLIT_LIMIT`` splits; empty tuples, a zero count and no stamp when the
            instrument has none.
        """
        ...


@runtime_checkable
class CalendarReader(Protocol):
    """Read-only access to the four market-wide calendars, for the CAL screen.

    The calendars name no instrument. The read is bounded by
    :data:`portopt_db.stored_views.CALENDAR_ROW_LIMIT` and by a window of at most
    :data:`portopt_db.stored_views.CALENDAR_MAX_DAYS` days, and runs inside a read-only
    transaction under a statement time limit.
    """

    def calendar(
        self, kind: CalendarKind, start: dt.date, end: dt.date
    ) -> CalendarView:
        """Read the rows of one calendar inside a date window.

        Args:
            kind: Which of the four calendars to read.
            start: The first day of the window.
            end: The last day of the window, inclusive.

        Returns:
            The rows ordered by date and cut at ``CALENDAR_ROW_LIMIT``, the exact count
            of the window and the newest stamp among its rows; an empty tuple, a zero
            count and no stamp for an empty window.

        Raises:
            ValueError: ``end`` is before ``start`` or the window is wider than
                ``CALENDAR_MAX_DAYS`` days.
        """
        ...


@runtime_checkable
class EtfReader(Protocol):
    """Read-only access to one fund's composition and facts, for the ETF screens.

    Every read is bounded by the limits of :mod:`portopt_db.etf_views` and runs inside a
    read-only transaction under a statement time limit.
    """

    def instrument_type(self, instrument_id: uuid.UUID) -> str | None:
        """Return what kind of instrument a listing is.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The stored type (``ETF`` for a fund), or ``None`` for an unknown instrument
            or one without a type.
        """
        ...

    def holdings(self, instrument_id: uuid.UUID) -> HoldingsView | None:
        """Read the newest holdings snapshot of a fund.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The constituents, largest weight first then by symbol, cut at
            ``HOLDINGS_LIMIT``; ``None`` when nothing is stored.
        """
        ...

    def mix(self, instrument_id: uuid.UUID) -> MixView | None:
        """Read what a fund is made of, each part at its own newest snapshot.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The asset, sector, valuation, bond and rating parts, a part without rows
            being ``None``; ``None`` when all five are absent.
        """
        ...

    def facts(self, instrument_id: uuid.UUID) -> EtfFacts | None:
        """Read a fund's fees, size and identity.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The facts, a missing figure being ``None``; ``None`` when the fund has no
            metadata row and no operations snapshot.
        """
        ...


@runtime_checkable
class EconomicReader(Protocol):
    """Read-only access to the stored economic series, for the ECO screen.

    Every read is bounded by the limits of :mod:`portopt_db.macro_views` and runs inside
    a read-only transaction under a statement time limit. A missing or non-finite value
    is skipped, as if the observation did not exist.
    """

    def levels(self, series_ids: Sequence[str]) -> tuple[SeriesLevel, ...]:
        """Read where each of the named series stands.

        Args:
            series_ids: FRED identifiers, matched exactly.

        Returns:
            One level per series that has a value, in the order asked.
        """
        ...

    def history(self, series_id: str) -> tuple[SeriesPoint, ...]:
        """Read one series' newest observations.

        Args:
            series_id: The FRED identifier, matched exactly.

        Returns:
            At most ``SERIES_LIMIT`` observations, oldest first; empty for a series
            with nothing stored.
        """
        ...


@runtime_checkable
class FxBoardReader(Protocol):
    """Read-only access to the stored currency rates, for the FX screen.

    Every read is bounded by the limits of :mod:`portopt_db.macro_views` and runs inside
    a read-only transaction under a statement time limit. A non-finite rate is skipped,
    as if the observation did not exist.
    """

    def pairs(self) -> tuple[PairLevel, ...]:
        """Read where each stored pair stands.

        Returns:
            At most ``PAIR_LIMIT`` pairs, ordered by base then quote code.
        """
        ...

    def history(self, base: str, quote: str) -> tuple[SeriesPoint, ...]:
        """Read one pair's newest rates.

        Args:
            base: ISO-4217 code the rate is expressed in.
            quote: ISO-4217 code of the unit being priced.

        Returns:
            At most ``SERIES_LIMIT`` rates, oldest first; empty for a pair that is not
            stored.
        """
        ...


@runtime_checkable
class MarketBoardReader(Protocol):
    """Read-only access to the index quotes and sector rollups, for the MKTS screen.

    Every read is bounded by the limits of :mod:`portopt_db.macro_views` and runs inside
    a read-only transaction under a statement time limit. A figure that is not finite
    reads as ``None``, and it takes no place ahead of a finite one.
    """

    def quotes(self) -> QuoteBoard:
        """Read the newest quote snapshot of every market.

        Returns:
            At most ``QUOTE_LIMIT`` quotes; an empty board with nothing stored.
        """
        ...

    def sectors(self, region: str) -> SectorBoard:
        """Read the sectors of one region, each at its newest snapshot.

        Args:
            region: ISO 3166 alpha-2 code, matched exactly.

        Returns:
            At most ``SECTOR_LIMIT`` sectors; an empty board for a region with none.
        """
        ...

    def sector_detail(self, sector_key: str, region: str) -> SectorDetail:
        """Read the industries and largest companies of one sector.

        Args:
            sector_key: Yahoo's sector slug, matched exactly.
            region: ISO 3166 alpha-2 code, matched exactly.

        Returns:
            The lists of the sector's newest snapshot, at most ``INDUSTRY_LIMIT`` and
            ``COMPANY_LIMIT`` long; both empty for a sector that is not stored.
        """
        ...


@runtime_checkable
class MacroNewsReader(Protocol):
    """Read-only access to the macro news, for the TOP screen.

    Every read is bounded by the limits of :mod:`portopt_db.macro_views` and runs inside
    a read-only transaction under a statement time limit.
    """

    def headlines(self, theme: str | None) -> MacroNewsFeed:
        """Read the newest headlines of one theme, or of all.

        Args:
            theme: The stored theme name, or ``None`` for every article.

        Returns:
            At most ``MACRO_NEWS_LIMIT`` headlines, the newest first; an empty feed with
            nothing stored.
        """
        ...

    def body(self, news_id: uuid.UUID) -> str | None:
        """Read the text of one article.

        Args:
            news_id: The id of a headline of :meth:`headlines`.

        Returns:
            The full text, else the snippet, else ``None`` when neither is stored or
            the article is gone.
        """
        ...


__all__ = [
    "AnalystReader",
    "CalendarReader",
    "EconomicReader",
    "EtfReader",
    "EventsReader",
    "FilingsReader",
    "FundamentalsReader",
    "FxBoardReader",
    "FxRatePoint",
    "FxRateReader",
    "HoldersReader",
    "InsidersReader",
    "InstrumentClass",
    "InstrumentHit",
    "InstrumentSearchReader",
    "InstrumentSummary",
    "MacroNewsReader",
    "MarketBoardReader",
    "NewsReader",
    "OptionsReader",
    "PriceBar",
    "PriceReader",
    "ProfileReader",
    "ProfileSummary",
    "SecuritySummaryReader",
    "UniverseReader",
]
