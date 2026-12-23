"""The result types and limits of the cockpit's Macro screens.

The ECO, FX, MKTS and TOP screens read the stored economic series, currency rates, index
quotes, sector rollups and macro news without writing anything.
:class:`portopt_db.ports.EconomicReader`, :class:`portopt_db.ports.FxBoardReader`,
:class:`portopt_db.ports.MarketBoardReader` and
:class:`portopt_db.ports.MacroNewsReader` are the readers the cockpit types against and
they return the frozen dataclasses defined here. This module imports only the standard
library, so a view can name the types and a test can fake a reader without importing
SQLAlchemy or a repository.

Values follow the stored columns and nothing is converted:

* A series value is in the series' own unit, which the database does not record.
* A rate is the number of base-currency units for one unit of the quote currency.
* A quote's price and change are in a currency the database does not record, and its
  change percent is in percent points (``1.25`` is 1.25 %).
* A sector's market weight and a company's weight are fractions.

A figure that is not stored or not finite is ``None``.

A value compared with the latest one is taken from the stored history: the observation
before it, or the newest one on or before the latest date minus ``MONTH_BACK_DAYS`` or
``YEAR_BACK_DAYS`` days, and ``None`` when the history does not reach that far.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass

SERIES_LIMIT = 5_000
PAIR_LIMIT = 100
MONTH_BACK_DAYS = 30
YEAR_BACK_DAYS = 365
QUOTE_LIMIT = 500
SECTOR_LIMIT = 50
INDUSTRY_LIMIT = 100
COMPANY_LIMIT = 100
MACRO_NEWS_LIMIT = 200
# The most themes of one article the headline read takes.
THEME_LIMIT = 20
# The order the market groups are listed in; a market not named here follows them.
MARKET_ORDER = (
    "US",
    "GB",
    "ASIA",
    "EUROPE",
    "RATES",
    "COMMODITIES",
    "CURRENCIES",
    "CRYPTOCURRENCIES",
)


@dataclass(frozen=True)
class SeriesPoint:
    """One observation of a series or of a currency pair.

    Attributes:
        date: The observation's date.
        value: The stored figure.
    """

    date: dt.date
    value: float


@dataclass(frozen=True)
class SeriesLevel:
    """Where one economic series stands (``fred_observations``).

    Attributes:
        series_id: The series' FRED identifier.
        latest: The newest stored value.
        date: The observation date of :attr:`latest`.
        previous: The value of the observation before it.
        year_ago: The newest value on or before a year before :attr:`date`.
        updated_at: When the latest observation was last fetched.
    """

    series_id: str
    latest: float
    date: dt.date
    previous: float | None
    year_ago: float | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class PairLevel:
    """Where one currency pair stands (``fx_rates``).

    Attributes:
        base: ISO-4217 code the rate is expressed in.
        quote: ISO-4217 code of the unit being priced.
        rate: The newest stored rate, base units per one quote unit.
        date: The date of :attr:`rate`.
        day_ago: The rate of the observation before it.
        month_ago: The newest rate on or before a month before :attr:`date`.
        year_ago: The newest rate on or before a year before :attr:`date`.
        updated_at: When the latest rate was last fetched.
    """

    base: str
    quote: str
    rate: float
    date: dt.date
    day_ago: float | None
    month_ago: float | None
    year_ago: float | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class QuoteRow:
    """One quoted symbol of a market's newest snapshot (``market_summaries``).

    Attributes:
        market: The stored market identifier, such as ``US``.
        symbol: The Yahoo symbol of the index, rate, commodity or currency.
        name: Its short name, or ``None``.
        price: The quoted price, in a currency the database does not record.
        change: The move from the previous close, in the price's unit.
        change_percent: The same move in percent points.
        state: The session state Yahoo reported, or ``None``.
        as_of: The day of the market's snapshot.
        updated_at: When the row was last fetched.
    """

    market: str
    symbol: str
    name: str | None
    price: float | None
    change: float | None
    change_percent: float | None
    state: str | None
    as_of: dt.date
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class QuoteBoard:
    """The newest quote snapshot of every market.

    Attributes:
        rows: The quotes, by market in ``MARKET_ORDER`` and by symbol inside one.
        as_of: The newest snapshot day of any market, ``None`` with no row.
        updated_at: The newest fetch of any row, ``None`` with no stamp.
    """

    rows: tuple[QuoteRow, ...]
    as_of: dt.date | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class SectorRow:
    """One sector of a region, at its newest snapshot (``sector_snapshots``).

    Attributes:
        sector_key: Yahoo's sector slug, such as ``technology``.
        name: The sector's name, or the slug when none is stored.
        market_weight: The sector's share of the total market, or ``None``.
        companies_count: How many companies it holds, or ``None``.
        as_of: The day of the snapshot.
        updated_at: When the snapshot was last fetched.
    """

    sector_key: str
    name: str
    market_weight: float | None
    companies_count: int | None
    as_of: dt.date
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class SectorBoard:
    """The sectors of one region.

    Attributes:
        region: The ISO 3166 alpha-2 code asked for.
        rows: The sectors, the largest market weight first and those without one after
            them by name.
        as_of: The newest snapshot day of any sector, ``None`` with no row.
        updated_at: The newest fetch of any sector, ``None`` with no stamp.
    """

    region: str
    rows: tuple[SectorRow, ...]
    as_of: dt.date | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class CompanyRow:
    """One of a sector's largest companies (``sector_top_companies``).

    Attributes:
        symbol: Its Yahoo symbol.
        name: Its name, or ``None``.
        weight: Its share of the sector, or ``None``.
        rating: The analysts' consensus as stored, or ``None``.
        known: Whether a listing of the instrument universe carries the symbol.
    """

    symbol: str
    name: str | None
    weight: float | None
    rating: str | None
    known: bool


@dataclass(frozen=True)
class SectorDetail:
    """The industries and largest companies of one sector in one region.

    Attributes:
        sector_key: Yahoo's sector slug.
        region: The ISO 3166 alpha-2 code.
        industries: The industry names (the slug when a name is not stored), in order.
        companies: The companies, the largest weight first and those without one last.
        as_of: The day of the sector snapshot both lists belong to, ``None`` when the
            sector is not stored for the region.
    """

    sector_key: str
    region: str
    industries: tuple[str, ...]
    companies: tuple[CompanyRow, ...]
    as_of: dt.date | None


@dataclass(frozen=True)
class MacroHeadline:
    """One macro news article without its text (``macro_news``).

    Attributes:
        news_id: The id of the article's row, which the body is read by.
        publish_time: When it was published, or ``None``.
        publisher: Who published it, or ``None``.
        title: Its headline, or ``None``.
        link: Its address, or ``None``.
        themes: The macro themes it was tagged with, by name.
    """

    news_id: uuid.UUID
    publish_time: dt.datetime | None
    publisher: str | None
    title: str | None
    link: str | None
    themes: tuple[str, ...]


@dataclass(frozen=True)
class MacroNewsFeed:
    """The newest macro headlines, of one theme or of all.

    Attributes:
        articles: The newest headlines, at most ``MACRO_NEWS_LIMIT``; an article with no
            publication time comes after every dated one.
        total: How many articles of the theme are stored.
        fetched_at: The newest fetch of any macro article, ``None`` with none stored.
        newest_article: The newest publication time among the theme's articles.
    """

    articles: tuple[MacroHeadline, ...]
    total: int
    fetched_at: dt.datetime | None
    newest_article: dt.datetime | None


__all__ = [
    "COMPANY_LIMIT",
    "INDUSTRY_LIMIT",
    "MACRO_NEWS_LIMIT",
    "MARKET_ORDER",
    "MONTH_BACK_DAYS",
    "PAIR_LIMIT",
    "QUOTE_LIMIT",
    "SECTOR_LIMIT",
    "SERIES_LIMIT",
    "THEME_LIMIT",
    "YEAR_BACK_DAYS",
    "CompanyRow",
    "MacroHeadline",
    "MacroNewsFeed",
    "PairLevel",
    "QuoteBoard",
    "QuoteRow",
    "SectorBoard",
    "SectorDetail",
    "SectorRow",
    "SeriesLevel",
    "SeriesPoint",
]
