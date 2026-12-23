"""The result types, limits and enums of the cockpit's stored-data screens.

The HDS, INS, OMON, FIL, N, EVT and CAL screens read stored Yahoo data without writing
anything. :mod:`portopt_db.ports` declares the seven readers the cockpit types against
(``HoldersReader``, ``InsidersReader``, ``OptionsReader``, ``FilingsReader``,
``NewsReader``, ``EventsReader`` and ``CalendarReader``) and every one of them returns
the frozen dataclasses defined here. This module imports only the standard library, so
a view can name the types and a test can fake a reader without importing SQLAlchemy or
a repository.

Units follow the stored columns and nothing is converted:

* A share, contract or holder count is a plain integer.
* A percent held and an implied volatility are fractions (``0.25`` is 25 %), shown as a
  percent. The stored value is not clipped: a percent held can be above ``1`` (Yahoo
  reports an institutions figure of ``255.87`` for some listings) and an implied
  volatility reaches ``13.9`` on an illiquid contract.
* ``surprise_percent`` is the one percent field in percent points (``6.74`` is 6.74 %).
* Money has no currency column in these tables, so the unit was measured. A holder
  ``value`` is shares times the price in the listing's quote unit (pence for a ``GBp``
  listing). An insider ``value`` is in US dollars whatever the listing. Option strikes,
  bids, asks, last prices and dividend amounts are per share in the quote unit.
  Earnings estimates and actuals carry no currency at all. The reader hands over what is
  stored; the screen labels it.
* Every ``total`` counts all the rows stored for the instrument (or, for a calendar, in
  the window) while the tuple beside it holds at most the limit named in its docstring.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import TypeAlias

HOLDER_LIMIT = 100
ROSTER_LIMIT = 100
INSIDER_TRANSACTION_LIMIT = 200
OPTIONS_EXPIRY_LIMIT = 1_000
FILINGS_LIMIT = 200
NEWS_LIMIT = 100
SIBLING_LIMIT = 25
# Four of 710 articles shared by several instruments carry a different publish time under
# each of them, so an exact-time match would miss those; an hour does not.
SIBLING_WINDOW_HOURS = 1
EVENT_EARNINGS_PAST = 12
EVENT_EARNINGS_UPCOMING = 8
DIVIDEND_LIMIT = 40
SPLIT_LIMIT = 20
CALENDAR_ROW_LIMIT = 2_000
# The economic calendar holds about 450 rows a week, so a 30-day window of it still
# fits under CALENDAR_ROW_LIMIT.
CALENDAR_MAX_DAYS = 30


class CalendarKind(str, Enum):
    """Which of the four market-wide calendars a read or a screen concerns.

    Each value is the key the reader and the cockpit use for one calendar table:
    ``earnings_calendar``, ``ipo_calendar``, ``split_calendar`` and
    ``economic_event_calendar``.
    """

    EARNINGS = "earnings"
    IPO = "ipo"
    SPLITS = "splits"
    ECONOMIC = "economic"


@dataclass(frozen=True)
class MajorHolders:
    """The ownership breakdown Yahoo reports for one instrument (``major_holders``).

    Every percent is a fraction (``0.6`` is 60 %) as stored, so a figure above ``1`` is
    shown as stored. A field whose name differs from its stored column is listed here
    with the column it comes from.

    Attributes:
        insiders_percent: The fraction held by insiders,
            ``insiders_percent_held``.
        institutions_percent: The fraction held by institutions,
            ``institutions_percent_held``; Yahoo reports values far above ``1`` for
            some listings.
        institutions_float_percent: The fraction of the free float held by
            institutions, ``institutions_float_percent_held``.
        institutions_count: The number of institutional holders.
    """

    insiders_percent: Decimal | None
    institutions_percent: Decimal | None
    institutions_float_percent: Decimal | None
    institutions_count: int | None


@dataclass(frozen=True)
class HolderRow:
    """One institutional or fund holder of an instrument.

    Built from ``institutional_holders`` and ``mutual_fund_holders``, which have the
    same columns.

    Attributes:
        name: The holder's name, ``holder_name``.
        date_reported: The date the holder last reported its position.
        shares: The number of shares held.
        value: The position's value in whole units of the listing's quote unit (pence
            for a ``GBp`` listing); the table has no currency column.
        pct_held: The fraction of the instrument's shares the holder owns (``0.09``
            is 9 %).
    """

    name: str
    date_reported: dt.date | None
    shares: int | None
    value: int | None
    pct_held: Decimal | None


@dataclass(frozen=True)
class HoldersView:
    """What is stored about the holders of one instrument.

    Attributes:
        major: The ownership breakdown; ``None`` when the instrument has none.
        institutions: The institutional holders, largest ``shares`` first, at most
            ``HOLDER_LIMIT``.
        funds: The mutual fund holders, largest ``shares`` first, at most
            ``HOLDER_LIMIT``.
        updated_at: The newest ``updated_at`` among everything returned; ``None`` when
            nothing is stored.
    """

    major: MajorHolders | None
    institutions: tuple[HolderRow, ...]
    funds: tuple[HolderRow, ...]
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class InsiderSummary:
    """The six-month insider buy and sell summary (``insider_purchases``).

    Attributes:
        purchase_shares: The shares insiders bought.
        sale_shares: The shares insiders sold.
        net_shares: Bought minus sold, as Yahoo reports it; negative for a net sale.
        total_insider_shares: The shares insiders hold in total.
    """

    purchase_shares: int | None
    sale_shares: int | None
    net_shares: int | None
    total_insider_shares: int | None


@dataclass(frozen=True)
class RosterRow:
    """One insider on the company's roster (``insider_roster``).

    Attributes:
        name: The insider's name, ``insider_name``.
        position: The insider's role at the company.
        most_recent_transaction: Yahoo's text for the insider's latest transaction.
        latest_transaction_date: The date of that transaction.
        shares_owned_directly: The shares the insider owns directly.
    """

    name: str
    position: str | None
    most_recent_transaction: str | None
    latest_transaction_date: dt.date | None
    shares_owned_directly: int | None


@dataclass(frozen=True)
class InsiderTransaction:
    """One insider transaction (``insider_transactions``).

    Attributes:
        start_date: The transaction date.
        insider: The insider's name, ``insider_name``.
        position: The insider's role at the company.
        transaction_type: Yahoo's free text for the kind of transaction; the set of
            values is open.
        shares: The number of shares moved.
        value: The transaction's value in whole US dollars whatever the listing's
            currency; the table has no currency column.
        ownership: Yahoo's short code for how the shares are held, as stored.
    """

    start_date: dt.date | None
    insider: str
    position: str | None
    transaction_type: str
    shares: int | None
    value: int | None
    ownership: str | None


@dataclass(frozen=True)
class InsidersView:
    """What is stored about the insiders of one instrument.

    Attributes:
        summary: The six-month summary; ``None`` when the instrument has none.
        roster: The roster, newest ``latest_transaction_date`` first, at most
            ``ROSTER_LIMIT``.
        transactions: The newest transactions by ``start_date``, at most
            ``INSIDER_TRANSACTION_LIMIT``.
        transactions_total: How many transactions are stored, uncapped.
        updated_at: The newest ``updated_at`` among the summary, the roster and the
            transactions; ``None`` when nothing is stored.
    """

    summary: InsiderSummary | None
    roster: tuple[RosterRow, ...]
    transactions: tuple[InsiderTransaction, ...]
    transactions_total: int
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class ExpiryCount:
    """One expiry of an options snapshot and how many contracts it holds.

    Attributes:
        expiry: The expiry date.
        contracts: The number of calls and puts stored for it, uncapped.
    """

    expiry: dt.date
    contracts: int


@dataclass(frozen=True)
class OptionContract:
    """One option contract of a snapshot (``options_chain``).

    Prices are per share in the listing's quote unit; the table has no currency column.

    Attributes:
        strike: The strike price.
        option_type: ``call`` or ``put``.
        bid: The best bid.
        ask: The best ask.
        last_price: The last traded price.
        volume: The contracts traded in the session.
        open_interest: The open contracts.
        implied_volatility: The implied volatility as a fraction (``0.3`` is 30 %); it
            reaches ``13.9`` on illiquid contracts and is shown as stored.
        in_the_money: Whether Yahoo flagged the contract in the money; ``None`` when
            it did not say.
        contract_symbol: Yahoo's contract symbol, unique within a snapshot.
    """

    strike: Decimal | None
    option_type: str
    bid: Decimal | None
    ask: Decimal | None
    last_price: Decimal | None
    volume: int | None
    open_interest: int | None
    implied_volatility: Decimal | None
    in_the_money: bool | None
    contract_symbol: str


@dataclass(frozen=True)
class OptionsExpiryView:
    """The contracts of one expiry of one options snapshot.

    Attributes:
        as_of: The snapshot date.
        expiry: The expiry date.
        contracts: The contracts ordered by strike then type, at most
            ``OPTIONS_EXPIRY_LIMIT``; the matching :class:`ExpiryCount` says how many
            are stored.
    """

    as_of: dt.date
    expiry: dt.date
    contracts: tuple[OptionContract, ...]


@dataclass(frozen=True)
class OptionsView:
    """The newest options snapshot of one instrument, without the whole chain.

    A chain can hold about 3,000 contracts over two dozen expiries, so only the expiry
    list and the contracts of the nearest expiry come with it; the others are read one
    at a time.

    Attributes:
        as_of: The newest snapshot date; ``None`` when no options are stored.
        expiries: Every expiry of that snapshot with its contract count, ascending.
        first: The contracts of the nearest expiry on or after ``as_of`` (the smallest
            expiry when none is later); ``None`` when no options are stored.
    """

    as_of: dt.date | None
    expiries: tuple[ExpiryCount, ...]
    first: OptionsExpiryView | None


@dataclass(frozen=True)
class Filing:
    """One SEC filing (``sec_filings``).

    Attributes:
        filing_date: The date the filing was made.
        form_type: The SEC form (``10-K``, ``8-K``).
        title: The filing's title.
        url: The link to the filing; ``None`` when Yahoo gave none. It is shown as text
            and never opened.
    """

    filing_date: dt.date | None
    form_type: str
    title: str
    url: str | None


@dataclass(frozen=True)
class FormCount:
    """How many stored filings carry one form type.

    Attributes:
        form_type: The SEC form.
        filings: The number of stored filings of that form, uncapped.
    """

    form_type: str
    filings: int


@dataclass(frozen=True)
class FilingsView:
    """What is stored about the SEC filings of one instrument.

    Attributes:
        filings: The newest filings by ``filing_date``, at most ``FILINGS_LIMIT``.
        total: How many filings are stored, uncapped.
        forms: The count per form type, the most frequent first.
        updated_at: The newest ``updated_at`` of the instrument's filings; ``None``
            when none is stored.
    """

    filings: tuple[Filing, ...]
    total: int
    forms: tuple[FormCount, ...]
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class NewsItem:
    """One news article of an instrument's feed, without its body (``ticker_news``).

    Attributes:
        news_uuid: Yahoo's article id; the same article carries the same id under every
            instrument whose feed returned it.
        publish_time: When the article was published.
        publisher: The publisher's name.
        title: The headline.
        link: The article's URL, shown as text and never opened.
        has_body: Whether a body is stored for the article; the body itself is read
            only for a selected article, :class:`NewsArticle`.
    """

    news_uuid: str
    publish_time: dt.datetime | None
    publisher: str | None
    title: str | None
    link: str | None
    has_body: bool


@dataclass(frozen=True)
class NewsFeed:
    """What is stored about the news of one instrument.

    Attributes:
        articles: The newest articles by ``publish_time``, at most ``NEWS_LIMIT``.
        total: How many articles are stored for the instrument, uncapped.
        fetched_at: The newest ``updated_at`` of the instrument's articles, when the
            feed was last fetched; ``None`` when none is stored.
        newest_article: The newest ``publish_time``, to read beside ``fetched_at``
            because a fetch can return only old articles; ``None`` when none is stored.
    """

    articles: tuple[NewsItem, ...]
    total: int
    fetched_at: dt.datetime | None
    newest_article: dt.datetime | None


@dataclass(frozen=True)
class Sibling:
    """Another instrument whose feed returned the same article.

    Attributes:
        symbol: The instrument's Yahoo symbol.
        name: The instrument's name; ``None`` when it has none.
    """

    symbol: str
    name: str | None


@dataclass(frozen=True)
class NewsArticle:
    """The body of one stored article and where else it appeared.

    Attributes:
        news_uuid: Yahoo's article id.
        body: The article's text, ``full_content``; ``None`` when no body is stored.
            It is not cut here and a screen limits what it draws.
        siblings: The other instruments that carry the same article with a publish
            time within ``SIBLING_WINDOW_HOURS`` hours of this one, at most
            ``SIBLING_LIMIT``; empty when the article has no publish time.
        siblings_total: How many other instruments match, uncapped.
    """

    news_uuid: str
    body: str | None
    siblings: tuple[Sibling, ...]
    siblings_total: int


@dataclass(frozen=True)
class EarningsEvent:
    """One earnings date of an instrument (``earnings_dates``).

    Attributes:
        earnings_date: The reporting date, past or upcoming.
        eps_estimate: The consensus EPS estimate; the table has no currency column.
        eps_actual: The reported EPS; ``None`` for a date not yet reported.
        surprise_percent: The surprise in percent points (``6.74`` is 6.74 %), not a
            fraction.
    """

    earnings_date: dt.date | None
    eps_estimate: Decimal | None
    eps_actual: Decimal | None
    surprise_percent: Decimal | None


@dataclass(frozen=True)
class Dividend:
    """One dividend payment (``dividends``).

    Attributes:
        date: The ex-dividend date.
        amount: The payment per share in the listing's quote unit (pence for a ``GBp``
            listing); the table has no currency column.
    """

    date: dt.date | None
    amount: Decimal | None


@dataclass(frozen=True)
class Split:
    """One stock split (``stock_splits``).

    Attributes:
        date: The split date.
        ratio: The new shares per old share (``4`` is a four-for-one split, ``0.5`` a
            one-for-two reverse split).
    """

    date: dt.date | None
    ratio: Decimal | None


@dataclass(frozen=True)
class EventsView:
    """The dated corporate events stored for one instrument.

    Attributes:
        earnings: The newest ``EVENT_EARNINGS_PAST`` earnings dates on or before today
            and the next ``EVENT_EARNINGS_UPCOMING`` after it, ascending by date.
        dividends: The newest dividends by date, at most ``DIVIDEND_LIMIT``.
        dividends_total: How many dividends are stored, uncapped.
        splits: The newest splits, at most ``SPLIT_LIMIT``.
        updated_at: The newest ``updated_at`` among the three tables; ``None`` when
            nothing is stored.
    """

    earnings: tuple[EarningsEvent, ...]
    dividends: tuple[Dividend, ...]
    dividends_total: int
    splits: tuple[Split, ...]
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class EarningsCalendarRow:
    """One row of the market-wide earnings calendar (``earnings_calendar``).

    Attributes:
        event_date: The reporting date.
        ticker: Yahoo's ticker for the company, which is not always a symbol of the
            instrument universe.
        company: The company's name, ``company_name``.
        eps_estimate: The consensus EPS estimate; no currency is stored.
        eps_actual: The reported EPS; ``None`` for a date not yet reported.
        surprise_percent: The surprise in percent points, ``eps_surprise_pct``.
    """

    event_date: dt.date | None
    ticker: str
    company: str | None
    eps_estimate: Decimal | None
    eps_actual: Decimal | None
    surprise_percent: Decimal | None


@dataclass(frozen=True)
class IpoCalendarRow:
    """One row of the market-wide IPO calendar (``ipo_calendar``).

    Attributes:
        ipo_date: The listing or pricing date.
        ticker: Yahoo's ticker for the company.
        company: The company's name, ``company_name``.
        exchange: The exchange it lists on, as Yahoo spells it.
        currency: The currency it is priced in.
    """

    ipo_date: dt.date | None
    ticker: str
    company: str | None
    exchange: str | None
    currency: str | None


@dataclass(frozen=True)
class SplitCalendarRow:
    """One row of the market-wide split calendar (``split_calendar``).

    Attributes:
        split_date: The split date.
        ticker: Yahoo's ticker for the company.
        company: The company's name, ``company_name``.
        ratio: Yahoo's text for the ratio (``4:1``); a string here, unlike
            :attr:`Split.ratio`, because the calendar stores it as text.
    """

    split_date: dt.date | None
    ticker: str
    company: str | None
    ratio: str | None


@dataclass(frozen=True)
class EconomicCalendarRow:
    """One row of the market-wide economic calendar (``economic_event_calendar``).

    The row names no instrument, so a screen offers no ticker link for it. ``actual``
    and ``prior`` are Yahoo's text, with its own unit (``3.1%``, ``225K``).

    Attributes:
        event_date: The release date.
        country: The country the release concerns.
        event: The release's name.
        actual: The published figure as text; ``None`` before the release.
        prior: The previous figure as text.
    """

    event_date: dt.date | None
    country: str
    event: str
    actual: str | None
    prior: str | None


CalendarRow: TypeAlias = (
    EarningsCalendarRow | IpoCalendarRow | SplitCalendarRow | EconomicCalendarRow
)


@dataclass(frozen=True)
class CalendarView:
    """The rows of one market-wide calendar inside a date window.

    Attributes:
        kind: Which calendar it is; every row in :attr:`rows` is of the matching type.
        start: The first day of the window, as asked.
        end: The last day of the window, as asked, inclusive.
        rows: The rows ordered by date, at most ``CALENDAR_ROW_LIMIT``.
        total: How many rows the window holds, uncapped; larger than ``len(rows)`` when
            the window was cut.
        updated_at: The newest ``updated_at`` among the rows of the window; ``None``
            when the window is empty, because the stamp of the whole table is not read.
    """

    kind: CalendarKind
    start: dt.date
    end: dt.date
    rows: tuple[CalendarRow, ...]
    total: int
    updated_at: dt.datetime | None


__all__ = [
    "CALENDAR_MAX_DAYS",
    "CALENDAR_ROW_LIMIT",
    "DIVIDEND_LIMIT",
    "EVENT_EARNINGS_PAST",
    "EVENT_EARNINGS_UPCOMING",
    "FILINGS_LIMIT",
    "HOLDER_LIMIT",
    "INSIDER_TRANSACTION_LIMIT",
    "NEWS_LIMIT",
    "OPTIONS_EXPIRY_LIMIT",
    "ROSTER_LIMIT",
    "SIBLING_LIMIT",
    "SIBLING_WINDOW_HOURS",
    "SPLIT_LIMIT",
    "CalendarKind",
    "CalendarRow",
    "CalendarView",
    "Dividend",
    "EarningsCalendarRow",
    "EarningsEvent",
    "EconomicCalendarRow",
    "EventsView",
    "ExpiryCount",
    "Filing",
    "FilingsView",
    "FormCount",
    "HolderRow",
    "HoldersView",
    "InsiderSummary",
    "InsiderTransaction",
    "InsidersView",
    "IpoCalendarRow",
    "MajorHolders",
    "NewsArticle",
    "NewsFeed",
    "NewsItem",
    "OptionContract",
    "OptionsExpiryView",
    "OptionsView",
    "RosterRow",
    "Sibling",
    "Split",
    "SplitCalendarRow",
]
