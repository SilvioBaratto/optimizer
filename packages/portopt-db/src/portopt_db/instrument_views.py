"""The result types, limits and enums of the cockpit's instrument screens.

The DES, FA, ANR and SEC screens read one instrument's stored Yahoo data without
writing anything. :mod:`portopt_db.ports` declares the four readers the cockpit types
against (``ProfileReader``, ``FundamentalsReader``, ``AnalystReader`` and
``SecuritySummaryReader``) and every one of them returns the frozen dataclasses defined
here. This module imports only the standard library, so a view can name the types and a
test can fake a reader without importing SQLAlchemy or a repository.

Units follow the stored columns and nothing is converted:

* Money is in whole currency units of the currency the table that holds it names (a
  statement's ``currency_code``, an estimate's ``currency``, the profile's ``currency``
  for quote fields and price targets). The profile currency can be a minor unit such as
  ``GBp``, pence, and then the quote fields are in pence.
* A fraction is a plain ratio (``0.12`` is 12 %), except the two fields documented as
  percent points (the earnings surprises, where ``6.74`` is 6.74 %).
* A forward period is a relative label (``0q``, ``+1q``, ``0y``, ``+1y``, and for growth
  ``+5y``, ``-5y`` and ``LTG``), and an analyst rating snapshot a signed month offset
  (``0m``, ``-1m``, ``-2m``, ``-3m``). Neither is a calendar date: the same label names
  a later period after each quarter or year end, so it is shown together with the
  ``updated_at`` stamp of its fetch.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

READ_TIMEOUT_MS = 5_000
ANNUAL_PERIODS = 8
QUARTERLY_PERIODS = 12
# A quarter-end is 31 March, 30 June, 30 September or 31 December; the weekly "Current"
# panel is read on top of these.
VALUATION_QUARTER_ENDS = 8
EARNINGS_HISTORY_QUARTERS = 12
EARNINGS_DATES_PER_SIDE = 8
ANALYST_ACTION_LIMIT = 200
# The period code of the newest snapshot of Yahoo's recommendation trend; the older ones
# count back in months (``-1m``, ``-2m``, ``-3m``).
CURRENT_RATINGS_PERIOD = "0m"


class StatementKind(str, Enum):
    """Which statement or panel of ``financial_statements`` a figure belongs to.

    Each value is the stored ``statement_type``.
    """

    INCOME = "income_statement"
    BALANCE = "balance_sheet"
    CASH_FLOW = "cashflow"
    VALUATION = "valuation_measures"


class PeriodKind(str, Enum):
    """How often a statement column is reported.

    Each value is the stored ``period_type``. The three statements are ``ANNUAL`` or
    ``QUARTERLY``; the valuation panel is ``POINT_IN_TIME`` because a column describes
    a date, not a reporting period.
    """

    ANNUAL = "annual"
    QUARTERLY = "quarterly"
    POINT_IN_TIME = "point_in_time"


@dataclass(frozen=True)
class ProfileView:
    """One instrument's latest stored profile, as the description screen shows it.

    Built from ``ticker_profiles`` and ``ticker_profile_extras``, the instrument's own
    row and the newest ``shares_outstanding`` rows. Every field is ``None`` when it is
    not stored. Quote fields are in the unit of :attr:`currency`, which can be a minor
    unit such as ``GBp``; :attr:`market_cap` and :attr:`enterprise_value` are whole
    units of the currency Yahoo quotes the listing in and are not converted.

    A field whose name differs from its stored column is listed here with the column it
    comes from.

    Attributes:
        name: The full name, ``ticker_profiles.long_name``.
        symbol: The Yahoo symbol the profile was fetched under.
        isin: The ISIN from ``instruments.isin``, the authoritative one;
            ``ticker_profiles.isin`` is a legacy value that can differ.
        instrument_type: The listing's broad kind, ``instruments.instrument_type``
            (``STOCK`` or ``ETF``), not Yahoo's ``ticker_profiles.quote_type``.
        exchange: Yahoo's short exchange code (``NYQ``, ``JPX``), not a market
            identifier code.
        country: The country of domicile as an English name; ``None`` for funds.
        sector: Yahoo's own sector label, not GICS text; ``None`` for funds.
        industry: Yahoo's industry label under :attr:`sector`; ``None`` for funds.
        employees: The headcount, ``ticker_profiles.full_time_employees``.
        website: The issuer's URL.
        currency: The currency or minor unit the listing is quoted in, as Yahoo spells
            it (``GBp`` is pence).
        summary: The business or fund description,
            ``ticker_profiles.long_business_summary``.
        market_cap: Market capitalisation in whole currency units.
        enterprise_value: Market cap plus debt minus cash, in whole currency units.
        price: The last price in the unit of :attr:`currency`,
            ``ticker_profiles.current_price``; ``None`` for funds, which Yahoo gives no
            current price.
        week52_low: The trailing 52-week low, ``ticker_profiles.fifty_two_week_low``.
        week52_high: The trailing 52-week high, ``ticker_profiles.fifty_two_week_high``.
        trailing_pe: Price over trailing-12-month EPS; dimensionless.
        forward_pe: Price over forward EPS; dimensionless.
        price_to_book: Price over book value per share; dimensionless.
        beta: The equity beta against Yahoo's benchmark; dimensionless, ``None`` for
            funds.
        dividend_yield: The forward dividend yield as a fraction (``0.0031`` is 0.31 %).
        ex_dividend_date: The latest ex-dividend date.
        gross_margin: Gross profit over revenue as a fraction,
            ``ticker_profiles.gross_margins``.
        operating_margin: Operating income over revenue as a fraction,
            ``ticker_profiles.operating_margins``.
        profit_margin: Net income over revenue as a fraction,
            ``ticker_profiles.profit_margins``.
        shares: The newest stored share count, a count of shares and not a value, from
            ``shares_outstanding.shares``.
        shares_date: The date of :attr:`shares`, ``shares_outstanding.date``.
        shares_year_ago: The stored share count nearest twelve months before
            :attr:`shares_date`; ``None`` when the history is shorter.
        last_fiscal_year_end: The newest annual ``income_statement`` period date, the
            end of the last reported fiscal year; ``None`` without statements.
        short_shares: The number of shares sold short,
            ``ticker_profile_extras.shares_short``.
        short_ratio: Days to cover, short interest over average daily volume.
        insider_percent: The fraction of shares held by insiders (``0.10`` is 10 %),
            ``ticker_profile_extras.held_percent_insiders``; despite its name it is not
            percent points.
        institution_percent: The fraction of shares held by institutions, which Yahoo
            can report above ``1``, ``ticker_profile_extras.held_percent_institutions``.
        overall_risk: Yahoo's overall governance risk score, an integer from 1 (low) to
            10 (high).
        audit_risk: The governance audit risk score, 1 to 10.
        board_risk: The governance board risk score, 1 to 10.
        compensation_risk: The governance compensation risk score, 1 to 10.
        shareholder_rights_risk: The governance shareholder-rights risk score, 1 to 10.
        updated_at: When the profile was last fetched, ``ticker_profiles.updated_at``.
    """

    name: str | None
    symbol: str | None
    isin: str | None
    instrument_type: str | None
    exchange: str | None
    country: str | None
    sector: str | None
    industry: str | None
    employees: int | None
    website: str | None
    currency: str | None
    summary: str | None
    market_cap: Decimal | None
    enterprise_value: Decimal | None
    price: Decimal | None
    week52_low: Decimal | None
    week52_high: Decimal | None
    trailing_pe: Decimal | None
    forward_pe: Decimal | None
    price_to_book: Decimal | None
    beta: Decimal | None
    dividend_yield: Decimal | None
    ex_dividend_date: dt.date | None
    gross_margin: Decimal | None
    operating_margin: Decimal | None
    profit_margin: Decimal | None
    shares: int | None
    shares_date: dt.date | None
    shares_year_ago: int | None
    last_fiscal_year_end: dt.date | None
    short_shares: int | None
    short_ratio: Decimal | None
    insider_percent: Decimal | None
    institution_percent: Decimal | None
    overall_risk: int | None
    audit_risk: int | None
    board_risk: int | None
    compensation_risk: int | None
    shareholder_rights_risk: int | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class StatementSummary:
    """Which columns one statement group holds, without its figures.

    Attributes:
        kind: The statement or panel.
        period_kind: How often its columns are reported.
        periods: How many distinct period dates are stored for the group.
        newest: The newest stored period date.
        fetched_at: The newest ``updated_at`` of the group, which is when the weekly
            sweep last rewrote it; ``None`` when no row carries one.
    """

    kind: StatementKind
    period_kind: PeriodKind
    periods: int
    newest: dt.date
    fetched_at: dt.datetime | None


@dataclass(frozen=True)
class StatementRow:
    """One line item across the periods of a :class:`StatementTable`.

    Attributes:
        line_item: yfinance's row label as stored (``Total Revenue``). The set of
            labels is open and differs by statement and by company.
        values: One value per period of the table, in the table's period order, ``None``
            for a period the line item was not stored for. Amounts are whole currency
            units of the table's currency; per-share items, counts and ratios are not
            money although the table stamps one currency on every row.
    """

    line_item: str
    values: tuple[Decimal | None, ...]


@dataclass(frozen=True)
class StatementTable:
    """A bounded slice of one statement group: the newest periods and their line items.

    Attributes:
        kind: The statement or panel.
        period_kind: How often its columns are reported.
        periods: The period dates, newest first; each row's values follow this order.
        currency: The ``currency_code`` of the newest row, an ISO 4217 major unit (a
            sub-unit such as ``GBp`` is already stored as ``GBP``). For the three
            statements it is the company's reporting currency, which can differ from the
            listing currency; for the valuation panel it is the listing currency.
            ``None`` when the currency was never known.
        fetched_at: The newest ``updated_at`` among the rows read.
        rows: The line items, ordered by label.
        current_date: For the valuation panel, the date of the weekly "Current" panel
            (the date the sweep ran, and the newest column), otherwise ``None``. The
            other columns of a valuation table are calendar quarter-ends.
    """

    kind: StatementKind
    period_kind: PeriodKind
    periods: tuple[dt.date, ...]
    currency: str | None
    fetched_at: dt.datetime | None
    rows: tuple[StatementRow, ...]
    current_date: dt.date | None


@dataclass(frozen=True)
class ForwardRow:
    """One forward period of the earnings or revenue consensus.

    Attributes:
        period: The relative label: ``0q`` (current quarter), ``+1q``, ``0y`` (current
            fiscal year) or ``+1y``. Not a date.
        num_analysts: The analysts behind the consensus.
        average: The consensus mean. For earnings it is EPS per share; for revenue,
            whole currency units, never thousands or millions.
        low: The lowest single analyst estimate, in the unit of :attr:`average`.
        high: The highest single analyst estimate, in the unit of :attr:`average`.
        year_ago: The reported figure for the same period a year earlier (EPS or
            revenue), the base of :attr:`growth`.
        growth: The expected growth of :attr:`average` over :attr:`year_ago` as a
            fraction (``0.2245`` is +22.45 %); ``None`` when :attr:`year_ago` is
            missing.
        currency: The currency Yahoo quotes the figures in, which can differ from the
            listing currency (an ADR); ``None`` when unknown.
    """

    period: str
    num_analysts: int | None
    average: Decimal | None
    low: Decimal | None
    high: Decimal | None
    year_ago: Decimal | None
    growth: Decimal | None
    currency: str | None


@dataclass(frozen=True)
class GrowthRow:
    """One period of the growth estimates of the instrument against Yahoo's index.

    Both trends are fractions (``0.12`` is 12 %), not currency amounts, and the table
    has no currency.

    Attributes:
        period: ``0q``, ``+1q``, ``0y``, ``+1y``, ``+5y`` (next five years, annualised),
            ``-5y`` (past five years) or ``LTG`` (long-term growth).
        stock_trend: The instrument's consensus growth; ``None`` where Yahoo has no
            analyst figure and always on the ``LTG`` row.
        index_trend: The growth estimate of Yahoo's market index for the same period, a
            benchmark that is not specific to the instrument; ``None`` on the ``+5y``
            and ``-5y`` rows.
    """

    period: str
    stock_trend: Decimal | None
    index_trend: Decimal | None


@dataclass(frozen=True)
class EpsTrendRow:
    """How one period's consensus EPS moved over the last 90 days.

    Attributes:
        period: ``0q``, ``+1q``, ``0y`` or ``+1y``.
        current: The consensus EPS at the last fetch, per share in :attr:`currency`;
            stored as ``eps_trend.current_estimate``.
        days_ago_7: The same consensus 7 days before the fetch.
        days_ago_30: The same consensus 30 days before the fetch.
        days_ago_60: The same consensus 60 days before the fetch.
        days_ago_90: The same consensus 90 days before the fetch.
        currency: The currency of the per-share amounts; ``None`` when unknown.
    """

    period: str
    current: Decimal | None
    days_ago_7: Decimal | None
    days_ago_30: Decimal | None
    days_ago_60: Decimal | None
    days_ago_90: Decimal | None
    currency: str | None


@dataclass(frozen=True)
class EpsRevisionRow:
    """How many analysts moved one period's EPS estimate recently.

    The counts are analysts, not percentages. The 7-day and 30-day windows both end at
    the fetch and overlap, so they are not added.

    Attributes:
        period: ``0q``, ``+1q``, ``0y`` or ``+1y``.
        up_7: Analysts who raised the estimate in the last 7 days,
            ``eps_revisions.up_last_7days``.
        up_30: Analysts who raised it in the last 30 days, ``up_last_30days``.
        down_7: Analysts who lowered it in the last 7 days, ``down_last_7days``.
        down_30: Analysts who lowered it in the last 30 days, ``down_last_30days``.
    """

    period: str
    up_7: int | None
    up_30: int | None
    down_7: int | None
    down_30: int | None


@dataclass(frozen=True)
class EstimatesView:
    """The five forward-estimate tables of one instrument, each newest-fetch only.

    Every tuple is empty when the instrument has no row in that table, and the tables
    keep no history: a fetch overwrites the previous consensus.

    Attributes:
        earnings: The EPS consensus per period.
        revenue: The revenue consensus per period.
        growth: The growth estimates per period.
        eps_trend: The 90-day EPS consensus movement per period.
        revisions: The up and down revision counts per period.
        updated_at: The newest ``updated_at`` among the five tables; ``None`` when none
            has a row.
    """

    earnings: tuple[ForwardRow, ...]
    revenue: tuple[ForwardRow, ...]
    growth: tuple[GrowthRow, ...]
    eps_trend: tuple[EpsTrendRow, ...]
    revisions: tuple[EpsRevisionRow, ...]
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class SurpriseRow:
    """One reported quarter of ``earnings_history``.

    The table has no currency column, so the EPS currency is not stored.

    Attributes:
        period_date: The fiscal quarter end, not the report date.
        eps_estimate: The consensus EPS estimate, per share.
        eps_actual: The reported EPS, per share.
        eps_difference: The absolute surprise as Yahoo supplies it (positive is a beat),
            which can differ from ``eps_actual - eps_estimate`` by Yahoo's rounding.
        surprise_percent: The surprise in percent points (``6.74`` is a 6.74 % beat,
            negative a miss), already multiplied by 100.
    """

    period_date: dt.date
    eps_estimate: Decimal | None
    eps_actual: Decimal | None
    eps_difference: Decimal | None
    surprise_percent: Decimal | None


@dataclass(frozen=True)
class EarningsDateRow:
    """One earnings event of ``earnings_dates``, past or upcoming.

    The table has no currency column, so the EPS currency is not stored.

    Attributes:
        earnings_date: The calendar date of the event; a future date is a projection
            Yahoo may move.
        eps_estimate: The consensus EPS estimate, per share.
        eps_actual: The reported EPS; ``None`` until the company has reported, which is
            how an upcoming event is recognised.
        surprise_percent: The surprise in percent points (``6.74`` is 6.74 %, unscaled);
            ``None`` until reported.
    """

    earnings_date: dt.date
    eps_estimate: Decimal | None
    eps_actual: Decimal | None
    surprise_percent: Decimal | None


@dataclass(frozen=True)
class SurprisesView:
    """The earnings-surprise history and the earnings calendar of one instrument.

    Attributes:
        history: The newest quarters of ``earnings_history``, newest first.
        dates: The ``earnings_dates`` around today, newest first: the upcoming events
            (no actual yet) and the reported ones.
        updated_at: The newest ``updated_at`` among the rows read; ``None`` when there
            are none.
    """

    history: tuple[SurpriseRow, ...]
    dates: tuple[EarningsDateRow, ...]
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class RecommendationRow:
    """One snapshot of the analysts' ratings.

    The five fields are counts of analysts, not fractions.

    Attributes:
        period: A signed month offset: ``0m`` is the current snapshot and ``-1m``,
            ``-2m``, ``-3m`` the snapshots that many months earlier. It is not a
            calendar month, as a fetch overwrites the label.
        strong_buy: Analysts rating "strong buy".
        buy: Analysts rating "buy".
        hold: Analysts rating "hold".
        sell: Analysts rating "sell".
        strong_sell: Analysts rating "strong sell".
    """

    period: str
    strong_buy: int | None
    buy: int | None
    hold: int | None
    sell: int | None
    strong_sell: int | None


@dataclass(frozen=True)
class PriceTarget:
    """The analysts' 12-month price targets, absolute prices.

    The table stores no currency: the figures are in the unit of the profile's
    ``currency`` (pence for a ``GBp`` listing).

    Attributes:
        current: The market price Yahoo reported at the fetch.
        low: The lowest analyst target.
        high: The highest analyst target.
        mean: The mean of the targets.
        median: The median of the targets.
        updated_at: When the targets were last fetched, not when the analysts set them.
    """

    current: Decimal | None
    low: Decimal | None
    high: Decimal | None
    mean: Decimal | None
    median: Decimal | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class AnalystAction:
    """One rating change by one research firm.

    Attributes:
        action_date: The date the firm published the change.
        firm: The firm's name as Yahoo spells it; ``""`` when Yahoo gave none.
        from_grade: The previous rating in the firm's own words; ``None`` or ``""``
            when there was none, as in an initiation.
        to_grade: The new rating in the firm's own words; ``""`` when Yahoo gave none.
        action: Yahoo's short code: ``up``, ``down``, ``init`` (coverage initiated),
            ``main`` (maintained) or ``reit`` (reiterated); ``None`` when absent.
    """

    action_date: dt.date
    firm: str
    from_grade: str | None
    to_grade: str
    action: str | None


@dataclass(frozen=True)
class AnalystView:
    """The analyst data of one instrument.

    Attributes:
        recommendations: The rating snapshots ordered ``0m``, ``-1m``, ``-2m``, ``-3m``.
        target: The price targets, ``None`` when none are stored.
        actions: The newest :data:`ANALYST_ACTION_LIMIT` rating changes, newest first.
        actions_total: How many rating changes are stored, not capped, so a screen can
            say it shows the newest of many.
        recommendations_updated_at: The newest ``updated_at`` among the rating
            snapshots; ``None`` when there are none.
    """

    recommendations: tuple[RecommendationRow, ...]
    target: PriceTarget | None
    actions: tuple[AnalystAction, ...]
    actions_total: int
    recommendations_updated_at: dt.datetime | None


@dataclass(frozen=True)
class SecuritySummary:
    """What is stored for one instrument, for the hub screen: stamps and counts only.

    Attributes:
        profile_updated_at: When the profile was last fetched; ``None`` without one.
        statements: One entry per stored statement group.
        estimates_updated_at: The newest ``updated_at`` among the five estimate tables.
        analyst_count: The analysts in the ``0m`` rating snapshot (the sum of its five
            counts); ``None`` when there is no such snapshot.
        recommendations_updated_at: The newest ``updated_at`` among the rating
            snapshots.
        actions_total: How many analyst rating changes are stored.
        last_action: The date of the newest rating change; ``None`` when there are none.
        target_updated_at: When the price targets were last fetched.
        holders_updated_at: The newest ``updated_at`` among the ownership breakdown and
            the institutional and fund holders; ``None`` when none is stored.
        insiders_updated_at: The newest ``updated_at`` among the insider summary, the
            roster and the transactions; ``None`` when none is stored.
        insider_transactions: How many insider transactions are stored.
        options_as_of: The date of the newest options snapshot; ``None`` without one.
        options_expiries: How many distinct expiries the newest snapshot holds; zero
            without a snapshot.
        filings_total: How many SEC filings are stored.
        filings_newest: The date of the newest filing; ``None`` when there are none.
        news_total: How many news articles are stored.
        news_fetched_at: The newest ``updated_at`` among the articles, which says when
            the news job last saw the feed; ``None`` without an article.
        news_newest: The newest publish time among the articles; ``None`` when there are
            none or none is dated.
        events_updated_at: The newest ``updated_at`` among the earnings dates, the
            dividends and the splits; ``None`` when none is stored.
        dividends_total: How many dividends are stored.
        next_earnings: The first earnings date after today; ``None`` when none is
            stored. A date equal to today counts as past, as on the EVT screen.
        instrument_type: The listing's stored type (``ETF`` for a fund); ``None`` for
            an unknown instrument or one without a type. It is not stored data.
        holdings_count: How many constituents the newest holdings snapshot of a fund
            holds; zero without one, and for every listing that is not a fund.
        holdings_updated_at: The newest ``updated_at`` among that snapshot's rows;
            ``None`` without one.
        mix_updated_at: The newest ``updated_at`` among a fund's asset classes,
            sector weights, valuation ratios, bond figures and bond ratings; ``None``
            when none is stored, and for every listing that is not a fund.

    The fields after the first eight default to ``None`` or zero, so a construction
    that names only those eight keeps working.
    """

    profile_updated_at: dt.datetime | None
    statements: tuple[StatementSummary, ...]
    estimates_updated_at: dt.datetime | None
    analyst_count: int | None
    recommendations_updated_at: dt.datetime | None
    actions_total: int
    last_action: dt.date | None
    target_updated_at: dt.datetime | None
    holders_updated_at: dt.datetime | None = None
    insiders_updated_at: dt.datetime | None = None
    insider_transactions: int = 0
    options_as_of: dt.date | None = None
    options_expiries: int = 0
    filings_total: int = 0
    filings_newest: dt.date | None = None
    news_total: int = 0
    news_fetched_at: dt.datetime | None = None
    news_newest: dt.datetime | None = None
    events_updated_at: dt.datetime | None = None
    dividends_total: int = 0
    next_earnings: dt.date | None = None
    instrument_type: str | None = None
    holdings_count: int = 0
    holdings_updated_at: dt.datetime | None = None
    mix_updated_at: dt.datetime | None = None


__all__ = [
    "ANALYST_ACTION_LIMIT",
    "ANNUAL_PERIODS",
    "CURRENT_RATINGS_PERIOD",
    "EARNINGS_DATES_PER_SIDE",
    "EARNINGS_HISTORY_QUARTERS",
    "QUARTERLY_PERIODS",
    "READ_TIMEOUT_MS",
    "VALUATION_QUARTER_ENDS",
    "AnalystAction",
    "AnalystView",
    "EarningsDateRow",
    "EpsRevisionRow",
    "EpsTrendRow",
    "EstimatesView",
    "ForwardRow",
    "GrowthRow",
    "PeriodKind",
    "PriceTarget",
    "ProfileView",
    "RecommendationRow",
    "SecuritySummary",
    "StatementKind",
    "StatementRow",
    "StatementSummary",
    "StatementTable",
    "SurpriseRow",
    "SurprisesView",
]
