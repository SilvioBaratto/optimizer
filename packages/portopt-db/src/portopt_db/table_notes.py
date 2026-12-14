"""Curated notes for the table browser: a group, a one-line description and the
columns the browser treats specially, for every table of the database.

The catalog reader knows a table's columns and keys from PostgreSQL, but not what the
table is for, which column is its time axis, or which free-text columns hold prompts
and error text that do not belong in a grid. That knowledge is written down here, keyed
``"<schema>.<name>"``. ``test_table_notes.py`` fails when a model gains a table without
a note, so a new table is never listed as unmapped by accident.

Besides the ORM tables, the map covers three tables created at runtime by APScheduler
and Alembic (:data:`RUNTIME_CREATED`) and the six tables LangGraph creates in its own
``langgraph`` schema. None of those has a model, so their notes name no columns.
"""

from __future__ import annotations

from dataclasses import dataclass

from portopt_db.table_browser import ColumnKind

_UNIVERSE = "Universe"
_PRICES_AND_FX = "Prices and FX"
_FUNDAMENTALS = "Fundamentals"
_ANALYSTS = "Analysts"
_OWNERSHIP = "Ownership"
_INSIDERS = "Insiders"
_OPTIONS = "Options"
_FILINGS_AND_NEWS = "Filings and news"
_ETFS = "ETFs"
_CALENDARS = "Calendars"
_MACRO = "Macro"
_SECTORS = "Sectors"
_FUND = "Fund"
_OPERATIONS = "Operations"
_INTERNAL = "Internal"
_UNMAPPED = "Unmapped"

TABLE_GROUPS: tuple[str, ...] = (
    _UNIVERSE,
    _PRICES_AND_FX,
    _FUNDAMENTALS,
    _ANALYSTS,
    _OWNERSHIP,
    _INSIDERS,
    _OPTIONS,
    _FILINGS_AND_NEWS,
    _ETFS,
    _CALENDARS,
    _MACRO,
    _SECTORS,
    _FUND,
    _OPERATIONS,
    _INTERNAL,
    _UNMAPPED,
)

_INSTRUMENT_ID = "instrument_id"

# A JSON or binary column is a payload, not a value a person reads in a grid, so the
# browser hides it whatever table it is in and the notes do not have to list it.
_PAYLOAD_KINDS = frozenset({ColumnKind.JSON, ColumnKind.BINARY})


@dataclass(frozen=True)
class TableNote:
    """What the browser knows about one table beyond what the catalog says.

    Attributes:
        group: The domain heading the table is listed under; one of
            :data:`TABLE_GROUPS`.
        description: One plain line, at most 100 characters, saying what a row is.
        date_column: The column that dates a row (a bar, a snapshot, a period, a
            publication or an event), used for the latest-date header and for charts.
            ``None`` when the table has no single natural date.
        instrument_column: The column that holds ``instruments.id``, so the browser
            can show tickers and filter on the linked instrument. ``None`` when the
            table is not per instrument.
        hidden_columns: Free-text columns hidden by default on top of the JSON and
            binary columns, which :func:`is_hidden` hides by kind.
        daily: True when the table gains a row on every trading day, so a latest date
            several days behind the price bars means stale data; period, event and
            forward-looking tables stay False.
    """

    group: str
    description: str
    date_column: str | None = None
    instrument_column: str | None = None
    hidden_columns: frozenset[str] = frozenset()
    daily: bool = False


RUNTIME_CREATED: frozenset[str] = frozenset(
    {
        "public.apscheduler_jobs",
        "public.fund_apscheduler_jobs",
        "public.alembic_version",
    }
)

UNMAPPED_NOTE = TableNote(group=_UNMAPPED, description="not described yet")

TABLE_NOTES: dict[str, TableNote] = {
    # Universe
    "public.exchanges": TableNote(
        _UNIVERSE, "Trading venues that host the instruments of the universe"
    ),
    "public.instruments": TableNote(
        _UNIVERSE,
        "Every tradable listing (stock or ETF) in the universe; delisted ones kept",
    ),
    "public.pinned_instruments": TableNote(
        _UNIVERSE, "Tickers an owner pinned so the weekly universe build keeps them"
    ),
    # Prices and FX
    "public.price_history": TableNote(
        _PRICES_AND_FX,
        "Daily OHLCV bar per instrument, with the dividend and split of the day",
        date_column="date",
        instrument_column=_INSTRUMENT_ID,
        daily=True,
    ),
    "public.dividends": TableNote(
        _PRICES_AND_FX,
        "Cash dividend payments per instrument and ex-date",
        date_column="date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.stock_splits": TableNote(
        _PRICES_AND_FX,
        "Stock split and reverse split events per instrument",
        date_column="date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.fx_rates": TableNote(
        _PRICES_AND_FX,
        "Daily exchange rate between two currencies",
        date_column="date",
        daily=True,
    ),
    # Fundamentals
    "public.financial_statements": TableNote(
        _FUNDAMENTALS,
        "Income, balance sheet, cash flow and valuation line items per period",
        date_column="period_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.shares_outstanding": TableNote(
        _FUNDAMENTALS,
        "Shares outstanding per instrument over time",
        date_column="date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.ticker_profiles": TableNote(
        _FUNDAMENTALS,
        "Latest Yahoo profile per instrument: identity, quote, ratios, dividends",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.ticker_profile_extras": TableNote(
        _FUNDAMENTALS,
        "Extra Yahoo fields per instrument: short interest, ownership, governance",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Analysts
    "public.analyst_actions": TableNote(
        _ANALYSTS,
        "Rating changes published by analyst firms, per instrument and date",
        date_column="action_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.analyst_price_targets": TableNote(
        _ANALYSTS,
        "Latest analyst price-target low, high, mean and median per instrument",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.analyst_recommendations": TableNote(
        _ANALYSTS,
        "Analyst ratings per bucket, last monthly snapshots per instrument",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.earnings_estimate": TableNote(
        _ANALYSTS,
        "Consensus EPS estimate per instrument and forward period",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.earnings_history": TableNote(
        _ANALYSTS,
        "Reported versus estimated EPS of past quarters per instrument",
        date_column="period_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.eps_revisions": TableNote(
        _ANALYSTS,
        "Analysts revising EPS up or down over 7 and 30 days, per forward period",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.eps_trend": TableNote(
        _ANALYSTS,
        "Consensus EPS per forward period next to its value 7 to 90 days earlier",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.growth_estimates": TableNote(
        _ANALYSTS,
        "Analyst growth estimate per period, next to the index's growth",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.revenue_estimate": TableNote(
        _ANALYSTS,
        "Consensus revenue estimate per instrument and forward period",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Ownership
    "public.institutional_holders": TableNote(
        _OWNERSHIP,
        "Institutions holding each instrument and the size of their position",
        date_column="date_reported",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.major_holders": TableNote(
        _OWNERSHIP,
        "Share of each company held by insiders and by institutions",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.mutual_fund_holders": TableNote(
        _OWNERSHIP,
        "Mutual funds holding each instrument and the size of their position",
        date_column="date_reported",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Insiders
    "public.insider_purchases": TableNote(
        _INSIDERS,
        "Latest net insider buy and sell share summary per instrument",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.insider_roster": TableNote(
        _INSIDERS,
        "Named insiders per company with their position and latest transaction",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.insider_transactions": TableNote(
        _INSIDERS,
        "Insider trades and grants reported for each instrument",
        date_column="start_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Options
    "public.options_chain": TableNote(
        _OPTIONS,
        "Listed option contracts per instrument for each snapshot date",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Filings and news
    "public.sec_filings": TableNote(
        _FILINGS_AND_NEWS,
        "SEC filing index per instrument: date, form type, description, link",
        date_column="filing_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.ticker_news": TableNote(
        _FILINGS_AND_NEWS,
        "Yahoo news articles per instrument, with the scraped text when it worked",
        date_column="publish_time",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.macro_news": TableNote(
        _FILINGS_AND_NEWS,
        "Macro-themed news articles from allowlisted publishers",
        date_column="publish_time",
    ),
    "public.macro_news_themes": TableNote(
        _FILINGS_AND_NEWS,
        "Macro theme tags of each macro news article, one row per theme",
    ),
    # ETFs
    "public.etf_asset_classes": TableNote(
        _ETFS,
        "Share of a fund's assets in stock, bond, cash and other, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_bond_holdings": TableNote(
        _ETFS,
        "Duration and maturity of a bond ETF's holdings, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_bond_ratings": TableNote(
        _ETFS,
        "Share of an ETF's bonds in each credit-rating bucket, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_equity_holdings": TableNote(
        _ETFS,
        "P/E, P/B, P/S and P/CF of an ETF's equity portion, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_fund_operations": TableNote(
        _ETFS,
        "Expense ratio, turnover and net assets of an ETF, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_holdings": TableNote(
        _ETFS,
        "Top holdings of each ETF with their weights, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_metadata": TableNote(
        _ETFS,
        "Headline facts per ETF: assets, NAV, issuer, expense ratio, category",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.etf_sector_weights": TableNote(
        _ETFS,
        "Share of each ETF's portfolio in each sector, per snapshot",
        date_column="as_of",
        instrument_column=_INSTRUMENT_ID,
    ),
    # Calendars
    "public.earnings_calendar": TableNote(
        _CALENDARS,
        "Market-wide earnings reports with consensus and reported EPS",
        date_column="event_date",
    ),
    "public.earnings_dates": TableNote(
        _CALENDARS,
        "Past and upcoming earnings events per instrument, with EPS and surprise",
        date_column="earnings_date",
        instrument_column=_INSTRUMENT_ID,
    ),
    "public.economic_event_calendar": TableNote(
        _CALENDARS,
        "Scheduled macro data releases by country, with realized and prior values",
        date_column="event_date",
    ),
    "public.ipo_calendar": TableNote(
        _CALENDARS,
        "Scheduled and recent IPOs from Yahoo's market-wide calendar",
        date_column="ipo_date",
    ),
    "public.split_calendar": TableNote(
        _CALENDARS,
        "Announced stock splits from Yahoo's market-wide calendar",
        date_column="split_date",
    ),
    # Macro
    "public.fred_observations": TableNote(
        _MACRO,
        "FRED series observations: spreads, VIX, Treasury rates, indicators",
        date_column="date",
        daily=True,
    ),
    "public.market_journal": TableNote(
        _MACRO,
        "Daily macro, market and news digest, built from stored rows without an LLM",
        date_column="as_of",
        daily=True,
    ),
    "public.market_summaries": TableNote(
        _MACRO,
        "Regional market quotes (indices, futures, FX, rates, crypto) per day",
        date_column="as_of",
    ),
    # Sectors
    "public.sector_industries": TableNote(
        _SECTORS,
        "Industries listed under each Yahoo sector, per region and snapshot",
        date_column="as_of",
    ),
    "public.sector_snapshots": TableNote(
        _SECTORS,
        "Overview of each Yahoo sector per region: market cap, weight, counts",
        date_column="as_of",
    ),
    "public.sector_top_companies": TableNote(
        _SECTORS,
        "Largest companies of each sector per region and snapshot, with rating",
        date_column="as_of",
    ),
    # Fund
    "public.agent_decisions": TableNote(
        _FUND,
        "Append-only audit trail of the agent steps of each fund run",
        date_column="created_at",
        hidden_columns=frozenset({"llm_prompt", "llm_response"}),
    ),
    "public.agent_runs": TableNote(
        _FUND,
        "One fund run, a rebalance round or a profiling attempt, with inputs and result",
        date_column="asof",
    ),
    "public.fund_autonomy_state": TableNote(
        _FUND,
        "Armed or frozen state of each portfolio and of the fund, set by the killswitch",
    ),
    "public.human_audit_log": TableNote(
        _FUND,
        "Append-only log of human actions on the fund: approvals, edits, killswitch",
        date_column="created_at",
    ),
    "public.mifid_profiles": TableNote(
        _FUND,
        "Saved versions of a portfolio's questionnaire answers and derived limits",
        date_column="created_at",
    ),
    "public.nav_history": TableNote(
        _FUND,
        "Daily marked-to-market value of each paper portfolio and its benchmark",
        date_column="date",
    ),
    "public.paper_orders": TableNote(
        _FUND,
        "Simulated order tickets: target weights, fills and modelled costs",
        date_column="asof",
    ),
    "public.portfolio_journal": TableNote(
        _FUND,
        "One record per approved rebalance: target weights, fills and weight change",
        date_column="as_of",
    ),
    "public.portfolio_mandates": TableNote(
        _FUND,
        "Mandate of each portfolio: capital, currency, gates, benchmark, eligible tickers",
    ),
    "public.positions": TableNote(
        _FUND,
        "Paper holdings of each portfolio after its latest approved rebalance",
        date_column="asof",
    ),
    # Operations
    "public.background_jobs": TableNote(
        _OPERATIONS,
        "Runs of scheduled daemon steps, with state, progress and the job-slot lock",
        date_column="started_at",
    ),
    "public.background_job_errors": TableNote(
        _OPERATIONS,
        "Error messages recorded against a background job run",
        date_column="created_at",
        hidden_columns=frozenset({"message"}),
    ),
    "public.apscheduler_jobs": TableNote(
        _OPERATIONS, "Scheduled jobs of the ingestion daemon, kept by APScheduler"
    ),
    "public.fund_apscheduler_jobs": TableNote(
        _OPERATIONS, "Scheduled jobs of the fund daemon, kept by APScheduler"
    ),
    # Internal
    "public.alembic_version": TableNote(
        _INTERNAL, "Applied head revision of the schema migrations"
    ),
    "langgraph.checkpoint_migrations": TableNote(
        _INTERNAL, "Applied migrations of the LangGraph checkpointer schema"
    ),
    "langgraph.checkpoint_blobs": TableNote(
        _INTERNAL, "Serialised channel values that LangGraph checkpoints share"
    ),
    "langgraph.checkpoint_writes": TableNote(
        _INTERNAL, "Pending writes, interrupts and errors of LangGraph graph tasks"
    ),
    "langgraph.checkpoints": TableNote(
        _INTERNAL, "Saved LangGraph state snapshots that let a paused run resume"
    ),
    "langgraph.store": TableNote(
        _INTERNAL,
        "LangGraph long-term store: saved Ask conversations, constraint-set cache",
    ),
    "langgraph.store_migrations": TableNote(
        _INTERNAL, "Applied migrations of the LangGraph store schema"
    ),
}


def note_for(schema: str, name: str) -> TableNote:
    """Return the note of a table, or :data:`UNMAPPED_NOTE` when it has none.

    Args:
        schema: The PostgreSQL schema of the table, for example ``"public"``.
        name: The table's name inside that schema.

    Returns:
        The curated note, or the shared unmapped note so a table added without one is
        still listed, under the ``Unmapped`` group.
    """
    return TABLE_NOTES.get(f"{schema}.{name}", UNMAPPED_NOTE)


def is_hidden(note: TableNote, column: str, kind: ColumnKind) -> bool:
    """Say whether the browser hides a column by default.

    Args:
        note: The note of the table the column belongs to.
        column: The column's name.
        kind: How the browser classifies the column's values.

    Returns:
        True for every JSON and binary column, and for each free-text column the
        note names; False for every other column.
    """
    return kind in _PAYLOAD_KINDS or column in note.hidden_columns
