"""The stored-data domains of the SEC hub, one function for each.

:class:`~portopt_db.repositories.instrument_views.summary_reader.SecuritySummaryReadRepository`
reports for each of the domains of the HDS, INS, OMON, FIL, N and EVT screens, and for
a fund those of HOLD and MIX, how much is stored and when it was last fetched. Every
function here answers one domain with counts and maxima computed inside the database, so
the hub never lists a row and never selects an article body. Each runs in the caller's
transaction and opens none, so the caller makes it read-only and bounds it in time.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TypeAlias, TypedDict

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.models.market_data.etf_metadata import (
    ETFAssetClass,
    ETFBondHoldings,
    ETFBondRating,
    ETFEquityHoldings,
    ETFHolding,
    ETFSectorWeight,
)
from portopt_db.models.market_data.yfinance_data import Dividend as StoredDividend
from portopt_db.models.market_data.yfinance_data import (
    EarningsDate,
    InsiderPurchaseSummary,
    InsiderRosterHolder,
    InstitutionalHolder,
    MajorHolders,
    MutualFundHolder,
    OptionContract,
    SecFiling,
    StockSplit,
    TickerNews,
)
from portopt_db.models.market_data.yfinance_data import (
    InsiderTransaction as StoredTransaction,
)
from portopt_db.models.universe.universe import Instrument

_ETF_TYPE = "ETF"

_StampedTable: TypeAlias = (
    type[MajorHolders]
    | type[InstitutionalHolder]
    | type[MutualFundHolder]
    | type[InsiderPurchaseSummary]
    | type[InsiderRosterHolder]
    | type[StoredTransaction]
    | type[EarningsDate]
    | type[StoredDividend]
    | type[StockSplit]
    | type[ETFAssetClass]
    | type[ETFSectorWeight]
    | type[ETFEquityHoldings]
    | type[ETFBondHoldings]
    | type[ETFBondRating]
)
_MIX_TABLES: tuple[_StampedTable, ...] = (
    ETFAssetClass,
    ETFSectorWeight,
    ETFEquityHoldings,
    ETFBondHoldings,
    ETFBondRating,
)


class HoldersFields(TypedDict):
    """The holders fields of ``SecuritySummary``."""

    holders_updated_at: dt.datetime | None


class InsidersFields(TypedDict):
    """The insiders fields of ``SecuritySummary``."""

    insiders_updated_at: dt.datetime | None
    insider_transactions: int


class OptionsFields(TypedDict):
    """The options fields of ``SecuritySummary``."""

    options_as_of: dt.date | None
    options_expiries: int


class FilingsFields(TypedDict):
    """The filings fields of ``SecuritySummary``."""

    filings_total: int
    filings_newest: dt.date | None


class NewsFields(TypedDict):
    """The news fields of ``SecuritySummary``."""

    news_total: int
    news_fetched_at: dt.datetime | None
    news_newest: dt.datetime | None


class EventsFields(TypedDict):
    """The events fields of ``SecuritySummary``."""

    events_updated_at: dt.datetime | None
    dividends_total: int
    next_earnings: dt.date | None


class FundFields(TypedDict):
    """The listing type and the HOLD and MIX fields of ``SecuritySummary``."""

    instrument_type: str | None
    holdings_count: int
    holdings_updated_at: dt.datetime | None
    mix_updated_at: dt.datetime | None


def _stamp(
    session: Session, table: _StampedTable, instrument_id: uuid.UUID
) -> dt.datetime | None:
    stamp: dt.datetime | None = session.execute(
        sa.select(sa.func.max(table.updated_at)).where(
            table.instrument_id == instrument_id
        )
    ).scalar_one()
    return stamp


def _count_and_stamp(
    session: Session, table: _StampedTable, instrument_id: uuid.UUID
) -> tuple[int, dt.datetime | None]:
    total, stamp = session.execute(
        sa.select(sa.func.count(), sa.func.max(table.updated_at)).where(
            table.instrument_id == instrument_id
        )
    ).one()
    return int(total), stamp


def _latest(*stamps: dt.datetime | None) -> dt.datetime | None:
    return max((stamp for stamp in stamps if stamp is not None), default=None)


def holders_fields(session: Session, instrument_id: uuid.UUID) -> HoldersFields:
    """Date the newest stored holder data of an instrument.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The newest ``updated_at`` among the ownership breakdown and the institutional
        and fund holders, including rows the HDS screen cuts off; ``None`` when the
        instrument has none.
    """
    tables = (MajorHolders, InstitutionalHolder, MutualFundHolder)
    return HoldersFields(
        holders_updated_at=_latest(
            *(_stamp(session, table, instrument_id) for table in tables)
        )
    )


def insiders_fields(session: Session, instrument_id: uuid.UUID) -> InsidersFields:
    """Count the stored insider transactions of an instrument and date its insider data.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The uncapped number of insider transactions and the newest ``updated_at``
        among the insider summary, the roster and the transactions; zero and ``None``
        when the instrument has none.
    """
    transactions, transactions_stamp = _count_and_stamp(
        session, StoredTransaction, instrument_id
    )
    return InsidersFields(
        insiders_updated_at=_latest(
            _stamp(session, InsiderPurchaseSummary, instrument_id),
            _stamp(session, InsiderRosterHolder, instrument_id),
            transactions_stamp,
        ),
        insider_transactions=transactions,
    )


def options_fields(session: Session, instrument_id: uuid.UUID) -> OptionsFields:
    """Date the newest options snapshot of an instrument and count its expiries.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The newest ``as_of`` and the number of distinct expiries that snapshot holds;
        ``(None, 0)`` when the instrument has no options stored. Older snapshots are
        not counted.
    """
    as_of = session.execute(
        sa.select(sa.func.max(OptionContract.as_of)).where(
            OptionContract.instrument_id == instrument_id
        )
    ).scalar_one()
    if as_of is None:
        return OptionsFields(options_as_of=None, options_expiries=0)
    expiries = session.execute(
        sa.select(sa.func.count(sa.distinct(OptionContract.expiry))).where(
            OptionContract.instrument_id == instrument_id,
            OptionContract.as_of == as_of,
        )
    ).scalar_one()
    return OptionsFields(options_as_of=as_of, options_expiries=int(expiries))


def filings_fields(session: Session, instrument_id: uuid.UUID) -> FilingsFields:
    """Count the stored SEC filings of an instrument and date the newest.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The uncapped number of filings and the newest ``filing_date``; ``(0, None)``
        when the instrument has none.
    """
    total, newest = session.execute(
        sa.select(sa.func.count(), sa.func.max(SecFiling.filing_date)).where(
            SecFiling.instrument_id == instrument_id
        )
    ).one()
    return FilingsFields(filings_total=int(total), filings_newest=newest)


def news_fields(session: Session, instrument_id: uuid.UUID) -> NewsFields:
    """Count the stored articles of an instrument and date its feed.

    The aggregate names the stamp and the publish time only, so no article body is
    selected.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        The uncapped number of articles, the newest ``updated_at`` (when the feed was
        last fetched) and the newest ``publish_time``; zero and ``None`` for both when
        the instrument has no article.
    """
    total, fetched_at, newest = session.execute(
        sa.select(
            sa.func.count(),
            sa.func.max(TickerNews.updated_at),
            sa.func.max(TickerNews.publish_time),
        ).where(TickerNews.instrument_id == instrument_id)
    ).one()
    return NewsFields(
        news_total=int(total), news_fetched_at=fetched_at, news_newest=newest
    )


def events_fields(
    session: Session, instrument_id: uuid.UUID, today: dt.date
) -> EventsFields:
    """Date the stored events of an instrument and find its next earnings date.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.
        today: The date that splits past earnings dates from upcoming ones.

    Returns:
        The newest ``updated_at`` among the earnings dates, the dividends and the
        splits; the uncapped number of dividends; and the first earnings date after
        ``today`` (a date equal to ``today`` is past, as on the EVT screen), or
        ``None`` when none is stored.
    """
    dividends_total, dividends_stamp = _count_and_stamp(
        session, StoredDividend, instrument_id
    )
    next_earnings = session.execute(
        sa.select(sa.func.min(EarningsDate.earnings_date)).where(
            EarningsDate.instrument_id == instrument_id,
            EarningsDate.earnings_date > today,
        )
    ).scalar_one()
    return EventsFields(
        events_updated_at=_latest(
            _stamp(session, EarningsDate, instrument_id),
            dividends_stamp,
            _stamp(session, StockSplit, instrument_id),
        ),
        dividends_total=dividends_total,
        next_earnings=next_earnings,
    )


def _newest_holdings(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.datetime | None]:
    newest_date = (
        sa.select(sa.func.max(ETFHolding.as_of))
        .where(ETFHolding.instrument_id == instrument_id)
        .scalar_subquery()
    )
    total, stamp = session.execute(
        sa.select(sa.func.count(), sa.func.max(ETFHolding.updated_at)).where(
            ETFHolding.instrument_id == instrument_id,
            ETFHolding.as_of == newest_date,
        )
    ).one()
    return int(total), stamp


def fund_fields(session: Session, instrument_id: uuid.UUID) -> FundFields:
    """Read a listing's type and, for a fund, date its holdings and its mix.

    Args:
        session: The session to read through.
        instrument_id: The instrument's primary key.

    Returns:
        ``instruments.instrument_type``; for an ``ETF`` the number of rows of the
        newest holdings snapshot, the newest ``updated_at`` among them and the newest
        among the five tables of the MIX screen. Any other listing reads no fund table
        and gets zero and ``None``.
    """
    instrument_type = session.execute(
        sa.select(Instrument.instrument_type).where(Instrument.id == instrument_id)
    ).scalar_one_or_none()
    if instrument_type != _ETF_TYPE:
        return FundFields(
            instrument_type=instrument_type,
            holdings_count=0,
            holdings_updated_at=None,
            mix_updated_at=None,
        )
    holdings_count, holdings_updated_at = _newest_holdings(session, instrument_id)
    return FundFields(
        instrument_type=instrument_type,
        holdings_count=holdings_count,
        holdings_updated_at=holdings_updated_at,
        mix_updated_at=_latest(
            *(_stamp(session, table, instrument_id) for table in _MIX_TABLES)
        ),
    )
