"""The reader behind the MKTS screen: index quotes and sector rollups.

:class:`MarketBoardReadRepository` implements
:class:`~portopt_db.ports.MarketBoardReader` on one SQLAlchemy session.
``market_summaries`` and the three sector tables keep a history of dated snapshots, so
each market, and each sector of a region, is read at its own newest ``as_of``. A figure
that is not finite is read as ``NULL`` by the statement itself. It writes nothing: every
public method opens a read-only transaction under a statement limit through
:func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from typing import Any, TypeVar

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    COMPANY_LIMIT,
    INDUSTRY_LIMIT,
    MARKET_ORDER,
    QUOTE_LIMIT,
    SECTOR_LIMIT,
    CompanyRow,
    QuoteBoard,
    QuoteRow,
    SectorBoard,
    SectorDetail,
    SectorRow,
)
from portopt_db.models.market_data.market_structure import (
    SectorIndustry,
    SectorSnapshot,
    SectorTopCompany,
)
from portopt_db.models.market_data.market_summary import MarketSummary
from portopt_db.repositories._listed_symbols import listed_symbols
from portopt_db.repositories.instrument_views._values import to_float
from portopt_db.repositories.macro_views._series import finite_or_null
from portopt_db.repositories.read_only import reading

_StampT = TypeVar("_StampT", dt.date, dt.datetime)


def _newest(stamps: Iterable[_StampT | None]) -> _StampT | None:
    return max((stamp for stamp in stamps if stamp is not None), default=None)


def _market_rank() -> sa.ColumnElement[Any]:
    ranks = {market: rank for rank, market in enumerate(MARKET_ORDER)}
    return sa.case(ranks, value=MarketSummary.market, else_=len(ranks))


def _quote_query() -> sa.Select[
    str, str, str | None, Any, Any, Any, str | None, dt.date, dt.datetime
]:
    newest = (
        sa.select(MarketSummary.market, sa.func.max(MarketSummary.as_of).label("as_of"))
        .group_by(MarketSummary.market)
        .subquery()
    )
    same_snapshot = sa.and_(
        MarketSummary.market == newest.c.market,
        MarketSummary.as_of == newest.c.as_of,
    )
    return (
        sa.select(
            MarketSummary.market,
            MarketSummary.symbol,
            MarketSummary.short_name,
            finite_or_null(MarketSummary.price),
            finite_or_null(MarketSummary.change),
            finite_or_null(MarketSummary.change_percent),
            MarketSummary.market_state,
            MarketSummary.as_of,
            MarketSummary.updated_at,
        )
        .join(newest, same_snapshot)
        .order_by(_market_rank(), MarketSummary.market, MarketSummary.symbol)
        .limit(QUOTE_LIMIT)
    )


def _quote_rows(session: Session) -> tuple[QuoteRow, ...]:
    return tuple(
        QuoteRow(
            market=row.market,
            symbol=row.symbol,
            name=row.short_name,
            price=to_float(row.price),
            change=to_float(row.change),
            change_percent=to_float(row.change_percent),
            state=row.market_state,
            as_of=row.as_of,
            updated_at=row.updated_at,
        )
        for row in session.execute(_quote_query())
    )


def _newest_sector_days(region: str) -> sa.Subquery:
    return (
        sa.select(
            SectorSnapshot.sector_key,
            sa.func.max(SectorSnapshot.as_of).label("as_of"),
        )
        .where(SectorSnapshot.region == region)
        .group_by(SectorSnapshot.sector_key)
        .subquery()
    )


def _sector_query(
    region: str,
) -> sa.Select[str, str | None, Any, int | None, dt.date, dt.datetime]:
    newest = _newest_sector_days(region)
    same_snapshot = sa.and_(
        SectorSnapshot.sector_key == newest.c.sector_key,
        SectorSnapshot.as_of == newest.c.as_of,
    )
    weight = finite_or_null(SectorSnapshot.market_weight)
    return (
        sa.select(
            SectorSnapshot.sector_key,
            SectorSnapshot.name,
            weight,
            SectorSnapshot.companies_count,
            SectorSnapshot.as_of,
            SectorSnapshot.updated_at,
        )
        .join(newest, same_snapshot)
        .where(SectorSnapshot.region == region)
        .order_by(
            weight.desc().nulls_last(), SectorSnapshot.name, SectorSnapshot.sector_key
        )
        .limit(SECTOR_LIMIT)
    )


def _sector_rows(session: Session, region: str) -> tuple[SectorRow, ...]:
    return tuple(
        SectorRow(
            sector_key=row.sector_key,
            name=row.name or row.sector_key,
            market_weight=to_float(row.market_weight),
            companies_count=row.companies_count,
            as_of=row.as_of,
            updated_at=row.updated_at,
        )
        for row in session.execute(_sector_query(region))
    )


def _snapshot_day(session: Session, sector_key: str, region: str) -> dt.date | None:
    query = (
        sa.select(sa.func.max(SectorSnapshot.as_of))
        .where(SectorSnapshot.sector_key == sector_key, SectorSnapshot.region == region)
        .limit(1)
    )
    return session.execute(query).scalar_one()


def _industries(
    session: Session, sector_key: str, region: str, day: dt.date
) -> tuple[str, ...]:
    shown = sa.func.coalesce(
        SectorIndustry.industry_name, SectorIndustry.industry_key
    ).label("shown")
    query = (
        sa.select(shown)
        .where(
            SectorIndustry.sector_key == sector_key,
            SectorIndustry.region == region,
            SectorIndustry.as_of == day,
        )
        .order_by(shown, SectorIndustry.industry_key)
        .limit(INDUSTRY_LIMIT)
    )
    return tuple(row.shown for row in session.execute(query))


def _companies(
    session: Session, sector_key: str, region: str, day: dt.date
) -> tuple[CompanyRow, ...]:
    weight = finite_or_null(SectorTopCompany.weight)
    query = (
        sa.select(
            SectorTopCompany.symbol,
            SectorTopCompany.name,
            weight,
            SectorTopCompany.rating,
        )
        .where(
            SectorTopCompany.sector_key == sector_key,
            SectorTopCompany.region == region,
            SectorTopCompany.as_of == day,
        )
        .order_by(weight.desc().nulls_last(), SectorTopCompany.symbol)
        .limit(COMPANY_LIMIT)
    )
    rows = session.execute(query).all()
    known = listed_symbols(session, [row.symbol for row in rows])
    return tuple(
        CompanyRow(
            symbol=row.symbol,
            name=row.name,
            weight=to_float(row.weight),
            rating=row.rating,
            known=row.symbol in known,
        )
        for row in rows
    )


class MarketBoardReadRepository:
    """Reads the quotes and sector rollups for the cockpit without ever writing.

    The repository holds no state beyond its session, so one instance serves a session
    for as long as the caller keeps it.
    """

    def __init__(self, session: Session) -> None:
        """Bind the reader to a session.

        Args:
            session: The session to read through. Each read makes its current
                transaction read-only; the caller owns its end.
        """
        self._session = session

    def quotes(self) -> QuoteBoard:
        """Read the newest quote snapshot of every market.

        A price, change or change percent that is missing or not finite is ``None``;
        the quote is listed all the same.

        Returns:
            At most ``QUOTE_LIMIT`` quotes, the markets in ``MARKET_ORDER``.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            rows = _quote_rows(self._session)
        return QuoteBoard(
            rows=rows,
            as_of=_newest(row.as_of for row in rows),
            updated_at=_newest(row.updated_at for row in rows),
        )

    def sectors(self, region: str) -> SectorBoard:
        """Read the sectors of one region, each at its newest snapshot.

        Args:
            region: ISO 3166 alpha-2 code, matched exactly.

        Returns:
            At most ``SECTOR_LIMIT`` sectors, the largest market weight first and those
            without a finite one after them by name.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`quotes`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            rows = _sector_rows(self._session, region)
        return SectorBoard(
            region=region,
            rows=rows,
            as_of=_newest(row.as_of for row in rows),
            updated_at=_newest(row.updated_at for row in rows),
        )

    def sector_detail(self, sector_key: str, region: str) -> SectorDetail:
        """Read the industries and largest companies of one sector.

        Both belong to the sector's newest snapshot in the region.

        Args:
            sector_key: Yahoo's sector slug, matched exactly.
            region: ISO 3166 alpha-2 code, matched exactly.

        Returns:
            At most ``INDUSTRY_LIMIT`` industries by name and ``COMPANY_LIMIT``
            companies, the largest finite weight first; both empty, with no day, for a
            sector that is not stored.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`quotes`.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            day = _snapshot_day(self._session, sector_key, region)
            if day is None:
                return SectorDetail(sector_key, region, (), (), None)
            return SectorDetail(
                sector_key=sector_key,
                region=region,
                industries=_industries(self._session, sector_key, region, day),
                companies=_companies(self._session, sector_key, region, day),
                as_of=day,
            )
