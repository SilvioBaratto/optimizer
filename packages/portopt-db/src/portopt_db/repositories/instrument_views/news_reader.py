"""The reader behind the N screen: an instrument's stored news and one article's body.

:class:`NewsReadRepository` implements :class:`~portopt_db.ports.NewsReader` on one
SQLAlchemy session. ``ticker_news`` holds the article bodies, which are large, so the
feed read cuts the list to the newest ``NEWS_LIMIT`` and never selects ``full_content``;
the body of one article is read only when it is selected. The instruments that carry the
same article are found through the ``publish_time`` index, since ``news_uuid`` has none.
It writes nothing: every public method opens a read-only transaction under a statement
limit through :func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import TickerNews
from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    NEWS_LIMIT,
    SIBLING_LIMIT,
    SIBLING_WINDOW_HOURS,
    NewsArticle,
    NewsFeed,
    NewsItem,
    Sibling,
)

_SIBLING_WINDOW = dt.timedelta(hours=SIBLING_WINDOW_HOURS)


def _newest_articles(
    session: Session, instrument_id: uuid.UUID
) -> tuple[NewsItem, ...]:
    # The body is reduced to a flag inside the database so a hundred articles never
    # carry their text over the wire. ``news_uuid`` completes the order, so articles
    # published at the same moment, or not dated at all, are cut at the same row on every
    # read; an undated article sorts last, since the database would otherwise put NULL
    # first on a descending sort.
    has_body = sa.and_(
        TickerNews.full_content.is_not(None),
        sa.func.length(TickerNews.full_content) > 0,
    ).label("has_body")
    rows = session.execute(
        sa.select(
            TickerNews.news_uuid,
            TickerNews.publish_time,
            TickerNews.publisher,
            TickerNews.title,
            TickerNews.link,
            has_body,
        )
        .where(TickerNews.instrument_id == instrument_id)
        .order_by(TickerNews.publish_time.desc().nulls_last(), TickerNews.news_uuid)
        .limit(NEWS_LIMIT)
    ).all()
    return tuple(
        NewsItem(
            news_uuid=row.news_uuid,
            publish_time=row.publish_time,
            publisher=row.publisher,
            title=row.title,
            link=row.link,
            has_body=bool(row.has_body),
        )
        for row in rows
    )


def _totals(
    session: Session, instrument_id: uuid.UUID
) -> tuple[int, dt.datetime | None, dt.datetime | None]:
    total, fetched_at, newest_article = session.execute(
        sa.select(
            sa.func.count(),
            sa.func.max(TickerNews.updated_at),
            sa.func.max(TickerNews.publish_time),
        ).where(TickerNews.instrument_id == instrument_id)
    ).one()
    return int(total), fetched_at, newest_article


def _stored_article(
    session: Session, instrument_id: uuid.UUID, news_uuid: str
) -> tuple[str | None, dt.datetime | None] | None:
    row = session.execute(
        sa.select(TickerNews.full_content, TickerNews.publish_time).where(
            TickerNews.instrument_id == instrument_id,
            TickerNews.news_uuid == news_uuid,
        )
    ).one_or_none()
    return None if row is None else (row.full_content, row.publish_time)


def _sibling_filters(
    instrument_id: uuid.UUID, news_uuid: str, published: dt.datetime
) -> tuple[sa.ColumnElement[bool], ...]:
    # The time range comes first because ``ix_ticker_news_publish_time`` is the only
    # index that can answer it; ``news_uuid`` has none, so the id filters only trim the
    # few rows the range returns. An hour, not an exact match, because a few articles
    # carry a slightly different publish time under each instrument.
    return (
        TickerNews.publish_time.between(
            published - _SIBLING_WINDOW, published + _SIBLING_WINDOW
        ),
        TickerNews.news_uuid == news_uuid,
        TickerNews.instrument_id != instrument_id,
    )


def _siblings(
    session: Session, instrument_id: uuid.UUID, news_uuid: str, published: dt.datetime
) -> tuple[tuple[Sibling, ...], int]:
    filters = _sibling_filters(instrument_id, news_uuid, published)
    symbol = sa.func.coalesce(Instrument.yfinance_ticker, Instrument.ticker).label(
        "symbol"
    )
    rows = session.execute(
        sa.select(symbol, Instrument.name)
        .select_from(TickerNews)
        .join(Instrument, Instrument.id == TickerNews.instrument_id)
        .where(*filters)
        .order_by(symbol, TickerNews.instrument_id)
        .limit(SIBLING_LIMIT)
    ).all()
    total = session.execute(
        sa.select(sa.func.count()).select_from(TickerNews).where(*filters)
    ).scalar_one()
    return tuple(Sibling(row.symbol, row.name) for row in rows), int(total)


class NewsReadRepository:
    """Reads one instrument's news for the cockpit without ever writing.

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

    def news(self, instrument_id: uuid.UUID) -> NewsFeed:
        """Read the newest articles of an instrument, without their bodies.

        Args:
            instrument_id: The instrument's primary key.

        Returns:
            The newest ``NEWS_LIMIT`` articles ordered by publish time descending (an
            undated article last) then article id; the uncapped count of stored
            articles; the newest ``updated_at`` and the newest ``publish_time`` among
            every stored article, including those beyond the limit. ``has_body`` is
            true when a non-empty body is stored, and the body itself is never read. A
            stored NULL is ``None`` and text is returned as stored. An instrument with
            no articles gets an empty tuple, a zero total and no stamps.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            total, fetched_at, newest_article = _totals(self._session, instrument_id)
            return NewsFeed(
                articles=_newest_articles(self._session, instrument_id),
                total=total,
                fetched_at=fetched_at,
                newest_article=newest_article,
            )

    def article(self, instrument_id: uuid.UUID, news_uuid: str) -> NewsArticle | None:
        """Read the body of one article and the other instruments that carry it.

        Args:
            instrument_id: The instrument's primary key.
            news_uuid: Yahoo's article id, ``NewsItem.news_uuid``.

        Returns:
            The article's body as stored (``None`` when there is none, an empty string
            included as stored) and the instruments whose feed returned the same
            ``news_uuid`` with a publish time within ``SIBLING_WINDOW_HOURS`` hours of
            this article's, ordered by Yahoo symbol and cut at ``SIBLING_LIMIT``, with
            the uncapped count. An article with no publish time has no siblings and no
            second query is run for it. ``None`` when the instrument has no article with
            that id.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            stored = _stored_article(self._session, instrument_id, news_uuid)
            if stored is None:
                return None
            body, published = stored
            siblings, siblings_total = (
                ((), 0)
                if published is None
                else _siblings(self._session, instrument_id, news_uuid, published)
            )
            return NewsArticle(
                news_uuid=news_uuid,
                body=body,
                siblings=siblings,
                siblings_total=siblings_total,
            )
