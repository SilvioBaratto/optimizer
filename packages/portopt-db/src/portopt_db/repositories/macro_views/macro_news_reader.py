"""The reader behind the TOP screen: macro headlines and one article's text.

:class:`MacroNewsReadRepository` implements
:class:`~portopt_db.ports.MacroNewsReader` on one SQLAlchemy session. It selects
columns, never ``MacroNews`` entities, whose themes would load in a query of their own
without a limit. It writes nothing: every public method opens a read-only transaction
under a statement limit through :func:`~portopt_db.repositories.read_only.reading`.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections import defaultdict
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    MACRO_NEWS_LIMIT,
    THEME_LIMIT,
    MacroHeadline,
    MacroNewsFeed,
)
from portopt_db.models.macro.macro_regime import MacroNews, MacroNewsTheme
from portopt_db.repositories.read_only import reading


def _of_theme(theme: str | None) -> sa.ColumnElement[bool]:
    if theme is None:
        return sa.true()
    return sa.exists().where(
        MacroNewsTheme.news_id == MacroNews.id, MacroNewsTheme.theme == theme
    )


def _themes(
    session: Session, article_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, list[str]]:
    themes: dict[uuid.UUID, list[str]] = defaultdict(list)
    if not article_ids:
        return themes
    query = (
        sa.select(MacroNewsTheme.news_id, MacroNewsTheme.theme)
        .where(MacroNewsTheme.news_id.in_(article_ids))
        .order_by(MacroNewsTheme.news_id, MacroNewsTheme.theme)
        .limit(len(article_ids) * THEME_LIMIT)
    )
    for news_id, theme in session.execute(query):
        themes[news_id].append(theme)
    return themes


def _articles(session: Session, theme: str | None) -> tuple[MacroHeadline, ...]:
    query = (
        sa.select(
            MacroNews.id,
            MacroNews.publish_time,
            MacroNews.publisher,
            MacroNews.title,
            MacroNews.link,
        )
        .where(_of_theme(theme))
        .order_by(MacroNews.publish_time.desc().nulls_last(), MacroNews.id)
        .limit(MACRO_NEWS_LIMIT)
    )
    rows = session.execute(query).all()
    themes = _themes(session, [row.id for row in rows])
    return tuple(
        MacroHeadline(
            news_id=row.id,
            publish_time=row.publish_time,
            publisher=row.publisher,
            title=row.title,
            link=row.link,
            themes=tuple(themes.get(row.id, ())),
        )
        for row in rows
    )


def _totals(session: Session, theme: str | None) -> tuple[int, dt.datetime | None]:
    query = (
        sa.select(sa.func.count(), sa.func.max(MacroNews.publish_time))
        .select_from(MacroNews)
        .where(_of_theme(theme))
        .limit(1)
    )
    total, newest = session.execute(query).one()
    return total, newest


def _fetched_at(session: Session) -> dt.datetime | None:
    # Over every theme: a theme without news was still fetched.
    query = sa.select(sa.func.max(MacroNews.updated_at)).limit(1)
    return session.execute(query).scalar_one()


class MacroNewsReadRepository:
    """Reads the macro news for the cockpit without ever writing.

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

    def headlines(self, theme: str | None) -> MacroNewsFeed:
        """Read the newest headlines of one theme, or of all.

        Args:
            theme: The stored theme name, or ``None`` for every article.

        Returns:
            At most ``MACRO_NEWS_LIMIT`` headlines, the newest first and the undated
            last, each with all its themes, and how many the theme has stored.

        Raises:
            sqlalchemy.exc.DBAPIError: If the database fails the read, including the
                statement limit; the session has been rolled back.
        """
        with reading(self._session, READ_TIMEOUT_MS):
            articles = _articles(self._session, theme)
            total, newest = _totals(self._session, theme)
            return MacroNewsFeed(
                articles=articles,
                total=total,
                fetched_at=_fetched_at(self._session),
                newest_article=newest,
            )

    def body(self, news_id: uuid.UUID) -> str | None:
        """Read the text of one article.

        Args:
            news_id: The id of a headline of :meth:`headlines`.

        Returns:
            The full text unless it is blank, else the snippet unless it is blank, else
            ``None``; ``None`` also for an article that is not stored.

        Raises:
            sqlalchemy.exc.DBAPIError: As for :meth:`headlines`.
        """
        query = (
            sa.select(MacroNews.full_content, MacroNews.snippet)
            .where(MacroNews.id == news_id)
            .limit(1)
        )
        with reading(self._session, READ_TIMEOUT_MS):
            row = self._session.execute(query).one_or_none()
        if row is None:
            return None
        return next((text for text in row if text is not None and text.strip()), None)
