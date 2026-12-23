"""Tests for ``MacroNewsReadRepository``, the reader behind the TOP screen.

The reader returns the newest macro headlines, of one theme or of all, with the themes
of each, and one article's text. It runs on the in-memory SQLite database of the unit
suite; the read-only transaction is covered by ``test_read_only_helper.py`` and
``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, cast

import pytest
import sqlalchemy as sa
from _reader_probes import FailingSession, captured_sql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import (
    MACRO_NEWS_LIMIT,
    MacroHeadline,
    MacroNewsFeed,
)
from portopt_db.models.macro.macro_regime import MacroNews, MacroNewsTheme
from portopt_db.ports import MacroNewsReader
from portopt_db.repositories import read_only
from portopt_db.repositories.macro_views.macro_news_reader import (
    MacroNewsReadRepository,
)

_NEWEST = dt.datetime(2026, 12, 12, 9, 0)
_FETCHED = dt.datetime(2026, 12, 12, 4, 0)
_LATER_FETCH = dt.datetime(2026, 12, 12, 6, 0)


def _article(
    session: Session, *themes: str, hours_old: int | None = 0, **fields: Any
) -> uuid.UUID:
    """Store one article with its themes and return its id."""
    row_id = uuid.uuid4()
    published = None if hours_old is None else _NEWEST - dt.timedelta(hours=hours_old)
    values = {
        "id": row_id,
        "news_id": f"news-{row_id}",
        "title": "Title",
        "publisher": "Reuters",
        "link": "https://example.test/a",
        "publish_time": published,
        "snippet": "Short.",
        "full_content": "The whole text.",
        "updated_at": _FETCHED,
        **fields,
    }
    session.execute(sa.insert(MacroNews), [values])
    if themes:
        session.execute(
            sa.insert(MacroNewsTheme),
            [
                {"id": uuid.uuid4(), "news_id": row_id, "theme": theme}
                for theme in themes
            ],
        )
    return row_id


def _reader(session: Session) -> MacroNewsReadRepository:
    return MacroNewsReadRepository(session)


def test_the_repository_is_a_macro_news_reader(db_session: Session) -> None:
    assert isinstance(_reader(db_session), MacroNewsReader)


def test_the_newest_article_comes_first_with_its_themes(db_session: Session) -> None:
    undated = _article(db_session, hours_old=None, title="Undated")
    old = _article(db_session, "yield_curve", hours_old=5, title="Old")
    new = _article(
        db_session,
        "yield_curve",
        "monetary_policy",
        title="New",
        updated_at=_LATER_FETCH,
    )

    feed = _reader(db_session).headlines(None)

    assert [row.news_id for row in feed.articles] == [new, old, undated]
    assert feed.articles[0] == MacroHeadline(
        new,
        _NEWEST,
        "Reuters",
        "New",
        "https://example.test/a",
        ("monetary_policy", "yield_curve"),
    )
    assert feed.articles[2].themes == ()
    assert (feed.total, feed.fetched_at, feed.newest_article) == (
        3,
        _LATER_FETCH,
        _NEWEST,
    )


def test_a_theme_filters_the_feed(db_session: Session) -> None:
    _article(db_session, "yield_curve", title="Curve")
    credit = _article(
        db_session, "credit_conditions", "yield_curve", hours_old=2, title="Credit"
    )

    feed = _reader(db_session).headlines("credit_conditions")

    assert [row.news_id for row in feed.articles] == [credit]
    # A row keeps all its themes, not only the one it was found by.
    assert feed.articles[0].themes == ("credit_conditions", "yield_curve")
    assert (feed.total, feed.newest_article) == (1, _NEWEST - dt.timedelta(hours=2))


def test_the_feed_is_bounded_and_counts_what_is_stored(db_session: Session) -> None:
    for number in range(MACRO_NEWS_LIMIT + 5):
        _article(db_session, "business_cycle", hours_old=number)

    feed = _reader(db_session).headlines("business_cycle")

    assert len(feed.articles) == MACRO_NEWS_LIMIT
    assert feed.total == MACRO_NEWS_LIMIT + 5
    assert feed.articles[0].publish_time == _NEWEST


def test_the_themes_of_the_feed_are_read_in_one_query(db_session: Session) -> None:
    for number in range(3):
        _article(db_session, "yield_curve", hours_old=number)

    with captured_sql(db_session) as statements:
        _reader(db_session).headlines(None)

    assert len([sql for sql in statements if "macro_news_themes" in sql]) == 1


def test_no_stored_news_gives_an_empty_feed(db_session: Session) -> None:
    assert _reader(db_session).headlines(None) == MacroNewsFeed((), 0, None, None)


def test_a_theme_without_news_keeps_the_fetch_stamp(db_session: Session) -> None:
    _article(db_session, "yield_curve")

    feed = _reader(db_session).headlines("volatility_risk")

    assert feed == MacroNewsFeed((), 0, _FETCHED, None)


@pytest.mark.parametrize(
    ("full", "snippet", "body"),
    [
        ("The whole text.", "Short.", "The whole text."),
        (None, "Short.", "Short."),
        ("  \n ", "Short.", "Short."),
        (None, "  ", None),
        (None, None, None),
    ],
)
def test_the_body_falls_back_to_the_snippet(
    db_session: Session, full: str | None, snippet: str | None, body: str | None
) -> None:
    row_id = _article(db_session, full_content=full, snippet=snippet)

    assert _reader(db_session).body(row_id) == body


def test_an_article_that_is_not_stored_has_no_body(db_session: Session) -> None:
    assert _reader(db_session).body(uuid.uuid4()) is None


def test_every_statement_has_a_limit(db_session: Session) -> None:
    row_id = _article(db_session, "yield_curve")

    with captured_sql(db_session) as statements:
        _reader(db_session).headlines(None)
        _reader(db_session).headlines("yield_curve")
        _reader(db_session).body(row_id)

    assert statements
    assert [sql for sql in statements if "LIMIT" not in sql] == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    _reader(db_session).headlines(None)
    _reader(db_session).body(uuid.uuid4())

    assert calls == [(db_session, READ_TIMEOUT_MS)] * 2


@pytest.mark.parametrize(
    ("name", "arguments"), [("headlines", (None,)), ("body", (uuid.uuid4(),))]
)
def test_a_database_error_rolls_the_session_back_and_propagates(
    name: str, arguments: tuple[object, ...]
) -> None:
    session = FailingSession()
    repository = MacroNewsReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, name)(*arguments)

    assert session.rollbacks == 1
