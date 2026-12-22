"""Tests for ``NewsReadRepository``, the reader behind the N news screen.

The reader returns an instrument's newest articles cut at a fixed limit without their
bodies, the uncapped total and the two stamps; for one selected article it returns the
body and the other instruments that carry it within an hour. It runs on the in-memory
SQLite database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import seed_universe
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import TickerNews
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import NewsReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.news_reader import NewsReadRepository
from portopt_db.stored_views import (
    NEWS_LIMIT,
    SIBLING_LIMIT,
    SIBLING_WINDOW_HOURS,
    NewsArticle,
    NewsFeed,
    NewsItem,
    Sibling,
)

_SEEDED_ARTICLES = 120
_SEEDED_SIBLINGS = 30
_PUBLISHED = dt.datetime(2026, 12, 10, 12, 0)
_WINDOW = dt.timedelta(hours=SIBLING_WINDOW_HOURS)
_BEYOND_THE_WINDOW = dt.timedelta(hours=2 * SIBLING_WINDOW_HOURS)
_LATER = _PUBLISHED + dt.timedelta(hours=5)
_ARTICLE_UUID = "article-1"
_BODY_SIZE = 1_000


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(
    session: Session,
    ticker: str = "AAPL",
    *,
    name: str | None = None,
    yahoo_symbol: str | None = None,
) -> Instrument:
    instrument = seed_universe(session, ticker=ticker).instrument
    instrument.name = name
    instrument.yfinance_ticker = yahoo_symbol
    session.flush()
    return instrument


def _article(
    instrument: Instrument,
    news_uuid: str = _ARTICLE_UUID,
    publish_time: dt.datetime | None = _PUBLISHED,
    **fields: object,
) -> TickerNews:
    return TickerNews(
        instrument_id=instrument.id,
        news_uuid=news_uuid,
        publish_time=publish_time,
        **fields,
    )


def _hourly_articles(instrument: Instrument, count: int) -> list[TickerNews]:
    """Build ``count`` articles, one an hour, so a later index is a newer article."""
    return [
        _article(
            instrument,
            f"news-{offset:03d}",
            _PUBLISHED + dt.timedelta(hours=offset),
            updated_at=_stamp(1),
        )
        for offset in range(count)
    ]


def _seed(session: Session, *rows: TickerNews) -> None:
    session.add_all(rows)
    session.flush()


def _feed(session: Session, instrument: Instrument) -> NewsFeed:
    return NewsReadRepository(session).news(instrument.id)


def _article_of(
    session: Session, instrument: Instrument, news_uuid: str = _ARTICLE_UUID
) -> NewsArticle | None:
    return NewsReadRepository(session).article(instrument.id, news_uuid)


def _existing_article(session: Session, instrument: Instrument) -> NewsArticle:
    article = _article_of(session, instrument)
    assert article is not None
    return article


@contextmanager
def _recorded_statements(session: Session) -> Iterator[list[str]]:
    statements: list[str] = []

    def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
        statements.append(statement)

    bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(bind, "before_cursor_execute", record)


def test_repository_implements_the_news_port(db_session: Session) -> None:
    assert isinstance(NewsReadRepository(db_session), NewsReader)


def test_an_instrument_with_nothing_stored_gets_an_empty_feed(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _feed(db_session, instrument) == NewsFeed((), 0, None, None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    feed = NewsReadRepository(db_session).news(uuid.uuid4())

    assert feed == NewsFeed((), 0, None, None)


def test_more_articles_than_the_limit_return_the_newest_and_the_full_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_hourly_articles(instrument, _SEEDED_ARTICLES))

    feed = _feed(db_session, instrument)

    assert len(feed.articles) == NEWS_LIMIT == 100
    assert feed.total == _SEEDED_ARTICLES
    assert [article.news_uuid for article in feed.articles] == [
        f"news-{_SEEDED_ARTICLES - 1 - rank:03d}" for rank in range(NEWS_LIMIT)
    ]


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(NEWS_LIMIT - 1, NEWS_LIMIT - 1, id="one-below-the-limit"),
        pytest.param(NEWS_LIMIT, NEWS_LIMIT, id="at-the-limit"),
        pytest.param(NEWS_LIMIT + 1, NEWS_LIMIT, id="one-above-the-limit"),
    ],
)
def test_the_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_hourly_articles(instrument, stored))

    feed = _feed(db_session, instrument)

    assert len(feed.articles) == returned
    assert feed.total == stored


def test_an_article_without_a_publish_time_sorts_after_every_dated_one(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _article(instrument, "undated", None),
        _article(instrument, "older", _PUBLISHED - dt.timedelta(days=3)),
        _article(instrument, "newer", _PUBLISHED),
    )

    feed = _feed(db_session, instrument)

    listed = [article.news_uuid for article in feed.articles]
    assert listed == ["newer", "older", "undated"]


def test_articles_with_one_publish_time_are_ordered_by_id_so_a_cut_is_stable(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *[
            _article(instrument, f"tie-{index:03d}", _PUBLISHED)
            for index in range(NEWS_LIMIT + 5)
        ],
    )

    feed = _feed(db_session, instrument)

    assert [article.news_uuid for article in feed.articles] == [
        f"tie-{index:03d}" for index in range(NEWS_LIMIT)
    ]


def test_an_article_carries_its_stored_fields_without_its_body(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _article(
            instrument,
            publisher="Reuters",
            title="Apple beats",
            link="https://example.test/a",
            full_content="The full text.",
        ),
    )

    (article,) = _feed(db_session, instrument).articles

    assert article == NewsItem(
        _ARTICLE_UUID,
        _PUBLISHED,
        "Reuters",
        "Apple beats",
        "https://example.test/a",
        True,
    )


@pytest.mark.parametrize(
    ("stored_body", "has_body"),
    [
        pytest.param(None, False, id="null"),
        pytest.param("", False, id="empty-string"),
        pytest.param(" ", True, id="one-space"),
        pytest.param("Text", True, id="text"),
    ],
)
def test_has_body_is_true_only_for_a_non_empty_stored_body(
    db_session: Session, stored_body: str | None, has_body: bool
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument, full_content=stored_body))

    (article,) = _feed(db_session, instrument).articles

    assert article.has_body is has_body


def test_the_feed_read_never_selects_the_body_column(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument, full_content="x" * _BODY_SIZE))

    with _recorded_statements(db_session) as statements:
        _feed(db_session, instrument)

    select_lists = [
        re.split(r"\sFROM\s", statement, maxsplit=1)[0] for statement in statements
    ]
    assert select_lists
    for select_list in select_lists:
        without_flag = re.sub(
            r"ticker_news\.full_content IS NOT NULL\s+AND\s+"
            r"length\(ticker_news\.full_content\)\s*>\s*\S+",
            "",
            select_list,
        )
        assert "full_content" not in without_flag


def test_the_stamps_are_the_newest_of_every_stored_article(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    middle = _PUBLISHED + dt.timedelta(hours=2)
    _seed(
        db_session,
        _article(instrument, "a", _PUBLISHED, updated_at=_stamp(2)),
        _article(instrument, "b", _LATER, updated_at=_stamp(9)),
        _article(instrument, "c", middle, updated_at=_stamp(4)),
    )

    feed = _feed(db_session, instrument)

    assert feed.fetched_at == _stamp(9)
    assert feed.newest_article == _LATER


def test_fetched_at_can_be_far_newer_than_the_newest_article(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument, "old", _PUBLISHED, updated_at=_stamp(14)))

    feed = _feed(db_session, instrument)

    assert feed.fetched_at == _stamp(14)
    assert feed.newest_article == _PUBLISHED


def test_the_stamps_count_even_for_an_article_beyond_the_limit(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *_hourly_articles(instrument, NEWS_LIMIT),
        _article(
            instrument,
            "ancient",
            _PUBLISHED - dt.timedelta(days=400),
            updated_at=_stamp(20),
        ),
    )

    feed = _feed(db_session, instrument)

    assert all(article.news_uuid != "ancient" for article in feed.articles)
    assert feed.fetched_at == _stamp(20)


def test_undated_articles_leave_the_newest_article_unset(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument, "undated", None, updated_at=_stamp(3)))

    feed = _feed(db_session, instrument)

    assert feed.newest_article is None
    assert feed.fetched_at == _stamp(3)
    assert feed.total == 1


def test_text_that_looks_like_markup_or_an_escape_is_not_altered(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    title = "[red]Headline[/red]\x1b[31m"
    _seed(db_session, _article(instrument, title=title, publisher="[bold]X[/bold]"))

    (article,) = _feed(db_session, instrument).articles

    assert (article.title, article.publisher) == (title, "[bold]X[/bold]")


def test_other_instruments_are_ignored_by_the_feed(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _article(other, updated_at=_stamp(1)))

    assert _feed(db_session, mine) == NewsFeed((), 0, None, None)


def test_the_body_of_an_article_is_read_by_instrument_and_uuid(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _article(instrument, full_content="The full text."),
        _article(instrument, "other-article", full_content="Another text."),
    )

    article = _article_of(db_session, instrument)

    assert article == NewsArticle(_ARTICLE_UUID, "The full text.", (), 0)


def test_an_article_without_a_stored_body_has_a_none_body(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument))

    assert _existing_article(db_session, instrument).body is None


def test_an_empty_body_is_returned_as_stored(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument, full_content=""))

    assert _existing_article(db_session, instrument).body == ""


def test_an_unknown_news_uuid_returns_none(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _article(instrument))

    assert _article_of(db_session, instrument, "no-such-article") is None


def test_an_article_stored_only_under_another_instrument_returns_none(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _article(other, full_content="Not mine."))

    assert _article_of(db_session, mine) is None


def test_the_other_instruments_carrying_the_article_inside_the_window_are_siblings(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    msft = _instrument(db_session, "MSFT", name="Microsoft Corp")
    goog = _instrument(db_session, "GOOG", name="Alphabet Inc")
    _seed(
        db_session,
        _article(mine, full_content="Body"),
        _article(msft, publish_time=_PUBLISHED + dt.timedelta(minutes=20)),
        _article(goog, publish_time=_PUBLISHED - dt.timedelta(minutes=40)),
    )

    article = _article_of(db_session, mine)

    assert article == NewsArticle(
        _ARTICLE_UUID,
        "Body",
        (Sibling("GOOG", "Alphabet Inc"), Sibling("MSFT", "Microsoft Corp")),
        2,
    )


def test_the_article_itself_is_never_its_own_sibling(db_session: Session) -> None:
    mine = _instrument(db_session)
    _seed(db_session, _article(mine))

    article = _existing_article(db_session, mine)

    assert (article.siblings, article.siblings_total) == ((), 0)


def test_a_copy_two_hours_away_is_not_a_sibling(db_session: Session) -> None:
    mine = _instrument(db_session)
    far = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _article(mine),
        _article(far, publish_time=_PUBLISHED + _BEYOND_THE_WINDOW),
    )

    article = _existing_article(db_session, mine)

    assert (article.siblings, article.siblings_total) == ((), 0)


def test_the_window_is_inclusive_at_exactly_one_hour_and_closed_just_after(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    on_edge = _instrument(db_session, "EDGE")
    past_edge = _instrument(db_session, "PAST")
    just_past = _PUBLISHED + _WINDOW + dt.timedelta(seconds=1)
    _seed(
        db_session,
        _article(mine),
        _article(on_edge, publish_time=_PUBLISHED - _WINDOW),
        _article(past_edge, publish_time=just_past),
    )

    article = _existing_article(db_session, mine)

    assert [sibling.symbol for sibling in article.siblings] == ["EDGE"]
    assert article.siblings_total == 1


def test_another_article_with_a_different_uuid_is_not_a_sibling(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _article(mine), _article(other, "different-article"))

    assert _existing_article(db_session, mine).siblings_total == 0


def test_more_siblings_than_the_limit_return_the_first_by_symbol_and_the_total(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    others = [
        _instrument(db_session, f"S{index:02d}") for index in range(_SEEDED_SIBLINGS)
    ]
    _seed(db_session, _article(mine), *[_article(other) for other in others])

    article = _existing_article(db_session, mine)

    assert len(article.siblings) == SIBLING_LIMIT == 25
    assert article.siblings_total == _SEEDED_SIBLINGS
    assert [sibling.symbol for sibling in article.siblings] == [
        f"S{index:02d}" for index in range(SIBLING_LIMIT)
    ]


def test_a_sibling_is_named_by_its_yahoo_symbol_then_by_its_ticker(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    suffixed = _instrument(db_session, "ENI", yahoo_symbol="ENI.MI", name="Eni SpA")
    plain = _instrument(db_session, "MSFT")
    _seed(db_session, _article(mine), _article(suffixed), _article(plain))

    article = _existing_article(db_session, mine)

    assert article.siblings == (Sibling("ENI.MI", "Eni SpA"), Sibling("MSFT", None))


def test_an_article_without_a_publish_time_has_no_siblings_and_runs_no_second_query(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _article(mine, publish_time=None, full_content="Body"),
        _article(other, publish_time=None),
        _article(other, "later", _PUBLISHED),
    )

    with _recorded_statements(db_session) as statements:
        article = _article_of(db_session, mine)

    assert article == NewsArticle(_ARTICLE_UUID, "Body", (), 0)
    assert len(statements) == 1


def test_a_copy_without_a_publish_time_is_not_a_sibling_of_a_dated_article(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _article(mine), _article(other, publish_time=None))

    assert _existing_article(db_session, mine).siblings_total == 0


def test_the_sibling_read_filters_on_the_publish_time_range_before_the_uuid(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _article(mine), _article(other))

    with _recorded_statements(db_session) as statements:
        _article_of(db_session, mine)

    sibling_reads = [
        statement for statement in statements if "JOIN instruments" in statement
    ]
    assert len(sibling_reads) == 1
    where_clause = re.split(r"\sWHERE\s", sibling_reads[0], maxsplit=1)[1]
    assert where_clause.index("publish_time") < where_clause.index("news_uuid")
    assert where_clause.index("news_uuid") < where_clause.index("instrument_id")


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )
    repository = NewsReadRepository(db_session)

    repository.news(uuid.uuid4())
    repository.article(uuid.uuid4(), _ARTICLE_UUID)

    assert calls == [(db_session, READ_TIMEOUT_MS)] * 2


class _FailingSession:
    """A session whose every statement fails like a lost connection."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    def rollback(self) -> None:
        self.rollbacks += 1


def test_a_feed_read_database_error_rolls_the_session_back_and_propagates() -> None:
    session = _FailingSession()

    with pytest.raises(OperationalError):
        NewsReadRepository(cast(Session, session)).news(uuid.uuid4())

    assert session.rollbacks == 1


def test_an_article_read_database_error_rolls_the_session_back_and_propagates() -> None:
    session = _FailingSession()

    with pytest.raises(OperationalError):
        NewsReadRepository(cast(Session, session)).article(uuid.uuid4(), _ARTICLE_UUID)

    assert session.rollbacks == 1
