"""The text of the N screen, built from a stored news feed without a terminal.

``news_list`` turns a ``NewsFeed`` into one page of the headline table.
``article_text`` turns one headline and its stored article into the title, meta line,
body, link and "also in" chips. ``news_header`` builds the pinned header. All are pure,
so what each time is spelled as, which stamp the stale flag is judged on, how a body is
cut and wrapped, how many chips show and that no line outgrows the panel are decided
here; the view test only checks that the lines reach the screen.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _stored_fakes import make_empty_news_feed, make_news_article, make_news_feed
from portopt_db.stored_views import NEWS_LIMIT, NewsItem, Sibling

from fund.text_safety import MAX_MESSAGE_CHARS
from fund.tui._views.news_model import (
    SIBLING_CHIPS,
    ArticleText,
    NewsList,
    article_text,
    headline_at,
    news_header,
    news_list,
    pending_article,
)
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH, MAX_LINE_WIDTH

_UTC = dt.timezone.utc
# Four hours after the fetch stamp of ``make_news_feed``.
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=_UTC)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=_UTC)
_PUBLISHED = dt.datetime(2026, 12, 11, 9, 30, tzinfo=_UTC)


def _headline(number: int = 0, **overrides) -> NewsItem:
    fields = {
        "news_uuid": f"uuid-{number}",
        "publish_time": _PUBLISHED - dt.timedelta(hours=number),
        "publisher": "Reuters",
        "title": f"Headline {number}",
        "link": f"https://example.com/news/{number}",
        "has_body": True,
    }
    return NewsItem(**{**fields, **overrides})


def _feed(count: int, total: int | None = None, **overrides):
    rows = tuple(_headline(number) for number in range(count))
    fields = {
        "articles": rows,
        "total": count if total is None else total,
        "newest_article": rows[0].publish_time if rows else None,
        **overrides,
    }
    return make_news_feed(**fields)


def _list(feed=None, page: int = 0, row: int = 0, width: int = LINE_WIDTH) -> NewsList:
    return news_list(make_news_feed() if feed is None else feed, page, row, width)


def _rows(page: NewsList) -> list[str]:
    """The lines of the table under its heading, mark column cut off."""
    return [line[CURSOR_WIDTH:] for line in page.table.splitlines()[1:]]


def _siblings(count: int) -> tuple[Sibling, ...]:
    return tuple(Sibling(f"SYM{number}", f"Name {number}") for number in range(count))


def _text(headline=None, article=None, width: int = LINE_WIDTH) -> ArticleText:
    shown = _headline() if headline is None else headline
    stored = make_news_article() if article is None else article
    return article_text(shown, stored, width)


# --- the header -----------------------------------------------------------------------


def test_the_header_names_the_fetch_and_the_newest_article() -> None:
    header = news_header("AAPL", make_news_feed(), _NOW, "Apple Inc.", LINE_WIDTH + 20)

    assert header == (
        "N AAPL  Apple Inc.  fetched 2026-12-12  age 4 h  newest article 2026-12-11"
    )


def test_staleness_is_judged_on_the_fetch_not_on_the_newest_article() -> None:
    quiet = make_news_feed(
        fetched_at=dt.datetime(2026, 12, 12, 7, 0),
        newest_article=dt.datetime(2026, 11, 1, 9, 30, tzinfo=_UTC),
    )

    header = news_header("AAPL", quiet, _NOW, "Apple", LINE_WIDTH + 20)

    assert "stale" not in header
    assert "newest article 2026-11-01" in header


def test_a_fetch_five_days_old_is_stale_whatever_the_newest_article_is() -> None:
    busy = make_news_feed(newest_article=_FIVE_DAYS_LATER)

    header = news_header("AAPL", busy, _FIVE_DAYS_LATER, "Apple", LINE_WIDTH + 20)

    assert "stale, age 5.0 d" in header


def test_a_feed_that_was_never_fetched_is_stale_and_names_no_article() -> None:
    header = news_header("AAPL", make_empty_news_feed(), _NOW, "Apple", LINE_WIDTH + 20)

    assert "fetched -  stale, age unknown" in header
    assert header.endswith("newest article -")


def test_a_long_header_goes_on_two_lines_and_cuts_nothing() -> None:
    name = "Taiwan Semiconductor Manufacturing Company Limited"

    header = news_header("TSM", make_news_feed(), _FIVE_DAYS_LATER, name, LINE_WIDTH)

    lines = header.splitlines()
    assert len(lines) == 2
    assert all(len(line) <= LINE_WIDTH for line in lines)
    assert "stale, age 5.0 d" in header
    assert "newest article 2026-12-11" in header


# --- the list -------------------------------------------------------------------------


def test_a_row_shows_time_publisher_headline_and_whether_a_body_is_stored() -> None:
    page = _list()

    heading, row = page.table.splitlines()
    assert heading.split() == ["time", "(UTC)", "publisher", "title", "body"]
    cells = row[CURSOR_WIDTH:].split()
    assert cells[:3] == ["2026-12-11", "09:30", "Reuters"]
    assert "Apple ships a phone" in row
    assert cells[-1] == "yes"


def test_an_article_with_no_stored_body_is_marked_with_a_dash() -> None:
    feed = make_news_feed(
        articles=(_headline(0), _headline(1, has_body=False)), total=2
    )

    rows = _rows(_list(feed))

    assert rows[0].split()[-1] == "yes"
    assert rows[1].split()[-1] == "-"


def test_the_headlines_keep_the_order_they_were_loaded_in() -> None:
    page = _list(_feed(5))

    titles = [" ".join(row.split()[3:5]) for row in _rows(page)]
    assert titles == [f"Headline {number}" for number in range(5)]


def test_a_time_is_spelled_in_utc_whatever_zone_it_came_in() -> None:
    plus_two = dt.timezone(dt.timedelta(hours=2))
    feed = make_news_feed(
        articles=(
            _headline(
                0, publish_time=dt.datetime(2026, 12, 11, 11, 30, tzinfo=plus_two)
            ),
            _headline(1, publish_time=dt.datetime(2026, 12, 11, 8, 15)),
        ),
        total=2,
    )

    rows = _rows(_list(feed))

    assert rows[0].split()[:2] == ["2026-12-11", "09:30"]
    assert rows[1].split()[:2] == ["2026-12-11", "08:15"]


def test_a_missing_time_publisher_and_headline_print_dashes_never_none() -> None:
    bare = _headline(0, publish_time=None, publisher=None, title=None, link=None)

    page = _list(make_news_feed(articles=(bare,), total=1))

    row = _rows(page)[0]
    assert row.split()[:3] == ["-", "-", "-"]
    assert "None" not in page.table


def test_markup_and_escapes_in_a_headline_and_publisher_stay_literal() -> None:
    hostile = _headline(
        0, publisher="[b]Reu\x07ters[/b]", title="[red]Big[/]\x1b[2J\nnews\x9b"
    )

    page = _list(make_news_feed(articles=(hostile,), total=1))

    assert "[b]Reuters[/b]" in page.table
    assert "[red]Big[/][2J news" in page.table
    assert not any(mark in page.table for mark in "\x1b\x9b\x07")
    assert len(page.table.splitlines()) == 2


def test_the_first_page_holds_the_newest_25_and_the_status_counts_the_total() -> None:
    page = _list(_feed(NEWS_LIMIT, total=262))

    assert len(_rows(page)) == 25
    assert page.status == "showing 1-25 (first 100 of 262)"
    assert (page.page, page.pages) == (0, 4)


def test_the_last_page_stops_at_the_loaded_rows() -> None:
    page = _list(_feed(60), page=2)

    assert len(_rows(page)) == 10
    assert page.status == "showing 51-60 of 60"


@pytest.mark.parametrize(("asked", "shown"), [(-3, 0), (99, 3)])
def test_a_page_outside_the_loaded_rows_is_pulled_to_the_nearest_page(
    asked: int, shown: int
) -> None:
    assert _list(_feed(NEWS_LIMIT), page=asked).page == shown


def test_the_cursor_marks_one_row_and_stays_inside_the_page() -> None:
    feed = _feed(60)

    marked = _list(feed, row=2)
    clamped = _list(feed, page=2, row=20)

    lines = marked.table.splitlines()
    assert lines[3].startswith("▸ ")
    assert sum(line.startswith("▸") for line in lines) == 1
    assert (marked.row, marked.rows) == (2, 25)
    assert (clamped.row, clamped.rows) == (9, 10)


def test_the_headline_under_the_cursor_is_found_by_page_and_row() -> None:
    feed = _feed(60)

    assert headline_at(feed, 0, 0) is feed.articles[0]
    assert headline_at(feed, 1, 3) is feed.articles[28]
    assert headline_at(feed, 99, 99) is feed.articles[59]
    assert headline_at(make_empty_news_feed(), 0, 0) is None


def test_the_title_of_the_block_is_a_rule_as_wide_as_the_line() -> None:
    page = _list()

    assert page.title.startswith("─ News")
    assert len(page.title) == LINE_WIDTH


def test_a_feed_with_no_article_says_so_and_has_no_status() -> None:
    page = _list(make_empty_news_feed())

    assert page.table == "no news stored"
    assert page.status == ""
    assert (page.page, page.pages, page.rows) == (0, 1, 0)


@pytest.mark.parametrize("width", [LINE_WIDTH, 100, MAX_LINE_WIDTH])
def test_no_line_is_wider_than_the_line_even_with_the_longest_text(width: int) -> None:
    longest = _headline(0, publisher="P" * 300, title="T" * 500)

    page = _list(make_news_feed(articles=(longest,), total=1), width=width)

    for line in (page.title, page.status, *page.table.splitlines()):
        assert len(line) <= width


# --- the article ----------------------------------------------------------------------


def test_an_article_has_a_title_a_meta_line_a_body_a_link_and_chips() -> None:
    text = _text()

    assert text.title == "Headline 0"
    assert text.meta == "Reuters  2026-12-11 09:30 UTC"
    assert text.body == "Apple shipped a phone."
    assert text.link == "link  https://example.com/news/0"
    assert [chip.symbol for chip in text.chips] == ["MSFT"]
    assert text.more == 0
    assert text.caption == "also in 1 other instrument"


def test_an_article_with_no_stored_body_says_so_and_still_shows_its_link() -> None:
    text = _text(article=make_news_article(body=None))

    assert text.body == "no body stored"
    assert text.link == "link  https://example.com/news/0"


def test_a_body_with_only_blanks_is_no_body() -> None:
    text = _text(article=make_news_article(body="  \n\t \n"))

    assert text.body == "no body stored"


def test_an_article_with_no_link_says_so() -> None:
    text = _text(headline=_headline(0, link=None))

    assert text.link == "no link stored for this article"


def test_markup_in_a_body_a_title_and_a_link_stays_literal() -> None:
    headline = _headline(0, title="[red]Big[/] news", link="https://x.example/[b]a[/b]")
    article = make_news_article(body="[link=https://evil]click[/link] [i]now")

    text = article_text(headline, article, LINE_WIDTH)

    assert text.title == "[red]Big[/] news"
    assert text.body == "[link=https://evil]click[/link] [i]now"
    assert text.link == "link  https://x.example/[b]a[/b]"


def test_terminal_escapes_are_removed_from_every_stored_field() -> None:
    headline = _headline(
        0, title="Ti\x1b[2Jtle\x07", publisher="Re\x9bu", link="http://x/\x1b"
    )
    article = make_news_article(body="bo\x1b]0;pwn\x07dy\x00 text")

    text = article_text(headline, article, LINE_WIDTH)

    for part in (text.title, text.meta, text.body, text.link):
        assert not any(mark in part for mark in "\x1b\x9b\x07\x00")
    assert text.body == "bo]0;pwndy text"
    assert text.title == "Ti[2Jtle"


def test_a_body_is_wrapped_to_the_line_and_keeps_its_paragraphs() -> None:
    paragraph = "word " * 60
    article = make_news_article(body=f"{paragraph}\n\n{paragraph}")

    text = _text(article=article, width=LINE_WIDTH)

    lines = text.body.splitlines()
    assert all(len(line) <= LINE_WIDTH for line in lines)
    assert len(lines) > 4
    assert "" in lines
    assert " ".join(" ".join(lines).split()) == " ".join((paragraph * 2).split())


def test_a_body_longer_than_the_limit_is_cut_and_says_how_much() -> None:
    body = "a" * MAX_MESSAGE_CHARS + "TAIL" * 100
    article = make_news_article(body=body)

    text = _text(article=article, width=MAX_LINE_WIDTH)

    flat = "".join(text.body.splitlines())
    assert "TAIL" not in text.body
    cut_note = "… (400 more characters not shown)"
    assert flat.startswith("a" * MAX_MESSAGE_CHARS + cut_note)
    assert len(flat) == MAX_MESSAGE_CHARS + len(cut_note)


def test_a_body_of_exactly_the_limit_is_not_cut() -> None:
    article = make_news_article(body="b" * MAX_MESSAGE_CHARS)

    text = _text(article=article, width=MAX_LINE_WIDTH)

    assert "not shown" not in text.body
    assert text.body.count("b") == MAX_MESSAGE_CHARS


def test_a_long_link_is_wrapped_to_the_line() -> None:
    url = "https://example.com/" + "p" * 200
    text = _text(headline=_headline(0, link=url), width=LINE_WIDTH)

    lines = text.link.splitlines()
    assert len(lines) > 1
    assert all(len(line) <= LINE_WIDTH for line in lines)
    assert "".join(lines).replace("link  ", "", 1) == url


def test_the_title_and_the_meta_line_are_wrapped_not_cut() -> None:
    headline = _headline(0, title="word " * 80, publisher="Pub " * 40)

    text = _text(headline=headline, width=LINE_WIDTH)

    for part in (text.title, text.meta):
        assert all(len(line) <= LINE_WIDTH for line in part.splitlines())
    assert text.title.split() == ["word"] * 80


# --- the "also in" chips --------------------------------------------------------------


def test_an_article_in_160_feeds_shows_24_chips_and_the_rest_as_a_count() -> None:
    article = make_news_article(siblings=_siblings(25), siblings_total=160)

    text = _text(article=article)

    assert SIBLING_CHIPS == 24
    assert len(text.chips) == 24
    assert text.more == 136
    assert text.more_label == "+136 more"
    assert text.caption == "also in 160 other instruments"
    assert [chip.symbol for chip in text.chips][:2] == ["SYM0", "SYM1"]


def test_160_loaded_siblings_still_show_24_chips() -> None:
    article = make_news_article(siblings=_siblings(160), siblings_total=160)

    text = _text(article=article)

    assert len(text.chips) == 24
    assert text.more == 136


@pytest.mark.parametrize(("count", "more"), [(24, 0), (25, 1)])
def test_the_chip_cap_is_exact(count: int, more: int) -> None:
    article = make_news_article(siblings=_siblings(count), siblings_total=count)

    text = _text(article=article)

    assert len(text.chips) == min(count, 24)
    assert text.more == more
    assert text.more_label == (f"+{more} more" if more else "")


def test_an_article_with_no_sibling_shows_no_chip_no_count_and_no_caption() -> None:
    article = make_news_article(siblings=(), siblings_total=0)

    text = _text(article=article)

    assert text.chips == ()
    assert text.more == 0
    assert text.more_label == ""
    assert text.caption == ""


def test_a_total_below_what_was_loaded_never_makes_a_negative_count() -> None:
    article = make_news_article(siblings=_siblings(5), siblings_total=2)

    text = _text(article=article)

    assert len(text.chips) == 5
    assert text.more == 0


# --- an article that is not there yet or any more -------------------------------------


def test_a_headline_waiting_for_its_article_shows_title_meta_and_link_only() -> None:
    text = pending_article(_headline(), LINE_WIDTH)

    assert text.title == "Headline 0"
    assert text.meta == "Reuters  2026-12-11 09:30 UTC"
    assert text.link == "link  https://example.com/news/0"
    assert (text.body, text.chips, text.more, text.caption) == ("", (), 0, "")


def test_an_article_the_listing_no_longer_stores_says_so() -> None:
    text = article_text(_headline(), None, LINE_WIDTH)

    assert text.body == "the article is no longer stored; press Reload (r)"
    assert text.chips == ()
    assert text.link == "link  https://example.com/news/0"
