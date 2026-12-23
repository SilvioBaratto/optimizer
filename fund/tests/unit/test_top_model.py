"""Tests for the text of the TOP screen: header, headline table and article."""

from __future__ import annotations

import datetime as dt

from _macro_fakes import make_headline
from portopt_db.macro_views import MacroHeadline, MacroNewsFeed

from fund.text_safety import MAX_MESSAGE_CHARS
from fund.tui._views.stored_text import LINE_WIDTH, MAX_LINE_WIDTH
from fund.tui._views.top_model import (
    THEMES,
    build_article,
    build_top_header,
    build_top_list,
    pending_article,
)

_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_FETCHED = dt.datetime(2026, 12, 12, 7, 0)
_PUBLISHED = dt.datetime(2026, 12, 11, 16, 30)


def _feed(*rows: MacroHeadline, total: int | None = None) -> MacroNewsFeed:
    return MacroNewsFeed(
        rows, len(rows) if total is None else total, _FETCHED, _PUBLISHED
    )


def _rows(table: str) -> list[str]:
    return table.split("\n")[1:]


def test_the_header_names_the_fetch_and_the_newest_article() -> None:
    header = build_top_header(_feed(make_headline()), _NOW, LINE_WIDTH)

    assert header == (
        "TOP  macro news  fetched 2026-12-12  age 5 h  newest article 2026-12-11"
    )


def test_a_fetch_older_than_four_days_is_stale_and_wraps() -> None:
    later = _NOW + dt.timedelta(days=30)

    header = build_top_header(_feed(make_headline()), later, LINE_WIDTH)

    first, second = header.split("\n")
    assert first.startswith("TOP  macro news  fetched 2026-12-12  stale, age ")
    assert second == "newest article 2026-12-11"
    assert max(len(first), len(second)) <= LINE_WIDTH


def test_nothing_stored_has_a_header_without_a_stamp() -> None:
    assert build_top_header(None, _NOW, LINE_WIDTH) == "TOP  macro news"


def test_a_wide_table_shows_the_minute_and_every_theme() -> None:
    row = make_headline(
        publish_time=_PUBLISHED, themes=("monetary_policy", "yield_curve")
    )

    page = build_top_list(_feed(row), 0, 0, MAX_LINE_WIDTH)

    heading, line = page.table.split("\n")
    assert heading.split() == ["time", "(UTC)", "publisher", "themes", "title"]
    assert "2026-12-11 16:30  Reuters" in line
    assert "monetary, yield curve" in line
    assert line.startswith("▸ ")


def test_a_narrow_table_drops_the_year_and_counts_the_themes_that_do_not_fit() -> None:
    row = make_headline(
        publish_time=_PUBLISHED,
        publisher="A Publisher With A Very Long Name",
        title="A headline " * 20,
        themes=("monetary_policy", "yield_curve", "credit_conditions"),
    )

    page = build_top_list(_feed(row), 0, 0, LINE_WIDTH)

    heading, line = page.table.split("\n")
    assert heading.split() == ["time", "(UTC)", "publisher", "themes", "title"]
    assert "▸ 12-11 16:30  A Publisher…  monetary +2" in line
    assert len(line) <= LINE_WIDTH
    assert line.split()[-1].endswith("…")


def test_missing_and_hostile_cells_stay_on_one_line() -> None:
    row = make_headline(
        publish_time=None,
        publisher=None,
        title="[bold]two\nlines\x1b[2J",
        themes=(),
    )

    (line,) = _rows(build_top_list(_feed(row), 0, 0, LINE_WIDTH).table)

    assert line.split()[:3] == ["▸", "-", "-"]
    assert "[bold]two lines" in line
    assert "\x1b" not in line


def test_the_pages_hold_25_headlines_and_say_what_they_show() -> None:
    rows = tuple(make_headline(title=f"Story {number}") for number in range(30))

    first = build_top_list(_feed(*rows), 0, 0, LINE_WIDTH)
    second = build_top_list(_feed(*rows), 1, 99, LINE_WIDTH)

    assert (first.pages, first.rows, first.status) == (2, 25, "showing 1-25 of 30")
    assert (second.page, second.row, second.rows) == (1, 4, 5)
    assert second.status == "showing 26-30 of 30"
    assert "Story 29" in _rows(second.table)[-1]


def test_more_stored_than_loaded_is_said() -> None:
    page = build_top_list(_feed(make_headline(), total=671), 0, 0, LINE_WIDTH)

    assert page.status == "showing 1-1 (first 1 of 671)"


def test_the_article_shows_title_meta_body_and_link() -> None:
    row = make_headline(
        publish_time=_PUBLISHED, themes=("yield_curve", "business_cycle")
    )

    article = build_article(row, "First.\n\nSecond.", LINE_WIDTH)

    assert article.title == "Yields rise"
    assert article.meta == "Reuters  2026-12-11 16:30 UTC  yield curve, cycle"
    assert article.body == "First.\n\nSecond."
    assert article.link == "link  https://example.test/yields"
    assert (article.chips, article.caption) == ((), "")


def test_a_long_body_is_cut_and_the_cut_is_said() -> None:
    article = build_article(make_headline(), "x" * (MAX_MESSAGE_CHARS + 50), LINE_WIDTH)

    assert "50 more characters not shown" in article.body
    assert max(map(len, article.body.split("\n"))) <= LINE_WIDTH


def test_an_article_without_text_or_link_says_so() -> None:
    article = build_article(make_headline(link=None), None, LINE_WIDTH)

    assert article.body == "no text stored for this article"
    assert article.link == "no link stored for this article"


def test_a_pending_article_has_no_body() -> None:
    article = pending_article(make_headline(), LINE_WIDTH)

    assert (article.title, article.body) == ("Yields rise", "")


def test_every_theme_has_a_chip_word_and_all_comes_first() -> None:
    assert [choice.chip for choice in THEMES] == [
        "All",
        "Monetary policy",
        "Growth",
        "Credit",
        "Yield curve",
        "Sector rotation",
        "Volatility",
        "Commodity inflation",
        "Geography",
        "Business cycle",
    ]
