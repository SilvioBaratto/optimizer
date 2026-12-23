"""The text of the N screen: a stored news feed as header, headline table and article.

:func:`news_list` lays one page of the headline table out as plain text with a row
cursor, :func:`article_text` spells the article of one headline (title, meta line, body,
link and the instruments that carried it too), and :func:`news_header` builds the pinned
header. Every rule about stamps, units, cut and wrapped text and missing values is
decided here without a terminal; the view only draws the strings and keeps the cursor.

The staleness flag is judged on the fetch stamp, the newest ``updated_at`` of the
instrument's articles, never on the time of the newest article: the news job fetches on
every run and re-stamps the rows it sees, so a quiet stock fetched today is current and
a stalled fetch shows on a busy one. The newest article's day is printed beside the
stamp as information. Times are the database's UTC and say so.

Text that came from the database (headlines, publishers, bodies, links) loses its
control characters and is never read as markup: it is folded to one line where a table
needs one and wrapped to the width otherwise, and the widget layer draws the lines with
markup interpretation off. A body is cut at the 20,000-character bound of
``fund.text_safety`` and the cut is said.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.text_safety import MAX_MESSAGE_CHARS, clip, strip_control
from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.list_paging import (
    clamp_page,
    page_count,
    page_slice,
    page_status,
)
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    link_text,
    rule,
    table_lines,
    with_cursor,
    wrap_text,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.stored_views import NewsArticle, NewsFeed, NewsItem, Sibling

__all__ = [
    "SIBLING_CHIPS",
    "ArticleText",
    "NewsList",
    "article_text",
    "headline_at",
    "news_header",
    "news_list",
    "pending_article",
]

# At most this many "also in" chips are drawn; a count says how many more there are.
SIBLING_CHIPS = 24

_CODE = "N"
# The news job fetches every run, so four days (a long weekend) is the point where the
# fetch is called stale.
_STAMP_DOMAIN = Domain.DAILY
_FETCH_LABEL = "fetched"
_TITLE_CHARS = 500
_PUBLISHER_CHARS = 200
_TIME_FORMAT = "%Y-%m-%d %H:%M"
_NO_LINK = "no link stored for this article"
_NO_BODY = "no body stored"
_GONE = "the article is no longer stored; press Reload (r)"
_HAS_BODY = "yes"


@dataclass(frozen=True)
class NewsList:
    """One page of the headline table.

    Attributes:
        title: The rule that opens the block.
        status: ``showing 1-25 (first 100 of 262)``, or empty when no row is shown.
        table: The column names and one row for each headline of the page behind the
            cursor's mark column, or the sentence that none is stored.
        page: The zero-based page this is, after it was pulled inside the rows.
        pages: How many pages the loaded rows make, at least one.
        row: The row the cursor is on, after it was pulled inside the page.
        rows: How many rows the page shows.
    """

    title: str
    status: str
    table: str
    page: int
    pages: int
    row: int
    rows: int


@dataclass(frozen=True)
class ArticleText:
    """The article of one headline, as the text of its pane.

    Attributes:
        title: The headline, wrapped to the line.
        meta: The publisher and the time the article was published, in UTC.
        body: The article's text, wrapped and cut at the limit; the sentence ``no body
            stored`` for an article that has none, and empty while it is still being
            read.
        link: The article's address as ``link  <url>`` plain wrapped text, or the
            sentence that there is none.
        chips: The instruments that carried the same article, at most
            :data:`SIBLING_CHIPS`.
        more: How many carriers the chips leave out.
        caption: The line that introduces the chips (``also in 160 other
            instruments``), empty for an article no other instrument carried.
    """

    title: str
    meta: str
    body: str
    link: str
    chips: tuple[Sibling, ...]
    more: int
    caption: str

    @property
    def more_label(self) -> str:
        """The text that stands for the carriers without a chip, empty for none."""
        return f"+{self.more} more" if self.more else ""


def news_header(
    symbol: str,
    feed: NewsFeed,
    now: dt.datetime,
    name: str | None = None,
    width: int = LINE_WIDTH,
) -> str:
    """Build the pinned header: symbol, name, the fetch stamp and the newest article.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        feed: The stored news; its fetch stamp carries the stale flag and its newest
            article is named beside it.
        now: The current time the age of the fetch is measured against.
        name: The listing's name, or ``None`` when it has none.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The header, on two lines when it does not fit one.
    """
    newest = NO_VALUE if feed.newest_article is None else _utc_day(feed.newest_article)
    return header_text(
        _CODE,
        symbol,
        name,
        feed.fetched_at,
        _STAMP_DOMAIN,
        now,
        bounded_width(width),
        label=_FETCH_LABEL,
        note=f"newest article {newest}",
    )


def news_list(feed: NewsFeed, page: int, row: int, width: int) -> NewsList:
    """Lay one page of the loaded headlines out as a table.

    Args:
        feed: The stored news; its loaded articles are paged, newest first.
        page: The zero-based page wanted; one outside the loaded rows is pulled to the
            nearest page that exists.
        row: The zero-based row of the page the cursor is on; one outside the page is
            pulled to the nearest row.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The title, status, table and where the cursor ended up.
    """
    line_width = bounded_width(width)
    loaded = feed.articles
    shown_page = clamp_page(page, len(loaded))
    shown = page_slice(loaded, shown_page)
    title = rule("News", line_width)
    if not shown:
        return NewsList(title, "", "no news stored", 0, 1, 0, 0)
    cursor = min(max(row, 0), len(shown) - 1)
    lines = table_lines(_columns(shown), line_width - CURSOR_WIDTH)
    return NewsList(
        title=title,
        status=page_status(shown_page, len(loaded), feed.total),
        table="\n".join(with_cursor(lines, cursor)),
        page=shown_page,
        pages=page_count(len(loaded)),
        row=cursor,
        rows=len(shown),
    )


def headline_at(feed: NewsFeed, page: int, row: int) -> NewsItem | None:
    """Find the headline a page and a row of the table stand for.

    Args:
        feed: The stored news.
        page: The zero-based page; one outside the loaded rows is pulled to the nearest.
        row: The zero-based row of the page; one outside it is pulled to the nearest.

    Returns:
        The headline, or ``None`` when no article is loaded.
    """
    shown = page_slice(feed.articles, page)
    if not shown:
        return None
    return shown[min(max(row, 0), len(shown) - 1)]


def article_text(
    headline: NewsItem, article: NewsArticle | None, width: int
) -> ArticleText:
    """Spell the article of a headline once its body has been read.

    Args:
        headline: The headline, from the list.
        article: The stored article, or ``None`` when the listing no longer stores one
            under the headline's id.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The pane's text: the body cut at the limit and wrapped to the width, the link
        and the chips of the instruments that carried the article too.
    """
    line_width = bounded_width(width)
    chips, more, caption = _carriers(article)
    return ArticleText(
        title=_title(headline, line_width),
        meta=_meta(headline, line_width),
        body=_body(article, line_width),
        link=link_text(headline.link, line_width, _NO_LINK),
        chips=chips,
        more=more,
        caption=caption,
    )


def pending_article(headline: NewsItem, width: int) -> ArticleText:
    """Spell a headline whose article has not been read yet.

    Args:
        headline: The headline, from the list.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The title, meta line and link, with no body and no chips, so a stale body never
        sits under the headline just chosen.
    """
    return dataclasses.replace(
        article_text(headline, None, width), body="", chips=(), more=0, caption=""
    )


def _columns(rows: Sequence[NewsItem]) -> tuple[Column, ...]:
    return (
        Column("time (UTC)", tuple(_utc_minute(row.publish_time) for row in rows)),
        Column("publisher", tuple(row.publisher for row in rows), flexible=True),
        Column("title", tuple(row.title for row in rows), flexible=True),
        Column("body", tuple(_HAS_BODY if row.has_body else NO_VALUE for row in rows)),
    )


def _title(headline: NewsItem, width: int) -> str:
    return "\n".join(wrap_text(one_line(headline.title, _TITLE_CHARS), width))


def _meta(headline: NewsItem, width: int) -> str:
    published = headline.publish_time
    stamp = NO_VALUE if published is None else f"{_utc_minute(published)} UTC"
    publisher = one_line(headline.publisher, _PUBLISHER_CHARS)
    return "\n".join(wrap_text(f"{publisher}  {stamp}", width))


def _body(article: NewsArticle | None, width: int) -> str:
    if article is None:
        return _GONE
    if article.body is None or not article.body.strip():
        return _NO_BODY
    cleaned = clip(strip_control(article.body), MAX_MESSAGE_CHARS)
    return "\n".join(wrap_text(cleaned, width))


def _carriers(article: NewsArticle | None) -> tuple[tuple[Sibling, ...], int, str]:
    if article is None:
        return (), 0, ""
    # The reader loads a few more than it draws, and its total can only be larger.
    known = max(article.siblings_total, len(article.siblings))
    chips = article.siblings[:SIBLING_CHIPS]
    if not known:
        return chips, 0, ""
    noun = "instrument" if known == 1 else "instruments"
    return chips, known - len(chips), f"also in {known:,} other {noun}"


def _utc_minute(moment: dt.datetime | None) -> str:
    if moment is None:
        return NO_VALUE
    return _as_utc(moment).strftime(_TIME_FORMAT)


def _utc_day(moment: dt.datetime) -> str:
    return _as_utc(moment).date().isoformat()


def _as_utc(moment: dt.datetime) -> dt.datetime:
    # A time with no zone is read as UTC, the zone the database stamps in, as the
    # freshness check does.
    if moment.tzinfo is None:
        return moment.replace(tzinfo=dt.timezone.utc)
    return moment.astimezone(dt.timezone.utc)
