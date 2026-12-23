"""The text of the TOP screen: the macro news header, headline table and article.

:func:`build_top_list` lays one page of the headlines out as a table with a row cursor:
a narrow line leaves out the year and counts the themes that do not fit, a wide one
shows more of both, and in both the title takes what the others leave.
:func:`build_article` spells one article, :func:`build_top_header` the line over both.

Titles, publishers, bodies and links come from the database, so they lose their control
characters, a table cell is folded to one line and nothing is read as markup. A body is
cut at the 20,000-character bound of ``fund.text_safety`` and the cut is said. This
module imports only the standard library and the pure instrument modules, never Textual.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from fund.text_safety import MAX_MESSAGE_CHARS, clip, strip_control
from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.list_paging import (
    clamp_page,
    page_count,
    page_slice,
    page_status,
)
from fund.tui._views.news_model import ArticleText
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    link_text,
    stamp_text,
    table_lines,
    with_cursor,
    wrap_text,
)

if TYPE_CHECKING:
    from portopt_db.macro_views import MacroHeadline, MacroNewsFeed

__all__ = [
    "THEMES",
    "ThemeChoice",
    "TopList",
    "build_article",
    "build_top_header",
    "build_top_list",
    "pending_article",
]


class ThemeChoice(NamedTuple):
    """One theme the screen can be narrowed to.

    Attributes:
        theme: The stored theme name, ``None`` for every article.
        chip: What its chip says.
        word: What a row of the table and an article call it.
    """

    theme: str | None
    chip: str
    word: str


THEMES = (
    ThemeChoice(None, "All", ""),
    ThemeChoice("monetary_policy", "Monetary policy", "monetary"),
    ThemeChoice("growth_indicators", "Growth", "growth"),
    ThemeChoice("credit_conditions", "Credit", "credit"),
    ThemeChoice("yield_curve", "Yield curve", "yield curve"),
    ThemeChoice("sector_rotation", "Sector rotation", "sectors"),
    ThemeChoice("volatility_risk", "Volatility", "volatility"),
    ThemeChoice("commodity_inflation", "Commodity inflation", "commodities"),
    ThemeChoice("geographic_allocation", "Geography", "geography"),
    ThemeChoice("business_cycle", "Business cycle", "cycle"),
)

_WORDS = {choice.theme: choice.word for choice in THEMES}
_TITLE = "TOP  macro news"
# The news job runs every day, so a long weekend is the point a fetch is called stale.
_STAMP_DOMAIN = Domain.DAILY
_SEPARATOR = "  "
# From this width the minute and every theme fit beside a readable title.
_WIDE_FROM = 100
_PUBLISHER_NARROW = 12
_PUBLISHER_WIDE = 20
_THEMES_NARROW = 13
_THEMES_WIDE = 30
_WORD_CHARS = 20
_TITLE_CHARS = 500
_PUBLISHER_CHARS = 200
_DAY_FORMAT = "%Y-%m-%d"
_MINUTE_FORMAT = "%Y-%m-%d %H:%M"
# A narrow row leaves the year to the header's newest article, so the title keeps room.
_SHORT_MINUTE_FORMAT = "%m-%d %H:%M"
_NO_TEXT = "no text stored for this article"
_NO_LINK = "no link stored for this article"


@dataclass(frozen=True)
class TopList:
    """One page of the headline table.

    Attributes:
        status: ``showing 1-25 (first 200 of 671)``.
        table: The column names and one row for each headline of the page behind the
            cursor's mark column.
        page: The zero-based page this is, after it was pulled inside the rows.
        pages: How many pages the loaded rows make, at least one.
        row: The row the cursor is on, after it was pulled inside the page.
        rows: How many rows the page shows.
    """

    status: str
    table: str
    page: int
    pages: int
    row: int
    rows: int


def build_top_header(feed: MacroNewsFeed | None, now: dt.datetime, width: int) -> str:
    """Build the header: the fetch stamp and the newest article's day.

    Args:
        feed: The headlines on screen, or ``None`` before they were read and with
            nothing stored.
        now: The current time the age of the fetch is measured against.
        width: The width of a line.

    Returns:
        One line, or two when the stale flag leaves no room for the newest article.
    """
    if feed is None or feed.fetched_at is None:
        return _TITLE
    fetched = stamp_text(feed.fetched_at, _STAMP_DOMAIN, now, label="fetched")
    lead = f"{_TITLE}{_SEPARATOR}{fetched}"
    newest = feed.newest_article
    day = NO_VALUE if newest is None else _utc(newest, _DAY_FORMAT)
    tail = f"newest article {day}"
    line = f"{lead}{_SEPARATOR}{tail}"
    return line if len(line) <= bounded_width(width) else f"{lead}\n{tail}"


def build_top_list(feed: MacroNewsFeed, page: int, row: int, width: int) -> TopList:
    """Lay one page of the loaded headlines out as a table.

    Args:
        feed: The headlines, newest first; at least one.
        page: The zero-based page wanted; one outside the loaded rows is pulled to the
            nearest page that exists.
        row: The zero-based row of the page the cursor is on; one outside the page is
            pulled to the nearest row.
        width: The width of a line.

    Returns:
        The status, table and where the cursor ended up.
    """
    line_width = bounded_width(width)
    loaded = feed.articles
    shown_page = clamp_page(page, len(loaded))
    shown = page_slice(loaded, shown_page)
    cursor = max(min(row, len(shown) - 1), 0)
    columns = _columns(shown, wide=line_width >= _WIDE_FROM)
    lines = table_lines(columns, line_width - CURSOR_WIDTH)
    return TopList(
        status=page_status(shown_page, len(loaded), feed.total),
        table="\n".join(with_cursor(lines, cursor)),
        page=shown_page,
        pages=page_count(len(loaded)),
        row=cursor,
        rows=len(shown),
    )


def build_article(headline: MacroHeadline, body: str | None, width: int) -> ArticleText:
    """Spell one article once its text has been read.

    Args:
        headline: The headline, from the list.
        body: The stored text, or ``None`` when none is stored.
        width: The width of a line.

    Returns:
        The pane's text: title, publisher, time and themes, the body cut at the limit
        and wrapped, and the link as text.
    """
    line_width = bounded_width(width)
    if body is None:
        text = _NO_TEXT
    else:
        cleaned = clip(strip_control(body), MAX_MESSAGE_CHARS)
        text = "\n".join(wrap_text(cleaned, line_width))
    return _article(headline, text, line_width)


def pending_article(headline: MacroHeadline, width: int) -> ArticleText:
    """Spell a headline whose text is not on screen.

    Args:
        headline: The headline, from the list.
        width: The width of a line.

    Returns:
        The title, meta line and link with no body, so another article's text never
        sits under the headline just chosen.
    """
    return _article(headline, "", bounded_width(width))


def _article(headline: MacroHeadline, body: str, width: int) -> ArticleText:
    title = one_line(headline.title, _TITLE_CHARS)
    published = headline.publish_time
    stamp = NO_VALUE
    if published is not None:
        stamp = f"{_utc(published, _MINUTE_FORMAT)} UTC"
    meta = [one_line(headline.publisher, _PUBLISHER_CHARS), stamp]
    if headline.themes:
        meta.append(", ".join(_word(theme) for theme in headline.themes))
    return ArticleText(
        title="\n".join(wrap_text(title, width)),
        meta="\n".join(wrap_text(_SEPARATOR.join(meta), width)),
        body=body,
        link=link_text(headline.link, width, _NO_LINK),
        chips=(),
        more=0,
        caption="",
    )


def _columns(rows: Sequence[MacroHeadline], *, wide: bool) -> tuple[Column, ...]:
    publisher_chars = _PUBLISHER_WIDE if wide else _PUBLISHER_NARROW
    theme_chars = _THEMES_WIDE if wide else _THEMES_NARROW
    form = _MINUTE_FORMAT if wide else _SHORT_MINUTE_FORMAT
    times = tuple(
        NO_VALUE if row.publish_time is None else _utc(row.publish_time, form)
        for row in rows
    )
    return (
        Column("time (UTC)", times),
        Column(
            "publisher",
            tuple(one_line(row.publisher, publisher_chars) for row in rows),
        ),
        Column("themes", tuple(_themes(row.themes, theme_chars) for row in rows)),
        Column("title", tuple(row.title for row in rows), flexible=True),
    )


def _word(theme: str) -> str:
    return _WORDS.get(theme) or one_line(theme, _WORD_CHARS)


def _themes(themes: Sequence[str], limit: int) -> str:
    words = [_word(theme) for theme in themes]
    if not words:
        return NO_VALUE
    listed = ", ".join(words)
    if len(listed) > limit and len(words) > 1:
        listed = f"{words[0]} +{len(words) - 1}"
    return one_line(listed, limit)


def _utc(moment: dt.datetime, form: str) -> str:
    # A time with no zone is read as UTC, the zone the database stamps in.
    if moment.tzinfo is not None:
        moment = moment.astimezone(dt.timezone.utc)
    return moment.strftime(form)
