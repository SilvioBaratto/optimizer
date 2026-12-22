"""The N screen: one listing's stored headlines, and the article of the one chosen.

``NewsView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. Its own read, ``observe.instrument_news``, brings the headlines (no bodies):
a pinned header (symbol, name, the fetch stamp with its stale flag and age, the newest
article's day), a pager and the table of 25 headlines with a row cursor.

Choosing a headline (``enter`` or a click) is a second read, ``observe.news_article``,
run through the base's detail channel: the headlines stay on screen while it runs, an
answer for a headline that is no longer the chosen one is dropped, and a failure is one
line under the controls that keeps the list. The article fills the pane under the table,
with the chips of the other instruments that carried it; a click on a chip links the
workspace's ticker to that instrument.

The text of every block is made by :mod:`fund.tui._views.news_model`; this module only
puts it into widgets, keeps the cursor and the choice, and lays the text out again when
the panel changes width. At module scope it imports Textual, the stdlib, the pure
modules and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays
light.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.news_article_pane import ArticlePane
from fund.tui._views.news_model import (
    ArticleText,
    NewsList,
    article_text,
    headline_at,
    news_header,
    news_list,
    pending_article,
)
from fund.tui._views.pick_list import PickList
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from collections.abc import Hashable

    from portopt_db.stored_views import NewsArticle, NewsFeed, NewsItem
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["NewsView"]

_HEADER_ID = "n-header"
_EMPTY_ID = "n-empty"
_MAIN_ID = "n-main"
_TITLE_ID = "n-title"
_PAGER_ID = "n-pager"
_PREVIOUS_ID = "n-previous"
_NEXT_ID = "n-next"
_STATUS_ID = "n-status"
_LIST_ID = "n-list"
_LIST_SCROLL_ID = "n-list-scroll"
_ARTICLE_ID = "n-article"
_NOTHING_CHOSEN = "press enter or click a headline to read the article"


@dataclass(frozen=True)
class _Shown:
    """What the headlines were last drawn from, to draw them again at another width."""

    symbol: str
    name: str | None
    feed: NewsFeed


@dataclass(frozen=True)
class _Opened:
    """The headline whose article the pane shows, and what is known of the article.

    Attributes:
        headline: The headline that was chosen.
        article: The stored article once it was read; ``None`` before that, and after a
            read that found the listing no longer stores it.
        read: Whether the read of the article has answered.
    """

    headline: NewsItem
    article: NewsArticle | None = None
    read: bool = False


class NewsView(InstrumentView):
    """The news of the linked listing: headlines, and the article of the one chosen.

    The headlines are read once for each symbol and again on ``Reload``; a reload or a
    new symbol forgets the chosen headline and returns to the first page. The arrow keys
    move the row cursor, ``enter`` or a click on a row chooses it (the article is read
    only then, never while the cursor passes), and ``n`` and ``p`` (or ``Next`` and
    ``Previous``) turn the pages of the newest 100 headlines. The article's text is
    plain: it cannot style the screen and its link is never opened. A listing with no
    stored article shows one sentence instead, and a delisted one shows the data it has
    under the base's delisted line.
    """

    BODY_SCROLL_ID = _ARTICLE_ID
    DETAIL_WHAT = "the article"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("n", "next_page", "Next page", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
        Binding("up", "cursor_up", "Previous headline", show=False),
        Binding("down", "cursor_down", "Next headline", show=False),
        Binding("enter", "open_article", "Read the article", show=False),
    ]

    DEFAULT_CSS = f"""
    NewsView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    NewsView #{_EMPTY_ID} {{ height: auto; }}
    NewsView #{_MAIN_ID} {{ height: 1fr; }}
    NewsView #{_TITLE_ID} {{ height: auto; }}
    NewsView #{_PAGER_ID} {{ height: 1; }}
    NewsView #{_PAGER_ID} Button {{ width: auto; min-width: 10; }}
    NewsView #{_STATUS_ID} {{ width: 1fr; padding: 0 1; }}
    NewsView #{_LIST_ID} {{ height: 1fr; min-height: 6; }}
    NewsView #{_ARTICLE_ID} {{ height: 1fr; min-height: 6; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._list: NewsList | None = None
        self._page = 0
        self._row = 0
        self._opened: _Opened | None = None
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no news and the screen's body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with Vertical(id=_MAIN_ID):
            yield Static("", id=_TITLE_ID, markup=False)
            with Horizontal(id=_PAGER_ID):
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield Static("", id=_STATUS_ID, markup=False)
            yield PickList(_LIST_SCROLL_ID, id=_LIST_ID)
            yield ArticlePane(id=_ARTICLE_ID)

    # --- the headlines: the view's own read ---------------------------------------

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[NewsFeed]:
        """Read the newest stored headlines of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The news read; its view is ``None`` for a listing with no article stored.
        """
        return observe.instrument_news(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the headlines of a listing, or say that none are stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        feed: NewsFeed | None = result.view
        self._opened = None
        if feed is None:
            self._shown = None
            self._show_missing(result.symbol)
            return
        self._shown = _Shown(result.symbol, result.name, feed)
        self._page = 0
        self._row = 0
        self._set_main_shown(True)
        self._draw()

    # --- the article: the detail read ---------------------------------------------

    def detail_key(self) -> Hashable | None:
        """Name the article that was chosen, by Yahoo's id, or ``None`` for none."""
        return None if self._opened is None else self._opened.headline.news_uuid

    def read_detail(
        self, session: Session, symbol: str, key: Hashable
    ) -> observe.InstrumentRead[NewsArticle]:
        """Read the body and the other carriers of the chosen article, on a worker.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.
            key: The Yahoo id of the article that was chosen.

        Returns:
            The article read; its view is ``None`` when the listing no longer stores it.
        """
        return observe.news_article(session, symbol, str(key))

    def paint_detail(self, key: Hashable, outcome: Any) -> None:
        """Draw the article that was read next to the headlines that stay on screen.

        Args:
            key: The article the read was for, which is the chosen one.
            outcome: What :meth:`read_detail` returned.
        """
        opened = self._opened
        if opened is None or opened.headline.news_uuid != key:
            return
        self._opened = dataclasses.replace(opened, article=outcome.view, read=True)
        self._draw_article()

    # --- the keys and the mouse ----------------------------------------------------

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw()

    def action_next_page(self) -> None:
        """Show the next 25 headlines; nothing happens on the last page."""
        self._turn_page(1)

    def action_previous_page(self) -> None:
        """Show the previous 25 headlines; nothing happens on the first page."""
        self._turn_page(-1)

    def action_cursor_down(self) -> None:
        """Move the cursor to the next headline; it stops at the last of the page."""
        self._move_cursor(1)

    def action_cursor_up(self) -> None:
        """Move the cursor to the previous headline; it stops at the first."""
        self._move_cursor(-1)

    def action_open_article(self) -> None:
        """Choose the headline under the cursor and read its article."""
        shown = self._shown
        if shown is None:
            return
        headline = headline_at(shown.feed, self._page, self._row)
        if headline is None or (self._opened and self._opened.headline == headline):
            return
        self._opened = _Opened(headline)
        self._draw_article()
        self.query_one(f"#{_ARTICLE_ID}", ArticlePane).scroll_home(animate=False)
        self.detail_changed()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Turn the page when ``Previous`` or ``Next`` is pressed."""
        if event.button.id in (_PREVIOUS_ID, _NEXT_ID):
            event.stop()
            self._turn_page(1 if event.button.id == _NEXT_ID else -1)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Choose the headline that was clicked."""
        message.stop()
        page = self._list
        if self._shown is None or page is None or not 0 <= message.row < page.rows:
            return
        self._row = message.row
        self._draw_list()
        self.action_open_article()

    def _turn_page(self, step: int) -> None:
        page = self._list
        if self._shown is None or page is None:
            return
        if 0 <= page.page + step < page.pages:
            self._page = page.page + step
            self._row = 0
            self._draw_list()

    def _move_cursor(self, step: int) -> None:
        page = self._list
        if self._shown is None or page is None:
            return
        if 0 <= page.row + step < page.rows:
            self._row = page.row + step
            self._draw_list()

    # --- drawing -------------------------------------------------------------------

    def _draw(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        header = news_header(
            shown.symbol, shown.feed, self._now(), shown.name, self._line_width
        )
        self.query_one(f"#{_HEADER_ID}", Static).update(header)
        self._draw_list()
        self._draw_article()

    def _draw_list(self) -> None:
        shown = self._shown
        if shown is None:
            return
        page = news_list(shown.feed, self._page, self._row, self._line_width)
        self._list = page
        self._page, self._row = page.page, page.row
        self.query_one(f"#{_TITLE_ID}", Static).update(page.title)
        self.query_one(f"#{_LIST_ID}", PickList).show(page.table, page.row)
        self.query_one(f"#{_STATUS_ID}", Static).update(page.status)
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = page.page == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = page.page >= page.pages - 1
        self.query_one(f"#{_PAGER_ID}").display = bool(page.status)

    def _draw_article(self) -> None:
        pane = self.query_one(f"#{_ARTICLE_ID}", ArticlePane)
        opened = self._opened
        if opened is None:
            pane.show_sentence(_NOTHING_CHOSEN)
            return
        pane.show(self._opened_text(opened))

    def _opened_text(self, opened: _Opened) -> ArticleText:
        if not opened.read:
            return pending_article(opened.headline, self._line_width)
        return article_text(opened.headline, opened.article, self._line_width)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("news", symbol))
        self._set_main_shown(False)

    def _set_main_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_MAIN_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
