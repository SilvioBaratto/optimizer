"""The TOP screen: the macro headlines by theme, and the article of the one chosen.

``TopView`` follows no instrument. It reads the newest headlines on a worker when it is
first shown, when a theme chip is clicked and on ``Reload``; an answer for a theme no
longer asked for is dropped, and a failed read says so in one sentence with no cause in
it. The headlines are a table of 25 with a row cursor; choosing one (``enter`` or a
click) reads its text into :class:`~fund.tui._views.top_article.TopArticle` below. The
text is made by :mod:`fund.tui._views.top_model`.

At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, cast

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    make_detail_read,
)
from fund.tui._views.list_paging import page_slice
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line, toolbar_button
from fund.tui._views.top_article import TopArticle
from fund.tui._views.top_chips import ThemeChips
from fund.tui._views.top_model import build_top_header, build_top_list

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from portopt_db.macro_views import MacroNewsFeed
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

    from fund.tui._views.instrument_detail import DetailAnswer
    from fund.tui._views.top_model import TopList

__all__ = ["TopView"]

_TOOLBAR_ID = "top-toolbar"
_RELOAD_ID = "top-reload"
_PREVIOUS_ID = "top-previous"
_NEXT_ID = "top-next"
_STATUS_ID = "top-status"
_HEADER_ID = "top-header"
_CHIPS_ID = "top-chips"
_MESSAGE_ID = "top-message"
_CONTENT_ID = "top-content"
_LIST_ID = "top-list"
_SCROLL_ID = "top-scroll"
_ARTICLE_ID = "top-article"

_READING = "reading the macro news…"
_UNREAD = "could not read the macro news; press r to try again"
_NOT_REFRESHED = "could not refresh the macro news; showing the last read"
_NONE_STORED = "no macro news stored yet"
_NONE_OF_THEME = "no macro news for this theme"


def _read_feed(session: Session, _label: str, theme: Hashable) -> MacroNewsFeed:
    return observe.macro_headlines(session, cast("str | None", theme))


class TopView(ShellView):
    """The macro headlines, newest first, over the article of the one chosen.

    The up and down arrows move the cursor, ``enter`` or a click chooses a headline,
    ``n`` and ``p`` (or ``Next`` and ``Previous``) turn the pages of the newest 200,
    the page keys scroll the article and ``r`` (or ``Reload``) reads again from the
    first page. A theme chip narrows the headlines.
    """

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("n", "turn_page(1)", "Next page", show=False),
        Binding("p", "turn_page(-1)", "Previous page", show=False),
        Binding("up", "move_cursor(-1)", "Previous headline", show=False),
        Binding("down", "move_cursor(1)", "Next headline", show=False),
        Binding("enter", "open_article", "Read the article", show=False),
        Binding("pageup", "scroll_article('page_up')", "Page up", show=False),
        Binding("pagedown", "scroll_article('page_down')", "Page down", show=False),
        Binding("home", "scroll_article('home')", "Article start", show=False),
        Binding("end", "scroll_article('end')", "Article end", show=False),
    ]

    DEFAULT_CSS = f"""
    TopView #{_TOOLBAR_ID} {{ height: 1; }}
    TopView #{_TOOLBAR_ID} Button {{ width: auto; min-width: 8; margin-right: 1; }}
    TopView #{_STATUS_ID} {{ width: 1fr; }}
    TopView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    TopView #{_CHIPS_ID} {{ height: auto; }}
    TopView #{_MESSAGE_ID} {{ height: auto; }}
    TopView #{_CONTENT_ID} {{ height: 1fr; }}
    TopView #{_LIST_ID} {{ height: 1fr; min-height: 5; }}
    TopView #{_ARTICLE_ID} {{ height: 1fr; min-height: 5; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._theme: str | None = None
        self._channel = DetailChannel(view_key, FailureLog("read", "screen"))
        self._content: tuple[DetailIdentity, MacroNewsFeed] | None = None
        self._list: TopList | None = None
        self._page = 0
        self._row = 0
        self._line_width = 0

    def compose(self) -> ComposeResult:
        """Yield the pager, the header, the chips, the headlines and the article."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
            yield toolbar_button("Previous", _PREVIOUS_ID)
            yield toolbar_button("Next", _NEXT_ID)
            yield Static("", id=_STATUS_ID, markup=False)
        yield Static("", id=_HEADER_ID, markup=False)
        yield ThemeChips(id=_CHIPS_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield PickList(_SCROLL_ID, id=_LIST_ID)
            yield TopArticle(self, id=_ARTICLE_ID)

    def on_mount(self) -> None:
        """Draw the header and chips the screen opens with."""
        self._draw()

    # --- the poll loop -----------------------------------------------------------

    def refresh_view(self) -> None:
        """Repaint the sentence, and read if the theme asked for has not been read."""
        self.render_count += 1
        self._sync_message()
        if self.display and self._channel.wants(self._identity()):
            self._read_soon()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the headlines off the event loop when the screen wants them.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when the panel is hidden or the
            theme on screen was already asked.
        """
        self._sync_message()
        identity = self._identity()
        if not (self.display and self._channel.wants(identity)):
            return None
        request = self._channel.begin(identity)
        scope = partial(_short_session, self.shell._session_factory)
        return make_detail_read(request, identity, scope, _read_feed), self._apply

    # --- keys and clicks -----------------------------------------------------------

    def action_reload(self) -> None:
        """Read the headlines again and start from the first page."""
        self._channel.reset()
        self._start_over()

    def action_turn_page(self, step: int) -> None:
        """Turn the page; nothing happens past the first or the last.

        Args:
            step: ``1`` for the next page, ``-1`` for the previous.
        """
        page = self._list
        if page is not None and 0 <= page.page + step < page.pages:
            self._page, self._row = page.page + step, 0
            self._draw()

    def action_move_cursor(self, step: int) -> None:
        """Move the row cursor; it stops at the first and last headline of the page.

        Args:
            step: ``1`` for the next headline, ``-1`` for the previous.
        """
        page = self._list
        if page is not None and 0 <= page.row + step < page.rows:
            self._row = page.row + step
            self._draw()

    def action_open_article(self) -> None:
        """Choose the headline under the cursor and read its text."""
        feed = self._feed()
        if feed is None or not feed.articles:
            return
        headline = page_slice(feed.articles, self._page)[self._row]
        self.query_one(TopArticle).choose(headline)

    def action_scroll_article(self, step: str) -> None:
        """Scroll the article's text.

        Args:
            step: ``page_up``, ``page_down``, ``home`` or ``end``.
        """
        article = self.query_one(TopArticle)
        scroll = {
            "page_up": article.scroll_page_up,
            "page_down": article.scroll_page_down,
            "home": article.scroll_home,
            "end": article.scroll_end,
        }[step]
        scroll(animate=False)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Choose the headline that was clicked."""
        message.stop()
        page = self._list
        if page is not None and 0 <= message.row < page.rows:
            self._row = message.row
            self._draw()
            self.action_open_article()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Do what ``Reload``, ``Previous`` or ``Next`` asks."""
        event.stop()
        if event.button.id == _RELOAD_ID:
            self.action_reload()
        else:
            self.action_turn_page(1 if event.button.id == _NEXT_ID else -1)

    def on_theme_chips_chosen(self, message: ThemeChips.Chosen) -> None:
        """Narrow the headlines to the theme that was clicked."""
        message.stop()
        self.focus()
        if message.theme != self._theme:
            self._theme = message.theme
            self._start_over()

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if layout_width(self.size.width) != self._line_width:
            self._draw()
            self.query_one(TopArticle).redraw()

    # --- internals -------------------------------------------------------------------

    def _now(self) -> dt.datetime:
        """Return the current time in UTC; a test overrides it to move the clock."""
        return dt.datetime.now(dt.timezone.utc)

    def _identity(self) -> DetailIdentity:
        # The first field is what the failure log names.
        return DetailIdentity("news", "list", self._theme)

    def _feed(self) -> MacroNewsFeed | None:
        if self._content is None or self._content[0] != self._identity():
            return None
        return self._content[1]

    def _start_over(self) -> None:
        self._page = self._row = 0
        self.query_one(TopArticle).clear()
        self._draw()
        self._sync_message()
        self._read_soon()

    def _read_soon(self) -> None:
        # Deferred so the change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice.
        if self.is_attached:
            self.call_later(self.shell._poll_visible_views)

    def _apply(self, answer: DetailAnswer) -> None:
        outcome = self._channel.accept(
            answer.request, answer.identity, answer.outcome, self._identity()
        )
        self.render_count += 1
        if outcome.status is DetailStatus.PAINT:
            self._content = (answer.identity, outcome.value)
            self._draw()
        self._sync_message()
        # A chip or ``Reload`` pressed while this read was out asks for another one.
        if self.display and self._channel.wants(self._identity()):
            self._read_soon()

    def _sync_message(self) -> None:
        feed = self._feed()
        failed = self._channel.failed == self._identity()
        if feed is None:
            sentence = _UNREAD if failed else _READING
        elif failed:
            sentence = _NOT_REFRESHED
        elif feed.articles:
            sentence = ""
        else:
            sentence = _NONE_STORED if self._theme is None else _NONE_OF_THEME
        set_line(self.query_one(f"#{_MESSAGE_ID}", Static), sentence)

    def _draw(self) -> None:
        self._line_width = layout_width(self.size.width)
        feed = self._feed()
        header = build_top_header(feed, self._now(), self._line_width)
        self.query_one(f"#{_HEADER_ID}", Static).update(header)
        self.query_one(ThemeChips).show(self._theme, self._line_width)
        self._draw_list(feed)

    def _draw_list(self, feed: MacroNewsFeed | None) -> None:
        page = None
        if feed is not None and feed.articles:
            page = build_top_list(feed, self._page, self._row, self._line_width)
            self._page, self._row = page.page, page.row
            self.query_one(f"#{_LIST_ID}", PickList).show(page.table, page.row)
            self.query_one(f"#{_STATUS_ID}", Static).update(page.status)
        self._list = page
        self.query_one(f"#{_CONTENT_ID}").display = page is not None
        self.query_one(f"#{_STATUS_ID}").display = page is not None
        previous = self.query_one(f"#{_PREVIOUS_ID}", Button)
        previous.disabled = page is None or page.page == 0
        following = self.query_one(f"#{_NEXT_ID}", Button)
        following.disabled = page is None or page.page >= page.pages - 1
