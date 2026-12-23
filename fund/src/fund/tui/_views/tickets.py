"""The TICKETS screen: the header portfolio's paper tickets, to read and to follow.

``TicketsView`` is its own :class:`~fund.tui._views.shell.ShellView`: it follows the
portfolio picked in the header, not the linked ticker. It reads ``observe.ticket_book``
on a worker at every poll tick, drops an answer for a portfolio the header has left and
repaints only when the answer differs from what is on screen, so a tick does not move
the reader.

The upper list holds the tickets, newest first, and the lower one the open ticket. One
row cursor runs from the first ticket on into the open ticket's tickers: ``enter`` or a
click opens a ticket or, on a ticker, posts
:class:`~fund.tui._views.open_instrument.OpenInstrument`; a ticker that no listing of
the universe carries says so instead. Past the last ticker ``down`` scrolls on to the
end of the narrative. The screen has no action: nothing here changes a ticket.

The text is made by :mod:`fund.tui._views.tickets_model`; this module puts it into
widgets and keeps what the user chose. At module scope it imports Textual, the stdlib,
the pure modules and the agent-stack-free ``fund.observe``, so ``import fund.tui.app``
stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.message import Message
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.cal_model import not_in_universe
from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.stored_text import layout_width, with_cursor
from fund.tui._views.table_widgets import set_line, toolbar_button
from fund.tui._views.tickets_model import (
    build_ticket_detail,
    build_ticket_list,
    followed_selection,
)

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable

    from textual.binding import BindingType

__all__ = ["TicketsView"]

_TOOLBAR_ID = "tickets-toolbar"
_RELOAD_ID = "tickets-reload"
_MESSAGE_ID = "tickets-message"
_CONTENT_ID = "tickets-content"
_HEADER_ID = "tickets-header"
_LIST_ID = "tickets-list"
_LIST_SCROLL_ID = "tickets-list-scroll"
_TITLE_ID = "tickets-title"
_DETAIL_ID = "tickets-detail"
_DETAIL_SCROLL_ID = "tickets-detail-scroll"
_CHOICE_ID = "tickets-choice"
# More tickets scroll, so the lines of the open one keep most of a short panel.
_LIST_ROWS_SHOWN = 4

_NO_PORTFOLIO = "(no portfolio focused — pick one in the header)"
_READING = "reading the tickets…"
_UNREAD = "could not read the tickets; press r to try again"
_NOT_REFRESHED = "could not refresh the tickets; showing the last read"
_NONE_YET = "no paper tickets for this portfolio yet"


class TicketPicks(PickList):
    """One of the two lists of the screen, which says which of them was clicked."""

    class Picked(Message):
        """The user clicked a row of one of the lists.

        Attributes:
            picks: The list clicked.
            row: The zero-based row under the pointer, the heading not counted.
        """

        def __init__(self, picks: TicketPicks, row: int) -> None:
            super().__init__()
            self.picks = picks
            self.row = row

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Pass a click on with the list it was made in."""
        message.stop()
        self.post_message(self.Picked(self, message.row))


class TicketsView(ShellView):
    """The paper tickets of the header portfolio, the newest open.

    The up and down arrows move the row cursor, ``enter`` or a click opens the ticket
    or the ticker it is on and ``r`` (or ``Reload``) reads the tickets again.
    """

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("up", "move_cursor(-1)", "Previous row", show=False),
        Binding("down", "move_cursor(1)", "Next row", show=False),
        Binding("enter", "choose", "Open", show=False),
    ]

    DEFAULT_CSS = f"""
    TicketsView #{_TOOLBAR_ID} {{ height: 1; }}
    TicketsView #{_RELOAD_ID} {{ width: auto; min-width: 8; }}
    TicketsView #{_MESSAGE_ID} {{ height: auto; }}
    TicketsView #{_CONTENT_ID} {{ height: 1fr; }}
    TicketsView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    TicketsView #{_LIST_ID} {{ height: auto; }}
    TicketsView #{_LIST_SCROLL_ID} {{ height: auto; max-height: {_LIST_ROWS_SHOWN}; }}
    TicketsView #{_TITLE_ID} {{ height: auto; text-style: bold; }}
    TicketsView #{_CHOICE_ID} {{ height: auto; color: $warning; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._portfolio_id: uuid.UUID | None = None
        self._book: observe.TicketBook | None = None
        self._failed = False
        self._reload_wanted = False
        self._opened = 0
        # Numbers the tickets of the list, then the lines of the open one that lead to
        # a ticker.
        self._place = 0
        self._tickers: tuple[str | None, ...] = ()
        self._line_width = 0

    def compose(self) -> ComposeResult:
        """Yield the toolbar, the sentence and the two lists under their headers."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield Static("", id=_HEADER_ID, markup=False)
            yield TicketPicks(_LIST_SCROLL_ID, id=_LIST_ID)
            yield Static("", id=_TITLE_ID, markup=False)
            yield TicketPicks(_DETAIL_SCROLL_ID, id=_DETAIL_ID)
            yield Static("", id=_CHOICE_ID, markup=False)

    # --- the poll loop -----------------------------------------------------------

    def refresh_view(self) -> None:
        """Show what is held for the header portfolio, and read a new one at once."""
        self.render_count += 1
        changed = self._follow_header()
        self._sync_message()
        if changed and self._portfolio_id is not None:
            self._read_soon()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the header portfolio's tickets off the event loop.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when no portfolio is picked, which
            leaves the cheap :meth:`refresh_view` path.
        """
        self._follow_header()
        self._sync_message()
        portfolio_id = self._portfolio_id
        if portfolio_id is None:
            return None
        self._reload_wanted = False
        session_factory = self.shell._session_factory

        def read() -> tuple[uuid.UUID, observe.TicketBook | Exception]:
            try:
                with _short_session(session_factory) as session:
                    return portfolio_id, observe.ticket_book(session, portfolio_id)
            except Exception as exc:  # a failed read becomes a sentence, never a crash
                return portfolio_id, exc

        return read, self._apply

    # --- keys and clicks -----------------------------------------------------------

    def action_reload(self) -> None:
        """Read the tickets again at once; a read already out finishes first."""
        self._reload_wanted = True
        self._read_soon()

    def action_move_cursor(self, step: int) -> None:
        """Move the row cursor; past the last ticker, scroll the rest into sight.

        Args:
            step: ``1`` for the next row, ``-1`` for the previous.
        """
        book = self._book
        if book is None or not book.tickets:
            return
        last = len(book.tickets) + len(self._ticker_rows()) - 1
        place = min(max(self._place + step, 0), last)
        if place != self._place:
            self._place = place
            self._say("")
            self._draw()
        elif step > 0:
            scroll = self.query_one(f"#{_DETAIL_SCROLL_ID}", VerticalScroll)
            scroll.scroll_down(animate=False)

    def action_choose(self) -> None:
        """Open the ticket or the ticker under the cursor."""
        book = self._book
        if book is None or not book.tickets:
            return
        listed = len(book.tickets)
        if self._place < listed:
            self._open_ticket(self._place)
        else:
            self._open_ticker(self._ticker_rows()[self._place - listed])

    def on_ticket_picks_picked(self, message: TicketPicks.Picked) -> None:
        """Move the cursor to the row that was clicked and open what it names."""
        message.stop()
        book = self._book
        if book is None:
            return
        row = message.row
        if message.picks.id == _LIST_ID:
            if 0 <= row < len(book.tickets):
                self._open_ticket(row)
        elif row in self._ticker_rows():
            self._place = len(book.tickets) + self._ticker_rows().index(row)
            self._draw()
            self._open_ticker(row)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Read again when ``Reload`` is pressed."""
        if event.button.id == _RELOAD_ID:
            event.stop()
            self.action_reload()

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if layout_width(self.size.width) != self._line_width:
            self._draw()

    # --- internals -------------------------------------------------------------------

    def _follow_header(self) -> bool:
        """Drop what was read for another portfolio; say whether the header moved."""
        focused = self.shell._portfolio_id
        if focused == self._portfolio_id:
            return False
        self._portfolio_id = focused
        self._book, self._failed = None, False
        self._opened = self._place = 0
        return True

    def _read_soon(self) -> None:
        # Deferred so the change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice.
        if self.is_attached:
            self.call_later(self.shell._poll_visible_views)

    def _apply(self, answer: tuple[uuid.UUID, observe.TicketBook | Exception]) -> None:
        portfolio_id, outcome = answer
        self.render_count += 1
        if portfolio_id != self.shell._portfolio_id:
            # This read held back the one for the portfolio now in the header.
            self._read_soon()
            return
        if isinstance(outcome, Exception):
            self._read_failed("tickets", outcome)
            self._failed = True
        else:
            self._read_recovered("tickets")
            self._failed = False
            self._adopt(outcome)
        self._sync_message()
        if self._reload_wanted:
            self._read_soon()

    def _adopt(self, book: observe.TicketBook) -> None:
        if book == self._book:
            return
        self._opened, self._place = followed_selection(
            self._book, book, self._opened, self._place
        )
        self._book = book
        self._say("")
        self._draw()

    def _sync_message(self) -> None:
        book = self._book
        set_line(self.query_one(f"#{_MESSAGE_ID}", Static), self._sentence())
        content = self.query_one(f"#{_CONTENT_ID}", Vertical)
        content.display = book is not None and bool(book.tickets)

    def _sentence(self) -> str:
        if self._portfolio_id is None:
            return _NO_PORTFOLIO
        if self._book is None:
            return _UNREAD if self._failed else _READING
        if self._failed:
            return _NOT_REFRESHED
        return "" if self._book.tickets else _NONE_YET

    def _open_ticket(self, at: int) -> None:
        self._opened = self._place = at
        self._say("")
        self._draw()

    def _open_ticker(self, row: int) -> None:
        ticker = self._tickers[row]
        if ticker is None or self._book is None:
            return
        if ticker in self._book.unlisted:
            self._say(not_in_universe(ticker))
            return
        self._say("")
        self.post_message(OpenInstrument(ticker, self.view_key))

    def _say(self, sentence: str) -> None:
        set_line(self.query_one(f"#{_CHOICE_ID}", Static), sentence)

    def _ticker_rows(self) -> list[int]:
        return [row for row, ticker in enumerate(self._tickers) if ticker is not None]

    def _draw(self) -> None:
        book = self._book
        if book is None or not book.tickets:
            return
        self._line_width = layout_width(self.size.width)
        listing = build_ticket_list(book, self._line_width)
        detail = build_ticket_detail(book, self._opened, self._line_width)
        self._tickers = detail.tickers
        listed = len(book.tickets)
        stops = self._ticker_rows()
        self._place = min(self._place, listed + len(stops) - 1)
        marked = self._place if self._place < listed else -1
        line = stops[self._place - listed] if marked < 0 else -1
        self.query_one(f"#{_HEADER_ID}", Static).update(listing.header)
        self.query_one(f"#{_LIST_ID}", TicketPicks).show(
            "\n".join(with_cursor(listing.rows, marked)),
            self._opened if marked < 0 else marked,
        )
        self.query_one(f"#{_TITLE_ID}", Static).update(detail.title)
        # Row 0 holds the column names, so from the first line under them it is row 0
        # that is brought into view, or they would stay one row above the panel.
        self.query_one(f"#{_DETAIL_ID}", TicketPicks).show(
            "\n".join(with_cursor(detail.rows, line)), line if line > 1 else 0
        )
