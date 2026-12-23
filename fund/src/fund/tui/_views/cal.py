"""The CAL screen: the market-wide calendars of earnings, IPOs, splits, economy.

``CalView`` is its own :class:`~fund.tui._views.shell.ShellView`, not an
:class:`~fund.tui._views.instrument_view.InstrumentView`: a calendar names no
instrument, so it defines no ``set_ticker``, the workspace leaves it alone and it
follows no linked ticker. It reads one date window of one calendar at a time through
``observe.calendar_rows``. The read starts when the screen is shown for a calendar and
window it has not read, and again on ``Reload``; the window is made from today's date at
every poll, so a screen left open past midnight reads the new window. An answer that
comes back after the calendar, the window or the day moved on, or after a newer read was
started, is dropped, and a failed read says so in one sentence with no cause in it and
waits for ``Reload``. The rows page 25 at a time through what was loaded.

A row's ticker is a click target, and ``enter`` acts on the row under the cursor, but
only for a ticker that is a stored listing: the check runs on a worker for that one
ticker (:mod:`fund.tui._views.cal_lookup`), and the answer either links the workspace,
by the message a clicked ticker of the TABLE grid posts, or says the ticker is not in
the universe. An economic release has no ticker and nothing happens.

The text is made by :mod:`fund.tui._views.cal_model` and the bookkeeping of the read by
:mod:`fund.tui._views.cal_reads`; this module puts them into widgets and keeps what the
user chose. At module scope it imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.css.query import NoMatches
from textual.events import Resize
from textual.widgets import Static

from fund import observe
from fund.tui._views.cal_lookup import LookupAnswer, TickerLookup
from fund.tui._views.cal_model import (
    CALENDARS,
    CalPage,
    CalState,
    build_cal_page,
    lookup_failed,
    not_in_universe,
    read_message,
    window_dates,
)
from fund.tui._views.cal_reads import CalendarReads, CalIdentity, ReadStatus
from fund.tui._views.cal_widgets import CalControls, CalPager
from fund.tui._views.list_paging import PAGE_SIZE
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import GridTable, set_line

if TYPE_CHECKING:
    from collections.abc import Callable

    from portopt_db.stored_views import CalendarView
    from textual.binding import BindingType

__all__ = ["CalView"]

_CONTROLS_ID = "cal-controls"
_MESSAGE_ID = "cal-message"
_NOTE_ID = "cal-note"
_CONTENT_ID = "cal-content"
_HEADER_ID = "cal-header"
_TITLE_ID = "cal-title"
_PAGER_ID = "cal-pager"
_LIST_ID = "cal-list"
_SCROLL_ID = "cal-scroll"
# The page keys move the cursor by about what a 24-row terminal shows of the table.
_PAGE_JUMP = 8


@dataclass(frozen=True)
class _Answer:
    """What a calendar read brought back to the event loop.

    Attributes:
        request: The number the read was started under.
        identity: The calendar and window it was started for.
        outcome: The window's view, or what the read raised.
    """

    request: int
    identity: CalIdentity
    outcome: CalendarView | Exception


class CalView(ShellView):
    """The four market-wide calendars, one date window at a time.

    The keys ``1`` to ``4`` (or a click on a chip) choose the calendar, ``w`` (or a
    click on a window chip) cycles the window, ``n`` and ``p`` (or ``Next`` and
    ``Previous``) turn the pages, the arrow, page, home and end keys or a click move the
    row, ``enter`` or a click opens the row's ticker, and ``r`` reads the window again.
    Choosing a calendar or a window, even the one on screen, starts on its first page.
    """

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("n", "turn_page(1)", "Next page", show=False),
        Binding("p", "turn_page(-1)", "Previous page", show=False),
        Binding("up", "move_cursor(-1)", "Previous row", show=False),
        Binding("down", "move_cursor(1)", "Next row", show=False),
        Binding("pageup", f"move_cursor(-{_PAGE_JUMP})", "Up a screen", show=False),
        Binding("pagedown", f"move_cursor({_PAGE_JUMP})", "Down a screen", show=False),
        # A step of a whole page always lands on the first or the last row of it.
        Binding("home", f"move_cursor(-{PAGE_SIZE})", "First row", show=False),
        Binding("end", f"move_cursor({PAGE_SIZE})", "Last row", show=False),
        Binding("enter", "open_ticker", "Open the ticker", show=False),
        Binding("w", "cycle_window", "Next window", show=False),
        *(
            Binding(str(key), f"pick_kind({key - 1})", f"Calendar {key}", show=False)
            for key in range(1, len(CALENDARS) + 1)
        ),
    ]

    DEFAULT_CSS = f"""
    CalView #{_MESSAGE_ID} {{ height: auto; display: none; }}
    CalView #{_NOTE_ID} {{ height: auto; display: none; }}
    CalView #{_CONTENT_ID} {{ height: 1fr; }}
    CalView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    CalView #{_TITLE_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._state = CalState()
        self._reads = CalendarReads(FailureLog(subject="calendar"))
        self._lookup = TickerLookup(self)
        self._page: CalPage | None = None
        self._line_width = 0

    def compose(self) -> ComposeResult:
        """Yield the controls, the two sentences and the content."""
        yield CalControls(self._state, id=_CONTROLS_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        yield Static("", id=_NOTE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield Static("", id=_HEADER_ID, markup=False)
            yield Static("", id=_TITLE_ID, markup=False)
            yield CalPager(id=_PAGER_ID)
            yield PickList(_SCROLL_ID, id=_LIST_ID)

    # --- the poll loop -----------------------------------------------------------

    def refresh_view(self) -> None:
        """Repaint the sentences, and read if the screen has not yet.

        A screen that is shown and has no read for its calendar and window starts one
        here, so opening the function does not wait for the next tick; a screen that is
        current, waiting for its answer or hidden starts none.
        """
        self.render_count += 1
        self._sync_message()
        if self._reads.wants(self._identity(), shown=self.display):
            self._read_soon()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Start a read when the screen is shown and something to read changed.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when the panel is hidden or what is
            on screen is current, which leaves the cheap :meth:`refresh_view` path.
        """
        self._sync_message()
        identity = self._identity()
        if not self._reads.wants(identity, shown=self.display):
            return None
        request = self._reads.begin(identity)
        session_factory = self.shell._session_factory

        def read() -> _Answer:
            try:
                with _short_session(session_factory) as session:
                    outcome = observe.calendar_rows(
                        session, identity.kind, identity.start, identity.end
                    )
            except Exception as exc:  # a failed read becomes a sentence, never a crash
                return _Answer(request, identity, exc)
            return _Answer(request, identity, outcome)

        return read, self._apply

    # --- keys and clicks -----------------------------------------------------------

    def action_reload(self) -> None:
        """Read the window again at once; a read already out finishes first."""
        self._reads.reload()
        self._read_soon()

    def action_pick_kind(self, position: int) -> None:
        """Show another calendar.

        Args:
            position: The zero-based chip; one that does not exist is ignored.
        """
        if 0 <= position < len(CALENDARS):
            self._adopt(self._state.with_kind(CALENDARS[position]))

    def action_cycle_window(self) -> None:
        """Show the next window: the coming week, month and the past week in turn."""
        self._adopt(self._state.next_window())

    def action_turn_page(self, step: int) -> None:
        """Show the next or the previous 25 rows; nothing happens past either end.

        Args:
            step: ``1`` for the next page, ``-1`` for the previous.
        """
        page = self._page
        if page is not None and 0 <= page.page + step < page.pages:
            self._adopt(self._state.with_page(page.page + step))

    def action_move_cursor(self, step: int) -> None:
        """Move the cursor down or up the rows of the page; it stops at either end.

        Args:
            step: How many rows to move, negative for up.
        """
        page = self._page
        if page is None or not page.rows:
            return
        row = min(max(page.row + step, 0), page.rows - 1)
        if row != page.row:
            self._adopt(self._state.with_row(row))

    def action_open_ticker(self) -> None:
        """Link the workspace to the cursor row's ticker, if that is a stored listing.

        The check runs on a worker; a row with no ticker does nothing.
        """
        page = self._page
        if page is None or not page.rows:
            return
        ticker = page.tickers[page.row]
        if ticker is not None:
            self._lookup.begin(ticker, self._lookup_done)

    def on_cal_controls_picked(self, message: CalControls.Picked) -> None:
        """Do what a pressed chip or ``Reload`` asks."""
        message.stop()
        if message.reload:
            self.action_reload()
        elif message.kind is not None:
            self._adopt(self._state.with_kind(message.kind))
        elif message.window is not None:
            self._adopt(self._state.with_window(message.window))

    def on_cal_pager_turned(self, message: CalPager.Turned) -> None:
        """Turn the page when ``Previous`` or ``Next`` is pressed."""
        message.stop()
        self.action_turn_page(message.step)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked and open its ticker."""
        message.stop()
        page = self._page
        if page is None or not 0 <= message.row < page.rows:
            return
        self._adopt(self._state.with_row(message.row))
        self.action_open_ticker()

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._page is not None and layout_width(self.size.width) != self._line_width:
            self._draw()

    # --- internals -------------------------------------------------------------------

    def _today(self) -> dt.date:
        """Return the day the windows are counted from; a test moves it."""
        return dt.date.today()

    def _now(self) -> dt.datetime:
        """Return the current time in UTC; a test overrides it to move the clock."""
        return dt.datetime.now(dt.timezone.utc)

    def _identity(self) -> CalIdentity:
        start, end = window_dates(self._state.window, self._today())
        return CalIdentity(self._state.kind, start, end)

    def _read_soon(self) -> None:
        # Deferred so the state change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice. A
        # view outside the DOM has no shell to ask, and its first tick reads it.
        if self.is_attached:
            self.call_later(self.shell._poll_visible_views)

    def _adopt(self, state: CalState) -> None:
        """Take what the user chose: show it, forget the old row's note and read.

        The note is about the row the user opened and a check still out is for it, so
        both go with any change of calendar, window, page or row.
        """
        self._state = state
        self._lookup.cancel()
        set_line(self.query_one(f"#{_NOTE_ID}", Static), "")
        self.query_one(f"#{_CONTROLS_ID}", CalControls).show(state)
        self._sync_message()
        self._draw()
        if self._reads.wants(self._identity(), shown=self.display):
            self._read_soon()

    def _apply(self, answer: _Answer) -> None:
        """Take a finished read, unless the calendar, day or a newer read moved on."""
        self.render_count += 1
        decision = self._reads.accept(
            answer.request, answer.identity, answer.outcome, self._identity()
        )
        if decision.status is ReadStatus.PAINT:
            self._draw()
        self._sync_message()
        # A calendar the user moved to while this read was out is read now, not on the
        # next tick.
        if self._reads.wants(self._identity(), shown=self.display):
            self._read_soon()

    def _draw(self) -> None:
        view = self._reads.view_for(self._identity())
        if view is None:
            self._page = None
            return
        self._line_width = layout_width(self.size.width)
        page = build_cal_page(view, self._state, self._line_width, self._now())
        self._page = page
        state = self._state
        self._state = CalState(state.kind, state.window, page.page, page.row)
        set_line(self.query_one(f"#{_HEADER_ID}", Static), page.header)
        set_line(self.query_one(f"#{_TITLE_ID}", Static), page.title)
        self.query_one(f"#{_PAGER_ID}", CalPager).show(page)
        self.query_one(f"#{_LIST_ID}", PickList).show(page.table, page.row)

    def _sync_message(self) -> None:
        identity = self._identity()
        held = self._reads.view_for(identity) is not None
        text = read_message(held=held, failed=self._reads.failed_for(identity))
        try:
            set_line(self.query_one(f"#{_MESSAGE_ID}", Static), text)
            self.query_one(f"#{_CONTENT_ID}", Vertical).display = held
        except NoMatches:
            return

    def _lookup_done(self, answer: LookupAnswer) -> None:
        """Link the workspace to a ticker that is stored, else say why not."""
        if answer.failed:
            note = lookup_failed(answer.ticker)
        elif answer.known:
            self.post_message(GridTable.InstrumentChosen(answer.ticker))
            return
        else:
            note = not_in_universe(answer.ticker)
        set_line(self.query_one(f"#{_NOTE_ID}", Static), note)
