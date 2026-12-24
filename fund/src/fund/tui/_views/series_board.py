"""The base of the ECO and FX screens: a list of stored series over a chart.

``SeriesBoard`` is a :class:`~fund.tui._views.shell.ShellView` that follows no
instrument. It reads its list on a worker when it is first shown and again on
``Reload``; a failed read says so in one sentence with no cause in it and waits for
``Reload``. The list has one row cursor; ``enter`` or a click on a row opens its chart
under the list (:class:`~fund.tui._views.series_chart.SeriesChartPane`) and ``escape``
or ``Close chart`` closes it.

A screen supplies ``what`` and the hooks ``read_board``, ``board_text`` and
``read_history``; the text of the list is made by the screen's own pure model. At module
scope this imports Textual, the stdlib, the pure modules and the chart pane, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.events import Resize
from textual.widgets import Button, Static

from fund.tui._views.board_model import board_lines, seat_cursor
from fund.tui._views.pick_list import PickList
from fund.tui._views.series_chart import SeriesChartPane
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from collections.abc import Callable

    from portopt_db.macro_views import SeriesPoint
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

    from fund.tui._views.board_model import BoardRow, BoardText

__all__ = ["SeriesBoard"]

_TOOLBAR_ID = "board-toolbar"
_RELOAD_ID = "board-reload"
_CLOSE_ID = "board-close"
_MESSAGE_ID = "board-message"
_CONTENT_ID = "board-content"
_HEADER_ID = "board-header"
_LIST_ID = "board-list"
_SCROLL_ID = "board-scroll"
_FOOTNOTE_ID = "board-footnote"

_READING = "reading the {what}…"
_UNREAD = "could not read the {what}; press r to try again"
_NOT_REFRESHED = "could not refresh the {what}; showing the last read"
_NONE_STORED = "no {what} stored yet"


class SeriesBoard(ShellView):
    """A list of stored series with a row cursor, over the chart of a chosen one.

    The up and down arrows move the cursor, ``enter`` or a click opens the chart of the
    row, ``escape`` or ``Close chart`` closes it and ``r`` (or ``Reload``) reads the
    list, and the open chart, again.

    Attributes:
        what: A plain noun phrase for what the list holds, used in its sentences.
    """

    what: ClassVar[str] = "series"
    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("up", "move_cursor(-1)", "Previous row", show=False),
        Binding("down", "move_cursor(1)", "Next row", show=False),
        Binding("enter", "choose", "Chart", show=False),
        Binding("escape", "close_chart", "Close the chart", show=False),
    ]

    DEFAULT_CSS = f"""
    SeriesBoard #{_TOOLBAR_ID} {{ height: 1; }}
    SeriesBoard #{_TOOLBAR_ID} Button {{ width: auto; min-width: 8; margin-right: 1; }}
    SeriesBoard #{_CLOSE_ID} {{ display: none; }}
    SeriesBoard #{_MESSAGE_ID} {{ height: auto; }}
    SeriesBoard #{_CONTENT_ID} {{ height: 1fr; }}
    SeriesBoard #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    SeriesBoard #{_FOOTNOTE_ID} {{ height: auto; }}
    SeriesBoard #{_LIST_ID} {{ height: 2fr; min-height: 4; }}
    /* Two heading lines and the eight rows the chart needs for a plot. */
    SeriesBoard SeriesChartPane {{ height: 3fr; min-height: 10; display: none; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._content: Any = None
        self._failed = False
        self._wanted = True
        self._rows: tuple[BoardRow, ...] = ()
        self._cursor = 0
        self._cursor_key: str | None = None
        self._owners: tuple[int | None, ...] = ()
        self._line_width = 0

    def compose(self) -> ComposeResult:
        """Yield the toolbar, the sentence, the list and the chart under it."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
            yield toolbar_button("Close chart", _CLOSE_ID)
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield Static("", id=_HEADER_ID, markup=False)
            yield PickList(_SCROLL_ID, id=_LIST_ID)
            yield Static("", id=_FOOTNOTE_ID, markup=False)
            yield SeriesChartPane(self)

    # --- what a screen supplies ----------------------------------------------------

    def read_board(self, session: Session) -> Any:
        """Read what the list shows, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.

        Returns:
            Whatever :meth:`board_text` lays out.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def board_text(self, content: Any, now: dt.datetime, width: int) -> BoardText:
        """Lay what was read out as the list's text.

        Args:
            content: What :meth:`read_board` returned.
            now: The current time.
            width: The width of a line.

        Returns:
            The text; no rows when nothing is stored.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    def read_history(self, session: Session, key: str) -> tuple[SeriesPoint, ...]:
        """Read the history of one row, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            key: The key of the row.

        Returns:
            The observations, oldest first.

        Raises:
            NotImplementedError: A screen must supply it.
        """
        raise NotImplementedError

    # --- the poll loop -----------------------------------------------------------

    def refresh_view(self) -> None:
        """Repaint the sentence, and read if the screen has not yet."""
        self.render_count += 1
        self._sync_message()
        if self._wanted and self.display:
            self._read_soon()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the list off the event loop when the screen is shown and wants it.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when the panel is hidden or the
            list was read and ``Reload`` not pressed since.
        """
        self._sync_message()
        if not (self._wanted and self.display):
            return None
        self._wanted = False
        session_factory = self.shell._session_factory

        def read() -> tuple[Any, Exception | None]:
            try:
                with _short_session(session_factory) as session:
                    return self.read_board(session), None
            except Exception as exc:  # a failed read becomes a sentence, never a crash
                return None, exc

        return read, self._apply

    # --- keys and clicks -----------------------------------------------------------

    def action_reload(self) -> None:
        """Read the list and the open chart again; a list read still out ends first."""
        self._wanted = True
        self._read_soon()
        chart = self.query_one(SeriesChartPane)
        for row in self._rows:
            if row.key == chart.key:
                chart.open(row, partial(self.read_history, key=row.key))

    def action_move_cursor(self, step: int) -> None:
        """Move the row cursor; it stops at the first and the last row.

        Args:
            step: ``1`` for the next row, ``-1`` for the previous.
        """
        if not self._rows:
            return
        self._cursor = max(min(self._cursor + step, len(self._rows) - 1), 0)
        self._cursor_key = self._rows[self._cursor].key
        self._draw()

    def action_choose(self) -> None:
        """Open the chart of the row under the cursor, if the row has one."""
        if not self._rows:
            return
        row = self._rows[self._cursor]
        if row.chart is None:
            return
        chart = self.query_one(SeriesChartPane)
        chart.open(row, partial(self.read_history, key=row.key))
        # The list gives the chart room, so the cursor's row is brought into view again.
        self._draw()

    def action_close_chart(self) -> None:
        """Close the chart and give the keyboard back to the list."""
        self.query_one(SeriesChartPane).close()
        self.focus()
        self._draw()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let ``escape`` through to the rest of the app while no chart is open."""
        if action == "close_chart":
            return self.query_one(SeriesChartPane).key is not None
        return super().check_action(action, parameters)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked and open its chart."""
        message.stop()
        if not 0 <= message.row < len(self._owners):
            return
        position = self._owners[message.row]
        if position is None:
            return
        self.action_move_cursor(position - self._cursor)
        self.action_choose()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Do what ``Reload`` or ``Close chart`` asks."""
        if event.button.id == _RELOAD_ID:
            event.stop()
            self.action_reload()
        elif event.button.id == _CLOSE_ID:
            event.stop()
            self.action_close_chart()

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if layout_width(self.size.width) != self._line_width:
            self._draw()

    # --- internals -------------------------------------------------------------------

    def _now(self) -> dt.datetime:
        """Return the current time in UTC; a test overrides it to move the clock."""
        return dt.datetime.now(dt.timezone.utc)

    def _read_soon(self) -> None:
        # Deferred so the change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice.
        if self.is_attached:
            self.call_later(self.shell._poll_visible_views)

    def _apply(self, answer: tuple[Any, Exception | None]) -> None:
        content, error = answer
        self.render_count += 1
        self._failed = error is not None
        if error is not None:
            self._read_failed("list", error)
        else:
            self._read_recovered("list")
            self._content = content
            self._draw()
        self._sync_message()
        # ``Reload`` pressed while this read was out asks for another one.
        if self._wanted:
            self._read_soon()

    def _sync_message(self) -> None:
        if self._content is None:
            sentence = _UNREAD if self._failed else _READING
        elif self._failed:
            sentence = _NOT_REFRESHED
        else:
            sentence = "" if self._rows else _NONE_STORED
        message = self.query_one(f"#{_MESSAGE_ID}", Static)
        set_line(message, sentence.format(what=self.what))
        self.query_one(f"#{_CONTENT_ID}", Vertical).display = bool(self._rows)

    def _draw(self) -> None:
        if self._content is None:
            return
        self._line_width = layout_width(self.size.width)
        text = self.board_text(self._content, self._now(), self._line_width)
        self._rows = text.rows
        self._cursor = seat_cursor(text.rows, self._cursor_key, self._cursor)
        chart = self.query_one(SeriesChartPane)
        chart.follow(text.rows)
        self.query_one(f"#{_CLOSE_ID}", Button).display = chart.key is not None
        if not text.rows:
            return
        self._cursor_key = text.rows[self._cursor].key
        drawn = board_lines(text, self._cursor)
        self._owners = drawn.owners
        self.query_one(f"#{_HEADER_ID}", Static).update(text.header)
        set_line(self.query_one(f"#{_FOOTNOTE_ID}", Static), text.footnote)
        picks = self.query_one(f"#{_LIST_ID}", PickList)
        # The group name above the cursor's row and the note under it stay with it.
        picks.show(drawn.table, drawn.first)
        picks.call_after_refresh(picks.reveal, drawn.last)
