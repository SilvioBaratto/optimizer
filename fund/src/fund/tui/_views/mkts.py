"""The MKTS screen: index quotes by market, sectors by region and a sector's lists.

``MktsView`` follows no instrument. Two chips pick what the list shows: the newest
quotes, or the sectors of one region, which a second row of chips picks. The list is
read on a worker when it is first shown, when the mode or the region changes and on
``Reload``; an answer for something no longer asked for is dropped, and a failed read
says so in one sentence with no cause in it. The text of the list is made by
:mod:`fund.tui._views.mkts_model`. Choosing a sector (``enter`` or a click) opens
:class:`~fund.tui._views.mkts_detail.SectorDetailPane` under the list; while it is open
the arrows and ``enter`` act on its companies.

At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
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

from fund import observe
from fund.tui._views.board_model import board_lines, seat_cursor
from fund.tui._views.instrument_detail import (
    DetailChannel,
    DetailIdentity,
    DetailStatus,
    make_detail_read,
)
from fund.tui._views.mkts_detail import SectorDetailPane
from fund.tui._views.mkts_model import REGIONS, build_quote_text, build_sector_text
from fund.tui._views.pick_list import PickList
from fund.tui._views.shell import ShellView, _short_session
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from sqlalchemy.orm import Session
    from textual.binding import BindingType

    from fund.tui._views.board_model import BoardRow, BoardText
    from fund.tui._views.instrument_detail import DetailAnswer

__all__ = ["MktsView"]

_QUOTES = "quotes"
_SECTORS = "sectors"
# What the chip of each mode says, and what the sentences call what it lists.
_MODES = {_QUOTES: ("Quotes", "quotes"), _SECTORS: ("Sectors", "sector data")}

_TOOLBAR_ID = "mkts-toolbar"
_REGIONS_ID = "mkts-regions"
_REGION_PREFIX = "mkts-region-"
_MODE_PREFIX = "mkts-"
_RELOAD_ID = "mkts-reload"
_CLOSE_ID = "mkts-close"
_MESSAGE_ID = "mkts-message"
_CONTENT_ID = "mkts-content"
_HEADER_ID = "mkts-header"
_LIST_ID = "mkts-list"
_SCROLL_ID = "mkts-scroll"
_FOOTNOTE_ID = "mkts-footnote"
_DETAIL_ID = "mkts-detail"

_CHOSEN_MARK = "● "
_NO_MARK = "  "
_READING = "reading the {what}…"
_UNREAD = "could not read the {what}; press r to try again"
_NOT_REFRESHED = "could not refresh the {what}; showing the last read"
_NONE_STORED = {
    _QUOTES: "no market quotes stored yet",
    _SECTORS: "no sector data for this region",
}


def _read_list(session: Session, mode: str, region: Hashable) -> Any:
    if mode == _QUOTES:
        return observe.market_quotes(session)
    return observe.market_sectors(session, str(region))


class MktsView(ShellView):
    """The index quotes, or the sectors of a region over the lists of a chosen one.

    The up and down arrows move the cursor, ``enter`` or a click on a sector opens its
    industries and companies, ``escape`` or ``Close detail`` closes them and ``r`` (or
    ``Reload``) reads what is on screen again. A quote has nothing to open.
    """

    can_focus = True

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("r", "reload", "Reload", show=False),
        Binding("up", "move_cursor(-1)", "Previous row", show=False),
        Binding("down", "move_cursor(1)", "Next row", show=False),
        Binding("enter", "choose", "Open", show=False),
        Binding("escape", "close_detail", "Close the sector", show=False),
    ]

    DEFAULT_CSS = f"""
    MktsView #{_TOOLBAR_ID} {{ height: 1; }}
    MktsView #{_REGIONS_ID} {{ height: 1; }}
    MktsView #{_TOOLBAR_ID} Button {{ width: auto; min-width: 8; margin-right: 1; }}
    MktsView #{_REGIONS_ID} Button {{ width: auto; min-width: 4; margin-right: 1; }}
    MktsView #{_CLOSE_ID} {{ display: none; }}
    MktsView #{_MESSAGE_ID} {{ height: auto; }}
    MktsView #{_CONTENT_ID} {{ height: 1fr; }}
    MktsView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    MktsView #{_FOOTNOTE_ID} {{ height: auto; }}
    MktsView #{_LIST_ID} {{ height: 2fr; min-height: 4; }}
    MktsView SectorDetailPane {{ height: 3fr; min-height: 8; display: none; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._mode = _QUOTES
        self._region = REGIONS[0]
        self._channel = DetailChannel(view_key, FailureLog("read", "screen"))
        self._content: tuple[DetailIdentity, Any] | None = None
        self._rows: tuple[BoardRow, ...] = ()
        self._cursor = 0
        self._cursor_key: str | None = None
        self._owners: tuple[int | None, ...] = ()
        self._line_width = 0

    def compose(self) -> ComposeResult:
        """Yield the chips, the sentence, the list and the sector pane under it."""
        with Horizontal(id=_TOOLBAR_ID):
            yield toolbar_button("Reload", _RELOAD_ID)
            for mode, (word, _) in _MODES.items():
                yield toolbar_button(word, f"{_MODE_PREFIX}{mode}")
            yield toolbar_button("Close detail", _CLOSE_ID)
        with Horizontal(id=_REGIONS_ID):
            for region in REGIONS:
                yield toolbar_button(region, f"{_REGION_PREFIX}{region}")
        yield Static("", id=_MESSAGE_ID, markup=False)
        with Vertical(id=_CONTENT_ID):
            yield Static("", id=_HEADER_ID, markup=False)
            yield PickList(_SCROLL_ID, id=_LIST_ID)
            yield Static("", id=_FOOTNOTE_ID, markup=False)
            yield SectorDetailPane(self, id=_DETAIL_ID)

    def on_mount(self) -> None:
        """Mark the chips of the mode and region the screen opens on."""
        self._mark_chips()

    # --- the poll loop -----------------------------------------------------------

    def refresh_view(self) -> None:
        """Repaint the sentence, and read if what is asked for has not been read."""
        self.render_count += 1
        self._sync_message()
        if self.display and self._channel.wants(self._identity()):
            self._read_soon()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Read the list off the event loop when the screen is shown and wants it.

        Returns:
            The ``(read, apply)`` pair, or ``None`` when the panel is hidden or what it
            asks for was already asked.
        """
        self._sync_message()
        identity = self._identity()
        if not (self.display and self._channel.wants(identity)):
            return None
        request = self._channel.begin(identity)
        scope = partial(_short_session, self.shell._session_factory)
        return make_detail_read(request, identity, scope, _read_list), self._apply

    # --- keys and clicks -----------------------------------------------------------

    def action_reload(self) -> None:
        """Read the list and the open sector again."""
        self._channel.reset()
        self._sync_message()
        self._read_soon()
        self.query_one(SectorDetailPane).reload()

    def action_move_cursor(self, step: int) -> None:
        """Move the cursor of the open sector's companies, else of the list.

        Args:
            step: ``1`` for the next row, ``-1`` for the previous.
        """
        pane = self.query_one(SectorDetailPane)
        if pane.key is not None:
            pane.move_cursor(step)
            return
        self._seat(self._cursor + step)

    def action_choose(self) -> None:
        """Choose the company of the open sector, else open the sector under it."""
        pane = self.query_one(SectorDetailPane)
        if pane.key is not None:
            pane.choose()
            return
        self._open_sector()

    def action_close_detail(self) -> None:
        """Close the sector and give the keyboard back to the list."""
        self.query_one(SectorDetailPane).close()
        self.focus()
        self._draw()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Let ``escape`` through to the rest of the app while no sector is open."""
        if action == "close_detail":
            return self.query_one(SectorDetailPane).key is not None
        return super().check_action(action, parameters)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked and open its sector."""
        message.stop()
        if not 0 <= message.row < len(self._owners):
            return
        position = self._owners[message.row]
        if position is not None:
            self._seat(position)
            self._open_sector()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Do what a chip, ``Reload`` or ``Close detail`` asks."""
        event.stop()
        pressed = event.button.id or ""
        if pressed == _RELOAD_ID:
            self.action_reload()
        elif pressed == _CLOSE_ID:
            self.action_close_detail()
        elif pressed.startswith(_REGION_PREFIX):
            self._switch(self._mode, pressed.removeprefix(_REGION_PREFIX))
        else:
            self._switch(pressed.removeprefix(_MODE_PREFIX), self._region)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if layout_width(self.size.width) != self._line_width:
            self._draw()
            self.query_one(SectorDetailPane).redraw()

    # --- internals -------------------------------------------------------------------

    def _now(self) -> dt.datetime:
        """Return the current time in UTC; a test overrides it to move the clock."""
        return dt.datetime.now(dt.timezone.utc)

    def _identity(self) -> DetailIdentity:
        # The first field is what the failure log names; quotes have no region.
        region = self._region if self._mode == _SECTORS else ""
        return DetailIdentity(self._mode, "list", region)

    def _shown_content(self) -> Any:
        if self._content is None or self._content[0] != self._identity():
            return None
        return self._content[1]

    def _switch(self, mode: str, region: str) -> None:
        if (mode, region) == (self._mode, self._region):
            return
        self._mode, self._region = mode, region
        self._cursor, self._cursor_key = 0, None
        self.query_one(SectorDetailPane).close()
        self._mark_chips()
        self._draw()
        self._sync_message()
        self.focus()
        self._read_soon()

    def _mark_chips(self) -> None:
        for mode, (word, _) in _MODES.items():
            self._mark(f"{_MODE_PREFIX}{mode}", word, chosen=mode == self._mode)
        for region in REGIONS:
            chosen = region == self._region
            self._mark(f"{_REGION_PREFIX}{region}", region, chosen=chosen)
        self.query_one(f"#{_REGIONS_ID}").display = self._mode == _SECTORS

    def _mark(self, button_id: str, word: str, *, chosen: bool) -> None:
        button = self.query_one(f"#{button_id}", Button)
        button.label = f"{_CHOSEN_MARK if chosen else _NO_MARK}{word}"
        button.variant = "primary" if chosen else "default"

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
        failed = self._channel.failed == self._identity()
        if self._shown_content() is None:
            sentence = _UNREAD if failed else _READING
        elif failed:
            sentence = _NOT_REFRESHED
        else:
            sentence = "" if self._rows else _NONE_STORED[self._mode]
        message = self.query_one(f"#{_MESSAGE_ID}", Static)
        set_line(message, sentence.format(what=_MODES[self._mode][1]))
        self.query_one(f"#{_CONTENT_ID}", Vertical).display = bool(self._rows)

    def _seat(self, position: int) -> None:
        if not self._rows:
            return
        self._cursor = max(min(position, len(self._rows) - 1), 0)
        self._cursor_key = self._rows[self._cursor].key
        self._draw()

    def _open_sector(self) -> None:
        content = self._shown_content()
        if self._mode != _SECTORS or content is None or not self._rows:
            return
        key = self._rows[self._cursor].key
        for sector in content.rows:
            if sector.sector_key == key:
                pane = self.query_one(SectorDetailPane)
                pane.open(key, content.region, sector.name)
        # The list gives the pane room, so the cursor's row is brought into view again.
        self._draw()

    def _build_text(self, content: Any) -> BoardText:
        build = build_quote_text if self._mode == _QUOTES else build_sector_text
        return build(content, self._now(), self._line_width)

    def _draw(self) -> None:
        content = self._shown_content()
        pane = self.query_one(SectorDetailPane)
        self.query_one(f"#{_CLOSE_ID}", Button).display = pane.key is not None
        if content is None:
            self._rows, self._owners = (), ()
            return
        self._line_width = layout_width(self.size.width)
        text = self._build_text(content)
        self._rows = text.rows
        if not text.rows:
            return
        self._cursor = seat_cursor(text.rows, self._cursor_key, self._cursor)
        self._cursor_key = text.rows[self._cursor].key
        drawn = board_lines(text, self._cursor)
        self._owners = drawn.owners
        self.query_one(f"#{_HEADER_ID}", Static).update(text.header)
        set_line(self.query_one(f"#{_FOOTNOTE_ID}", Static), text.footnote)
        picks = self.query_one(f"#{_LIST_ID}", PickList)
        # The market name above the cursor's row and the note under it stay with it.
        picks.show(drawn.table, drawn.first)
        picks.call_after_refresh(picks.reveal, drawn.last)
