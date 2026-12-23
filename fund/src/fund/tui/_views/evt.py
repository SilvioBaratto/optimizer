"""The EVT screen: one listing's stored corporate events in a header and three blocks.

``EvtView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.instrument_events``, and the drawing of the
answer: a pinned header (symbol, name, update stamp with its stale flag and age) over a
scrolling body of the earnings dates, the dividends and the splits.

The text of every block is made by :mod:`fund.tui._views.evt_model`; this module only
puts it into widgets and lays it out again when the panel changes width. At module scope
it imports Textual, the stdlib, the pure modules and the agent-stack-free
``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.events import Resize
from textual.widgets import Static

from fund import observe
from fund.tui._views.evt_model import build_evt_text
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.stored_text import layout_width

if TYPE_CHECKING:
    from portopt_db.stored_views import EventsView
    from sqlalchemy.orm import Session

__all__ = ["EvtView"]

_HEADER_ID = "evt-header"
_EMPTY_ID = "evt-empty"
_SCROLL_ID = "evt-scroll"
_EARNINGS_ID = "evt-earnings"
_DIVIDENDS_ID = "evt-dividends"
_SPLITS_ID = "evt-splits"
_BODY_IDS = (_EARNINGS_ID, _DIVIDENDS_ID, _SPLITS_ID)


@dataclass(frozen=True)
class _Shown:
    """What the blocks were last drawn from, to draw them again at another width."""

    symbol: str
    name: str | None
    events: EventsView
    currency: str | None


class EvtView(InstrumentView):
    """The corporate events of the linked listing: earnings, dividends and splits.

    The events are read once for each symbol and again on ``Reload``. At 80 columns the
    body is taller than the panel, so it scrolls with the mouse wheel and the arrow,
    page, home and end keys; a new symbol starts at the top. A listing with no stored
    event shows one sentence instead of the blocks, one with only some kinds shows a
    sentence for each missing block, and a delisted one shows the data it has under the
    base's delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID

    DEFAULT_CSS = f"""
    EvtView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    EvtView #{_EMPTY_ID} {{ height: auto; }}
    EvtView #{_SCROLL_ID} {{ height: 1fr; }}
    EvtView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no events and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            for body_id in _BODY_IDS:
                yield Static("", id=body_id, markup=False)

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[EventsView]:
        """Read the stored events of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The events read; its view is ``None`` for a listing with no earnings date,
            no dividend and no split stored.
        """
        return observe.instrument_events(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the events of a listing, or say that none are stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        events: EventsView | None = result.view
        if events is None:
            self._shown = None
            self._show_missing(result.symbol)
            self._settle_body_scroll(None)
            return
        self._shown = _Shown(result.symbol, result.name, events, result.quote_currency)
        self._set_blocks_shown(True)
        self._draw_blocks()
        self._settle_body_scroll(result.symbol)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw_blocks()

    def _today(self) -> dt.date:
        """Return the day the reader split the earnings dates at; a test moves it.

        The reader chose the upcoming rows by the date of this process, so the screen
        asks the same clock: a day taken from the UTC time of ``_now`` differs from it
        for the hours around midnight and would mark the wrong date as the next one.
        """
        return dt.date.today()

    def _draw_blocks(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        text = build_evt_text(
            shown.symbol,
            shown.events,
            shown.currency,
            self._today(),
            self._now(),
            shown.name,
            self._line_width,
        )
        parts = (text.header, text.earnings, text.dividends, text.splits)
        for widget_id, part in zip((_HEADER_ID, *_BODY_IDS), parts, strict=True):
            self.query_one(f"#{widget_id}", Static).update(part)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("events", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
