"""The ANR screen: one listing's stored analyst data in a header and three blocks.

``AnrView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, the analyst data together with the listing's price, and
the drawing of the answer: a pinned header (symbol, analyst count, update stamp with its
stale flag and age) over a scrolling body of the rating distribution, the price target
on a range bar and the rating changes, which page 25 at a time through what was loaded.

The text of every block is made by :mod:`fund.tui._views.anr_model`; this module only
puts it into widgets and keeps the page. At module scope it imports Textual, the stdlib,
the pure modules and the agent-stack-free ``fund.observe``, so ``import fund.tui.app``
stays light.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.anr_model import (
    AnrData,
    actions_page,
    build_anr_text,
    layout_width,
    page_count,
)
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["AnrView"]

_HEADER_ID = "anr-header"
_EMPTY_ID = "anr-empty"
_SCROLL_ID = "anr-scroll"
_RATINGS_ID = "anr-ratings"
_TARGET_ID = "anr-target"
_ACTIONS_TITLE_ID = "anr-actions-title"
_PAGER_ID = "anr-pager"
_PREVIOUS_ID = "anr-previous"
_NEXT_ID = "anr-next"
_STATUS_ID = "anr-status"
_ACTIONS_ID = "anr-actions"


@dataclass(frozen=True)
class _Shown:
    """What the body was last drawn from, kept to draw it again at another width."""

    symbol: str
    anr: AnrData
    currency: str | None


class AnrView(InstrumentView):
    """The analysts of the linked listing: what they rate, target and changed.

    The analyst data is read once for each symbol and again on ``Reload``. At 80 columns
    the body is taller than the panel, so it scrolls with the mouse wheel and the arrow,
    page, home and end keys; a new symbol starts at the top. The rating changes show 25
    to a page: ``n`` and ``p`` (or the ``Next`` and ``Previous`` buttons) move through
    the loaded changes, and a new symbol or a reload returns to the first page. A
    listing no analyst covers shows one sentence instead of the blocks, and a delisted
    one shows the data it has under the base's delisted line.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        # The view keeps focus so ``r`` works on a sentence-only screen, so it forwards
        # the scroll keys to the body rather than making the body a second focus stop.
        Binding("up", "scroll_body('scroll_up')", "Scroll up", show=False),
        Binding("down", "scroll_body('scroll_down')", "Scroll down", show=False),
        Binding("pageup", "scroll_body('page_up')", "Page up", show=False),
        Binding("pagedown", "scroll_body('page_down')", "Page down", show=False),
        Binding("home", "scroll_body('scroll_home')", "Top", show=False),
        Binding("end", "scroll_body('scroll_end')", "Bottom", show=False),
        Binding("n", "next_page", "Next page", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
    ]

    DEFAULT_CSS = f"""
    AnrView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    AnrView #{_EMPTY_ID} {{ height: auto; }}
    AnrView #{_SCROLL_ID} {{ height: 1fr; }}
    AnrView #{_SCROLL_ID} Static {{ height: auto; }}
    AnrView #{_PAGER_ID} {{ height: 1; }}
    AnrView #{_PAGER_ID} Button {{ width: auto; min-width: 10; }}
    AnrView #{_STATUS_ID} {{ width: 1fr; padding: 0 1; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        # Tells a reload of the symbol on screen, which keeps the reader's place in the
        # body, from a new symbol, which starts at the top.
        self._painted_symbol: str | None = None
        self._page = 0
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no data and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=_RATINGS_ID, markup=False)
            yield Static("", id=_TARGET_ID, markup=False)
            yield Static("", id=_ACTIONS_TITLE_ID, markup=False)
            with Horizontal(id=_PAGER_ID):
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield Static("", id=_STATUS_ID, markup=False)
            yield Static("", id=_ACTIONS_ID, markup=False)

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read the analyst data and the price of the linked listing, off the loop.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The analyst read with its view replaced by an :class:`AnrData` that adds the
            profile's price; the view is ``None`` for a listing no analyst covers, and
            then the profile is not read.
        """
        analysts = observe.instrument_analysts(session, symbol)
        if analysts.view is None:
            return analysts
        # The analyst view carries no price of its own for the range bar and upside.
        profile = observe.instrument_profile(session, symbol)
        price = None if profile.view is None else profile.view.price
        return dataclasses.replace(
            analysts, view=AnrData(analysts=analysts.view, price=price)
        )

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the analyst data of a listing, or say that none is stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        anr: AnrData | None = result.view
        if anr is None:
            self._shown = None
            self._painted_symbol = None
            self._show_missing(result.symbol)
            return
        from_top = result.symbol != self._painted_symbol
        self._shown = _Shown(result.symbol, anr, result.quote_currency)
        self._painted_symbol = result.symbol
        self._page = 0
        self._set_blocks_shown(True)
        self._draw_blocks()
        if from_top:
            self.query_one(f"#{_SCROLL_ID}", VerticalScroll).scroll_home(animate=False)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw_blocks()

    def action_next_page(self) -> None:
        """Show the next 25 rating changes; nothing happens on the last page."""
        self._turn_page(1)

    def action_previous_page(self) -> None:
        """Show the previous 25 rating changes; nothing happens on the first page."""
        self._turn_page(-1)

    def action_scroll_body(self, scroll_action: str) -> None:
        """Scroll the body (the arrow, page, home and end keys).

        Args:
            scroll_action: Name of the ``VerticalScroll`` action to run, such as
                ``"page_down"`` or ``"scroll_end"``.
        """
        body = self.query_one(f"#{_SCROLL_ID}", VerticalScroll)
        getattr(body, f"action_{scroll_action}")()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Turn the page when ``Previous`` or ``Next`` is pressed."""
        turns = {
            _PREVIOUS_ID: self.action_previous_page,
            _NEXT_ID: self.action_next_page,
        }
        turn = turns.get(event.button.id or "")
        if turn is not None:
            event.stop()
            turn()

    # A method, not a bare call, so a test can move the clock the age is measured by.
    def _now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc)

    def _turn_page(self, step: int) -> None:
        shown = self._shown
        if shown is None:
            return
        pages = page_count(len(shown.anr.analysts.actions))
        if 0 <= self._page + step < pages:
            self._page += step
            self._draw_actions(shown)

    def _draw_blocks(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        text = build_anr_text(
            shown.symbol, shown.anr, shown.currency, self._now(), self._line_width
        )
        for widget_id, part in (
            (_HEADER_ID, text.header),
            (_RATINGS_ID, text.ratings),
            (_TARGET_ID, text.target),
        ):
            self.query_one(f"#{widget_id}", Static).update(part)
        self._draw_actions(shown)

    def _draw_actions(self, shown: _Shown) -> None:
        page = actions_page(shown.anr.analysts, self._page, self._line_width)
        self._page = page.page
        self.query_one(f"#{_ACTIONS_TITLE_ID}", Static).update(page.title)
        self.query_one(f"#{_STATUS_ID}", Static).update(page.status)
        self.query_one(f"#{_ACTIONS_ID}", Static).update(page.table)
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = page.page == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = page.page >= page.pages - 1
        self.query_one(f"#{_PAGER_ID}").display = bool(page.status)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("analyst data", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
