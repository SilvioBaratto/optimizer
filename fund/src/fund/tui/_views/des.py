"""The DES screen: one listing's stored profile in a header and four blocks.

``DesView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.instrument_profile``, and the drawing of the
answer: a pinned header (symbol, name, exchange, currency, update stamp with its stale
flag and age) over a scrolling body of the identity, quote and valuation, ownership and
risk, and business summary blocks.

The text of every block is made by :mod:`fund.tui._views.des_model`; this module only
puts it into widgets. At module scope it imports Textual, the stdlib, the pure modules
and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund import observe
from fund.tui._views.des_model import DesText, build_des_text
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView

if TYPE_CHECKING:
    from portopt_db.instrument_views import ProfileView
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["DesView"]

_HEADER_ID = "des-header"
_EMPTY_ID = "des-empty"
_SCROLL_ID = "des-scroll"
_IDENTITY_ID = "des-identity"
_QUOTE_ID = "des-quote"
_OWNERSHIP_ID = "des-ownership"
_SUMMARY_ID = "des-summary"
_BODY_IDS = (_IDENTITY_ID, _QUOTE_ID, _OWNERSHIP_ID, _SUMMARY_ID)


class DesView(InstrumentView):
    """The description of the linked listing: who it is, its quote and what it holds.

    The profile is read once for each symbol and again on ``Reload``. At 80 columns the
    body is taller than the panel, so it scrolls with the mouse wheel and the arrow,
    page, home and end keys; a new symbol starts at the top. A listing with no stored
    profile shows one sentence instead of the blocks, and a delisted one shows the data
    it has under the base's delisted line.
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
    ]

    DEFAULT_CSS = f"""
    DesView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    DesView #{_EMPTY_ID} {{ height: auto; }}
    DesView #{_SCROLL_ID} {{ height: 1fr; }}
    DesView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        # Tells a reload of the symbol on screen, which keeps the reader's place in the
        # body, from a new symbol, which starts at the top.
        self._painted_symbol: str | None = None

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no profile and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            for body_id in _BODY_IDS:
                yield Static("", id=body_id, markup=False)

    def read(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[ProfileView]:
        """Read the stored profile of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The profile read; its view is ``None`` for a listing with no profile row.
        """
        return observe.instrument_profile(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the profile of a listing, or say that none is stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        profile = result.view
        if profile is None:
            self._painted_symbol = None
            self._show_missing(result.symbol)
            return
        text = build_des_text(result.symbol, result.name, profile, self._now())
        self._show_profile(text, from_top=result.symbol != self._painted_symbol)
        self._painted_symbol = result.symbol

    def action_scroll_body(self, scroll_action: str) -> None:
        """Scroll the body (the arrow, page, home and end keys).

        Args:
            scroll_action: Name of the ``VerticalScroll`` action to run, such as
                ``"page_down"`` or ``"scroll_end"``.
        """
        body = self.query_one(f"#{_SCROLL_ID}", VerticalScroll)
        getattr(body, f"action_{scroll_action}")()

    # A method, not a bare call, so a test can move the clock the age is measured by.
    def _now(self) -> dt.datetime:
        return dt.datetime.now(dt.timezone.utc)

    def _show_profile(self, text: DesText, *, from_top: bool) -> None:
        parts = (text.header, text.identity, text.quote, text.ownership, text.summary)
        for widget_id, part in zip((_HEADER_ID, *_BODY_IDS), parts, strict=True):
            self.query_one(f"#{widget_id}", Static).update(part)
        self._set_blocks_shown(True)
        if from_top:
            self.query_one(f"#{_SCROLL_ID}", VerticalScroll).scroll_home(animate=False)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("profile", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
