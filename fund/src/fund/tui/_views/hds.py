"""The HDS screen: one listing's stored holders in a header and three blocks.

``HdsView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.instrument_holders``, and the drawing of the
answer: a pinned header (symbol, name, update stamp with its stale flag and age) over a
scrolling body of the ownership summary, the institutional holders and the fund holders.

The text of every block is made by :mod:`fund.tui._views.hds_model`; this module only
puts it into widgets and lays it out again when the panel changes width. At module scope
it imports Textual, the stdlib, the pure modules and the agent-stack-free
``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.events import Resize
from textual.widgets import Static

from fund import observe
from fund.tui._views.hds_model import build_hds_text
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.stored_text import layout_width

if TYPE_CHECKING:
    from portopt_db.stored_views import HoldersView
    from sqlalchemy.orm import Session

__all__ = ["HdsView"]

_HEADER_ID = "hds-header"
_EMPTY_ID = "hds-empty"
_SCROLL_ID = "hds-scroll"
_SUMMARY_ID = "hds-summary"
_INSTITUTIONS_ID = "hds-institutions"
_FUNDS_ID = "hds-funds"
_BODY_IDS = (_SUMMARY_ID, _INSTITUTIONS_ID, _FUNDS_ID)


@dataclass(frozen=True)
class _Shown:
    """What the blocks were last drawn from, to draw them again at another width."""

    symbol: str
    name: str | None
    holders: HoldersView
    currency: str | None


class HdsView(InstrumentView):
    """The holders of the linked listing: who owns it and how much they hold.

    The holders are read once for each symbol and again on ``Reload``. At 80 columns the
    body is taller than the panel, so it scrolls with the mouse wheel and the arrow,
    page, home and end keys; a new symbol starts at the top. Holder names are text, not
    links. A listing with no stored holder shows one sentence instead of the blocks, and
    a delisted one shows the data it has under the base's delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID

    DEFAULT_CSS = f"""
    HdsView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    HdsView #{_EMPTY_ID} {{ height: auto; }}
    HdsView #{_SCROLL_ID} {{ height: 1fr; }}
    HdsView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no holders and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            for body_id in _BODY_IDS:
                yield Static("", id=body_id, markup=False)

    def read(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[HoldersView]:
        """Read the stored holders of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The holders read; its view is ``None`` for a listing with no holder and no
            ownership breakdown stored.
        """
        return observe.instrument_holders(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the holders of a listing, or say that none are stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        holders: HoldersView | None = result.view
        if holders is None:
            self._shown = None
            self._show_missing(result.symbol)
            self._settle_body_scroll(None)
            return
        self._shown = _Shown(result.symbol, result.name, holders, result.quote_currency)
        self._set_blocks_shown(True)
        self._draw_blocks()
        self._settle_body_scroll(result.symbol)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw_blocks()

    def _draw_blocks(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        text = build_hds_text(
            shown.symbol,
            shown.holders,
            shown.currency,
            self._now(),
            shown.name,
            self._line_width,
        )
        parts = (text.header, text.summary, text.institutions, text.funds)
        for widget_id, part in zip((_HEADER_ID, *_BODY_IDS), parts, strict=True):
            self.query_one(f"#{widget_id}", Static).update(part)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("holders", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
