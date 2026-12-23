"""The INS screen: one listing's stored insiders in a header, two blocks and a table.

``InsView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.instrument_insiders``, and the drawing of the
answer: a pinned header (symbol, name, update stamp with its stale flag and age) over a
scrolling body of the six-month summary, the roster and the transactions, which page 25
at a time through what was loaded.

The text of every block is made by :mod:`fund.tui._views.ins_model`; this module only
puts it into widgets, keeps the page and lays the text out again when the panel changes
width. At module scope it imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.ins_model import build_ins_text, transactions_page
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.list_paging import page_count
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from portopt_db.stored_views import InsidersView
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["InsView"]

_HEADER_ID = "ins-header"
_EMPTY_ID = "ins-empty"
_SCROLL_ID = "ins-scroll"
_SUMMARY_ID = "ins-summary"
_ROSTER_ID = "ins-roster"
_TRANSACTIONS_TITLE_ID = "ins-transactions-title"
_PAGER_ID = "ins-pager"
_PREVIOUS_ID = "ins-previous"
_NEXT_ID = "ins-next"
_STATUS_ID = "ins-status"
_TRANSACTIONS_ID = "ins-transactions"


@dataclass(frozen=True)
class _Shown:
    """What the body was last drawn from, to draw it again at another width."""

    symbol: str
    name: str | None
    insiders: InsidersView


class InsView(InstrumentView):
    """The insiders of the linked listing: what they hold, bought, sold and did.

    The insiders are read once for each symbol and again on ``Reload``. At 80 columns
    the body is taller than the panel, so it scrolls with the mouse wheel and the arrow,
    page, home and end keys; a new symbol starts at the top. The transactions show 25 to
    a page: ``n`` and ``p`` (or the ``Next`` and ``Previous`` buttons) move through the
    loaded transactions, and a new symbol or a reload returns to the first page. Insider
    names are text, not links. A listing with no stored insider shows one sentence
    instead of the blocks, and a delisted one shows the data it has under the base's
    delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("n", "next_page", "Next page", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
    ]

    DEFAULT_CSS = f"""
    InsView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    InsView #{_EMPTY_ID} {{ height: auto; }}
    InsView #{_SCROLL_ID} {{ height: 1fr; }}
    InsView #{_SCROLL_ID} Static {{ height: auto; }}
    InsView #{_PAGER_ID} {{ height: 1; }}
    InsView #{_PAGER_ID} Button {{ width: auto; min-width: 10; }}
    InsView #{_STATUS_ID} {{ width: 1fr; padding: 0 1; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._page = 0
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no insiders and the scrolling body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=_SUMMARY_ID, markup=False)
            yield Static("", id=_ROSTER_ID, markup=False)
            yield Static("", id=_TRANSACTIONS_TITLE_ID, markup=False)
            with Horizontal(id=_PAGER_ID):
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield Static("", id=_STATUS_ID, markup=False)
            yield Static("", id=_TRANSACTIONS_ID, markup=False)

    def read(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[InsidersView]:
        """Read the stored insiders of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The insiders read; its view is ``None`` for a listing with no summary, no
            roster and no transaction stored.
        """
        return observe.instrument_insiders(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the insiders of a listing, or say that none are stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        insiders: InsidersView | None = result.view
        if insiders is None:
            self._shown = None
            self._show_missing(result.symbol)
            self._settle_body_scroll(None)
            return
        self._shown = _Shown(result.symbol, result.name, insiders)
        self._page = 0
        self._set_blocks_shown(True)
        self._draw_blocks()
        self._settle_body_scroll(result.symbol)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw_blocks()

    def action_next_page(self) -> None:
        """Show the next 25 transactions; nothing happens on the last page."""
        self._turn_page(1)

    def action_previous_page(self) -> None:
        """Show the previous 25 transactions; nothing happens on the first page."""
        self._turn_page(-1)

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

    def _turn_page(self, step: int) -> None:
        shown = self._shown
        if shown is None:
            return
        pages = page_count(len(shown.insiders.transactions))
        if 0 <= self._page + step < pages:
            self._page += step
            self._draw_transactions(shown)
            # The layout is not final until the repaint, so the scroll waits for it.
            self.call_after_refresh(self._scroll_to_transactions)

    def _scroll_to_transactions(self) -> None:
        # At 80x24 the new page sits below the roster, so without this the key looks
        # dead.
        self.query_one(f"#{_SCROLL_ID}", VerticalScroll).scroll_to_widget(
            self.query_one(f"#{_TRANSACTIONS_TITLE_ID}", Static),
            animate=False,
            top=True,
        )

    def _draw_blocks(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        text = build_ins_text(
            shown.symbol, shown.insiders, self._now(), shown.name, self._line_width
        )
        for widget_id, part in (
            (_HEADER_ID, text.header),
            (_SUMMARY_ID, text.summary),
            (_ROSTER_ID, text.roster),
        ):
            self.query_one(f"#{widget_id}", Static).update(part)
        self._draw_transactions(shown)

    def _draw_transactions(self, shown: _Shown) -> None:
        page = transactions_page(
            shown.insiders, self._page, self._line_width, shown.symbol
        )
        self._page = page.page
        self.query_one(f"#{_TRANSACTIONS_TITLE_ID}", Static).update(page.title)
        self.query_one(f"#{_STATUS_ID}", Static).update(page.status)
        self.query_one(f"#{_TRANSACTIONS_ID}", Static).update(page.table)
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = page.page == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = page.page >= page.pages - 1
        self.query_one(f"#{_PAGER_ID}").display = bool(page.status)

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("insiders", symbol))
        self._set_blocks_shown(False)

    def _set_blocks_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_SCROLL_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
