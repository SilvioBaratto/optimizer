"""The HOLD screen: what one ETF holds, and the way from a holding to its instrument.

``HoldView`` is an :class:`~fund.tui._views.etf_screen.EtfScreen`, so it follows the
linked ticker, stays on the fund it drew while a share is linked and says why it has
nothing to show. It adds one read, ``observe.instrument_holdings``, and the drawing of
the answer: a header with the snapshot's date and age, what the weights add up to and a
table of the holdings with a row cursor.

A holding is chosen with ``enter`` or a click. One that is a listing of the instrument
universe posts :class:`~fund.tui._views.open_instrument.OpenInstrument`, so the
workspace links it and shows its description; any other says it is not in the universe.

The text of every block is made by :mod:`fund.tui._views.hold_model`; this module only
puts it into widgets, keeps the cursor and lays the text out again when the panel
changes width. At module scope it imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.events import Resize
from textual.widgets import Static

from fund import observe
from fund.tui._views.cal_model import not_in_universe
from fund.tui._views.etf_screen import EtfScreen, fund_content
from fund.tui._views.hold_model import build_hold_text
from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.pick_list import PickList
from fund.tui._views.stored_text import layout_width, with_cursor
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from portopt_db.etf_views import HoldingsView
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["HoldView"]

_HEADER_ID = "hold-header"
_SUMMARY_ID = "hold-summary"
_LIST_ID = "hold-list"
_SCROLL_ID = "hold-scroll"
_FOOTNOTE_ID = "hold-footnote"
_CHOICE_ID = "hold-choice"


@dataclass(frozen=True)
class _Shown:
    """What the table was last drawn from, to draw it again."""

    symbol: str
    name: str | None
    holdings: HoldingsView


class HoldView(EtfScreen):
    """The holdings of the linked ETF, the largest first, with a row cursor.

    The up and down arrows move the cursor and ``enter`` or a click chooses a holding.
    The cursor stays where it is while the same fund is on screen and returns to the
    first row for another one.
    """

    BODY_SCROLL_ID = _SCROLL_ID
    what: ClassVar[str] = "holdings"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "cursor_up", "Previous holding", show=False),
        Binding("down", "cursor_down", "Next holding", show=False),
        Binding("enter", "choose", "Open", show=False),
    ]

    DEFAULT_CSS = f"""
    HoldView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    HoldView #{_SUMMARY_ID} {{ height: auto; }}
    HoldView #{_FOOTNOTE_ID} {{ height: auto; }}
    HoldView #{_CHOICE_ID} {{ height: auto; color: $warning; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._cursor = 0
        self._line_width = 0

    def compose_fund(self) -> ComposeResult:
        """Yield the header, the summary, the table and the two lines under it."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_SUMMARY_ID, markup=False)
        yield PickList(_SCROLL_ID, id=_LIST_ID)
        yield Static("", id=_FOOTNOTE_ID, markup=False)
        yield Static("", id=_CHOICE_ID, markup=False)

    def fetch(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[observe.EtfRead[HoldingsView]]:
        """Read the newest holdings of one listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The Yahoo symbol to read, spelled as stored.

        Returns:
            The holdings read; its content is ``None`` for a listing that is not an ETF
            or a fund with no holding stored.
        """
        return observe.instrument_holdings(session, symbol)

    def draw(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the holdings of a fund.

        Args:
            result: The read of the linked listing; its view holds the holdings.
        """
        holdings: HoldingsView = fund_content(result)
        if self._shown is None or self._shown.symbol != self.fund_symbol:
            self._cursor = 0
        self._cursor = min(self._cursor, len(holdings.rows) - 1)
        self._shown = _Shown(self.fund_symbol, result.name, holdings)
        self._say("")
        self._draw_table()

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw_table()

    def action_cursor_down(self) -> None:
        """Move the cursor to the next holding; it stops at the last one."""
        self._move_cursor(self._cursor + 1)

    def action_cursor_up(self) -> None:
        """Move the cursor to the previous holding; it stops at the first one."""
        self._move_cursor(self._cursor - 1)

    def action_choose(self) -> None:
        """Open the holding under the cursor, or say it is not in the universe."""
        if self._shown is None or not self.is_drawn:
            return
        holding = self._shown.holdings.rows[self._cursor]
        if holding.known:
            self.post_message(OpenInstrument(holding.symbol, self.view_key))
        else:
            self._say(not_in_universe(holding.symbol))

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked and choose it."""
        message.stop()
        if self._move_cursor(message.row):
            self.action_choose()

    def _move_cursor(self, row: int) -> bool:
        """Put the cursor on a row of the table on screen; say whether it could."""
        if self._shown is None or not self.is_drawn:
            return False
        if not 0 <= row < len(self._shown.holdings.rows):
            return False
        self._cursor = row
        self._say("")
        self._draw_table()
        return True

    def _draw_table(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        text = build_hold_text(
            shown.symbol, shown.name, shown.holdings, self._now(), self._line_width
        )
        self.query_one(f"#{_HEADER_ID}", Static).update(text.header)
        self.query_one(f"#{_SUMMARY_ID}", Static).update(text.summary)
        table = "\n".join(with_cursor(text.rows, self._cursor))
        self.query_one(f"#{_LIST_ID}", PickList).show(table, self._cursor)
        set_line(self.query_one(f"#{_FOOTNOTE_ID}", Static), text.footnote)

    def _say(self, sentence: str) -> None:
        set_line(self.query_one(f"#{_CHOICE_ID}", Static), sentence)
