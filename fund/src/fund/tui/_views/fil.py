"""The FIL screen: one listing's stored SEC filings as form chips and a paged table.

``FilView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.instrument_filings``, and the drawing of the
answer: a pinned header (symbol, name, update stamp with its stale flag and age), seven
chips (every form, then the six most frequent), a pager, the table of 25 filings with a
row cursor, and the selected filing's link as plain text.

The text of every block is made by :mod:`fund.tui._views.fil_model`; this module only
puts it into widgets, keeps what the user chose and lays the text out again when the
panel changes width. At module scope it imports Textual, the stdlib, the pure modules
and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.content import Content
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.fil_model import (
    CHIP_COUNT,
    FilingsPage,
    FilState,
    build_filings_page,
    chip_form,
    chip_text,
    filings_header,
)
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.pick_list import PickList
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from portopt_db.stored_views import FilingsView
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["FilView"]

_HEADER_ID = "fil-header"
_EMPTY_ID = "fil-empty"
_MAIN_ID = "fil-main"
_CHIPS_ID = "fil-chips"
_CHIP_PREFIX = "fil-chip-"
_TITLE_ID = "fil-title"
_PAGER_ID = "fil-pager"
_PREVIOUS_ID = "fil-previous"
_NEXT_ID = "fil-next"
_STATUS_ID = "fil-status"
_LIST_ID = "fil-list"
_SCROLL_ID = "fil-scroll"
_URL_ID = "fil-url"
# Seven chips fit one row of a panel this wide; a narrower one lays them out in two.
_ONE_ROW_OF_CHIPS_WIDTH = 110
_NARROW_CHIP_COLUMNS = 4
# A link is wrapped, so a long one is cut by the pane instead of pushing the table off.
_URL_LINES = 4


@dataclass(frozen=True)
class _Shown:
    """What the screen was last drawn from, to draw it again at another width."""

    symbol: str
    name: str | None
    filings: FilingsView


class FilView(InstrumentView):
    """The SEC filings of the linked listing: the newest first, by form, 25 to a page.

    The filings are read once for each symbol and again on ``Reload``. The keys ``1``
    to ``7`` (or a click on a chip) limit the table to one form or to all of them, ``n``
    and ``p`` (or ``Next`` and ``Previous``) turn the pages, and the arrow keys or a
    click move the row whose link is shown. The form filter applies to the filings that
    were loaded, the newest 200, and the chips carry the counts of the whole table. A
    new symbol or a reload returns to all forms, the first page and the first row. A
    listing with no stored filing shows one sentence instead, and a delisted one shows
    the data it has under the base's delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("n", "next_page", "Next page", show=False),
        Binding("p", "previous_page", "Previous page", show=False),
        Binding("up", "cursor_up", "Previous row", show=False),
        Binding("down", "cursor_down", "Next row", show=False),
        *(
            Binding(str(key), f"pick_form({key - 1})", f"Form chip {key}", show=False)
            for key in range(1, CHIP_COUNT + 1)
        ),
    ]

    DEFAULT_CSS = f"""
    FilView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    FilView #{_EMPTY_ID} {{ height: auto; }}
    FilView #{_MAIN_ID} {{ height: 1fr; }}
    FilView #{_CHIPS_ID} {{
        layout: grid; grid-size: {_NARROW_CHIP_COLUMNS}; grid-rows: 1;
        grid-gutter: 0 1; height: auto;
    }}
    FilView #{_CHIPS_ID} Button {{ width: 1fr; min-width: 0; }}
    FilView #{_TITLE_ID} {{ height: auto; }}
    FilView #{_PAGER_ID} {{ height: 1; }}
    FilView #{_PAGER_ID} Button {{ width: auto; min-width: 10; }}
    FilView #{_STATUS_ID} {{ width: 1fr; padding: 0 1; }}
    FilView #{_URL_ID} {{ height: auto; max-height: {_URL_LINES}; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._state = FilState()
        self._page: FilingsPage | None = None
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no filings and the screen's body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with Vertical(id=_MAIN_ID):
            with Horizontal(id=_CHIPS_ID):
                for position in range(CHIP_COUNT):
                    yield toolbar_button("", f"{_CHIP_PREFIX}{position}")
            yield Static("", id=_TITLE_ID, markup=False)
            with Horizontal(id=_PAGER_ID):
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield Static("", id=_STATUS_ID, markup=False)
            yield PickList(_SCROLL_ID, id=_LIST_ID)
            yield Static("", id=_URL_ID, markup=False)

    def read(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[FilingsView]:
        """Read the stored SEC filings of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The filings read; its view is ``None`` for a listing with no filing stored.
        """
        return observe.instrument_filings(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the filings of a listing, or say that none are stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        filings: FilingsView | None = result.view
        if filings is None:
            self._shown = None
            self._show_missing(result.symbol)
            self._settle_body_scroll(None)
            return
        self._shown = _Shown(result.symbol, result.name, filings)
        self._state = FilState()
        self._set_main_shown(True)
        self._draw()
        self._settle_body_scroll(result.symbol)

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw()

    def action_next_page(self) -> None:
        """Show the next 25 filings; nothing happens on the last page."""
        self._turn_page(1)

    def action_previous_page(self) -> None:
        """Show the previous 25 filings; nothing happens on the first page."""
        self._turn_page(-1)

    def action_cursor_down(self) -> None:
        """Move the cursor to the next row; it stops at the last row of the page."""
        self._move_cursor(1)

    def action_cursor_up(self) -> None:
        """Move the cursor to the previous row; it stops at the first row."""
        self._move_cursor(-1)

    def action_pick_form(self, position: int) -> None:
        """Limit the table to the form of a chip, or to every form for the first chip.

        Args:
            position: The zero-based chip. A chip the listing does not have is ignored.
        """
        page = self._page
        if self._shown is None or page is None or position >= len(page.forms):
            return
        self._state = self._state.select_form(chip_form(page, position))
        self._draw()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Turn the page or choose the form of the button that was pressed."""
        button_id = event.button.id or ""
        if button_id.startswith(_CHIP_PREFIX):
            event.stop()
            self.action_pick_form(int(button_id.removeprefix(_CHIP_PREFIX)))
        elif button_id in (_PREVIOUS_ID, _NEXT_ID):
            event.stop()
            self._turn_page(1 if button_id == _NEXT_ID else -1)

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked."""
        message.stop()
        page = self._page
        if self._shown is None or page is None or not 0 <= message.row < page.rows:
            return
        self._state = self._state.with_row(message.row)
        self._draw()

    def _turn_page(self, step: int) -> None:
        page = self._page
        if self._shown is None or page is None:
            return
        if 0 <= page.page + step < page.pages:
            self._state = self._state.with_page(page.page + step)
            self._draw()

    def _move_cursor(self, step: int) -> None:
        page = self._page
        if self._shown is None or page is None:
            return
        if 0 <= page.row + step < page.rows:
            self._state = self._state.with_row(page.row + step)
            self._draw()

    def _draw(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        page = build_filings_page(shown.filings, self._state, self._line_width)
        self._page = page
        self._state = FilState(self._state.form, page.page, page.row)
        header = filings_header(
            shown.symbol, shown.filings, self._now(), shown.name, self._line_width
        )
        self.query_one(f"#{_HEADER_ID}", Static).update(header)
        self.query_one(f"#{_TITLE_ID}", Static).update(page.title)
        self.query_one(f"#{_LIST_ID}", PickList).show(page.table, page.row)
        set_line(self.query_one(f"#{_URL_ID}", Static), page.selected_url)
        self._draw_pager(page)
        self._draw_chips(page)

    def _draw_pager(self, page: FilingsPage) -> None:
        self.query_one(f"#{_STATUS_ID}", Static).update(page.status)
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = page.page == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = page.page >= page.pages - 1
        self.query_one(f"#{_PAGER_ID}").display = bool(page.status)

    def _draw_chips(self, page: FilingsPage) -> None:
        # A chip must keep its label whole, so a panel too narrow for one row gets two.
        wide = self.size.width >= _ONE_ROW_OF_CHIPS_WIDTH
        self.query_one(f"#{_CHIPS_ID}").styles.grid_size_columns = (
            CHIP_COUNT if wide else _NARROW_CHIP_COLUMNS
        )
        for position in range(CHIP_COUNT):
            button = self.query_one(f"#{_CHIP_PREFIX}{position}", Button)
            button.display = position < len(page.forms)
            if not button.display:
                continue
            form, count = page.forms[position]
            chosen = chip_form(page, position) == self._state.form
            # Content, not a string: Button parses a string as markup, and a stored form
            # type can hold brackets that raise an error or attach an action.
            button.label = Content(chip_text(position + 1, form, count, chosen=chosen))
            button.variant = "primary" if chosen else "default"

    def _show_missing(self, symbol: str) -> None:
        self.query_one(f"#{_EMPTY_ID}", Static).update(no_data("SEC filings", symbol))
        self._set_main_shown(False)

    def _set_main_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_MAIN_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
