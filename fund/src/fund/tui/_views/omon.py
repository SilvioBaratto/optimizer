"""The OMON screen: one listing's stored options snapshot as a strike ladder per expiry.

``OmonView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. Its own read, ``observe.instrument_options``, brings the newest snapshot:
its date, the list of expiries with their contract counts and the contracts of the
nearest expiry only, so the first paint needs no second read. The screen draws a pinned
header (symbol, name, snapshot date with its stale flag and age), up to eight expiry
chips, a pager, the totals of the expiry on screen and the strike ladder, calls on the
left and puts on the right, which scrolls under its own heading; the heading carries the
unit of the prices over the strike column.

Choosing another expiry (``n``, ``p``, a chip key or a click) is a second read,
``observe.options_expiry``, run through the base's detail channel: a chain can hold
thousands of contracts over two dozen expiries, so only the expiry on screen is ever
loaded. The ladder stays on screen while the next expiry loads, an answer for an expiry
that is no longer the chosen one is dropped, and a failure is one line under the
controls that keeps the ladder. The pager line names the expiry whose contracts are on
screen whenever it is not the chosen one.

The text of every block is made by :mod:`fund.tui._views.omon_model`; this module only
puts it into widgets, keeps the chosen expiry and lays the text out again when the panel
changes width. At module scope it imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

from portopt_db.stored_views import OptionsExpiryView
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.omon_model import (
    EXPIRY_CHIPS,
    ExpiryKey,
    OmonState,
    chip_text,
    expiry_summary,
    ladder,
    nearest_index,
    options_header,
    pager_status,
    price_unit,
    selected_expiry,
    stored_contracts,
    summary_text,
)
from fund.tui._views.stored_text import layout_width
from fund.tui._views.table_widgets import set_line, toolbar_button

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

    from portopt_db.stored_views import ExpiryCount, OptionsView
    from sqlalchemy.orm import Session
    from textual.binding import BindingType

__all__ = ["OmonView"]

_HEADER_ID = "omon-header"
_EMPTY_ID = "omon-empty"
_MAIN_ID = "omon-main"
_CHIPS_ID = "omon-chips"
_CHIP_PREFIX = "omon-chip-"
_PAGER_ID = "omon-pager"
_PREVIOUS_ID = "omon-previous"
_NEXT_ID = "omon-next"
_STATUS_ID = "omon-status"
_SUMMARY_ID = "omon-summary"
_HEAD_ID = "omon-head"
_SCROLL_ID = "omon-scroll"
_ROWS_ID = "omon-rows"
# Eight chips of this label fit one row of a panel this wide; a narrower one lays them
# out in two.
_ONE_ROW_OF_CHIPS_WIDTH = 140
_NARROW_CHIP_COLUMNS = 4


@dataclass(frozen=True)
class _Shown:
    """What the screen was last drawn from, to draw it again at another width."""

    symbol: str
    name: str | None
    currency: str | None
    as_of: dt.date
    options: OptionsView


class OmonView(InstrumentView):
    """The options of the linked listing: one expiry's strike ladder at a time.

    The snapshot is read once for each symbol and again on ``Reload``; a new symbol or a
    reload returns to the nearest expiry. ``n`` and ``p`` (or ``Next`` and ``Previous``)
    move through all the expiries, keys ``1`` to ``8`` or a click pick one of the first
    eight, and the arrow, page, home and end keys scroll the ladder. A listing with no
    stored snapshot shows one sentence instead, and a delisted one shows the data it has
    under the base's delisted line.
    """

    BODY_SCROLL_ID = _SCROLL_ID
    DETAIL_WHAT = "the contracts of this expiry"

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("n", "next_expiry", "Next expiry", show=False),
        Binding("p", "previous_expiry", "Previous expiry", show=False),
        *(
            Binding(
                str(key), f"pick_expiry({key - 1})", f"Expiry chip {key}", show=False
            )
            for key in range(1, EXPIRY_CHIPS + 1)
        ),
    ]

    DEFAULT_CSS = f"""
    OmonView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    OmonView #{_EMPTY_ID} {{ height: auto; }}
    OmonView #{_MAIN_ID} {{ height: 1fr; }}
    OmonView #{_CHIPS_ID} {{
        layout: grid; grid-size: {_NARROW_CHIP_COLUMNS}; grid-rows: 1;
        grid-gutter: 0 1; height: auto;
    }}
    OmonView #{_CHIPS_ID} Button {{ width: 1fr; min-width: 0; }}
    OmonView #{_PAGER_ID} {{ height: 1; }}
    OmonView #{_PAGER_ID} Button {{ width: auto; min-width: 10; }}
    OmonView #{_STATUS_ID} {{ width: 1fr; padding: 0 1; }}
    OmonView #{_SUMMARY_ID} {{ height: auto; }}
    OmonView #{_HEAD_ID} {{ height: auto; }}
    OmonView #{_SCROLL_ID} {{ height: 1fr; min-height: 3; }}
    OmonView #{_SCROLL_ID} Static {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._shown: _Shown | None = None
        self._state = OmonState()
        # The expiry whose contracts are in the ladder, which lags the chosen one while
        # that is read and stays behind when its read failed.
        self._loaded: OptionsExpiryView | None = None
        self._line_width = 0

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no options and the screen's body."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        with Vertical(id=_MAIN_ID):
            with Horizontal(id=_CHIPS_ID):
                for position in range(EXPIRY_CHIPS):
                    yield toolbar_button("", f"{_CHIP_PREFIX}{position}")
            with Horizontal(id=_PAGER_ID):
                yield toolbar_button("Previous", _PREVIOUS_ID)
                yield toolbar_button("Next", _NEXT_ID)
                yield Static("", id=_STATUS_ID, markup=False)
            yield Static("", id=_SUMMARY_ID, markup=False)
            yield Static("", id=_HEAD_ID, markup=False)
            with VerticalScroll(id=_SCROLL_ID, can_focus=False):
                yield Static("", id=_ROWS_ID, markup=False)

    # --- the snapshot: the view's own read ----------------------------------------

    def read(
        self, session: Session, symbol: str
    ) -> observe.InstrumentRead[OptionsView]:
        """Read the newest options snapshot of the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The options read; its view is ``None`` for a listing with no snapshot.
        """
        return observe.instrument_options(session, symbol)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the snapshot of a listing at its nearest expiry, or say none is stored.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        options: OptionsView | None = result.view
        if options is None or options.as_of is None:
            self._shown = None
            self._loaded = None
            self.query_one(f"#{_EMPTY_ID}", Static).update(
                no_data("options", result.symbol)
            )
            self._set_main_shown(False)
            self._settle_body_scroll(None)
            return
        self._shown = _Shown(
            result.symbol,
            result.name,
            result.quote_currency,
            options.as_of,
            options,
        )
        self._loaded = options.first
        self._state = OmonState(nearest_index(options))
        self._set_main_shown(True)
        self._draw()
        self._settle_body_scroll(result.symbol)

    # --- the contracts of the chosen expiry: the detail read ----------------------

    def detail_key(self) -> Hashable | None:
        """Name the expiry to read, or ``None`` while the ladder already shows it."""
        shown = self._shown
        if shown is None:
            return None
        chosen = selected_expiry(shown.options.expiries, self._state)
        on_screen = None if self._loaded is None else self._loaded.expiry
        if chosen is None or chosen == on_screen:
            return None
        return ExpiryKey(shown.as_of, chosen)

    def read_detail(
        self, session: Session, symbol: str, key: Hashable
    ) -> observe.InstrumentRead[OptionsExpiryView]:
        """Read the contracts of one expiry of the snapshot on screen, on a worker.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.
            key: The :class:`ExpiryKey` that :meth:`detail_key` named.

        Returns:
            The expiry read; its view is ``None`` when no contract is stored for it.
        """
        expiry_key = cast("ExpiryKey", key)
        return observe.options_expiry(
            session, symbol, expiry_key.as_of, expiry_key.expiry
        )

    def paint_detail(self, key: Hashable, outcome: Any) -> None:
        """Draw the contracts that were read in place of the ones on screen.

        Args:
            key: The :class:`ExpiryKey` the read was for, which is the chosen expiry.
            outcome: What :meth:`read_detail` returned.
        """
        expiry_key = cast("ExpiryKey", key)
        view: OptionsExpiryView | None = outcome.view
        if view is None:
            # An expiry the database no longer holds is drawn as one with no contract.
            view = OptionsExpiryView(expiry_key.as_of, expiry_key.expiry, ())
        self._loaded = view
        self._draw_expiries()
        self._draw_ladder()
        body = self._body_scroll()
        if body is not None:
            body.scroll_home(animate=False)

    # --- the keys and the mouse ----------------------------------------------------

    def on_resize(self, event: Resize) -> None:
        """Lay the text out again when the panel changed enough to change the width."""
        if self._shown is None or layout_width(self.size.width) == self._line_width:
            return
        self._draw()

    def action_next_expiry(self) -> None:
        """Choose the next expiry; nothing happens on the last one."""
        if self._shown is not None:
            self._move_to(self._state.next(self._shown.options.expiries))

    def action_previous_expiry(self) -> None:
        """Choose the previous expiry; nothing happens on the first one."""
        if self._shown is not None:
            self._move_to(self._state.previous(self._shown.options.expiries))

    def action_pick_expiry(self, position: int) -> None:
        """Choose the expiry of a chip.

        Args:
            position: The zero-based chip. A chip the listing does not have is ignored.
        """
        shown = self._shown
        if shown is None or position >= min(len(shown.options.expiries), EXPIRY_CHIPS):
            return
        self._move_to(self._state.select(position, shown.options.expiries))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Choose an expiry by the chip or pager button that was pressed."""
        button_id = event.button.id or ""
        if button_id.startswith(_CHIP_PREFIX):
            event.stop()
            self.action_pick_expiry(int(button_id.removeprefix(_CHIP_PREFIX)))
        elif button_id in (_PREVIOUS_ID, _NEXT_ID):
            event.stop()
            if button_id == _NEXT_ID:
                self.action_next_expiry()
            else:
                self.action_previous_expiry()

    def _move_to(self, state: OmonState) -> None:
        if state == self._state:
            return
        self._state = state
        self._draw_expiries()
        self.detail_changed()

    # --- drawing -------------------------------------------------------------------

    def _draw(self) -> None:
        shown = self._shown
        if shown is None:
            return
        self._line_width = layout_width(self.size.width)
        header = options_header(
            shown.symbol, shown.name, shown.as_of, self._now(), self._line_width
        )
        self.query_one(f"#{_HEADER_ID}", Static).update(header)
        self._draw_expiries()
        self._draw_ladder()

    def _draw_expiries(self) -> None:
        shown = self._shown
        if shown is None:
            return
        expiries = shown.options.expiries
        chosen = self._state.expiry_index
        # A chip must keep its label whole, so a panel too narrow for one row gets two.
        wide = self.size.width >= _ONE_ROW_OF_CHIPS_WIDTH
        self.query_one(f"#{_CHIPS_ID}").styles.grid_size_columns = (
            EXPIRY_CHIPS if wide else _NARROW_CHIP_COLUMNS
        )
        for position in range(EXPIRY_CHIPS):
            button = self.query_one(f"#{_CHIP_PREFIX}{position}", Button)
            button.display = position < len(expiries)
            if button.display:
                picked = position == chosen
                day = expiries[position].expiry
                button.label = chip_text(position + 1, day, chosen=picked)
                button.variant = "primary" if picked else "default"
        self._draw_pager(expiries, chosen)

    def _draw_pager(self, expiries: Sequence[ExpiryCount], chosen: int) -> None:
        on_screen = None if self._loaded is None else self._loaded.expiry
        status = pager_status(expiries, chosen, on_screen)
        self.query_one(f"#{_STATUS_ID}", Static).update(status)
        self.query_one(f"#{_PREVIOUS_ID}", Button).disabled = chosen == 0
        self.query_one(f"#{_NEXT_ID}", Button).disabled = chosen >= len(expiries) - 1

    def _draw_ladder(self) -> None:
        shown = self._shown
        if shown is None:
            return
        contracts = () if self._loaded is None else self._loaded.contracts
        text = ladder(contracts, self._line_width, price_unit(shown.currency))
        summary = ""
        if self._loaded is not None and contracts:
            expiry = self._loaded.expiry
            summary = summary_text(
                expiry,
                expiry_summary(contracts),
                stored_contracts(shown.options.expiries, expiry),
                self._line_width,
            )
        set_line(self.query_one(f"#{_SUMMARY_ID}", Static), summary)
        set_line(self.query_one(f"#{_HEAD_ID}", Static), text.head)
        self.query_one(f"#{_ROWS_ID}", Static).update(text.rows)

    def _set_main_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_MAIN_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
