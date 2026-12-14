"""The FA screen: one listing's stored statements and valuation in a grid.

``FaView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for something it has not read
are the base's. It adds the mode chips (``Income``, ``Balance``, ``Cash flow``,
``Valuation``, ``Estimates``, ``Surprises``; keys ``1`` to ``6``), the period chips
(``Annual`` and ``Quarterly``; keys ``a`` and ``q``) and a status line over the content,
so they stay on screen and usable while a read fails or a symbol is unknown, and under
them a header and a grid of the statement the chips choose.

What the chips choose is :class:`~fund.tui._views.fa_model.FaState`; the cells are made
by :mod:`fund.tui._views.fa_layout` and drawn by
:class:`~fund.tui._views.fa_grid.StatementGrid`. A chip whose group the listing does not
store is greyed and its reason is on the status line. At module scope this imports
Textual, the stdlib, the pure modules and the agent-stack-free ``fund.observe``, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

from portopt_db.instrument_views import PeriodKind
from textual.binding import Binding
from textual.containers import Horizontal
from textual.events import Resize
from textual.widgets import Button, Static

from fund import observe
from fund.tui._views.fa_grid import StatementGrid
from fund.tui._views.fa_layout import SCROLLBAR_COLUMNS
from fund.tui._views.fa_model import (
    CHOOSABLE_PERIODS,
    MODE_LABELS,
    MODE_ORDER,
    PERIOD_LABELS,
    FaData,
    FaMode,
    FaState,
    mode_reasons,
    period_reasons,
    status_line,
)
from fund.tui._views.fa_text import header_line, missing_sentence
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from collections.abc import Hashable

    from portopt_db.instrument_views import StatementSummary
    from sqlalchemy.orm import Session
    from textual.app import ComposeResult
    from textual.binding import BindingType

__all__ = ["FaView"]

_MODES_ID = "fa-modes"
_PERIODS_ID = "fa-periods"
_STATUS_ID = "fa-status"
_HEADER_ID = "fa-header"
_EMPTY_ID = "fa-empty"
_GRID_ID = "fa-grid"
_MODE_PREFIX = "fa-mode-"
_PERIOD_PREFIX = "fa-period-"
_MODE_KEYS = "123456"
# What each cursor key asks of the grid. Home and end are the first and last row: the
# table's own home and end move across the columns.
_GRID_KEYS = (
    ("up", "cursor_up", "Row up"),
    ("down", "cursor_down", "Row down"),
    ("pageup", "page_up", "Page up"),
    ("pagedown", "page_down", "Page down"),
    ("home", "scroll_top", "First row"),
    ("end", "scroll_bottom", "Last row"),
)
_CHOSEN = "●"
_LOADING = "loading"


def _chip_label(label: str, *, chosen: bool) -> str:
    # A chosen chip is marked in its text too, so the choice never rests on colour. The
    # other chips keep room for the mark: a button sized to its label keeps the width of
    # the label it was measured with, and one that grows would clip its own name.
    return f"{_CHOSEN if chosen else ' '} {label}"


class FaView(InstrumentView):
    """The financials of the linked listing: a statement, the valuation or a forecast.

    The chosen statement is read once for each symbol, mode and period, and again on
    ``Reload``. Switching the mode or the period reads the new choice on the next poll
    tick, and an answer for a choice left behind is dropped. The grid fits the panel, so
    it never scrolls sideways; at 80 columns it is taller than the panel and its own
    cursor keys (the arrow, page, home and end keys) move through it. A listing with
    nothing stored for the choice shows one sentence in place of the grid, and a
    delisted one shows the data it has under the base's delisted line.

    Attributes:
        state: The mode and the period the chips have chosen.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        *(
            Binding(key, f"select_mode('{mode.value}')", MODE_LABELS[mode], show=False)
            for key, mode in zip(_MODE_KEYS, MODE_ORDER, strict=True)
        ),
        Binding("a", "select_period('annual')", "Annual", show=False),
        Binding("q", "select_period('quarterly')", "Quarterly", show=False),
        *(
            Binding(key, f"grid_cursor('{action}')", title, show=False)
            for key, action, title in _GRID_KEYS
        ),
    ]

    DEFAULT_CSS = f"""
    FaView #{_MODES_ID} {{ height: 1; }}
    FaView #{_PERIODS_ID} {{ height: auto; min-height: 1; }}
    FaView #{_MODES_ID} Button, FaView #{_PERIODS_ID} Button {{
        width: auto;
        min-width: 1;
    }}
    FaView #{_STATUS_ID} {{ width: 1fr; height: auto; padding: 0 1; }}
    FaView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    FaView #{_EMPTY_ID} {{ height: auto; }}
    FaView #{_GRID_ID} {{ height: 1fr; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.state = FaState()
        # What the listing on screen stores, which the chips are greyed from.
        self._overview: tuple[StatementSummary, ...] = ()
        # What the grid was last drawn for: only a repaint of it keeps the reader's row.
        self._painted: tuple[str, Hashable] | None = None

    def compose_controls(self) -> ComposeResult:
        """Yield the mode chips, the period chips and the status line."""
        with Horizontal(id=_MODES_ID):
            for mode in MODE_ORDER:
                yield toolbar_button(
                    _chip_label(MODE_LABELS[mode], chosen=False),
                    f"{_MODE_PREFIX}{mode.value}",
                )
        with Horizontal(id=_PERIODS_ID):
            for period in CHOOSABLE_PERIODS:
                yield toolbar_button(
                    _chip_label(PERIOD_LABELS[period], chosen=False),
                    f"{_PERIOD_PREFIX}{period.value}",
                )
            yield Static("", id=_STATUS_ID, markup=False)

    def compose_content(self) -> ComposeResult:
        """Yield the header, the sentence for no grid and the grid."""
        yield Static("", id=_HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        yield StatementGrid(id=_GRID_ID)

    def on_mount(self) -> None:
        """Mark the chip of the choice the screen opens on."""
        self._refresh_controls()

    def read_key(self) -> Hashable:
        """Name the mode, and for a statement the period, the screen is on."""
        return self.state.read_key()

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read the chosen statement and what else the listing stores, off the loop.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The statement read with its view replaced by a :class:`FaData` that adds
            the stored groups and, for a listing with none, its instrument type. For a
            mode that reads no statement it is the stored groups alone. An unknown
            symbol comes back as it is, with no view.
        """
        args = self.state.statement_args()
        overview = observe.statement_overview(session, symbol)
        if overview.status is observe.InstrumentStatus.NO_INSTRUMENT:
            return overview
        statement: observe.InstrumentRead[Any] = overview
        if args is not None:
            statement = observe.instrument_statement(session, symbol, *args)
        stored = overview.view or ()
        data = FaData(
            table=None if args is None else statement.view,
            overview=stored,
            instrument_type=None if stored else self._instrument_type(session, symbol),
        )
        return dataclasses.replace(statement, view=data)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the grid of the chosen statement, or the sentence that stands in for it.

        Args:
            result: The read of the symbol and choice now on screen; its status is
                ``OK``, ``DELISTED`` or ``NO_DATA``.
        """
        data = result.view
        if not isinstance(data, FaData):
            return
        self._overview = data.overview
        self._refresh_controls()
        if self.state.statement_args() is None:
            self._show_sentence(_LOADING)
        elif data.table is None:
            self._show_sentence(missing_sentence(result.symbol, self.state, data))
        else:
            self._show_table(result.symbol, data)

    def set_ticker(self, symbol: str | None) -> None:
        """Point the screen at a listing, or at none, and drop what the last one stored.

        Args:
            symbol: The Yahoo symbol of the listing, or ``None`` for none.
        """
        previous = self.symbol
        super().set_ticker(symbol)
        if self.symbol != previous:
            self._overview = ()
            self._refresh_controls()

    def on_resize(self, event: Resize) -> None:
        """Lay the grid out again for the width the panel now has."""
        self.query_one(f"#{_GRID_ID}", StatementGrid).fit(self._grid_width())

    def action_select_mode(self, mode: str) -> None:
        """Show a mode, unless the listing stores nothing for it.

        Args:
            mode: The value of a :class:`FaMode`.
        """
        chosen = FaMode(mode)
        if chosen in mode_reasons(self._overview, self.state.period):
            return
        self.state.select_mode(chosen)
        self._after_choice()

    def action_select_period(self, period: str) -> None:
        """Show annual or quarterly columns, unless the choice has none to show.

        Args:
            period: The value of ``PeriodKind.ANNUAL`` or ``PeriodKind.QUARTERLY``.
        """
        chosen = PeriodKind(period)
        if chosen in period_reasons(self._overview, self.state.mode):
            return
        if self.state.select_period(chosen):
            self._after_choice()

    def action_grid_cursor(self, grid_action: str) -> None:
        """Move the grid's cursor with one of its own actions.

        Args:
            grid_action: Name of the ``DataTable`` action to run, such as
                ``"cursor_down"`` or ``"page_up"``.
        """
        grid = self.query_one(f"#{_GRID_ID}", StatementGrid)
        if grid.display:
            getattr(grid, f"action_{grid_action}")()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Choose the mode or the period of the chip that was pressed."""
        chip = event.button.id or ""
        if chip.startswith(_MODE_PREFIX):
            event.stop()
            self.action_select_mode(chip.removeprefix(_MODE_PREFIX))
        elif chip.startswith(_PERIOD_PREFIX):
            event.stop()
            self.action_select_period(chip.removeprefix(_PERIOD_PREFIX))

    def _instrument_type(self, session: Session, symbol: str) -> str | None:
        profile = observe.instrument_profile(session, symbol)
        return None if profile.view is None else profile.view.instrument_type

    def _after_choice(self) -> None:
        # The grid on screen belongs to the choice just left, so the base says
        # "reading" at once instead of waiting for the next tick.
        self._refresh_controls()
        self.refresh_view()

    def _refresh_controls(self) -> None:
        """Grey the chips the listing cannot answer and mark the ones chosen."""
        state = self.state
        greyed_modes = mode_reasons(self._overview, state.period)
        greyed_periods = (
            period_reasons(self._overview, state.mode) if state.has_period() else {}
        )
        for mode in MODE_ORDER:
            self._set_chip(
                f"{_MODE_PREFIX}{mode.value}",
                MODE_LABELS[mode],
                chosen=mode is state.mode,
                greyed=mode in greyed_modes,
            )
        for period in CHOOSABLE_PERIODS:
            self._set_chip(
                f"{_PERIOD_PREFIX}{period.value}",
                PERIOD_LABELS[period],
                chosen=state.has_period() and period is state.period,
                greyed=not state.has_period() or period in greyed_periods,
            )
        self.query_one(f"#{_STATUS_ID}", Static).update(
            status_line(self._overview, state)
        )

    def _set_chip(
        self, chip_id: str, label: str, *, chosen: bool, greyed: bool
    ) -> None:
        chip = self.query_one(f"#{chip_id}", Button)
        chip.label = _chip_label(label, chosen=chosen)
        chip.variant = "primary" if chosen else "default"
        chip.disabled = greyed

    def _show_table(self, symbol: str, data: FaData) -> None:
        identity = (symbol, self.state.read_key())
        keep_place = identity == self._painted
        self._painted = identity
        header = header_line(symbol, self.state, data.table, self._now())
        self.query_one(f"#{_HEADER_ID}", Static).update(header)
        self.query_one(f"#{_GRID_ID}", StatementGrid).show(
            data.table, self._grid_width(), keep_place=keep_place
        )
        self._set_grid_shown(True)

    def _show_sentence(self, sentence: str) -> None:
        self._painted = None
        self.query_one(f"#{_EMPTY_ID}", Static).update(sentence)
        self.query_one(f"#{_GRID_ID}", StatementGrid).show(None, 0)
        self._set_grid_shown(False)

    def _grid_width(self) -> int:
        return max(self.size.width - SCROLLBAR_COLUMNS, 0)

    def _set_grid_shown(self, shown: bool) -> None:
        self.query_one(f"#{_HEADER_ID}").display = shown
        self.query_one(f"#{_GRID_ID}").display = shown
        self.query_one(f"#{_EMPTY_ID}").display = not shown
