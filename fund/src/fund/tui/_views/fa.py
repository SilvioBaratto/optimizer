"""The FA screen: one listing's stored financials in a grid, forecasts and a chart.

``FaView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for something it has not read
are the base's. It adds the mode chips (``Income``, ``Balance``, ``Cash flow``,
``Valuation``, ``Estimates``, ``Surprises``; keys ``1`` to ``6``), the period chips
(``Annual`` and ``Quarterly``; keys ``y`` and ``m``) and a status line over the content,
so they stay on screen and usable while a read fails or a symbol is unknown, and under
them the :class:`~fund.tui._views.fa_content.FaContent` the chips choose a surface of: a
grid for a statement or the valuation, a scrolling body of blocks for the estimates or
the earnings surprises.

What the chips choose is :class:`~fund.tui._views.fa_model.FaState`; the cells are made
by :mod:`fund.tui._views.fa_layout`, the forward blocks by
:mod:`fund.tui._views.fa_forward_model`, and the reads by
:mod:`fund.tui._views.fa_reads`. ``g`` charts the grid's selected line item. A chip
whose group the listing does not store is greyed and its reason is on the status line.
At module scope this imports Textual, the stdlib, the pure modules and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

from portopt_db.instrument_views import PeriodKind
from textual.binding import Binding
from textual.css.query import NoMatches

from fund.tui._views.fa_chips import (
    MODE_PREFIX,
    MODES_ID,
    PERIOD_PREFIX,
    PERIODS_ID,
    STATUS_ID,
    compose_chips,
    refresh_chips,
)
from fund.tui._views.fa_content import FORWARD_ID, FaContent
from fund.tui._views.fa_forward_model import (
    build_estimates_text,
    build_surprises_text,
)
from fund.tui._views.fa_layout import SCROLLBAR_COLUMNS
from fund.tui._views.fa_model import (
    FORWARD_NOUNS,
    MODE_LABELS,
    MODE_ORDER,
    FaData,
    FaMode,
    FaState,
    mode_reasons,
    period_reasons,
)
from fund.tui._views.fa_reads import read_choice
from fund.tui._views.fa_text import header_line, missing_sentence
from fund.tui._views.instrument_text import no_data
from fund.tui._views.instrument_view import InstrumentView

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable

    from portopt_db.instrument_views import StatementSummary
    from sqlalchemy.orm import Session
    from textual.app import ComposeResult
    from textual.binding import BindingType
    from textual.events import Resize
    from textual.widgets import Button

    from fund import observe

__all__ = ["FaView"]

_CONTENT_ID = "fa-content"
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
# The same keys scroll the forward body while it is the surface on screen.
_SCROLL_KEYS = (
    ("up", "scroll_up", "Scroll up"),
    ("down", "scroll_down", "Scroll down"),
    ("pageup", "page_up", "Page up"),
    ("pagedown", "page_down", "Page down"),
    ("home", "scroll_home", "Top"),
    ("end", "scroll_end", "Bottom"),
)


class FaView(InstrumentView):
    """The financials of the linked listing: a statement, the valuation or a forecast.

    The chosen table is read once for each symbol, mode and period, and again on
    ``Reload``. Switching the mode or the period starts the read of the new choice at
    once, and an answer for a choice left behind is dropped. The grid fits the panel, so
    it never scrolls sideways; at 80 columns it is taller than the panel and its own
    cursor keys (the arrow, page, home and end keys) move through it. The estimates and
    the earnings surprises are blocks in a body that scrolls under the header with the
    same keys. A listing with nothing stored for the choice shows one sentence in place
    of the table, and a delisted one shows the data it has under the base's delisted
    line. ``g`` charts the selected line item of a statement or the valuation across the
    loaded periods and ``escape`` closes the chart.

    The keys are the digits, ``y``, ``m`` and ``g``: every letter the shell binds for
    itself (``a`` approve, ``q`` quit and the others of its table) is left to the shell,
    except ``g``, which the shell uses only on its Audit panel and which a view's own
    binding takes while the view has focus, as the table browser's does.

    Attributes:
        state: The mode and the period the chips have chosen.
    """

    BODY_SCROLL_ID = FORWARD_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        *(
            Binding(key, f"select_mode('{mode.value}')", MODE_LABELS[mode], show=False)
            for key, mode in zip(_MODE_KEYS, MODE_ORDER, strict=True)
        ),
        Binding("y", "select_period('annual')", "Annual", show=False),
        Binding("m", "select_period('quarterly')", "Quarterly", show=False),
        *(
            Binding(key, f"grid_cursor('{action}')", title, show=False)
            for key, action, title in _GRID_KEYS
        ),
        *(
            Binding(key, f"scroll_body('{action}')", title, show=False)
            for key, action, title in _SCROLL_KEYS
        ),
        Binding("g", "chart", "Chart", show=False),
        Binding("escape", "close_chart", "Close chart", show=False),
    ]

    DEFAULT_CSS = f"""
    FaView #{MODES_ID} {{ height: 1; }}
    FaView #{PERIODS_ID} {{ height: auto; min-height: 1; }}
    FaView #{MODES_ID} Button, FaView #{PERIODS_ID} Button {{
        width: auto;
        min-width: 1;
    }}
    FaView #{STATUS_ID} {{ width: 1fr; height: auto; padding: 0 1; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self.state = FaState()
        # The choice the read in flight was started for. The worker reads this, never
        # ``state``, which the chips may change while the read runs.
        self._dispatched = FaState()
        # What the listing on screen stores, which the chips are greyed from.
        self._overview: tuple[StatementSummary, ...] = ()
        # The statement groups come with the overview; whether a listing has estimates
        # or surprises only a read of that mode says, so the empty ones are noted here.
        self._forward_missing: set[FaMode] = set()

    def compose_controls(self) -> ComposeResult:
        """Yield the mode chips, the period chips and the status line."""
        yield from compose_chips()

    def compose_content(self) -> ComposeResult:
        """Yield the area the header, grid, forecasts and chart are drawn in."""
        yield FaContent(id=_CONTENT_ID)

    def on_mount(self) -> None:
        """Mark the chip of the choice the screen opens on."""
        self._refresh_controls()

    def read_key(self) -> Hashable:
        """Name the mode, and for a statement the period, the screen is on."""
        return self.state.read_key()

    def poll_task(self) -> tuple[Callable[[], Any], Callable[[Any], None]] | None:
        """Start a read for the choice now on screen, and read again if it moves on.

        Returns:
            The base's ``(read, apply)`` pair, or ``None`` when there is nothing new to
            read. ``apply`` also starts the next read when the chips chose something
            else while this one was out, so the last choice is always the one read.
        """
        # One read of a view is out at a time (the shell's ``_poll_inflight``), so the
        # worker cannot see this overwritten while it runs.
        self._dispatched = dataclasses.replace(self.state)
        task = super().poll_task()
        if task is None:
            return None
        read, apply = task

        def apply_then_catch_up(answer: Any) -> None:
            apply(answer)
            if (answer.symbol, answer.key) != (self.symbol, self.read_key()):
                self._read_soon()

        return read, apply_then_catch_up

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Read the dispatched choice and what else the listing stores, off the loop.

        It runs on a worker thread and reads the choice as it stood when the read was
        started, never the one the chips hold by now.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The read of the choice with its view replaced by a :class:`FaData`; see
            :func:`~fund.tui._views.fa_reads.read_choice`.
        """
        return read_choice(session, symbol, self._dispatched)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the table or blocks of the chosen mode, or the sentence for none.

        Args:
            result: The read of the symbol and choice now on screen; its status is
                ``OK``, ``DELISTED`` or ``NO_DATA``.
        """
        fa_read = result.view
        if not isinstance(fa_read, FaData):
            return
        self._overview = fa_read.overview
        # The rows the chart drew may be gone from the table this read brings.
        self._close_chart()
        if self.state.mode in FORWARD_NOUNS:
            self._paint_forward(result, fa_read)
        elif fa_read.table is None:
            sentence = missing_sentence(result.symbol, self.state, fa_read)
            self._content.show_sentence(sentence)
        else:
            self._paint_table(result.symbol, fa_read)
        self._refresh_controls()

    def set_ticker(self, symbol: str | None) -> None:
        """Point the screen at a listing, or at none, and drop what the last one stored.

        Args:
            symbol: The Yahoo symbol of the listing, or ``None`` for none.
        """
        previous = self.symbol
        super().set_ticker(symbol)
        if self.symbol != previous:
            self._overview = ()
            self._forward_missing.clear()
            self._close_chart()
            self._refresh_controls()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Give each key to the surface that is on screen.

        The cursor keys move the grid and the scroll keys the forward body, and only one
        of the two surfaces is shown at a time; ``escape`` is the screen's only while a
        chart or its sentence is open, so it reaches the shell otherwise.

        Args:
            action: Name of the action a key asks for.
            parameters: The action's parameters.

        Returns:
            Whether the action is available now.
        """
        if action in ("grid_cursor", "scroll_body", "close_chart"):
            return self._owns(action)
        return super().check_action(action, parameters)

    def on_resize(self, event: Resize) -> None:
        """Lay the grid out for the panel's new size and refit the chart."""
        self._content.fit(self._grid_width(), self.size.height)

    def action_reload(self) -> None:
        """Read again, and read a forward mode that was found empty afresh."""
        self._forward_missing.clear()
        self._refresh_controls()
        super().action_reload()

    def action_select_mode(self, mode: str) -> None:
        """Show a mode, unless the listing stores nothing for it.

        Args:
            mode: The value of a :class:`FaMode`.
        """
        chosen = FaMode(mode)
        greyed = mode_reasons(self._overview, self.state.period, self._forward_missing)
        if chosen in greyed:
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
        self._content.move_cursor(grid_action)

    def action_chart(self) -> None:
        """Chart the selected line item across every loaded period, or say why not."""
        self._content.chart_selected(self.size.height)

    def action_close_chart(self) -> None:
        """Close the chart, or the sentence that stands in for it."""
        self._close_chart()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Choose the mode or the period of the chip that was pressed."""
        chip = event.button.id or ""
        if chip.startswith(MODE_PREFIX):
            event.stop()
            self.action_select_mode(chip.removeprefix(MODE_PREFIX))
        elif chip.startswith(PERIOD_PREFIX):
            event.stop()
            self.action_select_period(chip.removeprefix(PERIOD_PREFIX))

    @property
    def _content(self) -> FaContent:
        return self.query_one(f"#{_CONTENT_ID}", FaContent)

    def _mounted_content(self) -> FaContent | None:
        # A key or a ticker change can arrive before the view has composed its content.
        try:
            return self._content
        except NoMatches:
            return None

    def _owns(self, action: str) -> bool:
        content = self._mounted_content()
        if content is None:
            return False
        if action == "close_chart":
            return content.chart_active
        return content.forward_shown is (action == "scroll_body")

    def _after_choice(self) -> None:
        # The grid on screen belongs to the choice just left, so the base says
        # "reading" at once instead of waiting for the next tick.
        self._close_chart()
        self._refresh_controls()
        self.refresh_view()
        self._read_soon()

    def _read_soon(self) -> None:
        # Deferred so the state change that asked for it is applied first; the shell's
        # in-flight guard keeps a view that is already reading from reading twice.
        self.call_later(self.shell._poll_visible_views)

    def _refresh_controls(self) -> None:
        refresh_chips(self, self.state, self._overview, self._forward_missing)

    def _close_chart(self) -> None:
        content = self._mounted_content()
        if content is None:
            return
        # A hidden chart must not keep the keyboard, or the keys of the screen go dead.
        if content.chart_has_focus:
            self.focus()
        content.close_chart()

    def _grid_width(self) -> int:
        return max(self.size.width - SCROLLBAR_COLUMNS, 0)

    def _paint_table(self, symbol: str, fa_read: FaData) -> None:
        if fa_read.table is None:
            return
        header = header_line(symbol, self.state, fa_read.table, self._now())
        key = (symbol, self.state.read_key())
        self._content.show_table(header, fa_read.table, self._grid_width(), key)

    def _paint_forward(
        self, result: observe.InstrumentRead[Any], fa_read: FaData
    ) -> None:
        mode = self.state.mode
        now = self._now()
        if mode is FaMode.ESTIMATES and fa_read.estimates is not None:
            text = build_estimates_text(
                result.symbol,
                result.name,
                fa_read.estimates,
                now,
                result.quote_currency,
            )
        elif mode is FaMode.SURPRISES and fa_read.surprises is not None:
            text = build_surprises_text(
                result.symbol, result.name, fa_read.surprises, now
            )
        else:
            self._forward_missing.add(mode)
            self._content.show_sentence(no_data(FORWARD_NOUNS[mode], result.symbol))
            return
        self._forward_missing.discard(mode)
        self._content.show_forward(
            text.header, text.blocks, (result.symbol, self.state.read_key())
        )
