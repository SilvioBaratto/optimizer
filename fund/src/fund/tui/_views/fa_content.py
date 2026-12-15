"""The content area of the FA screen: a header over the surface the mode needs.

:class:`FaContent` holds what is drawn under the chips and shows one surface at a time:
the grid of a statement or the valuation, the scrolling blocks of the estimates or the
earnings surprises, or one sentence for a mode with nothing to draw. The chart of the
grid's selected line item sits under the grid. The screen decides what to draw and this
widget draws it, so the screen holds no widget lookups and no display flags.

A paint carries a key (the symbol and what the chips chose): painting the same key again
is a reload and keeps the reader's row or scroll place, a new key starts at the top.

At module scope this imports Textual and the pure and widget modules of the screen, so
``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Any

from textual.containers import Vertical
from textual.widgets import Static

from fund.tui._views.fa_chart import LineItemChart
from fund.tui._views.fa_chart_model import plan_chart
from fund.tui._views.fa_forward import ForwardBody
from fund.tui._views.fa_grid import StatementGrid

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence

    from portopt_db.instrument_views import StatementTable
    from textual.app import ComposeResult

__all__ = ["CHART_ID", "FORWARD_ID", "GRID_ID", "HEADER_ID", "FaContent"]

HEADER_ID = "fa-header"
GRID_ID = "fa-grid"
FORWARD_ID = "fa-forward"
CHART_ID = "fa-chart"
_EMPTY_ID = "fa-empty"


class _Surface(Enum):
    """What the area shows under the header."""

    GRID = "grid"
    FORWARD = "forward"
    SENTENCE = "sentence"


class FaContent(Vertical):
    """The header, the grid, the forward blocks, the sentence and the chart of FA."""

    DEFAULT_CSS = f"""
    FaContent {{ height: 1fr; }}
    FaContent #{HEADER_ID} {{ height: auto; text-style: bold; }}
    FaContent #{_EMPTY_ID} {{ height: auto; }}
    FaContent #{GRID_ID} {{ height: 1fr; }}
    """

    def __init__(self, **kwargs: Any) -> None:
        """Build an area that shows the sentence surface until a paint says otherwise.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._grid = StatementGrid(id=GRID_ID)
        self._forward = ForwardBody(id=FORWARD_ID)
        self._dock = LineItemChart(id=CHART_ID)
        self._table: StatementTable | None = None
        self._header_for: Callable[[int | None], str] | None = None
        self._painted: Hashable | None = None

    def compose(self) -> ComposeResult:
        """Yield the header, the sentence, the grid, the forecast blocks, the chart."""
        yield Static("", id=HEADER_ID, markup=False)
        yield Static("", id=_EMPTY_ID, markup=False)
        yield self._grid
        yield self._forward
        yield self._dock

    @property
    def forward_shown(self) -> bool:
        """Whether the scrolling forward body is the surface on screen."""
        return self._forward.display

    @property
    def chart_active(self) -> bool:
        """Whether a chart or the sentence that stands in for it is on screen."""
        return self._dock.is_active

    @property
    def chart_has_focus(self) -> bool:
        """Whether the keyboard sits inside the chart."""
        return self._dock.has_focus_within

    def show_table(
        self,
        header: Callable[[int | None], str],
        table: StatementTable,
        width: int,
        key: Hashable,
    ) -> None:
        """Draw a statement or the valuation in the grid.

        Args:
            header: Builds the line above the grid from how many periods the grid
                drew (``None`` when it drew none); asked again whenever the grid is
                laid out for a new width, so the line never states a stale count.
            table: The stored table.
            width: Characters the grid may use, its scroll bar already taken off.
            key: What the table was made for; the same key as the last paint keeps the
                cursor on its row.
        """
        keep_place = key == self._painted
        self._painted = key
        self._table = table
        self._header_for = header
        self._grid.show(table, width, keep_place=keep_place)
        self._refresh_header()
        self._set_surface(_Surface.GRID)

    def show_forward(
        self, header: str, blocks: Sequence[Sequence[str]], key: Hashable
    ) -> None:
        """Draw the blocks of the estimates or the earnings surprises.

        Args:
            header: The pinned line above the blocks.
            blocks: The lines of each block.
            key: What the blocks were made for; a new key starts at the top and the same
                key as the last paint stays where the reader was.
        """
        restart = key != self._painted
        self._painted = key
        self._table = None
        self._header_for = None
        self._set_header(header)
        self._set_surface(_Surface.FORWARD)
        self._forward.show(blocks, restart=restart)

    def show_sentence(self, sentence: str) -> None:
        """Say why there is nothing to draw, in place of the grid and the blocks.

        Args:
            sentence: What to say.
        """
        self._painted = None
        self._table = None
        self._header_for = None
        self.query_one(f"#{_EMPTY_ID}", Static).update(sentence)
        self._grid.show(None, 0)
        self._set_surface(_Surface.SENTENCE)

    def fit(self, width: int, view_rows: int) -> None:
        """Lay the grid and the chart out again for the room the panel now has.

        Args:
            width: Characters the grid may use, its scroll bar already taken off.
            view_rows: The height of the FA panel in rows.
        """
        self._grid.fit(width)
        self._refresh_header()
        self._dock.refit(view_rows)

    def move_cursor(self, grid_action: str) -> None:
        """Move the grid's cursor with one of its own actions, if the grid is shown.

        Args:
            grid_action: Name of the ``DataTable`` action to run, such as
                ``"cursor_down"`` or ``"page_up"``.
        """
        if self._grid.display:
            getattr(self._grid, f"action_{grid_action}")()

    def chart_selected(self, view_rows: int) -> None:
        """Chart the grid's selected line item, or say why it cannot be drawn.

        Args:
            view_rows: The height of the FA panel in rows.
        """
        if self._table is None or not self._grid.display:
            return
        plan = plan_chart(self._grid.selected_row(), self._table, view_rows)
        self._dock.apply(plan, view_rows)

    def close_chart(self) -> None:
        """Remove the chart and the sentence that stands in for it."""
        self._dock.clear()

    def _set_header(self, header: str) -> None:
        self.query_one(f"#{HEADER_ID}", Static).update(header)

    def _refresh_header(self) -> None:
        if self._header_for is not None:
            self._set_header(self._header_for(self._grid.shown_periods))

    def _set_surface(self, surface: _Surface) -> None:
        self.query_one(f"#{HEADER_ID}").display = surface is not _Surface.SENTENCE
        self.query_one(f"#{_EMPTY_ID}").display = surface is _Surface.SENTENCE
        self._grid.display = surface is _Surface.GRID
        self._forward.display = surface is _Surface.FORWARD
