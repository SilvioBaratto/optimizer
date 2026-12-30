"""The LIST screen: one row for each name of a saved list, the holdings or a candidate.

Each name is described from its own history, so a young one shortens no other and there
is nothing to leave out. A row cursor picks a name and ``enter``, or a click, opens the
instrument. The keys that change a saved list are those of
:class:`~fund.tui._views.list_editing.ListEditingView`.

At module scope this imports Textual, the stdlib and pure or light modules; the figures
are computed by a module imported on the worker thread.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, cast

from textual.binding import Binding
from textual.widgets import Static

from fund.tui._views.analysis_reads import answering
from fund.tui._views.cal_model import not_in_universe
from fund.tui._views.list_editing import ListEditingView
from fund.tui._views.list_model import (
    LIST_NOTES,
    list_header_lines,
    list_sentence,
    list_table,
)
from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.pick_list import PickList
from fund.tui._views.stored_text import CURSOR_WIDTH, layout_width, with_cursor
from fund.tui._views.table_widgets import set_line

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual.app import ComposeResult
    from textual.binding import BindingType

    from fund.lab_types import LabBook, LabSource, ListRow
    from fund.tui._views.analysis_reads import FiguresKey
    from fund.tui._views.instrument_detail import DetailAnswer, DetailIdentity

__all__ = ["InstrumentListView"]

_LIST_ID = "list-rows"
_SCROLL_ID = "list-scroll"
_FOOTNOTE_ID = "list-footnote"
_CHOICE_ID = "list-choice"


class InstrumentListView(ListEditingView):
    """The names of the source with their dates, gaps, return and volatility.

    ``up`` and ``down`` move the cursor and ``enter``, or a click on a row, opens the
    name under it.
    """

    BODY_SCROLL_ID: ClassVar[str | None] = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "cursor_up", "Up", show=False),
        Binding("down", "cursor_down", "Down", show=False),
        Binding("enter", "open_row", "Open", show=False),
    ]

    DEFAULT_CSS = f"""
    InstrumentListView #{_FOOTNOTE_ID} {{ height: auto; color: $text-muted; }}
    InstrumentListView #{_CHOICE_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._rows: tuple[ListRow, ...] = ()
        self._unlisted: frozenset[str] = frozenset()
        self._drawn_source: LabSource | None = None
        self._cursor = 0

    def compose_body(self) -> ComposeResult:
        """Yield the table, what its columns mean and the line about a choice."""
        yield PickList(_SCROLL_ID, id=_LIST_ID)
        yield Static(LIST_NOTES, id=_FOOTNOTE_ID, markup=False)
        yield Static("", id=_CHOICE_ID, markup=False)

    # --- the frame's computation and words ------------------------------------------

    def compute(
        self, request: int, identity: DetailIdentity, book: LabBook
    ) -> Callable[[], DetailAnswer]:
        """Build the computation of one row for each name.

        Args:
            request: The number to stamp on the answer.
            identity: What the computation is for.
            book: What was read about the source.

        Returns:
            A function that never raises; its answer's outcome is the rows or the
            exception.
        """
        window = cast("FiguresKey", identity.detail_key).window

        def work() -> tuple[ListRow, ...]:
            # pandas is loaded here, so that importing the cockpit stays light.
            from fund.lab_measures import list_rows
            from fund.periods import periods_per_year

            periods = periods_per_year(book.prices.index)
            return list_rows(book, window=window, periods=periods)

        return answering(request, identity, work)

    def header_lines(self, read: Any, analysis: Any) -> Sequence[str]:
        """Date the prices and say that each name uses its own history."""
        return list_header_lines(read.book, today=self._today(), option=read.option)

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        """Say that a source has no names."""
        return list_sentence(book)

    def dropped_names(self) -> frozenset[str]:
        """Return none: a name left out on another screen is still listed here."""
        return frozenset()

    def limiters(self, analysis: Any) -> tuple[str, ...]:
        """Return none: no name shortens another's history."""
        return ()

    def can_draw(self, analysis: Any) -> bool:
        """Show the table only when the source has a name."""
        return bool(analysis)

    def draw_body(self, analysis: Any, book: Any) -> None:
        """Draw the rows, keeping the cursor while the source is the same.

        Args:
            analysis: One row for each name.
            book: What the rows were computed from.
        """
        names_changed = [row.ticker for row in analysis] != [
            row.ticker for row in self._rows
        ]
        if book.source != self._drawn_source:
            self._drawn_source, self._cursor = book.source, 0
            names_changed = True
        # The line about a chosen row may name one that is no longer listed.
        if names_changed:
            self._say("")
        self._rows, self._unlisted = analysis, book.unlisted
        self._cursor = min(self._cursor, len(self._rows) - 1)
        self._draw_rows()

    # --- keys and clicks ------------------------------------------------------------

    def action_cursor_down(self) -> None:
        """Move the cursor to the next name; it stops at the last one."""
        self._move_cursor(self._cursor + 1)

    def action_cursor_up(self) -> None:
        """Move the cursor to the previous name; it stops at the first one."""
        self._move_cursor(self._cursor - 1)

    def cursor_ticker(self) -> str | None:
        """Return the instrument of the row under the cursor, ``None`` without one."""
        if not self._rows or not self.body_shown:
            return None
        return self._rows[self._cursor].ticker

    def action_open_row(self) -> None:
        """Open the name under the cursor, or say it is not in the universe."""
        ticker = self.cursor_ticker()
        if ticker is None:
            return
        if ticker in self._unlisted:
            self._say(not_in_universe(ticker))
        else:
            self.post_message(OpenInstrument(ticker, self.view_key))

    def on_pick_list_clicked(self, message: PickList.Clicked) -> None:
        """Move the cursor to the row that was clicked and open it."""
        message.stop()
        if self._move_cursor(message.row):
            self.action_open_row()

    def _move_cursor(self, row: int) -> bool:
        """Put the cursor on a row on screen; say whether it could."""
        if not self.body_shown or not 0 <= row < len(self._rows):
            return False
        self._cursor = row
        self._say("")
        self._draw_rows()
        return True

    def _draw_rows(self) -> None:
        width = layout_width(self.size.width) - CURSOR_WIDTH
        table = "\n".join(with_cursor(list_table(self._rows, width), self._cursor))
        self.query_one(f"#{_LIST_ID}", PickList).show(table, self._cursor)

    def _say(self, sentence: str) -> None:
        set_line(self.query_one(f"#{_CHOICE_ID}", Static), sentence)
