"""The SEC screen: a hub with one row for each instrument screen.

``SecView`` is an :class:`~fund.tui._views.instrument_view.InstrumentView`, so the
sentences for no link, an unknown symbol, a delisted listing and a failed read, the
``Reload`` control and the rule that a read starts only for a symbol it has not read are
the base's. It adds one read, ``observe.security_summary``, and the drawing of the
answer: a header (symbol and name) over one row for each key of ``ROW_KEYS`` (``GP``,
``DES``, ``FA``, ``ANR``, ``HDS``, ``INS``, ``OMON``, ``FIL``, ``N`` and ``EVT``, and
for a fund ``HOLD`` and ``MIX``), each saying what is stored for that screen and how
fresh it is. The rows of a fund are hidden for any other listing.

A row is a target: the up and down arrows move a ``▸`` cursor, and ``enter`` or a click
posts :class:`SecView.Selected`. The view never reaches the workspace itself; the
workspace handles the message and opens the function. The rows sit in the base's
scrolling body, so on a short terminal the cursor keeps its row in view and the page
keys, ``home`` and ``end`` scroll the rest into sight.

The text of every row is made by :mod:`fund.tui._views.sec_model`; this module only puts
it into widgets. At module scope it imports Textual, Rich, the stdlib, the pure modules
and the agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Static

from fund import observe
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.sec_model import (
    ROW_KEYS,
    SecData,
    SecRow,
    build_sec_header,
    build_sec_rows,
    row_label,
    wrap_row,
)

if TYPE_CHECKING:
    from portopt_db.instrument_views import SecuritySummary
    from rich.console import Console, ConsoleOptions, RenderResult
    from sqlalchemy.orm import Session

__all__ = ["HUB_KEY", "SecView"]

HUB_KEY = "sec"
_HEADER_ID = "sec-header"
_ROWS_ID = "sec-rows"
_ROW_ID_PREFIX = "sec-row-"
_POSITION_BY_ROW_ID = {
    f"{_ROW_ID_PREFIX}{key}": position for position, key in enumerate(ROW_KEYS)
}


def _row_widget_id(key: str) -> str:
    return f"{_ROW_ID_PREFIX}{key}"


class _RowLines:
    """A row as Rich draws it: the label, and the text wrapped under itself.

    The width is only known when Rich draws, so the wrapping is done here and not when
    the row is built. A general-purpose wrapper would break inside ``age 4 h``.
    """

    def __init__(self, row: SecRow, selected: bool) -> None:
        self._row = row
        self._label = row_label(row, selected)

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        indent = " " * len(self._label)
        lines = wrap_row(self._row, options.max_width - len(self._label))
        shown = [f"{indent}{line}" for line in lines]
        shown[0] = f"{self._label}{lines[0]}"
        # A ``Text`` object, never a string, so a stored text is not read as markup.
        yield Text("\n".join(shown))


class SecView(InstrumentView):
    """What is stored for the linked listing, one row for each screen that opens it.

    The summary is read once for each symbol and again on ``Reload``. A listing with
    nothing stored still shows every row, each saying so. Opening a function is the
    workspace's job: a chosen row posts :class:`Selected` and nothing more.

    Attributes:
        selected_key: The function key of the row the cursor is on, or ``None`` before
            the first answer is drawn.
    """

    BODY_SCROLL_ID = _ROWS_ID

    class Selected(Message):
        """The user chose a row of the hub, by ``enter`` or by a click.

        Attributes:
            key: The function the row opens, one of ``ROW_KEYS``.
            hub: The key of the hub that posted it, so the workspace can place the
                function beside it.
        """

        def __init__(self, key: str, hub: str = HUB_KEY) -> None:
            super().__init__()
            self.key = key
            self.hub = hub

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "select_previous", "Previous row", show=False),
        Binding("down", "select_next", "Next row", show=False),
        Binding("enter", "open_row", "Open", show=False),
    ]

    DEFAULT_CSS = f"""
    SecView #{_HEADER_ID} {{ height: auto; text-style: bold; }}
    SecView #{_ROWS_ID} {{ height: 1fr; }}
    SecView #{_ROWS_ID} Static {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._rows: tuple[SecRow, ...] = ()
        self._selected = 0
        # Rows are choosable only for the listing they were drawn for: the base hides
        # them once another symbol is linked, and a key must not open from them.
        self._drawn_for: str | None = None

    @property
    def selected_key(self) -> str | None:
        """The function key of the row the cursor is on, or ``None`` with no rows."""
        return self._rows[self._selected].key if self._rows else None

    def compose_content(self) -> ComposeResult:
        """Yield the header and, in a scrolling body, one line for each row."""
        yield Static("", id=_HEADER_ID, markup=False)
        with VerticalScroll(id=_ROWS_ID, can_focus=False):
            for key in ROW_KEYS:
                yield Static("", id=_row_widget_id(key), markup=False)

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[SecData]:
        """Read what is stored for the linked listing, on a worker thread.

        Args:
            session: A short read-only session, rolled back by the caller.
            symbol: The linked symbol, exactly as handed over.

        Returns:
            The summary read with its view replaced by a :class:`SecData`, which holds
            the instrument type too when the listing stores no statement group; the view
            is ``None`` for a listing with nothing stored.
        """
        answer: observe.InstrumentRead[Any] = observe.security_summary(session, symbol)
        summary = answer.view
        if summary is None:
            return answer
        sec_read = SecData(summary, _type_to_tell_a_fund(session, symbol, summary))
        return dataclasses.replace(answer, view=sec_read)

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw the header and the rows of a listing.

        Args:
            result: The read of the symbol on screen; its status is ``OK``, ``DELISTED``
                or ``NO_DATA``.
        """
        sec_read = result.view if isinstance(result.view, SecData) else None
        summary = None if sec_read is None else sec_read.summary
        instrument_type = None if sec_read is None else sec_read.instrument_type
        self._rows = build_sec_rows(instrument_type, summary, self._now())
        # A share has fewer rows than the fund that may have held the cursor.
        self._selected = min(self._selected, len(self._rows) - 1)
        self._drawn_for = result.symbol
        header = self.query_one(f"#{_HEADER_ID}", Static)
        header.update(build_sec_header(result.symbol, result.name))
        self._draw_rows()

    def action_select_previous(self) -> None:
        """Move the cursor to the row above, stopping at the first."""
        self._move_cursor(-1)

    def action_select_next(self) -> None:
        """Move the cursor to the row below, stopping at the last."""
        self._move_cursor(1)

    def action_open_row(self) -> None:
        """Choose the row the cursor is on."""
        self._choose(self._selected)

    def on_click(self, event: events.Click) -> None:
        """Choose the row that was clicked."""
        clicked = event.widget
        row_id = "" if clicked is None else clicked.id or ""
        position = _POSITION_BY_ROW_ID.get(row_id)
        if position is None:
            return
        event.stop()
        self._choose(position)

    def _choosable_rows(self) -> tuple[SecRow, ...]:
        if self._drawn_for is None or self._drawn_for != self.shown_symbol:
            return ()
        return self._rows

    def _move_cursor(self, step: int) -> None:
        rows = self._choosable_rows()
        if not rows:
            return
        self._selected = max(0, min(len(rows) - 1, self._selected + step))
        self._draw_rows()
        self._keep_cursor_in_view()

    def _keep_cursor_in_view(self) -> None:
        key = self.selected_key
        if key is None:
            return
        line = self.query_one(f"#{_row_widget_id(key)}", Static)
        # A redrawn row can change height, so the scroll waits for the layout.
        self.call_after_refresh(line.scroll_visible, animate=False)

    def _choose(self, position: int) -> None:
        rows = self._choosable_rows()
        if not 0 <= position < len(rows):
            return
        self._selected = position
        self._draw_rows()
        self.post_message(self.Selected(rows[position].key, self.view_key))

    def _draw_rows(self) -> None:
        for position, row in enumerate(self._rows):
            line = self.query_one(f"#{_row_widget_id(row.key)}", Static)
            line.update(_RowLines(row, selected=position == self._selected))
        drawn = {row.key for row in self._rows}
        for key in ROW_KEYS:
            self.query_one(f"#{_row_widget_id(key)}", Static).display = key in drawn


def _type_to_tell_a_fund(
    session: Session, symbol: str, summary: SecuritySummary
) -> str | None:
    """Read the profile's instrument type, only where it decides what a row says.

    A listing that stores statements is no fund, and one with no profile has no type, so
    the common read costs one lookup and only a listing without statements costs two.
    """
    if summary.statements or summary.profile_updated_at is None:
        return None
    profile = observe.instrument_profile(session, symbol).view
    return None if profile is None else profile.instrument_type
