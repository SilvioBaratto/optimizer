"""A list of table rows with a row cursor, shared by the FIL and N screens.

:class:`PickList` draws a table that a pure model already laid out as text lines: the
heading stays fixed above the rows, the rows scroll under it, and a click on a row posts
:class:`PickList.Clicked`. It keeps no state of its own. The screen owns the cursor and
the selection, builds the text with the cursor's mark in it
(``stored_text.with_cursor``) and asks the list to show it, so what is on screen is
always what the model said.

At module scope this imports Textual and the stdlib only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import Vertical, VerticalScroll
from textual.geometry import Region
from textual.message import Message
from textual.widgets import Static

if TYPE_CHECKING:
    from textual import events
    from textual.app import ComposeResult

__all__ = ["PickList"]

_HEADING_ID = "pick-heading"
_ROWS_ID = "pick-rows"


class _Rows(Static):
    """The rows of the table; a click on one is reported to the list."""

    def on_click(self, event: events.Click) -> None:
        """Tell the list which row was clicked."""
        event.stop()
        self.post_message(PickList.Clicked(event.y))


class PickList(Vertical):
    """A table with a fixed heading, scrolling rows and clickable rows.

    The scrolling container is built with the id the owning screen names, so the screen
    can hand it to the instrument view as its body scroll and the page and home keys
    reach it.
    """

    DEFAULT_CSS = f"""
    PickList {{ height: 1fr; }}
    PickList #{_HEADING_ID} {{ height: auto; text-style: bold; }}
    PickList VerticalScroll {{ height: 1fr; }}
    PickList #{_ROWS_ID} {{ height: auto; }}
    """

    class Clicked(Message):
        """The user clicked a row of the table.

        Attributes:
            row: The zero-based row under the pointer, the heading not counted.
        """

        def __init__(self, row: int) -> None:
            super().__init__()
            self.row = row

    def __init__(self, scroll_id: str, **kwargs: Any) -> None:
        """Build an empty list.

        Args:
            scroll_id: The id of the scrolling container of the rows.
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self._scroll_id = scroll_id

    def compose(self) -> ComposeResult:
        """Yield the heading and the scrolling rows."""
        yield Static("", id=_HEADING_ID, markup=False)
        with VerticalScroll(id=self._scroll_id, can_focus=False):
            yield _Rows("", id=_ROWS_ID, markup=False)

    def show(self, table: str, cursor: int) -> None:
        """Draw a table and keep the cursor's row in view.

        Args:
            table: The lines of the table, the heading first and then one line for each
                row, as the model made them. A blank heading takes no room. A single
                line is a sentence that stands in for the table and has no heading.
            cursor: The zero-based row the cursor is on, which is scrolled into view.
        """
        heading, rows = table.split("\n", 1) if "\n" in table else ("", table)
        line = self.query_one(f"#{_HEADING_ID}", Static)
        line.update(heading)
        line.display = bool(heading.strip())
        self.query_one(f"#{_ROWS_ID}", Static).update(rows)
        self.call_after_refresh(self.reveal, cursor)

    def reveal(self, row: int) -> None:
        """Scroll the rows so that one is in view.

        Args:
            row: The zero-based row to bring into view.
        """
        rows = self.query_one(f"#{_ROWS_ID}", Static)
        self.query_one(f"#{self._scroll_id}", VerticalScroll).scroll_to_region(
            Region(0, row, max(rows.size.width, 1), 1), animate=False
        )
