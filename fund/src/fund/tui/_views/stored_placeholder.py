"""Stand-ins for the stored-data screens whose real views are not built yet.

``HDS``, ``INS``, ``OMON``, ``FIL``, ``N``, ``EVT`` and ``CAL`` are registered with the
workspace before their screens exist, so the function list, the command bar and the
help overlay can be proved together. Each key maps to one of these two classes until its
screen replaces it in :data:`fund.tui.views._VIEW_CLASSES`. Neither reads the database.

At module scope this imports Textual, the shared instrument view and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.app import ComposeResult
from textual.widgets import Static

from fund import observe
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.shell import ShellView

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

__all__ = ["CalendarsPlaceholderView", "StoredPlaceholderView"]

_NOT_BUILT = "this screen is not built yet"


class StoredPlaceholderView(InstrumentView):
    """An instrument screen that follows the linked symbol and shows one sentence."""

    def compose_content(self) -> ComposeResult:
        """Yield the sentence that stands in for the screen."""
        yield Static(_NOT_BUILT, markup=False)

    def read(self, session: Session, symbol: str) -> observe.InstrumentRead[Any]:
        """Answer without touching the database.

        Args:
            session: Unused: nothing is read.
            symbol: The linked symbol, handed back in the answer.

        Returns:
            A read with no data for ``symbol``, so the base shows the sentence.
        """
        return observe.InstrumentRead(
            symbol, observe.InstrumentStatus.NO_DATA, None, None, None, None
        )

    def paint(self, result: observe.InstrumentRead[Any]) -> None:
        """Draw nothing: the sentence composed with the content is the whole screen."""


class CalendarsPlaceholderView(ShellView):
    """The calendars screen, which takes no instrument, as one sentence."""

    def compose(self) -> ComposeResult:
        """Yield the sentence that stands in for the screen."""
        yield Static(_NOT_BUILT, markup=False)
