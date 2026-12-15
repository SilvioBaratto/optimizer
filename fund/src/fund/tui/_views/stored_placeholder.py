"""Stand-in for the stored-data screen whose real view is not built yet.

``CAL`` is registered with the workspace before its screen exists, so the function list,
the command bar and the help overlay can be proved together. Its key maps to this class
until its screen replaces it in :data:`fund.tui.views._VIEW_CLASSES`. It reads nothing.

At module scope this imports Textual and the shell view, so ``import fund.tui.app``
stays light.
"""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static

from fund.tui._views.shell import ShellView

__all__ = ["CalendarsPlaceholderView"]

_NOT_BUILT = "this screen is not built yet"


class CalendarsPlaceholderView(ShellView):
    """The calendars screen, which takes no instrument, as one sentence."""

    def compose(self) -> ComposeResult:
        """Yield the sentence that stands in for the screen."""
        yield Static(_NOT_BUILT, markup=False)
