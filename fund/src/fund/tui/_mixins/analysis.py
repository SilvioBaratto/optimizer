"""The choice the RISK and PORT screens share: source, window and left-out holdings.

It lives on the app, so two panels side by side describe the same thing, and it is never
saved.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fund.tui._mixins.host import ShellHost
from fund.tui._views.analysis_model import AnalysisSelection
from fund.tui._views.analysis_view import AnalysisView

if TYPE_CHECKING:
    import uuid


class AnalysisMixin(ShellHost):
    """Mixed into :class:`~fund.tui.app.ShellApp`.

    Attributes:
        analysis_selection: What both screens analyse. A screen changes it with
            :meth:`choose_analysis`.
    """

    analysis_selection = AnalysisSelection()

    def choose_analysis(self, selection: AnalysisSelection) -> None:
        """Replace the shared choice and let every visible screen follow it.

        Args:
            selection: The new choice; the current one changes nothing.
        """
        if selection == self.analysis_selection:
            return
        self.analysis_selection = selection
        for view in self._visible_views():
            if isinstance(view, AnalysisView):
                view.update_analysis()

    def _set_portfolio(self, portfolio_id: uuid.UUID | None) -> None:
        """Focus ``portfolio_id``; another one starts with its own source, all held."""
        if portfolio_id != self._portfolio_id:
            self.analysis_selection = self.analysis_selection.for_new_portfolio()
        self._portfolio_id = portfolio_id
