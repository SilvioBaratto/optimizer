"""The choice the RISK and PORT screens share: source, window and left-out holdings.

It lives on the app, so two panels side by side describe the same thing, and it is never
saved. So does the one copy of weights optimised on OPT or FRONT that both can show.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from fund.analysis_types import AnalysisSource
from fund.tui._mixins.host import ShellHost
from fund.tui._views.analysis_model import AnalysisSelection
from fund.tui._views.analysis_view import AnalysisView

if TYPE_CHECKING:
    import uuid

    from fund.analysis_types import OptCopy

# The function a copy is opened on.
_RISK_KEY = "risk"


class AnalysisMixin(ShellHost):
    """Mixed into :class:`~fund.tui.app.ShellApp`.

    Attributes:
        analysis_selection: What both screens analyse. A screen changes it with
            :meth:`choose_analysis`.
        opt_copy: The optimiser result opened last, or ``None``. Another header
            portfolio drops it.
    """

    analysis_selection = AnalysisSelection()
    opt_copy: OptCopy | None = None

    def choose_analysis(self, selection: AnalysisSelection) -> None:
        """Replace the shared choice and let every visible screen follow it.

        Args:
            selection: The new choice; the current one changes nothing.
        """
        if selection == self.analysis_selection:
            return
        self.analysis_selection = selection
        self._follow_analysis()

    def open_copy(self, copy: OptCopy) -> None:
        """Show an optimiser result on RISK, beside the screen that asked.

        It replaces any earlier copy and is analysed over its whole fitted period,
        with nothing left out.

        Args:
            copy: The weights with the names and period they were fitted on.
        """
        asked_from = self.workspace.active_key or ""
        self.opt_copy = copy
        self.analysis_selection = AnalysisSelection(source=AnalysisSource.OPT)
        self._follow_analysis()
        self.workspace.open_beside(_RISK_KEY, asked_from)

    def _follow_analysis(self) -> None:
        for view in self._visible_views():
            if isinstance(view, AnalysisView):
                view.update_analysis()

    def _set_portfolio(self, portfolio_id: uuid.UUID | None) -> None:
        """Focus ``portfolio_id``; another starts with its own source and no copy."""
        if portfolio_id != self._portfolio_id:
            self.analysis_selection = self.analysis_selection.for_new_portfolio()
            self.opt_copy = None
        self._portfolio_id = portfolio_id
