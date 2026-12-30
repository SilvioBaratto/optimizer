"""The PORT screen: how the header portfolio, or a candidate, would have behaved.

``PortView`` is an :class:`~fund.tui._views.analysis_view.AnalysisView`, which owns the
source and window chips, the header and every read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.widgets import Static

from fund.tui._views.analysis_view import FIGURES_ID, AnalysisView

if TYPE_CHECKING:
    from fund.analysis_types import Analysis, Book

__all__ = ["PortView"]


class PortView(AnalysisView):
    """The behaviour figures of the source chosen."""

    def draw_body(self, analysis: Analysis, book: Book) -> None:
        """Say over how much history the portfolio figures were computed.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        self.query_one(f"#{FIGURES_ID}", Static).update(
            f"portfolio figures over {analysis.period.days} daily returns"
        )
