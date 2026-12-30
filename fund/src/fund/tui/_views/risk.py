"""The RISK screen: how much the header portfolio, or a candidate, could lose.

``RiskView`` is an :class:`~fund.tui._views.analysis_view.AnalysisView`, which owns the
source and window chips, the header and every read. Its body says what one day could
lose, shares the risk out between the holdings (``m`` switches which risk) and draws the
drawdown, or says it in a line when the screen is too short for a chart. The words are
made by :mod:`fund.tui._views.risk_model`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.analysis_types import RiskMeasureName
from fund.tui._views.analysis_model import next_member
from fund.tui._views.analysis_view import FIGURES_ID, AnalysisView
from fund.tui._views.risk_model import (
    DRAWDOWN_HEADING,
    DRAWDOWN_TITLE,
    drawdown_line,
    share_heading,
    share_rows,
    tail_lines,
)
from fund.tui.charts import ChartView, column_spec

if TYPE_CHECKING:
    from textual.binding import BindingType

    from fund.analysis_types import Analysis, Book, RiskFigures

__all__ = ["RiskView"]

_HEADING_ID = "risk-shares-heading"
_SCROLL_ID = "risk-shares-scroll"
_SHARES_ID = "risk-shares"
_LINE_ID = "risk-drawdown-line"
_CHART_ID = "risk-drawdown"
# The columns the scrollbar of the share table takes from a row.
_SCROLLBAR_COLUMNS = 2


class RiskView(AnalysisView):
    """The one-day losses, shares of risk and drawdown of the source chosen."""

    BODY_SCROLL_ID = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("m", "switch_measure", "Measure"),
    ]

    DEFAULT_CSS = f"""
    RiskView #{FIGURES_ID} {{ height: auto; }}
    RiskView #{_HEADING_ID} {{ height: auto; text-style: bold; }}
    RiskView #{_SCROLL_ID} {{ height: 1fr; }}
    RiskView #{_SHARES_ID} {{ height: auto; }}
    RiskView #{_LINE_ID} {{ height: auto; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._measure = RiskMeasureName.VOLATILITY

    def compose_body(self) -> ComposeResult:
        """Yield the losses, the share table and the drawdown with its stand-in."""
        yield Static("", id=FIGURES_ID, markup=False)
        yield Static("", id=_HEADING_ID, markup=False)
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=_SHARES_ID, markup=False)
        yield Static("", id=_LINE_ID, markup=False)
        yield ChartView(id=_CHART_ID)

    def figure_options(self) -> dict[str, Any]:
        """Return the risk the holdings share out."""
        return {"measure": self._measure}

    def action_switch_measure(self) -> None:
        """Share out the other risk."""
        self._measure = next_member(self._measure)
        self.update_analysis()

    def draw_body(self, analysis: Analysis, book: Book) -> None:
        """Fill the losses, the share table and the drawdown.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        risk = analysis.risk
        if risk is None:
            return
        lines = tail_lines(risk, book.value, book.base_currency)
        self.query_one(f"#{FIGURES_ID}", Static).update("\n".join(lines))
        heading = share_heading(risk.shares, self._measure)
        self.query_one(f"#{_HEADING_ID}", Static).update(heading)
        rows = share_rows(risk.shares, width=self.size.width - _SCROLLBAR_COLUMNS)
        self.query_one(f"#{_SHARES_ID}", Static).update("\n".join(rows))
        self._draw_drawdown(risk)

    def _draw_drawdown(self, risk: RiskFigures) -> None:
        rows = self.chart_rows()
        chart = self.query_one(f"#{_CHART_ID}", ChartView)
        chart.display = bool(rows)
        line = self.query_one(f"#{_LINE_ID}", Static)
        # The chart draws no title of its own, so the line above it names it.
        line.update(DRAWDOWN_HEADING if rows else drawdown_line(risk))
        if not rows:
            return
        chart.styles.height = rows
        spec = column_spec(
            risk.dates,
            risk.drawdown,
            label=DRAWDOWN_TITLE,
            unit="%",
            draw_flat=True,
        )
        chart.set_spec(spec)
