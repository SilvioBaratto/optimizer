"""The PORT screen: how the header portfolio, or a candidate, would have behaved.

``PortView`` is an :class:`~fund.tui._views.analysis_view.AnalysisView`, which owns the
source and window chips, the header and every read. Its body scrolls: the yearly figures
and the benchmark, the growth of 100, a rolling figure (``m`` switches which), what the
portfolio is made of (``c``) and what earned its return (``h``). A screen too short for
a chart says it in a line. The words are made by :mod:`fund.tui._views.port_model`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widgets import Static

from fund.analysis_types import EarnedByGrouping, MadeOfGrouping, RollingFigure
from fund.tui._views.analysis_model import next_member
from fund.tui._views.analysis_view import FIGURES_ID, AnalysisView
from fund.tui._views.port_model import (
    earned_by_lines,
    growth_heading,
    growth_line,
    growth_series,
    made_of_lines,
    rolling_heading,
    rolling_line,
    rolling_sentence,
    rolling_series,
    summary_lines,
    uses_estimates,
)
from fund.tui._views.table_widgets import set_line
from fund.tui.charts import ChartView, column_spec, growth_spec, legend_text

if TYPE_CHECKING:
    from textual.binding import BindingType

    from fund.analysis_types import Analysis, BehaviourFigures, Book

__all__ = ["PortView"]

_SCROLL_ID = "port-scroll"
_GROWTH_ID = "port-growth"
_GROWTH_LINE_ID = "port-growth-line"
_ROLLING_HEADING_ID = "port-rolling-heading"
_ROLLING_ID = "port-rolling"
_ROLLING_LINE_ID = "port-rolling-line"
_MADE_OF_ID = "port-made-of"
_EARNED_BY_ID = "port-earned-by"
# Two charts share the screen with the tables, so each asks for less than one alone.
_CHART_SHARE = 0.3
# The columns the scrollbar of the body takes from a row.
_SCROLLBAR_COLUMNS = 2


class PortView(AnalysisView):
    """The behaviour figures and breakdowns of the source chosen."""

    BODY_SCROLL_ID = _SCROLL_ID

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("m", "next_rolling", "Rolling"),
        Binding("c", "next_made_of", "Made of"),
        Binding("h", "next_earned_by", "Earned by"),
    ]

    DEFAULT_CSS = f"""
    PortView #{_SCROLL_ID} {{ height: 1fr; }}
    PortView #{_SCROLL_ID} Static {{ height: auto; }}
    PortView #{_ROLLING_HEADING_ID} {{ margin-top: 1; text-style: bold; }}
    PortView #{_MADE_OF_ID} {{ margin-top: 1; }}
    PortView #{_EARNED_BY_ID} {{ margin-top: 1; }}
    """

    def __init__(self, view_key: str, view_title: str, **kwargs: Any) -> None:
        super().__init__(view_key, view_title, **kwargs)
        self._rolling = RollingFigure.VOLATILITY
        self._made_of = MadeOfGrouping.ASSET_CLASS
        self._earned_by = EarnedByGrouping.HOLDING

    def compose_body(self) -> ComposeResult:
        """Yield the figures, the two charts with their lines and the two tables."""
        with VerticalScroll(id=_SCROLL_ID, can_focus=False):
            yield Static("", id=FIGURES_ID, markup=False)
            yield Static("", id=_GROWTH_LINE_ID, markup=False)
            yield ChartView(id=_GROWTH_ID)
            yield Static("", id=_ROLLING_HEADING_ID, markup=False)
            yield ChartView(id=_ROLLING_ID)
            yield Static("", id=_ROLLING_LINE_ID, markup=False)
            yield Static("", id=_MADE_OF_ID, markup=False)
            yield Static("", id=_EARNED_BY_ID, markup=False)

    def figure_options(self) -> dict[str, Any]:
        """Return the figure followed over time."""
        return {"rolling": self._rolling}

    def action_next_rolling(self) -> None:
        """Follow the next figure over time."""
        self._rolling = next_member(self._rolling)
        self.update_analysis()

    def action_next_made_of(self) -> None:
        """Group the weight the next way."""
        self._made_of = next_member(self._made_of)
        self.redraw()

    def action_next_earned_by(self) -> None:
        """Group the return the next way."""
        self._earned_by = next_member(self._earned_by)
        self.redraw()

    def draw_body(self, analysis: Analysis, book: Book) -> None:
        """Fill the figures, the charts and the tables.

        Args:
            analysis: The figures of the choice shown.
            book: What they were computed from.
        """
        figures = analysis.behaviour
        if figures is None:
            return
        summary = summary_lines(figures, book.benchmark, book.benchmark_note)
        self._write(FIGURES_ID, summary)
        rows = self.chart_rows(_CHART_SHARE)
        self._draw_growth(figures, book.benchmark, rows)
        self._draw_rolling(figures, rows)
        self._draw_tables(analysis, book)

    def _write(self, widget_id: str, lines: Sequence[str]) -> None:
        self.query_one(f"#{widget_id}", Static).update("\n".join(lines))

    def _draw_growth(
        self, figures: BehaviourFigures, benchmark: str | None, rows: int
    ) -> None:
        series = growth_series(figures)
        spec = growth_spec(
            series.dates,
            series.portfolio,
            series.benchmark,
            benchmark_label=benchmark or "",
            asof=figures.dates[-1],
        )
        chart = self.query_one(f"#{_GROWTH_ID}", ChartView)
        chart.display = bool(rows)
        line = self.query_one(f"#{_GROWTH_LINE_ID}", Static)
        if not rows:
            line.update(growth_line(spec.title, series, benchmark))
            return
        legend = legend_text(spec, say_rebased=False)
        line.update(Text.assemble(f"{growth_heading(spec.title, series)}  ", legend))
        chart.styles.height = rows
        chart.set_spec(spec)

    def _draw_rolling(self, figures: BehaviourFigures, rows: int) -> None:
        self._write(_ROLLING_HEADING_ID, (rolling_heading(self._rolling),))
        series = rolling_series(figures, self._rolling)
        chart = self.query_one(f"#{_ROLLING_ID}", ChartView)
        chart.display = series is not None and bool(rows)
        line = self.query_one(f"#{_ROLLING_LINE_ID}", Static)
        if series is None:
            set_line(line, rolling_sentence(figures, self._rolling))
            return
        set_line(line, "" if rows else rolling_line(series))
        if not rows:
            return
        chart.styles.height = rows
        spec = column_spec(
            series.dates,
            series.values,
            label=series.label,
            unit=series.unit,
            draw_flat=True,
        )
        chart.set_spec(spec)

    def _draw_tables(self, analysis: Analysis, book: Book) -> None:
        width = self.size.width - _SCROLLBAR_COLUMNS
        estimated = uses_estimates(analysis.weights, book.facts)
        made_of = made_of_lines(
            self._made_of,
            analysis.made_of[self._made_of],
            width=width,
            estimated=estimated,
        )
        self._write(_MADE_OF_ID, made_of)
        earned_by = earned_by_lines(
            self._earned_by,
            analysis.earned_by[self._earned_by],
            width=width,
            estimated=estimated,
        )
        self._write(_EARNED_BY_ID, earned_by)
