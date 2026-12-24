"""The chart of one FA line item: a heading and a chart under the grid, or a sentence.

:class:`LineItemChart` shows what :func:`~fund.tui._views.fa_chart_model.plan_chart`
decided: the chart of the selected row in a :class:`~fund.tui.charts.ChartView`, or the
sentence that says why none can be drawn. The chart is hidden until a plan has points,
takes about two fifths of the panel and goes away again on ``clear``; the engine draws
and never acts, so nothing here changes what the grid shows.

At module scope this imports Textual, the chart engine and the pure modules of the
screen, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import Vertical
from textual.widgets import Static

from fund.tui._views.fa_chart_model import (
    MIN_VIEW_ROWS,
    TOO_SMALL,
    ChartPlan,
    chart_rows,
)
from fund.tui._views.instrument_text import safe
from fund.tui.charts import ChartView, column_spec

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from fund.tui._views.fa_chart_model import LineItemPoints

__all__ = ["LineItemChart"]

_NOTE_ID = "fa-chart-note"
_PANE_ID = "fa-chart-pane"
_HEADING_ID = "fa-chart-heading"
_VIEW_ID = "fa-chart-view"
_HEADING_CHARS = 100


class LineItemChart(Vertical):
    """The chart of the grid's selected row, or the reason there is none.

    Attributes:
        is_open: Whether the chart is on screen.
        heading_text: The line above the chart: the line item, the dates it spans and
            its unit; empty while no chart is shown.
        note_text: The sentence that stands in for the chart, empty when there is none.
    """

    DEFAULT_CSS = f"""
    LineItemChart {{ height: auto; }}
    LineItemChart #{_NOTE_ID} {{ height: auto; }}
    LineItemChart #{_PANE_ID} {{ display: none; }}
    LineItemChart #{_HEADING_ID} {{
        height: 1; text-style: bold; text-wrap: nowrap; text-overflow: ellipsis;
    }}
    LineItemChart #{_VIEW_ID} {{ height: 1fr; }}
    """

    def __init__(self, **kwargs: Any) -> None:
        """Build a chart that shows nothing until a plan is applied.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__(**kwargs)
        self.is_open = False
        self.heading_text = ""
        self.note_text = ""

    def compose(self) -> ComposeResult:
        """Yield the sentence line and the hidden pane with its heading and chart."""
        yield Static("", id=_NOTE_ID, markup=False)
        with Vertical(id=_PANE_ID):
            yield Static("", id=_HEADING_ID, markup=False)
            yield ChartView(id=_VIEW_ID)

    @property
    def is_active(self) -> bool:
        """Whether a chart or a sentence is on screen, which ``escape`` can clear."""
        return self.is_open or bool(self.note_text)

    def apply(self, plan: ChartPlan, view_rows: int) -> None:
        """Show a plan: the chart when it has points, else its sentence.

        Args:
            plan: What ``g`` decided for the selected row.
            view_rows: The height of the FA panel, which sizes the chart.
        """
        if plan.points is None:
            self._close_pane()
            self._set_note(plan.note)
            return
        self._set_note("")
        self._open_pane(plan.points, view_rows)

    def refit(self, view_rows: int) -> None:
        """Size an open chart for the panel, or give way to a sentence when too small.

        Args:
            view_rows: The height of the FA panel in rows after a resize.
        """
        if not self.is_open:
            return
        if view_rows < MIN_VIEW_ROWS:
            self.apply(ChartPlan(None, TOO_SMALL), view_rows)
        else:
            self._size_pane(view_rows)

    def clear(self) -> None:
        """Remove the chart and the sentence."""
        self._close_pane()
        self._set_note("")

    def _open_pane(self, points: LineItemPoints, view_rows: int) -> None:
        spec = column_spec(
            points.dates,
            points.values,
            label=points.label,
            unit=points.unit,
            asof=points.asof,
        )
        self.query_one(f"#{_VIEW_ID}", ChartView).set_spec(spec)
        span = f"{points.dates[0].isoformat()} to {points.dates[-1].isoformat()}"
        parts = [points.label, span, *([points.unit] if points.unit else [])]
        self.heading_text = safe("  ".join(parts), _HEADING_CHARS)
        self.query_one(f"#{_HEADING_ID}", Static).update(self.heading_text)
        self._size_pane(view_rows)
        self.query_one(f"#{_PANE_ID}").display = True
        self.is_open = True

    def _size_pane(self, view_rows: int) -> None:
        self.query_one(f"#{_PANE_ID}").styles.height = chart_rows(view_rows)

    def _close_pane(self) -> None:
        # A chart of the next row must open on its full range, not on this one's zoom.
        self.query_one(f"#{_VIEW_ID}", ChartView).set_spec(None)
        self.query_one(f"#{_PANE_ID}").display = False
        self.is_open = False
        self.heading_text = ""

    def _set_note(self, sentence: str) -> None:
        self.note_text = sentence
        note = self.query_one(f"#{_NOTE_ID}", Static)
        note.update(sentence)
        # An empty line would otherwise keep a row of the panel.
        note.display = bool(sentence)
