"""The legend of a chart: the names of its lines, each in its own colour."""

from __future__ import annotations

from rich.text import Text

from fund.tui.charts.frame import clean_text
from fund.tui.charts.model import ChartSpec
from fund.tui.charts.theme import style_for

__all__ = ["legend_text"]

_DOT = "●"
_LABEL_CHARS = 24
_REBASED_NOTE = " · rebased to 100"


def legend_text(spec: ChartSpec, *, say_rebased: bool = True) -> Text:
    """Name the lines of the chart's first pane, each with a dot in its own colour.

    The entries come from the spec the chart draws, so the names and the colours cannot
    drift from the lines, and a benchmark that was left out of the spec is left out
    here. The word beside each dot is what tells the lines apart where colour does not.

    Args:
        spec: The chart's spec.
        say_rebased: Whether to say that a rebased pane's lines start at 100; off for a
            caller whose heading already says so.

    Returns:
        The legend, on one line. A series that marks its points with a glyph is not
        named.
    """
    pane = spec.panes[0]
    legend = Text()
    # A series with a glyph is a marked point: its glyph on the plot already says it.
    lines = (series for series in pane.series if not series.glyph)
    for index, series in enumerate(lines):
        if index:
            legend.append("  ")
        legend.append(_DOT, style=style_for(series.style))
        legend.append(f" {clean_text(series.label, _LABEL_CHARS)}")
    if pane.rebase and say_rebased:
        legend.append(_REBASED_NOTE)
    return legend
