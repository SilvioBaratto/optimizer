"""The terminal chart engine: data model, theme, scales, raster, controller and view.

``ChartSpec`` describes a chart, ``ChartController`` holds its window and cursor, and
``ChartView`` draws it in a Textual widget. Keep this package import-light: the
standard library, Rich, Textual and the stdlib-only ``fund.text_safety``, and no
``deepagents``, ``langgraph``, ``optimizer``, ``skfolio`` or ``sqlalchemy`` at module
scope (guard: ``test_import_fund_tui_charts_is_light``).
"""

from __future__ import annotations

from fund.tui.charts.builders import column_spec, growth_spec
from fund.tui.charts.legend import legend_text
from fund.tui.charts.model import (
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    Window,
    XAxis,
    YScale,
)
from fund.tui.charts.theme import style_for
from fund.tui.charts.widget import ChartView, ToggleSpec

__all__ = [
    "ChartSpec",
    "ChartView",
    "Ohlc",
    "Pane",
    "Series",
    "SeriesKind",
    "ToggleSpec",
    "Window",
    "XAxis",
    "YScale",
    "column_spec",
    "growth_spec",
    "legend_text",
    "style_for",
]
