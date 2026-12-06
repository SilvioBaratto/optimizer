"""The terminal chart engine: the data model and the colour theme.

Later parts of the engine (scales, raster, controller, view) extend this package. Keep
it import-light: the standard library, Rich and Textual only, and no ``deepagents``,
``langgraph``, ``optimizer``, ``skfolio`` or ``sqlalchemy`` at module scope (guard:
``test_import_fund_tui_charts_is_light``).
"""

from __future__ import annotations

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
    "style_for",
]
