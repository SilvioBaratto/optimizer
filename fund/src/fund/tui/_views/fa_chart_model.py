"""What the FA ``g`` key charts: one statement row across the loaded periods.

:func:`plan_chart` turns the row the grid has selected into the points of a line chart
(the line item's values, oldest period first) or into the sentence that says why no
chart can be drawn, and :func:`chart_rows` sizes the chart for the panel. Both are pure,
so which values are skipped, which unit the axis carries and when the panel counts as
too small are decided here without a terminal; the chart widget only draws the plan.

The values are the stored ones: nothing is converted between currencies, scaled or
rebased. Text that came from the database (the line item) passes through
``instrument_text.safe``.

This module imports only the standard library and the pure instrument modules, never
Textual and never the chart engine.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.instrument_format import UnitKind, currency_label
from fund.tui._views.instrument_text import safe

if TYPE_CHECKING:
    from decimal import Decimal

    from portopt_db.instrument_views import StatementTable

    from fund.tui._views.statement_catalogue import ArrangedRow

__all__ = [
    "MIN_CHART_ROWS",
    "MIN_VIEW_ROWS",
    "NEEDS_TWO_VALUES",
    "NO_LINE_ITEM",
    "TOO_SMALL",
    "ChartPlan",
    "LineItemPoints",
    "chart_rows",
    "plan_chart",
]

# A line needs a segment to draw, so one value is a number and not a chart.
MIN_VALUES = 2
# Below this the grid would be squeezed to a few rows by a chart beside it.
MIN_VIEW_ROWS = 24
MIN_CHART_ROWS = 8
CHART_SHARE_PERCENT = 40
NEEDS_TWO_VALUES = "needs at least 2 values to draw a chart"
TOO_SMALL = "the panel is too small for a chart"
NO_LINE_ITEM = "select a line item to chart"

_LABEL_CHARS = 60
# Only an amount names a currency; a share count or a ratio has none.
_CURRENCY_UNITS = frozenset({UnitKind.MONEY, UnitKind.PER_SHARE})


@dataclass(frozen=True)
class LineItemPoints:
    """The values of one line item, ready for a line chart.

    Attributes:
        label: The line item as stored, cleaned and cut; it titles the chart.
        unit: The currency of a money or per-share line as the table spells it, else
            empty (a ratio, a count, a percent or a line the catalogue does not list).
        dates: The period dates, oldest first, one for each value.
        values: The stored values as floats, oldest period first; a period with no
            finite value is left out.
        asof: The day the table was fetched, else its newest charted period.
    """

    label: str
    unit: str
    dates: tuple[dt.date, ...]
    values: tuple[float, ...]
    asof: dt.date


@dataclass(frozen=True)
class ChartPlan:
    """What ``g`` does for the selected row.

    Attributes:
        points: The points to chart, or ``None`` when there is nothing to draw.
        note: The sentence that says why there is no chart, empty when there is one.
    """

    points: LineItemPoints | None
    note: str


def chart_rows(view_rows: int) -> int:
    """Size the chart for the panel.

    Args:
        view_rows: The height of the FA panel in rows.

    Returns:
        Two fifths of the panel, never under :data:`MIN_CHART_ROWS`.
    """
    return max(MIN_CHART_ROWS, view_rows * CHART_SHARE_PERCENT // 100)


def plan_chart(
    selected: ArrangedRow | None, table: StatementTable, view_rows: int
) -> ChartPlan:
    """Decide what ``g`` shows for the row the grid has selected.

    Args:
        selected: The selected line item, or ``None`` on a heading row or an empty grid.
        table: The stored table on screen; every loaded period is charted, not only the
            ones the grid had room for.
        view_rows: The height of the FA panel in rows.

    Returns:
        The points to chart. Without a selected row, with fewer than two finite values
        (a missing, ``NaN`` or out-of-range value is skipped, never drawn as zero) or in
        a panel under :data:`MIN_VIEW_ROWS` rows, the sentence that says so instead.
    """
    if selected is None:
        return ChartPlan(None, NO_LINE_ITEM)
    pairs = _finite_pairs(selected, table)
    if len(pairs) < MIN_VALUES:
        return ChartPlan(None, NEEDS_TWO_VALUES)
    if view_rows < MIN_VIEW_ROWS:
        return ChartPlan(None, TOO_SMALL)
    dates = tuple(day for day, _ in pairs)
    values = tuple(value for _, value in pairs)
    points = LineItemPoints(
        label=safe(selected.row.line_item, _LABEL_CHARS),
        unit=_unit_text(selected.unit, table.currency),
        dates=dates,
        values=values,
        asof=_asof(table, dates),
    )
    return ChartPlan(points, "")


def _finite_pairs(
    selected: ArrangedRow, table: StatementTable
) -> list[tuple[dt.date, float]]:
    """Pair each period with its value, oldest first, skipping what cannot be drawn."""
    values = selected.row.values
    pairs = []
    for index, day in enumerate(table.periods):
        number = _finite_float(values[index] if index < len(values) else None)
        if number is not None:
            pairs.append((day, number))
    return sorted(pairs, key=lambda pair: pair[0])


def _finite_float(value: Decimal | None) -> float | None:
    # A signalling NaN raises on float(), and a huge decimal overflows to infinity.
    if value is None or not value.is_finite():
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _unit_text(unit: UnitKind, currency: str | None) -> str:
    return currency_label(currency) if unit in _CURRENCY_UNITS else ""


def _asof(table: StatementTable, dates: tuple[dt.date, ...]) -> dt.date:
    fetched = table.fetched_at
    if fetched is None:
        return dates[-1]
    if fetched.tzinfo is None:
        fetched = fetched.replace(tzinfo=dt.timezone.utc)
    return fetched.astimezone(dt.timezone.utc).date()
