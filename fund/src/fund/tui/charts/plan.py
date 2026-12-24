"""Plan a pane: tidy every series in it and choose the y scale that holds them all.

Each series kind builds a :class:`~fund.tui.charts.drawable.Drawable` through
:data:`BUILDERS`; the plan asks every drawable which values it needs and fits one scale
to the union, so a candle series, a moving-average line and a volume bar can share a
pane.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from fund.tui.charts.areas import prepare_area, prepare_scatter, prepare_step
from fund.tui.charts.bars import prepare_bars
from fund.tui.charts.candles import prepare_candles
from fund.tui.charts.drawable import Drawable, Extent, Scaleless
from fund.tui.charts.heatmap import prepare_heatmap
from fund.tui.charts.lines import prepare_line
from fund.tui.charts.model import Pane, Series, SeriesKind, Window, YScale
from fund.tui.charts.scales import LinearScale, LogScale, make_scale, rebase_pane

# A kind missing here is not drawn yet; a pane of only such series reads as having no
# data instead of failing.
BUILDERS: dict[SeriesKind, Callable[[Series, YScale], Drawable]] = {
    SeriesKind.LINE: prepare_line,
    SeriesKind.AREA: prepare_area,
    SeriesKind.STEP: prepare_step,
    SeriesKind.SCATTER: prepare_scatter,
    SeriesKind.CANDLE: prepare_candles,
    SeriesKind.BAR: prepare_bars,
    SeriesKind.HEATMAP: prepare_heatmap,
}

# Keeps the extremes off the very first and last dot row of the pane.
_PAD_FRACTION = 0.03


@dataclass(frozen=True)
class PanePlan:
    """What a pane needs to be drawn.

    Attributes:
        items: The drawable series of the pane, in paint order.
        scale: Maps values to rows, or ``None`` when the pane has no points in the
            window, only equal values, or a range no scale can hold.
        count: Number of points of all series inside the window.
        low: Lowest value drawn, 0 when there is none.
        high: Highest value drawn, 0 when there is none.
        notes: What the series left out of the window, such as bars with a missing
            price; empty when nothing was left out.
        cells: Number of value cells of the series that need no scale, such as the
            entries of a heatmap; 0 when there are none.
    """

    items: tuple[Drawable, ...]
    scale: LinearScale | LogScale | None
    count: int
    low: float = 0.0
    high: float = 0.0
    notes: tuple[str, ...] = ()
    cells: int = 0

    @property
    def drawable(self) -> bool:
        """Whether the pane has anything to paint: a scale or cells that need none."""
        return self.scale is not None or self.cells > 0

    @property
    def scaleless(self) -> bool:
        """Whether the pane is painted without a y scale, so it has no y axis."""
        return self.scale is None and self.cells > 0


def _merge(extents: list[Extent]) -> Extent | None:
    if not extents:
        return None
    low = min(extent.low for extent in extents)
    high = max(extent.high for extent in extents)
    anchored = any(extent.anchor == low for extent in extents)
    count = sum(extent.count for extent in extents)
    return Extent(low, high, count, low if anchored else None)


def _is_flat(kind: YScale, low: float, high: float) -> bool:
    # Two different floats can share a logarithm once they are large enough, and a log
    # scale with no width would divide by zero.
    return low == high or (kind is YScale.LOG and math.log(low) == math.log(high))


def _padded(kind: YScale, extent: Extent) -> tuple[float, float]:
    low, high = extent.low, extent.high
    if kind is YScale.LOG:
        factor = (high / low) ** _PAD_FRACTION
        return low / factor, high * factor
    pad = (high - low) * _PAD_FRACTION
    # An anchored bottom, such as the zero of a bar pane, must stay on the pane edge.
    return (low if extent.anchor is not None else low - pad), high + pad


def _scale_of(
    kind: YScale, extent: Extent, draw_flat: bool
) -> LinearScale | LogScale | None:
    if not draw_flat and extent.count > 1 and _is_flat(kind, extent.low, extent.high):
        return None
    try:
        return make_scale(kind, *_padded(kind, extent))
    except (ValueError, OverflowError):
        # Values near the float limits overflow the span or the padding; such a pane
        # reads as having no data instead of stopping the chart.
        return None


def plan_pane(pane: Pane, window: Window) -> PanePlan:
    """Tidy the series of a pane and choose the scale that fits them.

    Args:
        pane: The pane. A series of a kind without a builder in :data:`BUILDERS` is
            skipped. A pane with ``rebase`` set is planned on the values of each
            series divided by its first value in the window, times 100, so the scale
            and the labels show the rebased numbers.
        window: The visible slice of the x axis; it must have a finite width.

    Returns:
        The plan. A single point gets a scale padded around it, so it draws as one dot;
        a pane with two or more equal points has no scale, as it has no range to show,
        unless it asks to ``draw_flat``, which scales it like a single point.
        A pane of a heatmap has no scale either, and says so by its ``cells``.
    """
    shown = rebase_pane(pane, window)
    items = tuple(
        BUILDERS[series.kind](series, shown.scale)
        for series in shown.series
        if series.kind in BUILDERS
    )
    remarks = (item.note(window) for item in items)
    notes = tuple(dict.fromkeys(remark for remark in remarks if remark))
    found = (item.extent(window) for item in items)
    merged = _merge([extent for extent in found if extent is not None])
    cells = sum(item.cell_count() for item in items if isinstance(item, Scaleless))
    if merged is None:
        return PanePlan(items, None, 0, notes=notes, cells=cells)
    scale = _scale_of(pane.scale, merged, pane.draw_flat)
    low, high = merged.low, merged.high
    # A level line has no extremes to name: the ends of its padded scale label the rows.
    if pane.draw_flat and scale is not None and low == high:
        low, high = scale.lo, scale.hi
    return PanePlan(items, scale, merged.count, low, high, notes, cells)
