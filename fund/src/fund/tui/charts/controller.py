"""Interaction state of one chart: range, zoom, pan, crosshair, toggles and readout.

The controller holds what the user did, never what is drawn. A widget passes
:meth:`ChartController.visible_spec` and :attr:`ChartController.window` to the
rasteriser and paints the crosshair from ``hover_x`` and ``pinned_x``. Every method is
total: a NaN or infinite input, an empty chart or a single point leaves the state
unchanged or clamps it, and the window never leaves the data.
"""

from __future__ import annotations

import math
from dataclasses import replace
from enum import Enum

from fund.tui.charts.anchor import Anchor
from fund.tui.charts.model import ChartSpec, Window, XAxis
from fund.tui.charts.readout import Readout, build_readout

__all__ = ["ChartController", "RangeKey", "Readout"]


class RangeKey(str, Enum):
    """The range buttons of a chart."""

    M1 = "1M"
    M3 = "3M"
    M6 = "6M"
    Y1 = "1Y"
    Y5 = "5Y"
    MAX = "MAX"


_RANGE_DAYS = {
    RangeKey.M1: 30,
    RangeKey.M3: 91,
    RangeKey.M6: 182,
    RangeKey.Y1: 365,
    RangeKey.Y5: 1826,
}
# Any finite window will do: a chart with no data draws a text line, not an axis.
_NO_DATA_WINDOW = Window(0.0, 1.0)


def _labels(spec: ChartSpec) -> frozenset[str]:
    return frozenset(s.label for pane in spec.panes for s in pane.series)


class ChartController:
    """The state a user changes while looking at a chart.

    Attributes:
        spec: The chart data; never mutated, replaced through :meth:`set_spec`.
        window: The slice of the x axis on show; always inside the data.
        hover_x: The data position under the pointer, or ``None``.
        pinned_x: The data position the user pinned, or ``None``. It survives
            window changes and is not drawn while it lies outside the window.
        hidden: Labels of the series the user switched off.
    """

    def __init__(self, spec: ChartSpec) -> None:
        """Start at the full extent with nothing hidden, hovered or pinned.

        Args:
            spec: The chart to show.
        """
        self.spec = spec
        self.hidden: frozenset[str] = frozenset()
        self.hover_x: float | None = None
        self.pinned_x: float | None = None
        self._anchor = Anchor.of(spec)
        self.window = self._anchor.extent or _NO_DATA_WINDOW

    def set_spec(self, spec: ChartSpec) -> None:
        """Replace the chart data, as after a refresh, without jumping the view.

        The window stays when it still overlaps the new data (pulled inside it when
        the data got shorter) and otherwise returns to the full extent. On a number
        axis a window that showed everything keeps showing everything. A cursor
        snaps to the nearest new position, or is dropped when it lies outside the new
        data; hidden labels of series that no longer exist are forgotten.

        Args:
            spec: The new chart data.
        """
        had_data = bool(self._anchor.xs)
        # Points in a plane arrive on every side, so a full view must grow with them.
        was_whole = spec.x_axis is XAxis.NUMBER and self.window == self._anchor.extent
        self.spec = spec
        self._anchor = Anchor.of(spec)
        self.hidden = self.hidden & _labels(spec)
        self.hover_x = self._resnap(self.hover_x)
        self.pinned_x = self._resnap(self.pinned_x)
        self.window = self._refreshed_window(had_data and not was_whole)

    def set_range(self, key: RangeKey) -> None:
        """Show the trailing range, measured back from the last data position.

        Args:
            key: The range button. ``MAX`` shows the full extent. The others need a
                date axis and do nothing on a numeric one; a range longer than the
                data, or one that would leave fewer than five points, is widened.
        """
        if key is RangeKey.MAX:
            self.reset()
        elif self.spec.x_axis is XAxis.DATE:
            window = self._anchor.trailing(_RANGE_DAYS[key])
            if window is not None:
                self.window = window

    def zoom(self, factor: float, around: float | None) -> None:
        """Scale the window width, keeping the point under the pointer in place.

        Args:
            factor: New width over old width; below 1 zooms in. A factor that is not
                a positive finite number is ignored. The result is clamped to between
                the span of five points and the full extent.
            around: The position that keeps its place in the window; ``None`` or NaN
                means the window's centre, and one outside the window is pulled in.
        """
        old = self.window
        old_width = old.x1 - old.x0
        if not (math.isfinite(factor) and factor > 0 and old_width > 0):
            return
        if around is None or math.isnan(around):
            around = (old.x0 + old.x1) / 2
        around = min(max(around, old.x0), old.x1)
        width = self._anchor.clamp_width(old_width * factor)
        share = (around - old.x0) / old_width
        self._place(around - share * width, width)

    def pan(self, dx: float) -> None:
        """Slide the window, stopping at the ends of the data.

        Args:
            dx: Distance along the x axis; negative moves left. NaN is ignored and
                an infinite value goes to the end of the data.
        """
        if not math.isnan(dx):
            self._place(self.window.x0 + dx, self._width)

    def reset(self) -> None:
        """Show the full extent; the crosshair and the toggles stay as they are."""
        extent = self._anchor.extent
        if extent is not None:
            self.window = extent

    def hover(self, x: float | None) -> None:
        """Move the hover crosshair to the data point nearest a position.

        Args:
            x: A position, usually from ``Geometry.x_at``; ``None`` or NaN clears
                the hover. Only points inside the window are candidates.
        """
        self.hover_x = self._snap(x)

    def toggle_pin(self, x: float) -> None:
        """Pin the crosshair at the data point nearest a position, or unpin it.

        Args:
            x: A position; pinning the point that is already pinned unpins it. NaN, or
                a window with no point in it, changes nothing.
        """
        snapped = self._snap(x)
        if snapped is not None:
            self.pinned_x = None if snapped == self.pinned_x else snapped

    def step_cursor(self, direction: int) -> None:
        """Move the pinned crosshair by one data point.

        With nothing pinned the cursor starts at the last point inside the window and
        takes the step from there. It stops at the ends of the data, and the window
        pans when the cursor would leave it.

        Args:
            direction: Only its sign counts; zero changes nothing.
        """
        sign = (direction > 0) - (direction < 0)
        start = self.pinned_x
        if start is None:
            start = self._anchor.at_or_before(self.window.x1)
        target = None if start is None or sign == 0 else self._anchor.step(start, sign)
        if target is None:
            return
        self.pinned_x = target
        self._reveal(target)

    def toggle_series(self, label: str) -> None:
        """Switch every series with this label off, or back on.

        Args:
            label: A series label; one that no series has changes nothing.
        """
        if label in _labels(self.spec):
            self.hidden = self.hidden ^ {label}

    def visible_spec(self) -> ChartSpec:
        """Return the chart without the hidden series.

        Returns:
            The spec itself when nothing is hidden. Otherwise a copy where a pane
            left without series is removed, so ``panes`` can be shorter than in
            :attr:`spec`; the other panes keep their weight and settings.
        """
        if not self.hidden:
            return self.spec
        panes = []
        for pane in self.spec.panes:
            kept = tuple(s for s in pane.series if s.label not in self.hidden)
            if kept:
                panes.append(replace(pane, series=kept))
        return replace(self.spec, panes=tuple(panes))

    def readout(self) -> Readout:
        """Describe the selected point: the pinned one, else the hovered one.

        Returns:
            The text and position, or an empty text and ``None`` when no point is
            selected.
        """
        x = self.pinned_x if self.pinned_x is not None else self.hover_x
        if x is None:
            return Readout("", None)
        return build_readout(self.visible_spec(), x)

    @property
    def _width(self) -> float:
        return self.window.x1 - self.window.x0

    def _snap(self, x: float | None) -> float | None:
        if x is None or math.isnan(x):
            return None
        return self._anchor.nearest(x, self.window)

    def _resnap(self, x: float | None) -> float | None:
        extent = self._anchor.extent
        if x is None or extent is None or not extent.x0 <= x <= extent.x1:
            return None
        return self._anchor.nearest(x)

    def _place(self, x0: float, width: float) -> None:
        fitted = self._anchor.fit(x0, width)
        if fitted is not None:
            self.window = fitted

    def _reveal(self, x: float) -> None:
        if x < self.window.x0:
            self._place(x, self._width)
        elif x > self.window.x1:
            self._place(x - self._width, self._width)

    def _refreshed_window(self, may_keep: bool) -> Window:
        extent = self._anchor.extent
        if extent is None:
            return _NO_DATA_WINDOW
        if may_keep and self._anchor.overlaps(self.window):
            return self._anchor.fit(self.window.x0, self._width) or extent
        return extent
