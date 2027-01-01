"""The x positions a chart cursor can sit on, and the window arithmetic over them.

On a date axis one series, the anchor, decides where the crosshair may stop, so the
cursor always lands on a real data point and a refresh or a hidden series never moves it
to a position that has no value behind it. On a number axis the series are points of
their own in a plane, so every series gives its positions and the window holds them all.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from fund.tui.charts.model import ChartSpec, Series, SeriesKind, Window, XAxis, YScale
from fund.tui.charts.scales import make_scale

# Fewer points than this make a zoomed or ranged chart a few isolated dots.
MIN_POINTS = 5


def anchor_series(spec: ChartSpec) -> Series | None:
    """Return the series whose points the cursor snaps to.

    Args:
        spec: The chart to read.

    Returns:
        The first series, in pane order, that is not a heatmap and has positions;
        ``None`` when the chart has none.
    """
    for pane in spec.panes:
        for series in pane.series:
            if series.kind is not SeriesKind.HEATMAP and series.x:
                return series
    return None


def _positioning_series(spec: ChartSpec) -> list[Series]:
    if spec.x_axis is XAxis.NUMBER:
        return [
            series
            for pane in spec.panes
            for series in pane.series
            if series.kind is not SeriesKind.HEATMAP
        ]
    anchor = anchor_series(spec)
    return [] if anchor is None else [anchor]


def _room_around(xs: tuple[float, ...], x_axis: XAxis) -> float:
    # A window without width cannot be drawn, and points in a plane can share one x.
    if x_axis is not XAxis.NUMBER or len(xs) != 1:
        return 0.0
    scale = make_scale(YScale.LINEAR, xs[0], xs[0])
    return scale.hi - xs[0]


def _smallest_span(xs: tuple[float, ...]) -> float:
    if len(xs) < MIN_POINTS:
        return xs[-1] - xs[0] if xs else 0.0
    ends = xs[MIN_POINTS - 1 :]
    return min(later - earlier for earlier, later in zip(xs, ends, strict=False))


@dataclass(frozen=True)
class Anchor:
    """The sorted, distinct, finite positions the cursor can sit on.

    Attributes:
        xs: Ascending positions of the anchor series, or of every series on a number
            axis; empty when there is none.
        min_width: The narrowest window a zoom may reach: the smallest span of
            ``MIN_POINTS`` consecutive positions, or the whole extent when there are
            fewer.
        margin: Room the extent leaves beyond each end: zero, except on a number axis
            whose points all share one position.
    """

    xs: tuple[float, ...] = ()
    min_width: float = 0.0
    margin: float = 0.0

    @classmethod
    def of(cls, spec: ChartSpec) -> Anchor:
        """Build the anchor of a chart.

        Args:
            spec: The chart to read.

        Returns:
            The anchor; empty when the chart has no usable series.
        """
        positions = (x for series in _positioning_series(spec) for x in series.x)
        xs = tuple(sorted({x for x in positions if math.isfinite(x)}))
        margin = _room_around(xs, spec.x_axis)
        return cls(xs, max(_smallest_span(xs), 2 * margin), margin)

    @property
    def extent(self) -> Window | None:
        """The span a full view shows, or ``None`` when there is no position."""
        if not self.xs:
            return None
        return Window(self.xs[0] - self.margin, self.xs[-1] + self.margin)

    def overlaps(self, window: Window) -> bool:
        """Tell whether a window touches the extent of the data."""
        extent = self.extent
        return extent is not None and window.x0 <= extent.x1 and window.x1 >= extent.x0

    def nearest(self, x: float, bounds: Window | None = None) -> float | None:
        """Return the position closest to ``x``.

        Args:
            x: Any position; one beyond the ends picks the nearest end.
            bounds: When given, only positions inside it are candidates.

        Returns:
            The position, or ``None`` when ``x`` is NaN or no candidate exists. On a
            tie the lower position wins.
        """
        low, high = self._slice(bounds)
        if low >= high or math.isnan(x):
            return None
        index = bisect_left(self.xs, x, low, high)
        candidates = self.xs[max(index - 1, low) : min(index + 1, high)]
        return min(candidates, key=lambda candidate: abs(candidate - x))

    def at_or_before(self, x: float) -> float | None:
        """Return the last position not after ``x``, or the first when none is."""
        if not self.xs or math.isnan(x):
            return None
        return self.xs[max(bisect_right(self.xs, x) - 1, 0)]

    def step(self, x: float, direction: int) -> float | None:
        """Move from the position nearest ``x`` by whole positions.

        Args:
            x: Where to start.
            direction: Positions to move; the result stops at the first or last one.

        Returns:
            The position reached, or ``None`` when the chart has none.
        """
        here = self.nearest(x)
        if here is None:
            return None
        index = bisect_left(self.xs, here) + direction
        return self.xs[min(max(index, 0), len(self.xs) - 1)]

    def trailing(self, days: float) -> Window | None:
        """Return the window that ends at the last position and reaches back.

        Args:
            days: How far back from the last position the window starts.

        Returns:
            The window, widened to hold ``MIN_POINTS`` positions and cut at the first
            position; ``None`` when the chart has none.
        """
        if not self.xs:
            return None
        start = self.xs[-1] - days
        if len(self.xs) - bisect_left(self.xs, start) < MIN_POINTS:
            start = self.xs[max(len(self.xs) - MIN_POINTS, 0)]
        return Window(max(start, self.xs[0]), self.xs[-1])

    def clamp_width(self, width: float) -> float:
        """Bring a window width between the narrowest zoom and the whole extent."""
        extent = self.extent
        full = 0.0 if extent is None else extent.x1 - extent.x0
        return min(max(width, self.min_width), full)

    def fit(self, x0: float, width: float) -> Window | None:
        """Place a window of a given width as close to ``x0`` as the data allows.

        Args:
            x0: Wanted left end; one past either end of the data is pulled back in.
            width: Wanted width, clamped as by :meth:`clamp_width`.

        Returns:
            A window that lies inside the extent, or ``None`` when the chart has no
            positions or an input is NaN.
        """
        extent = self.extent
        if extent is None or math.isnan(x0) or math.isnan(width):
            return None
        fitted = self.clamp_width(width)
        left = max(extent.x0, min(x0, extent.x1 - fitted))
        # left + fitted can round one step past the end of the extent.
        return Window(left, min(left + fitted, extent.x1))

    def _slice(self, bounds: Window | None) -> tuple[int, int]:
        if bounds is None:
            return 0, len(self.xs)
        return bisect_left(self.xs, bounds.x0), bisect_right(self.xs, bounds.x1)
