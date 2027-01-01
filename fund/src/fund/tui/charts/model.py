"""The data a chart draws: plain, hashable values with no pandas, numpy or database.

A caller turns its own rows into a :class:`ChartSpec`; the engine reads it and draws it.
Every container is a tuple and every class is frozen, so a spec can be compared, cached
and handed across threads without copying. Dates travel as ``date.toordinal()`` floats
in ``Series.x``, which keeps the engine free of any date type.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum

# The decimals of a price, for a pane whose caller does not ask for its own.
DEFAULT_DECIMALS = 2


class SeriesKind(str, Enum):
    """How one series is drawn inside a pane."""

    LINE = "line"
    AREA = "area"
    STEP = "step"
    BAR = "bar"
    SCATTER = "scatter"
    CANDLE = "candle"
    HEATMAP = "heatmap"


class XAxis(str, Enum):
    """What the shared horizontal axis measures."""

    DATE = "date"
    NUMBER = "number"


class YScale(str, Enum):
    """How a pane maps values to rows."""

    LINEAR = "linear"
    LOG = "log"


@dataclass(frozen=True)
class Window:
    """The visible slice of the x axis, both ends included."""

    x0: float
    x1: float


@dataclass(frozen=True)
class Ohlc:
    """One bar of open, high, low and close; any price may be missing."""

    open: float | None
    high: float | None
    low: float | None
    close: float | None


@dataclass(frozen=True)
class Series:
    """One drawn data set.

    A line, area, step, bar or scatter series carries ``y``; a candle series carries
    ``ohlc``; a heatmap carries ``matrix`` with its labels and no ``x``. ``style`` is a
    key of :func:`fund.tui.charts.theme.style_for`, never a colour.

    Attributes:
        kind: How the series is drawn.
        label: Name shown in the legend and the readout.
        style: Theme key that picks the colour.
        x: Positions along the x axis, one per value; dates are ordinal floats.
        y: Values aligned with ``x``; ``None`` marks a gap.
        ohlc: Bars aligned with ``x`` for a candle series.
        matrix: Rows of cells for a heatmap; ``None`` marks a missing cell.
        row_labels: One label per matrix row.
        col_labels: One label per matrix column.
        ordered: Whether a line series is drawn through its points in the order
            given, never sorted or merged, so it may turn back along x and hold two
            points at one position. The other kinds ignore it.
        glyph: Up to two characters drawn at each point of a line, area, step or
            scatter series, over whatever is drawn there; empty draws none.

    Raises:
        ValueError: When ``y`` or ``ohlc`` is given and its length differs from ``x``.
            An empty ``y`` or ``ohlc`` means the series does not use it.
    """

    kind: SeriesKind
    label: str
    style: str
    x: tuple[float, ...] = ()
    y: tuple[float | None, ...] = ()
    ohlc: tuple[Ohlc, ...] = ()
    matrix: tuple[tuple[float | None, ...], ...] = ()
    row_labels: tuple[str, ...] = ()
    col_labels: tuple[str, ...] = ()
    ordered: bool = False
    glyph: str = ""

    def __post_init__(self) -> None:
        for name, values in (("y", self.y), ("ohlc", self.ohlc)):
            if values and len(values) != len(self.x):
                raise ValueError(
                    f"{name} has {len(values)} values for {len(self.x)} x positions"
                )


@dataclass(frozen=True)
class Pane:
    """One horizontal band of the chart, with its own y scale.

    Attributes:
        series: Series drawn in the band, in paint order.
        weight: Share of the chart height relative to the other panes.
        scale: How values map to rows.
        title: Short heading drawn in the band.
        unit: Suffix for the raw values: on the side labels of a pane that is not
            rebased, and on the figures of the readout.
        rebase: Whether the series start at 100 at the first visible bar. The side
            labels of such a pane are plain index numbers with no unit.
        priority: Order in which a pane is dropped when the chart is too small;
            a higher number goes first.
        decimals: Decimals the readout spells a value and its change with.
        draw_flat: Whether two or more equal values are drawn as a level line rather
            than reported as not enough data.
    """

    series: tuple[Series, ...]
    weight: int = 1
    scale: YScale = YScale.LINEAR
    title: str = ""
    unit: str = ""
    rebase: bool = False
    priority: int = 0
    decimals: int = DEFAULT_DECIMALS
    draw_flat: bool = False


@dataclass(frozen=True)
class ChartSpec:
    """Everything the engine needs to draw one chart.

    Attributes:
        panes: Bands stacked top to bottom, sharing the x axis.
        x_axis: What the shared horizontal axis measures.
        title: Heading drawn above the panes.
        asof: Date of the latest data, when the chart has one.
        notes: Plain-text remarks the chart shows, such as dropped values.
    """

    panes: tuple[Pane, ...]
    x_axis: XAxis = XAxis.DATE
    title: str = ""
    asof: dt.date | None = None
    notes: tuple[str, ...] = ()
