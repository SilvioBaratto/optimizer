"""The line of text a chart shows for the point under its cursor."""

from __future__ import annotations

import math
from dataclasses import dataclass

from fund.tui.charts.axes import format_axis_value, to_date
from fund.tui.charts.frame import clean_text
from fund.tui.charts.model import ChartSpec, Ohlc, Pane, Series, SeriesKind, XAxis
from fund.tui.charts.scales import format_tick

_SEPARATOR = " · "
_LABEL_LIMIT = 40
_UNIT_LIMIT = 8
_TEXT_LIMIT = 500
_MISSING = "n/a"
# The label the price chart gives its volume series; the readout matches it in any case.
VOLUME_LABEL = "Volume"
_NUMBER_AXIS_STEP = 0.01
_PERCENT_DECIMALS = 1
_PERCENT_SCALE = 100.0
_UP = "▲"
_DOWN = "▼"
_FLAT = "■"
_LINE_LIKE = frozenset({SeriesKind.LINE, SeriesKind.AREA, SeriesKind.STEP})
_EMPTY_BAR = Ohlc(None, None, None, None)


@dataclass(frozen=True)
class Readout:
    """What the chart says about the selected point.

    Attributes:
        text: One line of printable text; empty when nothing is selected.
        x: The position the text describes, or ``None`` when nothing is selected.
    """

    text: str
    x: float | None


@dataclass(frozen=True)
class _Point:
    """One series' entry at the selected position."""

    pane: Pane
    series: Series
    index: int

    @property
    def unit(self) -> str:
        return clean_text(self.pane.unit, _UNIT_LIMIT)

    @property
    def label(self) -> str:
        return clean_text(self.series.label, _LABEL_LIMIT)

    @property
    def is_volume(self) -> bool:
        return self.series.label.casefold() == VOLUME_LABEL.casefold()

    @property
    def is_candle(self) -> bool:
        return self.series.kind is SeriesKind.CANDLE

    @property
    def value(self) -> float | None:
        """The number a change is measured on: a candle's close, else ``y``."""
        values = _values(self.series)
        return values[self.index] if self.index < len(values) else None

    @property
    def bar(self) -> Ohlc:
        bars = self.series.ohlc
        return bars[self.index] if self.index < len(bars) else _EMPTY_BAR


def _values(series: Series) -> tuple[float | None, ...]:
    if series.kind is SeriesKind.CANDLE:
        return tuple(bar.close for bar in series.ohlc)
    return series.y


def _price(value: float | None, unit: str, decimals: int) -> str:
    if value is None or not math.isfinite(value):
        return _MISSING
    return format_tick(value, 10.0**-decimals) + unit


def _volume(value: float | None, unit: str) -> str:
    if value is None or not math.isfinite(value):
        return _MISSING
    magnitude = abs(value)
    # Two significant digits of the magnitude keep a suffixed figure short (2.8M).
    step = 10.0 ** (math.floor(math.log10(magnitude)) - 1) if magnitude >= 1 else 1.0
    return format_axis_value(value, step) + unit


def _x_text(x_axis: XAxis, x: float) -> str:
    if x_axis is XAxis.DATE:
        return to_date(x).isoformat()
    return format_tick(x, _NUMBER_AXIS_STEP).rstrip("0").rstrip(".")


def _index_of(series: Series, x: float) -> int | None:
    if series.kind is SeriesKind.HEATMAP:
        return None
    try:
        return series.x.index(x)
    except ValueError:
        return None


def _points_at(spec: ChartSpec, x: float) -> list[_Point]:
    points = []
    for pane in spec.panes:
        for series in pane.series:
            index = _index_of(series, x)
            if index is not None:
                points.append(_Point(pane, series, index))
    return points


def _candle_text(point: _Point, volume: _Point | None) -> str:
    bar = point.bar
    prices = (("O", bar.open), ("H", bar.high), ("L", bar.low), ("C", bar.close))
    decimals = point.pane.decimals
    text = " ".join(
        f"{name} {_price(value, point.unit, decimals)}" for name, value in prices
    )
    if volume is not None:
        text += f" V {_volume(volume.value, volume.unit)}"
    return f"{point.label} {text}"


def _series_text(point: _Point, volume: _Point | None) -> str:
    if point.is_candle:
        return _candle_text(point, volume)
    if point.is_volume:
        return f"{point.label} {_volume(point.value, point.unit)}"
    return f"{point.label} {_price(point.value, point.unit, point.pane.decimals)}"


def _previous_value(series: Series, x: float) -> float | None:
    latest_x = -math.inf
    previous = None
    for position, value in zip(series.x, _values(series), strict=False):
        if latest_x < position < x and value is not None and math.isfinite(value):
            latest_x, previous = position, value
    return previous


def _signed(value: float, decimals: int) -> str:
    rounded = round(value, decimals)
    return f"{0.0:.{decimals}f}" if rounded == 0 else f"{rounded:+.{decimals}f}"


def _glyph(change: float, decimals: int) -> str:
    rounded = round(change, decimals)
    if rounded > 0:
        return _UP
    return _DOWN if rounded < 0 else _FLAT


def _change_text(point: _Point, x: float) -> str | None:
    current = point.value
    previous = _previous_value(point.series, x)
    if current is None or previous is None or not math.isfinite(current):
        return None
    change = current - previous
    decimals = point.pane.decimals
    text = f"{_glyph(change, decimals)} {_signed(change, decimals)}{point.unit}"
    if previous == 0:
        return text
    percent = change / abs(previous) * _PERCENT_SCALE
    return f"{text} ({_signed(percent, _PERCENT_DECIMALS)}%)"


def _change_part(points: list[_Point], x: float) -> str | None:
    for point in points:
        # The point before on an ordered line is a neighbour on a path, not an earlier
        # value, so a change against it would mean nothing.
        if point.series.ordered:
            continue
        if point.is_candle or point.series.kind in _LINE_LIKE:
            return _change_text(point, x)
    return None


def build_readout(spec: ChartSpec, x: float) -> Readout:
    """Describe the data at one position of a chart.

    Args:
        spec: The chart to read; pass the visible spec so hidden series stay out.
        x: A finite position. Only series with a point exactly at ``x`` appear.

    Returns:
        The date (or the number) of ``x``, then each series' value with its pane's
        unit. A candle series prints ``O H L C`` and, when a series named ``Volume``
        has the position too, ``V`` instead of a line of its own. The text ends with
        the signed change of the first line, area, step or candle series against its
        previous point in the whole series (``▲ +1.30 (+1.3%)``), left out when there
        is no previous point and never taken on an ordered series. Missing and
        non-finite values print ``n/a``. Text that came from the caller is cleaned of
        control characters.
    """
    points = _points_at(spec, x)
    volume = next((point for point in points if point.is_volume), None)
    folded = volume if any(point.is_candle for point in points) else None
    parts = [_x_text(spec.x_axis, x)]
    parts.extend(
        _series_text(point, folded)
        for point in points
        if folded is None or point is not folded
    )
    change = _change_part(points, x)
    if change:
        parts.append(change)
    return Readout(clean_text(_SEPARATOR.join(parts), _TEXT_LIMIT), x)
