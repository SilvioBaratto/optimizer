"""Pure builders that turn price bars, NAV points and frontiers into a chart spec.

A caller maps its own rows onto the plain tuples taken here, so this module imports
nothing from ``fund.observe`` and the chart package stays free of the database and the
agent stack. Colours never appear: every series names a theme key. Text that came from
the caller (symbols, units) goes into the spec as it is, and the engine cleans it when
it draws.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from fund.tui.charts.model import (
    DEFAULT_DECIMALS,
    ChartSpec,
    Ohlc,
    Pane,
    Series,
    SeriesKind,
    XAxis,
    YScale,
)
from fund.tui.charts.readout import VOLUME_LABEL
from fund.tui.charts.scales import drawdown

__all__ = [
    "NO_FX_NOTE",
    "BarData",
    "PriceStyle",
    "column_spec",
    "frontier_spec",
    "growth_spec",
    "nav_spec",
    "price_spec",
]

NO_FX_NOTE = "local currency, no FX adjustment"

_MAIN_WEIGHT = 3
_LOWER_WEIGHT = 1
# A pane with a higher priority is the first one dropped when the chart gets short.
_DROPPED_FIRST = 1
_NAV_LABEL = "NAV"
_BENCHMARK_LABEL = "Benchmark"
_DRAWDOWN_LABEL = "Drawdown"
# Said on the line itself: the history is worked out from weights, nobody lived it.
_SIMULATED_LABEL = "Portfolio (simulated)"
_GROWTH_TITLE = "Growth of 100"
_PRICE_STYLE = "price"
_BENCHMARK_STYLE = "benchmark"
_VOLUME_STYLE = "volume"
_DRAWDOWN_STYLE = "drawdown"
_PERCENT_UNIT = "%"
_PERCENT_SCALE = 100.0
_PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
_FRONTIER_TITLE = "Frontier"
_MARK_STYLE = "label"
_SELECTED_LABEL = "selected"
_SELECTED_GLYPH = "◆"
_SELECTED_STYLE = "cross"


class PriceStyle(str, Enum):
    """How the price pane draws the bars of an instrument."""

    CANDLES = "candles"
    LINE = "line"
    AREA = "area"


_CLOSE_KINDS = {PriceStyle.LINE: SeriesKind.LINE, PriceStyle.AREA: SeriesKind.AREA}


@dataclass(frozen=True)
class BarData:
    """The daily bars of one instrument, as plain tuples.

    Every price column stays in ``unit`` and nothing here converts a currency. A price
    or volume a bar lacks is ``None``, never zero.

    Attributes:
        symbol: The instrument's symbol, used as the chart title and series label.
        unit: The price unit as stored, such as ``USD`` or the minor unit ``GBp``;
            ``None`` when it is not known.
        asof: Date of the newest bar, or ``None`` when there is none.
        dates: Bar dates, ascending.
        open: Opening prices, one per date.
        high: Highest prices, one per date.
        low: Lowest prices, one per date.
        close: Closing prices, one per date.
        volume: Traded volumes, one per date.

    Raises:
        ValueError: When a price or volume column does not have one entry per date.
    """

    symbol: str
    unit: str | None
    asof: dt.date | None
    dates: tuple[dt.date, ...]
    open: tuple[float | None, ...]
    high: tuple[float | None, ...]
    low: tuple[float | None, ...]
    close: tuple[float | None, ...]
    volume: tuple[float | None, ...]

    def __post_init__(self) -> None:
        for name in _PRICE_COLUMNS:
            column = getattr(self, name)
            if len(column) != len(self.dates):
                raise ValueError(
                    f"{name} has {len(column)} values for {len(self.dates)} dates"
                )


def _ordinals(days: Sequence[dt.date]) -> tuple[float, ...]:
    return tuple(float(day.toordinal()) for day in days)


def _candles(bars: BarData) -> Series:
    ohlc = tuple(
        Ohlc(*prices)
        for prices in zip(bars.open, bars.high, bars.low, bars.close, strict=True)
    )
    return Series(
        SeriesKind.CANDLE, bars.symbol, _PRICE_STYLE, _ordinals(bars.dates), ohlc=ohlc
    )


def _closes(bars: BarData, kind: SeriesKind, style: str) -> Series:
    return Series(kind, bars.symbol, style, _ordinals(bars.dates), y=bars.close)


def _price_series(bars: BarData, style: PriceStyle) -> Series:
    if style is PriceStyle.CANDLES:
        return _candles(bars)
    return _closes(bars, _CLOSE_KINDS[style], _PRICE_STYLE)


def _volume_pane(bars: BarData) -> Pane:
    volume = Series(
        SeriesKind.BAR,
        VOLUME_LABEL,
        _VOLUME_STYLE,
        _ordinals(bars.dates),
        y=bars.volume,
    )
    return Pane(
        (volume,), weight=_LOWER_WEIGHT, title=VOLUME_LABEL, priority=_DROPPED_FIRST
    )


def _units_differ(left: BarData, right: BarData) -> bool:
    # Case matters: GBp (pence) and GBP (pounds) differ by a factor of 100.
    return bool(left.unit and right.unit and left.unit != right.unit)


def _require_aligned(
    dates: Sequence[dt.date],
    values: Sequence[float],
    benchmark: Sequence[float | None],
) -> None:
    # An empty benchmark means there is none; only a partial one is misaligned.
    if len(values) != len(dates) or (benchmark and len(benchmark) != len(dates)):
        raise ValueError(
            f"dates, values and benchmark differ in length: {len(dates)}, "
            f"{len(values)}, {len(benchmark)}"
        )


def _compared_lines(
    x: tuple[float, ...],
    values: Sequence[float],
    benchmark: Sequence[float | None],
    *,
    labels: tuple[str, str],
) -> tuple[Series, ...]:
    """Draw ``values`` and, when it has any level, the benchmark beside them."""
    own_label, benchmark_label = labels
    lines = [Series(SeriesKind.LINE, own_label, _PRICE_STYLE, x, y=tuple(values))]
    if any(level is not None for level in benchmark):
        lines.append(
            Series(
                SeriesKind.LINE,
                benchmark_label,
                _BENCHMARK_STYLE,
                x,
                y=tuple(benchmark),
            )
        )
    return tuple(lines)


def _drawdown_percent(nav: Sequence[float]) -> tuple[float | None, ...]:
    # A pane unit only labels the values, so the percent sign needs percent values; the
    # strip beside the chart prints the same drawdown as a percentage.
    return tuple(
        None if level is None else level * _PERCENT_SCALE for level in drawdown(nav)
    )


def price_spec(
    bars: BarData,
    *,
    style: PriceStyle = PriceStyle.CANDLES,
    log: bool = False,
    benchmark: BarData | None = None,
    vs_benchmark: bool = False,
) -> ChartSpec:
    """Build the price chart of one instrument: the price pane over a volume pane.

    Args:
        bars: The instrument's bars.
        style: How the price pane draws them. Ignored while a benchmark is compared.
        log: Whether the price pane uses a logarithmic scale.
        benchmark: Bars of a comparison instrument. It is drawn only with
            ``vs_benchmark``: on the shared price scale a raw benchmark at another
            level would flatten the candles, and the engine has no second axis.
        vs_benchmark: Whether to compare the two closes. The price pane then draws
            both as lines rebased to 100 at the first visible bar; candles are never
            rebased. Without a ``benchmark`` the flag has no effect.

    Returns:
        A spec whose price pane is three times as tall as the volume pane, which is
        dropped first when the chart is short. The price pane's unit is the stored one
        and the prices are unchanged. Comparing two instruments whose units are both
        known and differ adds the note ``local currency, no FX adjustment``.
    """
    compared = benchmark if vs_benchmark else None
    if compared is None:
        lines = (_price_series(bars, style),)
        notes: tuple[str, ...] = ()
    else:
        lines = (
            _closes(bars, SeriesKind.LINE, _PRICE_STYLE),
            _closes(compared, SeriesKind.LINE, _BENCHMARK_STYLE),
        )
        notes = (NO_FX_NOTE,) if _units_differ(bars, compared) else ()
    price = Pane(
        lines,
        weight=_MAIN_WEIGHT,
        scale=YScale.LOG if log else YScale.LINEAR,
        title="Price",
        unit=bars.unit or "",
        rebase=compared is not None,
    )
    return ChartSpec(
        (price, _volume_pane(bars)), XAxis.DATE, bars.symbol, bars.asof, notes
    )


def nav_spec(
    dates: Sequence[dt.date],
    nav: Sequence[float],
    benchmark: Sequence[float | None],
    *,
    base_currency: str,
    asof: dt.date | None,
) -> ChartSpec:
    """Build the NAV chart of a portfolio: NAV and benchmark over a drawdown pane.

    Args:
        dates: Dates of the marks, ascending.
        nav: The portfolio value on each date in ``base_currency``. The series keeps
            these raw values and the pane rebases them, so the readout still shows
            the money figure.
        benchmark: The benchmark level on each date, ``None`` where it has none; an
            empty sequence, or one with no level at all, leaves the benchmark out.
        base_currency: The currency of ``nav``, shown as the pane's unit.
        asof: Date of the newest mark, or ``None`` when there is none.

    Returns:
        A spec whose NAV pane (the NAV and the benchmark, both rebased to 100 at the
        first visible mark) is three times as tall as the drawdown pane, which is
        dropped first when the chart is short. The drawdown is each value against its
        running peak, in percent and at most 0 (``-25.0`` is 25 percent below the
        peak), and its pane's unit is ``%``. Fewer than two points still give a valid
        spec: the engine draws a single dot or, with none, says there is not enough
        data.

    Raises:
        ValueError: When ``nav`` or a non-empty ``benchmark`` does not have one entry
            per date.
    """
    _require_aligned(dates, nav, benchmark)
    x = _ordinals(dates)
    nav_pane = Pane(
        _compared_lines(x, nav, benchmark, labels=(_NAV_LABEL, _BENCHMARK_LABEL)),
        weight=_MAIN_WEIGHT,
        title=_NAV_LABEL,
        unit=base_currency,
        rebase=True,
    )
    curve = Series(
        SeriesKind.AREA, _DRAWDOWN_LABEL, _DRAWDOWN_STYLE, x, y=_drawdown_percent(nav)
    )
    drawdown_pane = Pane(
        (curve,),
        weight=_LOWER_WEIGHT,
        title=_DRAWDOWN_LABEL,
        unit=_PERCENT_UNIT,
        priority=_DROPPED_FIRST,
    )
    return ChartSpec((nav_pane, drawdown_pane), XAxis.DATE, _NAV_LABEL, asof)


def growth_spec(
    dates: Sequence[dt.date],
    portfolio: Sequence[float],
    benchmark: Sequence[float | None],
    *,
    benchmark_label: str,
    asof: dt.date | None,
) -> ChartSpec:
    """Build the growth of a simulated portfolio beside its benchmark, both rebased.

    Args:
        dates: The days of the history, ascending.
        portfolio: Growth of the portfolio on each date.
        benchmark: Growth of the benchmark on each date, ``None`` where it has no
            history; an empty sequence, or one with no level at all, leaves it out.
        benchmark_label: The benchmark's name in the legend and the readout.
        asof: Date of the newest day, or ``None``.

    Returns:
        A spec of one pane that rebases each line to 100 at its own first visible
        point, so a benchmark that starts later is 100 where it starts. A flat line
        is drawn as one.

    Raises:
        ValueError: When ``portfolio`` or a non-empty ``benchmark`` does not have one
            entry per date.
    """
    _require_aligned(dates, portfolio, benchmark)
    lines = _compared_lines(
        _ordinals(dates),
        portfolio,
        benchmark,
        labels=(_SIMULATED_LABEL, benchmark_label),
    )
    pane = Pane(lines, title=_GROWTH_TITLE, rebase=True, draw_flat=True)
    return ChartSpec((pane,), XAxis.DATE, _GROWTH_TITLE, asof)


def _ordered_line(
    label: str,
    style: str,
    points: Sequence[tuple[float, float]],
    *,
    glyph: str = "",
) -> Series:
    return Series(
        SeriesKind.LINE,
        label,
        style,
        tuple(x for x, _ in points),
        y=tuple(y for _, y in points),
        ordered=True,
        glyph=glyph,
    )


def frontier_spec(
    curves: Sequence[tuple[str, str, Sequence[tuple[float, float]]]],
    marks: Sequence[tuple[str, float, float]],
    selected: tuple[float, float] | None,
    *,
    x_label: str,
    y_label: str,
) -> ChartSpec:
    """Build the chart of efficient frontiers with single points marked on it.

    Args:
        curves: ``(label, style, points)`` per curve, the points ``(x, y)`` in the
            order of their portfolios; each is joined in that order. A curve without
            points is left out. ``style`` is a theme key.
        marks: ``(glyph, x, y)`` per marked point, the glyph up to two characters. A
            later mark is drawn over an earlier one, and one that cannot be drawn
            whole and apart from it is left out, so the least important come first.
        selected: The ``(x, y)`` of the point to highlight, drawn over every mark, or
            ``None``.
        x_label: What the horizontal axis measures, and over what time.
        y_label: What the vertical axis measures, and over what time.

    Returns:
        A spec on a number axis whose one pane holds the curves, then the marks, then
        the selected point. Its note names the two axes.
    """
    lines = [_ordered_line(*curve) for curve in curves if curve[2]]
    lines += [
        _ordered_line(glyph, _MARK_STYLE, ((x, y),), glyph=glyph)
        for glyph, x, y in marks
    ]
    if selected is not None:
        lines.append(
            _ordered_line(
                _SELECTED_LABEL, _SELECTED_STYLE, (selected,), glyph=_SELECTED_GLYPH
            )
        )
    pane = Pane(tuple(lines), title=_FRONTIER_TITLE, draw_flat=True)
    axes = f"across: {x_label} · up: {y_label}"
    return ChartSpec((pane,), XAxis.NUMBER, _FRONTIER_TITLE, notes=(axes,))


def column_spec(
    dates: Sequence[dt.date],
    values: Sequence[float | None],
    *,
    label: str,
    unit: str = "",
    asof: dt.date | None = None,
    decimals: int = DEFAULT_DECIMALS,
    draw_flat: bool = False,
) -> ChartSpec:
    """Build the chart of one table column: a single line over its dates.

    Args:
        dates: Dates of the rows, ascending. They are drawn in the order given and are
            never sorted here.
        values: The column's value on each date, ``None`` where the row has none.
            A missing value is a gap, never zero, and the line breaks there.
        label: The column's name, used as the chart title, the pane title and the
            series label.
        unit: The pane's unit as stored, shown on the readout; empty when unknown.
        asof: Date of the newest row, or ``None`` when there is none.
        decimals: Decimals the readout spells a value and its change with; a column of
            small figures needs more than the two of a price.
        draw_flat: Whether a column whose values are all equal is drawn as a level
            line rather than reported as not enough data.

    Returns:
        A spec with one linear pane that draws the values unchanged on a date axis.
        Fewer than two points still give a valid spec: the engine draws a single dot
        or, with none, says there is not enough data.

    Raises:
        ValueError: When ``values`` does not have one entry per date.
    """
    if len(values) != len(dates):
        raise ValueError(f"column has {len(values)} values for {len(dates)} dates")
    line = Series(
        SeriesKind.LINE, label, _PRICE_STYLE, _ordinals(dates), y=tuple(values)
    )
    pane = Pane((line,), title=label, unit=unit, decimals=decimals, draw_flat=draw_flat)
    return ChartSpec((pane,), XAxis.DATE, label, asof)
