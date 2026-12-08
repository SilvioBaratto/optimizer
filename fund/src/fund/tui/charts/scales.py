"""Scales, tick selection, rebasing and drawdown for the chart engine.

Everything here is a pure function over plain numbers and dates, standard library only.
A value that is ``None``, NaN or infinite is a gap: no function raises on one, and none
mutates its input.
"""

from __future__ import annotations

import datetime as dt
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace

from fund.tui.charts.model import Pane, Series, SeriesKind, Window, YScale

_STEP_MANTISSAS = (1.0, 2.0, 2.5, 5.0, 10.0)
# Absorbs the division error that would otherwise lose a tick sitting exactly on an end.
_TICK_EPSILON = 1e-9
_FLAT_LINEAR_PAD_FRACTION = 0.05
_FLAT_LINEAR_PAD_ABSOLUTE = 1.0
_FLAT_LOG_FACTOR = 1.05
_LOG_MULTIPLIER_SETS = ((1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 5))
_DECADE_MULTIPLIERS = (1,)

_MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)
_MONTHS_PER_YEAR = 12
_DAY_TICK_MAX_SPAN_DAYS = 60
_DAY_STRIDES = (1, 2, 3, 5, 7, 10, 14, 21, 30)
_MONTH_STRIDES = (1, 2, 3, 4, 6, 12)

_DECIMALS_TOLERANCE = 1e-9
_MAX_DECIMALS = 12
_FALLBACK_FORMAT = ".15g"

_REBASE_BASE = 100.0
_UNREBASED_KINDS = (SeriesKind.CANDLE, SeriesKind.HEATMAP)


def _require_finite_domain(lo: float, hi: float) -> None:
    # Checking the span as well keeps unit() from dividing by an overflowed infinity.
    if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(hi - lo)):
        raise ValueError(f"scale ends and span must be finite, got {lo!r} to {hi!r}")


def _require_width(lo: float, hi: float) -> None:
    if not hi > lo:
        raise ValueError(f"scale needs a domain with width, got {lo!r} to {hi!r}")


@dataclass(frozen=True)
class LinearScale:
    """Maps a value to its position inside a linear domain.

    Attributes:
        lo: Value at position 0.
        hi: Value at position 1.

    Raises:
        ValueError: When an end or the span is not finite, or ``hi`` is not above
            ``lo``.
    """

    lo: float
    hi: float

    def __post_init__(self) -> None:
        _require_finite_domain(self.lo, self.hi)
        _require_width(self.lo, self.hi)

    def unit(self, value: float) -> float:
        """Return where ``value`` falls: 0 at ``lo``, 1 at ``hi``, else beyond them."""
        return (value - self.lo) / (self.hi - self.lo)


@dataclass(frozen=True)
class LogScale:
    """Maps a value to its position inside a logarithmic domain.

    Attributes:
        lo: Value at position 0; must be positive.
        hi: Value at position 1.

    Raises:
        ValueError: When ``lo`` is not positive, an end or the span is not finite, or
            ``hi`` is not above ``lo``.
    """

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not self.lo > 0:
            raise ValueError(f"log scale needs a positive domain, got lo={self.lo!r}")
        _require_finite_domain(self.lo, self.hi)
        _require_width(self.lo, self.hi)

    def unit(self, value: float) -> float:
        """Return where ``value`` falls: 0 at ``lo``, 1 at ``hi``.

        A value that is not positive has no logarithm; it lands at negative infinity,
        below the domain, so a caller that clips to the plot area hides it.
        """
        if value <= 0:
            return -math.inf
        lo_log = math.log(self.lo)
        return (math.log(value) - lo_log) / (math.log(self.hi) - lo_log)


def make_scale(kind: YScale, lo: float, hi: float) -> LinearScale | LogScale:
    """Build the scale for a pane from the extremes of its data.

    A reversed pair is put in order and a zero span is widened around the value, so a
    flat series draws as a line in the middle instead of dividing by zero.

    Args:
        kind: Whether the pane is linear or logarithmic.
        lo: Lowest value to show.
        hi: Highest value to show.

    Returns:
        A scale whose ``unit`` is 0 at the low end and 1 at the high end.

    Raises:
        ValueError: When an end is not finite, or the scale is logarithmic and ``lo``
            is not positive. Callers drop such points with :func:`positive_only` first.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"scale ends must be finite, got {lo!r} to {hi!r}")
    low, high = min(lo, hi), max(lo, hi)
    if kind is YScale.LOG:
        if low == high and low > 0:
            low, high = low / _FLAT_LOG_FACTOR, high * _FLAT_LOG_FACTOR
        return LogScale(low, high)
    if low == high:
        pad = abs(low) * _FLAT_LINEAR_PAD_FRACTION or _FLAT_LINEAR_PAD_ABSOLUTE
        low, high = low - pad, high + pad
    return LinearScale(low, high)


def _nice_step(raw: float) -> float:
    """Return the smallest 1, 2, 2.5 or 5 times a power of ten that is at least ``raw``.

    Returns 0.0 when ``raw`` is too small to take a logarithm of or no finite step
    reaches it.
    """
    if not raw >= sys.float_info.min:
        return 0.0
    base = 10.0 ** math.floor(math.log10(raw))
    step = next((m * base for m in _STEP_MANTISSAS if m * base >= raw), math.inf)
    return step if math.isfinite(step) else 0.0


def nice_ticks(lo: float, hi: float, target: int) -> tuple[float, ...]:
    """Pick round axis values inside a range.

    The spacing is 1, 2, 2.5 or 5 times a power of ten, so there are at most
    ``target + 1`` ticks.

    Args:
        lo: Low end of the range.
        hi: High end of the range.
        target: How many ticks the caller would like.

    Returns:
        The ticks in ascending order, every one within ``[lo, hi]``. Empty when the
        range has no width (pad it with :func:`make_scale` first), an end is not
        finite, or ``target`` is below one.
    """
    span = hi - lo
    if target < 1 or not math.isfinite(span) or span <= 0:
        return ()
    step = _nice_step(span / target)
    if step == 0.0:
        return ()
    # The 2.5 mantissa needs one digit more than its power of ten to print exactly.
    decimals = max(0, 1 - math.floor(math.log10(step)))
    first = math.ceil(lo / step - _TICK_EPSILON)
    last = math.floor(hi / step + _TICK_EPSILON)
    ticks = (round(index * step, decimals) for index in range(first, last + 1))
    return tuple(tick for tick in ticks if lo <= tick <= hi)


def _log_candidates(
    lo: float, hi: float, multipliers: Sequence[int]
) -> tuple[float, ...]:
    first_exponent = math.floor(math.log10(lo))
    last_exponent = math.floor(math.log10(hi))
    # Parsing the decimal text gives 0.3 rather than 3 * 0.1 = 0.30000000000000004.
    candidates = (
        float(f"{multiplier}e{exponent}")
        for exponent in range(first_exponent, last_exponent + 1)
        for multiplier in multipliers
    )
    return tuple(value for value in candidates if lo <= value <= hi)


def log_ticks(lo: float, hi: float, target: int) -> tuple[float, ...]:
    """Pick axis values for a logarithmic range.

    Prefers every multiple of a decade, then 1, 2 and 5 of each decade, then whole
    decades, thinned to every few decades when the range spans more than ``target``.

    Args:
        lo: Low end of the range; must be positive.
        hi: High end of the range.
        target: How many ticks the caller would like at most.

    Returns:
        The ticks in ascending order, every one within ``[lo, hi]``. Empty when the
        range is not positive, finite and wide, or ``target`` is below one.
    """
    if target < 1 or not (math.isfinite(hi) and 0 < lo < hi):
        return ()
    for multipliers in _LOG_MULTIPLIER_SETS:
        ticks = _log_candidates(lo, hi, multipliers)
        if len(ticks) <= target:
            return ticks
    decades = _log_candidates(lo, hi, _DECADE_MULTIPLIERS)
    return decades[:: max(1, math.ceil(len(decades) / target))]


def _decimals_for(step: float) -> int | None:
    if not (math.isfinite(step) and step > 0):
        return None
    for decimals in range(_MAX_DECIMALS + 1):
        if abs(round(step, decimals) - step) <= step * _DECIMALS_TOLERANCE:
            return decimals
    return _MAX_DECIMALS


def format_tick(value: float, step: float) -> str:
    """Format an axis value with just enough decimals to tell neighbouring ticks apart.

    Args:
        value: The tick value.
        step: Distance between ticks; sets the number of decimals. A step that is not
            positive and finite falls back to the shortest exact text of ``value``.

    Returns:
        The text, never ``-0``; empty when ``value`` is not finite.
    """
    if not math.isfinite(value):
        return ""
    decimals = _decimals_for(step)
    if decimals is None:
        return format(value, _FALLBACK_FORMAT)
    text = f"{value:.{decimals}f}"
    return text.removeprefix("-") if float(text) == 0.0 else text


def _month_index(day: dt.date) -> int:
    return day.year * _MONTHS_PER_YEAR + day.month - 1


def _month_start(index: int) -> dt.date:
    year, month = divmod(index, _MONTHS_PER_YEAR)
    return dt.date(year, month + 1, 1)


def _month_stride(count: int, target: int) -> int:
    needed = math.ceil(count / target)
    for stride in _MONTH_STRIDES:
        if stride >= needed:
            return stride
    return math.ceil(needed / _MONTHS_PER_YEAR) * _MONTHS_PER_YEAR


def _month_ticks(
    first: dt.date, last: dt.date, target: int
) -> tuple[tuple[float, str], ...]:
    # Indices, not dates, so a range ending in the last month of year 9999 never
    # builds a date in year 10000.
    first_index = _month_index(first) + (0 if first.day == 1 else 1)
    starts = [_month_start(i) for i in range(first_index, _month_index(last) + 1)]
    stride = _month_stride(len(starts), target)
    # Aligning to the calendar keeps 2-, 3-, 6- and 12-month ticks on January, April...
    chosen = [d for d in starts if _month_index(d) % stride == 0] or starts[:1]
    return tuple(
        (
            float(day.toordinal()),
            _month_label(day, with_year=position == 0 or day.month == 1),
        )
        for position, day in enumerate(chosen)
    )


def _month_label(day: dt.date, *, with_year: bool) -> str:
    name = _MONTH_NAMES[day.month - 1]
    return f"{name} {day.year}" if with_year else name


def _day_ticks(
    first: dt.date, last: dt.date, target: int
) -> tuple[tuple[float, str], ...]:
    span = (last - first).days
    stride = next(
        (s for s in _DAY_STRIDES if span // s + 1 <= target), _DAY_STRIDES[-1]
    )
    days = (first + dt.timedelta(days=offset) for offset in range(0, span + 1, stride))
    ticks = tuple(
        (float(day.toordinal()), f"{day.day:02d} {_MONTH_NAMES[day.month - 1]}")
        for day in days
    )
    # The stride list ends at 30 days, which can still leave more than ``target``.
    return ticks[:target]


def date_ticks(
    first: dt.date, last: dt.date, target: int
) -> tuple[tuple[float, str], ...]:
    """Pick calendar-aligned axis labels for a date range.

    A span of more than 60 days gets month labels (``Jan 2025``, the year only on
    January and on the first label); a shorter one gets day labels (``03 Mar``).
    Month labels are thinned to every 2, 3, 4, 6 or 12 months, or to whole years,
    when there are more than ``target``.

    Args:
        first: First date of the axis.
        last: Last date of the axis.
        target: How many labels the caller would like at most.

    Returns:
        Pairs of the date's ordinal as a float, as in ``Series.x``, and its label,
        ascending. Empty when ``first`` is after ``last`` or ``target`` is below one.
    """
    if first > last or target < 1:
        return ()
    if (last - first).days > _DAY_TICK_MAX_SPAN_DAYS:
        return _month_ticks(first, last, target)
    return _day_ticks(first, last, target)


def _usable(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def rebase(values: Sequence[float | None], anchor: int) -> tuple[float | None, ...]:
    """Scale a series so the value at ``anchor`` becomes 100.

    Args:
        values: The series; ``None``, NaN and infinity are gaps.
        anchor: Index of the value that becomes 100.

    Returns:
        The rebased series with the same length. Every entry is ``None`` when the
        anchor is out of range, a gap or zero, and a gap stays ``None``.
    """
    base = values[anchor] if 0 <= anchor < len(values) else None
    if base is None or not math.isfinite(base) or base == 0:
        return (None,) * len(values)
    scaled = (
        _REBASE_BASE * value / base if value is not None else math.nan
        for value in values
    )
    return tuple(item if math.isfinite(item) else None for item in scaled)


def drawdown(values: Sequence[float | None]) -> tuple[float | None, ...]:
    """Measure each value against the highest value seen so far.

    Args:
        values: The series, for example a net asset value; ``None``, NaN and infinity
            are gaps.

    Returns:
        Fractions of at most 0 (``-0.25`` is 25 percent below the peak), same length
        as ``values``. A gap stays ``None``, and so does every point until a positive
        peak exists.
    """
    peak = -math.inf
    result: list[float | None] = []
    for value in values:
        if value is None or not math.isfinite(value):
            result.append(None)
            continue
        peak = max(peak, value)
        result.append(value / peak - 1.0 if peak > 0 else None)
    return tuple(result)


def positive_only(
    xs: Sequence[float], ys: Sequence[float | None]
) -> tuple[tuple[float, ...], tuple[float, ...], int]:
    """Keep the points a logarithmic scale can show.

    Args:
        xs: Positions, one per value.
        ys: Values aligned with ``xs``.

    Returns:
        The kept positions, the kept values and the number of points dropped: those
        whose value is zero, negative, ``None``, NaN or infinite, or whose position
        is not finite.

    Raises:
        ValueError: When ``xs`` and ``ys`` differ in length.
    """
    if len(xs) != len(ys):
        raise ValueError(f"xs and ys differ in length: {len(xs)} against {len(ys)}")
    kept = [
        (x, y)
        for x, y in zip(xs, ys, strict=True)
        if y is not None and math.isfinite(x) and math.isfinite(y) and y > 0
    ]
    return (
        tuple(x for x, _ in kept),
        tuple(y for _, y in kept),
        len(xs) - len(kept),
    )


def _first_visible_index(series: Series, window: Window) -> int | None:
    # strict=False: an empty ``y`` means the series carries no values, so nothing pairs.
    for index, (x, y) in enumerate(zip(series.x, series.y, strict=False)):
        if _usable(y) and window.x0 <= x <= window.x1:
            return index
    return None


def _rebase_series(series: Series, window: Window) -> Series:
    if series.kind in _UNREBASED_KINDS:
        return series
    anchor = _first_visible_index(series, window)
    if anchor is None:
        return series
    return replace(series, y=rebase(series.y, anchor))


def rebase_pane(pane: Pane, window: Window) -> Pane:
    """Rebase every series of a pane to 100 at the first bar the window shows.

    Args:
        pane: The pane; only one with ``rebase`` set is changed.
        window: The visible slice of the x axis.

    Returns:
        ``pane`` itself when it does not rebase, else a new pane whose line, area,
        step, bar and scatter series are rebased at their own first usable point
        inside ``window``. Candle and heatmap series, and a series with no usable
        point in the window, are kept as they are. The input is never changed.
    """
    if not pane.rebase:
        return pane
    return replace(pane, series=tuple(_rebase_series(s, window) for s in pane.series))
