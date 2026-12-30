"""What the PORT screen says: yearly figures, rolling figure and the two breakdowns.

The module is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe``
module and no reader.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

from fund.analysis_types import (
    GROWTH_BASE,
    ROLLING_DAYS,
    STALE_AFTER_DAYS,
    BehaviourFigures,
    BenchmarkNote,
    EarnedByGrouping,
    HoldingFacts,
    MadeOfGrouping,
    RollingFigure,
    Slice,
)
from fund.tui._views.analysis_model import (
    BAR_CELLS,
    NO_FIGURE,
    PART_GAP,
    PERCENT_FACTOR,
    TALLER_HINT,
    bar,
    benchmark_sentence,
    percent,
    switch,
)
from fund.tui._views.instrument_text import safe

__all__ = [
    "GrowthSeries",
    "RollingSeries",
    "earned_by_lines",
    "growth_heading",
    "growth_line",
    "growth_series",
    "made_of_lines",
    "rolling_heading",
    "rolling_line",
    "rolling_sentence",
    "rolling_series",
    "slice_rows",
    "summary_lines",
    "uses_estimates",
]

_ROLLING_TITLE = "Rolling 6 months"
_ROLLING_LABELS = {
    RollingFigure.VOLATILITY: "volatility",
    RollingFigure.SHARPE: "Sharpe",
    RollingFigure.BETA: "beta",
}
_MADE_OF_LABELS = {
    MadeOfGrouping.ASSET_CLASS: "asset class",
    MadeOfGrouping.SECTOR: "sector",
    MadeOfGrouping.CURRENCY: "currency",
}
_EARNED_BY_LABELS = {
    EarnedByGrouping.HOLDING: "holding",
    EarnedByGrouping.SECTOR: "sector",
}
# Asset classes are stored as identifiers.
_LABEL_WORDS = {"fixed_income": "fixed income", "multi_asset": "multi asset"}
_ESTIMATES = "Funds are split by the sector weights they report: estimates."
_FIGURE_GAP = "  "
_LABEL_CHARS = 22
_WEIGHT_HEADING = "Weight"
_PART_HEADING = "Part"
# The longest part of a return a row can carry, a loss in the hundreds.
_PART_WIDTH = len("-100.0%")


class GrowthSeries(NamedTuple):
    """The growth of the portfolio beside its benchmark, ready to draw.

    Attributes:
        since: The day both lines start on, where that is later than the first day of
            the history; else ``None``.
        dates: The days drawn.
        portfolio: Growth of the portfolio on each day.
        benchmark: Growth of the benchmark on each day, ``None`` where it has no
            history; empty when there is nothing to compare with.
    """

    since: dt.date | None
    dates: tuple[dt.date, ...]
    portfolio: tuple[float, ...]
    benchmark: tuple[float | None, ...]


class RollingSeries(NamedTuple):
    """A rolling figure ready to draw.

    Attributes:
        label: The chart's name.
        unit: ``%`` for volatility, whose values are in percent; else empty.
        dates: The days from the first one with a value.
        values: The figure on each, ``None`` where it cannot be computed.
    """

    label: str
    unit: str
    dates: tuple[dt.date, ...]
    values: tuple[float | None, ...]


def summary_lines(
    figures: BehaviourFigures,
    benchmark_label: str | None,
    note: BenchmarkNote | None,
) -> tuple[str, ...]:
    """Say how the history would have gone, and against its benchmark.

    Args:
        figures: The behaviour figures.
        benchmark_label: The benchmark's symbol, or ``None`` when none is named.
        note: Why there is nothing to compare with, or ``None``.

    Returns:
        A line of yearly figures, one of extremes with the days used, and one about
        the benchmark, which says from when or to when it is compared if that is not
        the whole history. A figure that does not exist reads ``—``.
    """
    yearly = (
        f"Return a year {percent(figures.annual_return)}",
        f"Volatility {percent(figures.volatility)}",
        f"Sharpe {_ratio(figures.sharpe)}",
        f"Sortino {_ratio(figures.sortino)}",
    )
    extremes = (
        f"Max drawdown {percent(-figures.max_drawdown)}",
        f"Best day {percent(figures.best_day)}",
        f"Worst day {percent(figures.worst_day)}",
    )
    days = f"{len(figures.dates)} daily returns"
    return (
        _FIGURE_GAP.join(yearly),
        PART_GAP.join((_FIGURE_GAP.join(extremes), days)),
        _benchmark_line(figures, benchmark_label, note),
    )


def growth_series(figures: BehaviourFigures) -> GrowthSeries:
    """Start the portfolio and its benchmark on one day, so their levels compare.

    Args:
        figures: The behaviour figures.

    Returns:
        The whole history, or, where the benchmark starts later than it, both lines
        from that day with 100 on it.
    """
    since = _late_start(figures)
    if since is None:
        return GrowthSeries(
            None, figures.dates, figures.growth, figures.benchmark_growth
        )
    start = figures.dates.index(since)
    level_at_start = figures.growth[start]
    portfolio = tuple(
        GROWTH_BASE * (level / level_at_start) for level in figures.growth[start:]
    )
    return GrowthSeries(
        since, figures.dates[start:], portfolio, figures.benchmark_growth[start:]
    )


def growth_heading(title: str, series: GrowthSeries) -> str:
    """Name the growth, with the day it starts on where that is not the first.

    Args:
        title: The chart's title.
        series: The series drawn under it.

    Returns:
        The heading.
    """
    return title if series.since is None else f"{title} from {series.since}"


def growth_line(title: str, series: GrowthSeries, benchmark_label: str | None) -> str:
    """Say where 100 invested would stand, for a screen too short for the chart.

    Args:
        title: The chart's title, which the line stands in for.
        series: The series the chart would draw.
        benchmark_label: The benchmark's symbol, or ``None``.

    Returns:
        The line.
    """
    standing = f"{growth_heading(title, series)}: portfolio {series.portfolio[-1]:.1f}"
    compared = [level for level in series.benchmark if level is not None]
    if compared:
        standing = f"{standing}, {safe(benchmark_label, _LABEL_CHARS)} "
        standing += f"{compared[-1]:.1f}"
    return f"{standing} {TALLER_HINT}"


def rolling_heading(figure: RollingFigure) -> str:
    """Name the rolling figures, the one followed in brackets.

    Args:
        figure: The figure followed.

    Returns:
        The line.
    """
    return f"{_ROLLING_TITLE}: {switch(_ROLLING_LABELS, figure)}"


def rolling_series(
    figures: BehaviourFigures, figure: RollingFigure
) -> RollingSeries | None:
    """Ready the rolling figure for its chart.

    Args:
        figures: The behaviour figures, computed with ``figure``.
        figure: The figure followed.

    Returns:
        The series from its first value, or ``None`` when it has none.
    """
    first = next(
        (at for at, value in enumerate(figures.rolling) if value is not None), None
    )
    if first is None:
        return None
    in_percent = figure is RollingFigure.VOLATILITY
    scale = PERCENT_FACTOR if in_percent else 1.0
    values = tuple(
        None if value is None else value * scale for value in figures.rolling[first:]
    )
    label = f"{_ROLLING_TITLE} {_ROLLING_LABELS[figure]}"
    unit = "%" if in_percent else ""
    return RollingSeries(label, unit, figures.dates[first:], values)


def rolling_sentence(figures: BehaviourFigures, figure: RollingFigure) -> str:
    """Say why there is no rolling figure to draw.

    Args:
        figures: The behaviour figures.
        figure: The figure followed.

    Returns:
        The sentence: the history is too short, or the figure has no value.
    """
    if not figures.rolling:
        return (
            f"rolling figures need more than {ROLLING_DAYS} daily returns; "
            f"this history has {len(figures.dates)}"
        )
    label = _ROLLING_LABELS[figure]
    return f"no rolling {label} can be worked out over this history"


def rolling_line(series: RollingSeries) -> str:
    """Say the rolling figure's latest value, for a screen too short for the chart.

    Args:
        series: A series with at least one value.

    Returns:
        The line.
    """
    day, value = next(
        (day, value)
        for day, value in zip(
            reversed(series.dates), reversed(series.values), strict=True
        )
        if value is not None
    )
    shown = f"{value:.1f}%" if series.unit else _ratio(value)
    return f"latest {shown} on {day} {TALLER_HINT}"


def made_of_lines(
    grouping: MadeOfGrouping,
    slices: Sequence[Slice],
    *,
    width: int,
    estimated: bool,
) -> tuple[str, ...]:
    """Lay out what the portfolio is made of.

    Args:
        grouping: What the slices group by.
        slices: The groups, heaviest first.
        width: The columns a row may take.
        estimated: Whether a fund's reported sector weights are among the holdings.

    Returns:
        The heading with the grouping in brackets, a row per group and, for sectors
        built on fund weights, the note that they are estimates.
    """
    heading = f"Made of  {switch(_MADE_OF_LABELS, grouping)}"
    note = (_ESTIMATES,) if estimated and grouping is MadeOfGrouping.SECTOR else ()
    return (heading, *slice_rows(slices, width=width), *note)


def earned_by_lines(
    grouping: EarnedByGrouping,
    slices: Sequence[Slice],
    *,
    width: int,
    estimated: bool,
) -> tuple[str, ...]:
    """Lay out which holdings or sectors earned the average yearly return.

    Args:
        grouping: What the slices group by.
        slices: The groups, the largest part first.
        width: The columns a row may take.
        estimated: Whether a fund's reported sector weights are among the holdings.

    Returns:
        The heading with the grouping in brackets, a sentence that the parts are of
        the arithmetic average and not of the compounded return, the column names, a
        row per group and, for sectors built on fund weights, the estimate note.
    """
    heading = f"Earned by  {switch(_EARNED_BY_LABELS, grouping)}"
    average = percent(sum(row.part_of_return or 0.0 for row in slices))
    meaning = (
        f"Parts of the average (arithmetic) yearly return, {average}, not compounded."
    )
    columns = (
        f"{'':<{_label_width(slices)}}{_FIGURE_GAP}{_WEIGHT_HEADING}"
        f"{_FIGURE_GAP}{_PART_HEADING:>{_PART_WIDTH}}"
    )
    note = (_ESTIMATES,) if estimated and grouping is EarnedByGrouping.SECTOR else ()
    return (heading, meaning, columns, *slice_rows(slices, width=width), *note)


def slice_rows(slices: Sequence[Slice], *, width: int) -> tuple[str, ...]:
    """Lay each group out with its weight, its part of the return if it has one, a bar.

    Args:
        slices: The groups, in the order to show them.
        width: The columns a row may take; a narrow one shortens the bars.

    Returns:
        One row per group. The bar shows the part of the return where there is one,
        else the weight; a group at zero or below has none.
    """
    labels = _label_width(slices)
    measures = [
        row.weight if row.part_of_return is None else row.part_of_return
        for row in slices
    ]
    figures = [_slice_figures(row) for row in slices]
    taken = labels + max(map(len, figures), default=0) + 2 * len(_FIGURE_GAP)
    cells = max(min(BAR_CELLS, width - taken), 0)
    largest = max(measures, default=0.0)
    return tuple(
        f"{_label(row.label):<{labels}}{_FIGURE_GAP}{shown}{_FIGURE_GAP}"
        f"{bar(measure, largest=largest, cells=cells)}".rstrip()
        for row, shown, measure in zip(slices, figures, measures, strict=True)
    )


def uses_estimates(analysed: Iterable[str], facts: Mapping[str, HoldingFacts]) -> bool:
    """Say whether a sector table of these holdings rests on a fund's weights.

    Args:
        analysed: The holdings in the figures.
        facts: What is stored about each holding.

    Returns:
        Whether any of them is split by the sector weights it reports.
    """
    return any(ticker in facts and facts[ticker].estimated for ticker in analysed)


def _benchmark_line(
    figures: BehaviourFigures, label: str | None, note: BenchmarkNote | None
) -> str:
    if note is not None:
        return benchmark_sentence(note, label)
    against = f"Against {safe(label, _LABEL_CHARS)}:"
    if figures.benchmark_from is None:
        return f"{against} no day of this history to compare"
    return (
        f"{against} beta {_ratio(figures.beta)}, "
        f"tracking error {percent(figures.tracking_error)}{_compared_span(figures)}"
    )


def _compared_span(figures: BehaviourFigures) -> str:
    """Say from and to when the benchmark is compared, where that is not all of it."""
    last = max(
        day
        for day, level in zip(figures.dates, figures.benchmark_growth, strict=True)
        if level is not None
    )
    late = _late_start(figures)
    since = f" from {late}" if late else ""
    ends_early = (figures.dates[-1] - last).days > STALE_AFTER_DAYS
    until = f" to {last}" if ends_early else ""
    return f", compared{since}{until}" if since or until else ""


def _late_start(figures: BehaviourFigures) -> dt.date | None:
    """Return the benchmark's first compared day, if the history starts before it."""
    first = figures.benchmark_from
    return None if first == figures.dates[0] else first


def _ratio(value: float | None) -> str:
    # Adding zero keeps a rounded nothing from reading "-0.00".
    return NO_FIGURE if value is None else f"{round(value, 2) + 0.0:.2f}"


def _label(label: str) -> str:
    return safe(_LABEL_WORDS.get(label, label), _LABEL_CHARS)


def _label_width(slices: Sequence[Slice]) -> int:
    return max((len(_label(row.label)) for row in slices), default=0)


def _slice_figures(row: Slice) -> str:
    weight = f"{percent(row.weight):>{len(_WEIGHT_HEADING)}}"
    if row.part_of_return is None:
        return weight
    return f"{weight}{_FIGURE_GAP}{percent(row.part_of_return):>{_PART_WIDTH}}"
