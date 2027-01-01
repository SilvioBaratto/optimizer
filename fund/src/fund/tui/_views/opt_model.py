"""The words and the table of OPT, the screen of optimiser rows.

The table sets each row's fitted figures beside its held-out ones; the detail says what
the row under the cursor was computed with and what it gives. Nothing here ranks the
rows. A setting that does not act on a row is never listed as if it did.

This module imports the standard library and pure modules only, never Textual.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

from fund.analysis_types import MIN_SHARED_DAYS, Period
from fund.lab_types import ViewMethod, ViewStart, black_litterman_allows
from fund.opt_rules import RowContext, greyed, row_values, settings_of
from fund.opt_types import HELD_FROM, Figures, Optimiser, held_out_days
from fund.tui._views.analysis_model import NO_FIGURE, PART_GAP, percent
from fund.tui._views.anr_actions import one_line
from fund.tui._views.est_model import RETURN_LABELS, RISK_LABELS
from fund.tui._views.lab_model import counted
from fund.tui._views.stored_text import wrap_text

if TYPE_CHECKING:
    from fund.lab_types import View
    from fund.opt_types import OptRow, RowResult, SettingValue
    from fund.tui.row_store import SavedRows

__all__ = [
    "MEASURE_WORDS",
    "NOW_LABEL",
    "NOW_NUMBER",
    "OBJECTIVE_WORDS",
    "OPTIMISER_WORDS",
    "VIEW_METHOD_WORDS",
    "VIEW_START_WORDS",
    "Frame",
    "Line",
    "Shown",
    "Table",
    "detail_lines",
    "header_note",
    "held_out_heading",
    "opt_table",
    "packed",
    "rows_sentence",
    "setting_word",
    "uses_views",
    "weight_lines",
]

NOW_NUMBER = "now"
NOW_LABEL = "As held"

_COMPUTING = "computing…"
_DOT = "●"
_FITTED = "fitted on all days"
# A held-out stretch shorter than this many months is said in days.
_FEWEST_MONTHS = 2
_VIEWS_NOTE = "The views were typed knowing the held-out period."
_BENCHMARK_UNCOVERED = (
    "The stored benchmark does not cover this period, so rows do not use it."
)
_ROWS_READING = "reading the saved rows…"
_ROWS_UNREACHED = (
    "The store cannot be reached, so the rows are not shown; press r to try again."
)
_ROWS_UNREADABLE = (
    "The saved rows cannot be read, so none are shown; they are left as they are."
)
_NO_ROWS = "There are no rows."

_FIGURE_HEADINGS = ("Return", "Vol", "Sharpe")
_HEADINGS = (*_FIGURE_HEADINGS, *_FIGURE_HEADINGS, "Largest", "Breaks")
# The space before each figure column. The last two have one, since their headings
# already pad them and an 80-column screen needs the room for the labels.
_GAPS = (2, 1, 1, 2, 1, 1, 1, 1)
_GROUP_COLUMNS = len(_FIGURE_HEADINGS)
_NUMBER_WIDTH = len(NOW_NUMBER)
_MIN_LABEL_WIDTH = 8
# Wider than this, the figures drift too far from their label to be read across.
_MAX_LABEL_WIDTH = 24
_NAME_CHARS = 24
_MONTHS_A_YEAR = 12

OPTIMISER_WORDS: Mapping[Optimiser, str] = MappingProxyType(
    {
        Optimiser.MEAN_RISK: "mean-risk",
        Optimiser.ROBUST_MEAN_RISK: "robust mean-risk",
        Optimiser.RISK_BUDGETING: "risk budgeting",
        Optimiser.MAX_DIVERSIFICATION: "max diversification",
        Optimiser.ROBUST_CVAR: "robust CVaR",
        Optimiser.BENCHMARK_TRACKER: "benchmark tracker",
        Optimiser.HRP: "HRP",
        Optimiser.HERC: "HERC",
        Optimiser.SCHUR: "Schur",
        Optimiser.NESTED_CLUSTERS: "nested clusters",
        Optimiser.STACKING: "stacking",
        Optimiser.INVERSE_VOLATILITY: "inverse volatility",
        Optimiser.EQUAL_WEIGHT: "equal weight",
        Optimiser.RANDOM: "random",
    }
)
OBJECTIVE_WORDS: Mapping[str, str] = MappingProxyType(
    {
        "minimize_risk": "min risk",
        "maximize_return": "max return",
        "maximize_utility": "max utility",
        "maximize_ratio": "max ratio",
    }
)
MEASURE_WORDS: Mapping[str, str] = MappingProxyType(
    {
        "variance": "variance",
        "semi_variance": "semi-variance",
        "standard_deviation": "standard deviation",
        "semi_deviation": "semi-deviation",
        "mean_absolute_deviation": "mean absolute deviation",
        "first_lower_partial_moment": "first lower partial moment",
        "cvar": "CVaR",
        "evar": "EVaR",
        "worst_realization": "worst realisation",
        "cdar": "CDaR",
        "max_drawdown": "maximum drawdown",
        "average_drawdown": "average drawdown",
        "edar": "EDaR",
        "ulcer_index": "ulcer index",
        "gini_mean_difference": "Gini mean difference",
    }
)
VIEW_METHOD_WORDS: Mapping[str, str] = MappingProxyType(
    {
        ViewMethod.ENTROPY_POOLING.value: "entropy pooling",
        ViewMethod.BLACK_LITTERMAN.value: "Black-Litterman",
    }
)
VIEW_START_WORDS: Mapping[str, str] = MappingProxyType(
    {
        ViewStart.CANDIDATES.value: "the candidates' estimates",
        ViewStart.EQUILIBRIUM.value: "equilibrium returns",
    }
)


def _share(share: float) -> str:
    return f"{share * 100:g}%"


def _sector_limits(kind: str, pairs: Sequence[tuple[str, float]]) -> str | None:
    named = (f"{one_line(name, _NAME_CHARS)} {_share(share)}" for name, share in pairs)
    listed = ", ".join(named)
    return f"{kind} {listed}" if listed else None


# Each setting in words; ``None`` for a value that limits nothing. The holding period
# only spreads the cost, so it is worded with it.
_SETTING_WORDS: Mapping[str, Callable[[Any], str | None]] = MappingProxyType(
    {
        "objective": OBJECTIVE_WORDS.get,
        "risk_measure": MEASURE_WORDS.get,
        "risk_aversion": lambda value: f"risk aversion {value:g}",
        "tail_level": lambda value: f"tail {_share(value)}",
        "floor": lambda value: f"floor {_share(value)}" if value > 0 else None,
        "cap": lambda value: f"cap {_share(value)}" if value < 1 else None,
        "most_names": lambda value: f"at most {value} names",
        "sector_caps": lambda value: _sector_limits("caps", value),
        "sector_floors": lambda value: _sector_limits("floors", value),
        "cost": lambda value: f"cost {_share(value)} a trade" if value else None,
        "turnover": lambda value: f"change at most {_share(value)} a name",
        "tracking_error": lambda value: f"tracking error at most {_share(value)}",
        "l1": lambda value: f"L1 {value:g}" if value else None,
        "l2": lambda value: f"L2 {value:g}" if value else None,
        "risk_free_rate": lambda value: f"risk-free {_share(value)}" if value else None,
        "most_risk": lambda value: f"risk at most {_share(value)}",
        "least_return": lambda value: f"return at least {_share(value)} a year",
        "returns_method": lambda value: f"{RETURN_LABELS[value]} returns",
        "risk_method": lambda value: f"{RISK_LABELS[value]} risk",
        "views_method": lambda value: f"your views by {VIEW_METHOD_WORDS[value]}",
        "views_start": lambda value: f"starting from {VIEW_START_WORDS[value]}",
        "mu_confidence": lambda value: f"return confidence {_share(value)}",
        "risk_uncertain": lambda value: "uncertain risk" if value else None,
        "radius": lambda value: f"radius {value:g}",
        "similarity": lambda value: f"{value.replace('_', ' ')} similarity",
        "grouping": lambda value: f"{value} grouping",
        "gamma": lambda value: f"gamma {value:g}",
        "keep_monotonic": lambda value: None if value else "variance may rise",
        "inner_objective": lambda value: f"inside groups {OBJECTIVE_WORDS[value]}",
        "inner_measure": lambda value: f"inside on {MEASURE_WORDS[value]}",
        "outer_objective": lambda value: f"across groups {OBJECTIVE_WORDS[value]}",
        "outer_measure": lambda value: f"across on {MEASURE_WORDS[value]}",
        "budgets": lambda value: "typed risk budgets" if value else None,
        "half_life": lambda value: f"half-life {value:g} days",
    }
)


class Frame(NamedTuple):
    """What a source's data lets the rows do, known before any row is fitted.

    Attributes:
        period: The span the rows are fitted on.
        days: Daily returns every name has in it.
        names: Names the rows are fitted on.
        periods: Bars that make a year.
        has_weights: Whether the source has weights in these names.
        has_benchmark: Whether the stored benchmark covers the period.
        benchmark_uncovered: Whether a benchmark is stored that does not cover it.
    """

    period: Period
    days: int
    names: int
    periods: int
    has_weights: bool
    has_benchmark: bool
    benchmark_uncovered: bool

    def context(self, views: Sequence[View]) -> RowContext:
        """Return what decides which settings act on a row under ``views``."""
        return RowContext(
            has_benchmark=self.has_benchmark,
            has_weights=self.has_weights,
            names=self.names,
            days=self.days,
            has_views=bool(views),
            black_litterman_ok=black_litterman_allows(views),
        )


class Line(NamedTuple):
    """One line of the table.

    Attributes:
        number: The row's number, or :data:`NOW_NUMBER`.
        label: The name the line is listed under.
        row: The row; ``None`` for the source's own weights.
        result: What was computed; ``None`` while it is being computed.
    """

    number: str
    label: str
    row: OptRow | None
    result: RowResult | None


class Shown(NamedTuple):
    """What the screen shows of one choice.

    Attributes:
        frame: The data the rows are fitted on.
        lines: The lines of the table, computed or not yet.
    """

    frame: Frame
    lines: tuple[Line, ...]

    @property
    def period(self) -> Period:
        """The span the rows are fitted on."""
        return self.frame.period


class Table(NamedTuple):
    """The table as text.

    Attributes:
        groups: The line naming the fitted and the held-out columns.
        heading: The column headings.
        rows: One line for each line of the table.
    """

    groups: str
    heading: str
    rows: tuple[str, ...]


def uses_views(row: OptRow) -> bool:
    """Say whether the views typed on a source can reach a row or one it combines."""
    asks = any(key == "views_method" for key, _ in row.settings)
    return asks or any(uses_views(member) for member in row.members)


def held_out_heading(days: int, periods: int) -> str:
    """Say how long the held-out period of ``days`` returns is.

    Args:
        days: Daily returns in the whole period.
        periods: Bars that make a year.

    Returns:
        In months from two months up, else in days; under the fewest days that give
        figures, that there are none.
    """
    kept_back = held_out_days(days)
    if kept_back < MIN_SHARED_DAYS:
        return f"held out: under {MIN_SHARED_DAYS} days"
    months = round(kept_back / periods * _MONTHS_A_YEAR)
    span = f"{months} months" if months >= _FEWEST_MONTHS else f"{kept_back} days"
    return f"held out (last {span})"


def header_note(frame: Frame, universe_size: int | None) -> str:
    """Say what the header of the lab screens does not.

    Args:
        frame: The data the rows are fitted on.
        universe_size: How many names a candidate's run chose among; ``None`` for
            holdings and lists.

    Returns:
        One line for each thing to say; an empty string when there is nothing.
    """
    run = "" if universe_size is None else f"from {universe_size} names of the run"
    uncovered = _BENCHMARK_UNCOVERED if frame.benchmark_uncovered else ""
    return "\n".join(line for line in (run, uncovered) if line)


def rows_sentence(saved: SavedRows | None, store_failed: bool) -> str:
    """Say why no rows are shown.

    Args:
        saved: The rows as read, or ``None`` before the first read has arrived.
        store_failed: Whether the store could not be reached.

    Returns:
        The sentence, or an empty string when there are rows.
    """
    if saved is None:
        return _ROWS_READING
    if store_failed:
        return _ROWS_UNREACHED
    if not saved.readable:
        return _ROWS_UNREADABLE
    return "" if saved.rows else _NO_ROWS


def opt_table(lines: Sequence[Line], width: int, held_out: str) -> Table:
    """Lay the lines out in columns that never cut a figure.

    Args:
        lines: The lines of the table.
        width: The width of a line; the labels take what the figures leave.
        held_out: The heading of the held-out columns.

    Returns:
        The table. A line without figures says why, or that it is computing.
    """
    cells = [_cells(line.result) for line in lines]
    widths = [
        max([len(heading), *(len(row[at]) for row in cells if row is not None)])
        for at, heading in enumerate(_HEADINGS)
    ]
    room = width - _NUMBER_WIDTH - 1 - sum(widths) - sum(_GAPS)
    label_width = min(max(room, _MIN_LABEL_WIDTH), _MAX_LABEL_WIDTH)
    lead = f"{'#'.ljust(_NUMBER_WIDTH)} {'Row'.ljust(label_width)}"
    fitted_width = sum(widths[:_GROUP_COLUMNS]) + sum(_GAPS[1:_GROUP_COLUMNS])
    groups = f"{'':{len(lead) + _GAPS[0]}}{_FITTED:{fitted_width}}"
    groups += f"{'':{_GAPS[_GROUP_COLUMNS]}}{held_out}"
    rows = tuple(
        _row_text(line, row, widths, label_width)
        for line, row in zip(lines, cells, strict=True)
    )
    return Table(groups, lead + _columns(_HEADINGS, widths), rows)


def detail_lines(
    line: Line,
    *,
    profile: Mapping[str, SettingValue],
    context: RowContext,
    barred: frozenset[str],
    width: int,
) -> tuple[str, ...]:
    """Spell out what one line was computed with and what it gives.

    Args:
        line: The line under the cursor.
        profile: What the header portfolio's profile sets on a row.
        context: What decides which settings act on it.
        barred: Names the mandate bars, which are marked among the weights.
        width: The width of a line.

    Returns:
        Its settings in words, the limits it breaks, its figures and its weights,
        largest first, no line wider than ``width``.
    """
    head = line.number if line.row is None else f"Row {line.number}"
    title = f"{head}{PART_GAP}{one_line(line.label, width)}"
    text = list(wrap_text(title, width))
    if line.row is not None:
        text += _setting_lines(line.row, line.result, profile, context, width)
    if line.result is None:
        return (*text, _COMPUTING)
    text += _result_lines(line.row, line.result, width, views_typed=context.has_views)
    text += weight_lines(line.result.weights or {}, barred, width)
    return tuple(text)


def _cells(result: RowResult | None) -> tuple[str, ...] | None:
    """Return a line's figure cells, or ``None`` when a sentence stands for them."""
    if result is None or (result.fitted is None and result.reason is not None):
        return None
    broken = f"{_DOT} {len(result.breaches)}" if result.breaches else ""
    return (
        *_figure_cells(result.fitted),
        *_figure_cells(result.held_out),
        percent(result.largest),
        broken,
    )


def _figure_cells(figures: Figures | None) -> tuple[str, str, str]:
    if figures is None:
        return (NO_FIGURE, NO_FIGURE, NO_FIGURE)
    sharpe = figures.sharpe
    # Adding zero turns a rounded -0.0 into 0.0.
    ratio = NO_FIGURE if sharpe is None else f"{round(sharpe, 2) + 0.0:.2f}"
    return (percent(figures.annual_return), percent(figures.volatility), ratio)


def _columns(cells: Sequence[str], widths: Sequence[int]) -> str:
    return "".join(
        " " * gap + cell.rjust(width)
        for cell, width, gap in zip(cells, widths, _GAPS, strict=True)
    )


def _row_text(
    line: Line,
    cells: tuple[str, ...] | None,
    widths: Sequence[int],
    label_width: int,
) -> str:
    label = one_line(line.label, label_width).ljust(label_width)
    lead = f"{line.number.ljust(_NUMBER_WIDTH)} {label}"
    if cells is not None:
        return (lead + _columns(cells, widths)).rstrip()
    room = sum(widths) + sum(_GAPS) - _GAPS[0]
    reason = None if line.result is None else line.result.reason
    sentence = _COMPUTING if reason is None else one_line(reason, room)
    return f"{lead}{'':{_GAPS[0]}}{sentence}"


def packed(items: Sequence[str], gap: str, width: int) -> list[str]:
    """Join items into lines, breaking between items and inside none that fits.

    Args:
        items: The pieces of text, in order.
        gap: What separates two items on one line.
        width: The width of a line; a wider item is wrapped on its own.

    Returns:
        The lines, none wider than ``width``.
    """
    lines: list[str] = []
    for item in items:
        if lines and len(lines[-1]) + len(gap) + len(item) <= width:
            lines[-1] = f"{lines[-1]}{gap}{item}"
        else:
            lines.extend(wrap_text(item, width))
    return lines


def _setting_lines(
    row: OptRow,
    result: RowResult | None,
    profile: Mapping[str, SettingValue],
    context: RowContext,
    width: int,
) -> list[str]:
    values = row_values(row, profile)
    unused = greyed(row.optimiser, values, context)
    lines = packed(_setting_words(row, values, unused), PART_GAP, width)
    for sentence in _not_applied(row, result, unused):
        lines.extend(wrap_text(sentence, width))
    return lines


def _setting_words(
    row: OptRow,
    values: Mapping[str, SettingValue],
    unused: Mapping[str, str],
) -> list[str]:
    words = [OPTIMISER_WORDS[row.optimiser]]
    for key in settings_of(row.optimiser):
        if key in unused or key not in values:
            continue
        said = setting_word(key, values[key])
        if said is not None and key == "cost":
            said += f" over {values['holding_years']:g} years"
        if said is not None:
            words.append(said)
    if row.members:
        members = ", ".join(one_line(m.label, _NAME_CHARS) for m in row.members)
        words.append(f"combines {members}")
    return words


def _not_applied(
    row: OptRow, result: RowResult | None, unused: Mapping[str, str]
) -> list[str]:
    """Say why a setting the owner changed on a row does not act on it."""
    said = () if result is None else (*result.notes, result.reason or "")
    reasons = dict.fromkeys(unused[key] for key, _ in row.settings if key in unused)
    return [
        f"Not applied: {reason}"
        for reason in reasons
        if not any(reason in text for text in said)
    ]


def _result_lines(
    row: OptRow | None, result: RowResult, width: int, *, views_typed: bool
) -> list[str]:
    sentences = [result.reason] if result.reason else []
    sentences += [f"{_DOT} Breaks: {breach}" for breach in result.breaches]
    sentences += result.notes
    if row is not None and views_typed and uses_views(row):
        sentences.append(_VIEWS_NOTE)
    lines = [text for sentence in sentences for text in wrap_text(sentence, width)]
    if result.weights is None:
        return lines
    effective = result.effective_names
    figures = [
        f"worst drawdown {percent(result.max_drawdown)}",
        f"CVaR 95% {percent(result.cvar_95)}",
        counted(result.names, "name"),
        f"effective {NO_FIGURE if effective is None else f'{effective:.1f}'}",
    ]
    return lines + packed(figures, PART_GAP, width)


def setting_word(key: str, value: SettingValue) -> str | None:
    """Put one setting of a row in words.

    Args:
        key: The setting.
        value: What it is set to.

    Returns:
        The words, or ``None`` for a setting without words and for a value that
        limits nothing.
    """
    said = _SETTING_WORDS.get(key)
    return None if said is None else said(value)


def weight_lines(
    weights: Mapping[str, float], barred: frozenset[str], width: int
) -> list[str]:
    """List the names held and their weights, largest first.

    Args:
        weights: Weight of each name.
        barred: Names the mandate bars, which are marked.
        width: The width of a line.

    Returns:
        The lines; none when nothing is held.
    """
    held = sorted(
        ((name, weight) for name, weight in weights.items() if weight > 0.0),
        key=lambda pair: (-pair[1], pair[0]),
    )
    items = [
        f"{one_line(name, _NAME_CHARS)}{' (barred)' if name in barred else ''} "
        f"{_weight(weight)}"
        for name, weight in held
    ]
    return packed(items, "  ", width)


def _weight(weight: float) -> str:
    # Rounded, a weight just under the threshold would read as a name that is held.
    return f"<{_share(HELD_FROM)}" if weight < HELD_FROM else percent(weight)
