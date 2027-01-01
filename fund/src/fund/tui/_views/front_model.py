"""The rules and words of FRONT, the screen of efficient frontiers.

Which curves are computed and drawn, where their letters go, and what is said of the
point under the cursor and of the rows. Curves are told apart by a letter as well as by
colour. Nothing here ranks a row or a curve.

This module imports the standard library and pure modules only, never Textual.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from itertools import pairwise
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from fund.opt_rules import RowContext, greyed, row_values
from fund.opt_types import RISK_MEASURES, CurveKind, Optimiser, OptRow
from fund.tui._views.analysis_model import PART_GAP, PERCENT_FACTOR, percent
from fund.tui._views.anr_actions import one_line
from fund.tui._views.opt_model import (
    MEASURE_WORDS,
    NOW_LABEL,
    NOW_NUMBER,
    held_out_heading,
    packed,
    setting_word,
    weight_lines,
)
from fund.tui._views.stored_text import wrap_text

if TYPE_CHECKING:
    from fund.analysis_types import Period
    from fund.opt_types import (
        Curve,
        CurvePoint,
        FrontierChoice,
        RowResult,
        SettingValue,
    )
    from fund.tui._views.opt_model import Frame

__all__ = [
    "FRONT_LIMITS",
    "MEASURES",
    "Addition",
    "ChartParts",
    "CurveLine",
    "Dots",
    "Figure",
    "LegendEntry",
    "RowLine",
    "RowPoint",
    "Shown",
    "above_line",
    "additions_on",
    "axis_labels",
    "chart_parts",
    "curve_kinds",
    "curve_refusal",
    "frontier_row",
    "legend_entries",
    "limits_of",
    "list_lines",
    "main_points",
    "marks_line",
    "most_names_applies",
    "point_at",
    "point_lines",
    "settings_lines",
    "status_lines",
    "store_sentence",
    "walked",
]

# The limits the screen lets the owner change, in the order they are said.
FRONT_LIMITS = ("floor", "cap", "most_names", "sector_caps", "sector_floors")
_GINI = "gini_mean_difference"
# Gini takes minutes a curve on a handful of names.
MEASURES = tuple(each for each in RISK_MEASURES if each != _GINI)

_TAIL_MEASURES = frozenset(
    {
        "cvar",
        "evar",
        "worst_realization",
        "cdar",
        "max_drawdown",
        "average_drawdown",
        "edar",
        "ulcer_index",
    }
)
_COVARIANCE_MEASURES = frozenset({"variance", "standard_deviation"})
# The most names a curve is computed on, by how long the solver takes on a measure.
_MOST_ON_A_TAIL_MEASURE = 50
_MOST_ON_A_COVARIANCE_MEASURE = 400
_MOST_ON_ANY_OTHER = 100
# Counting names makes each solve far slower, whatever the measure.
_MOST_WITH_A_NAME_LIMIT = 50

_A_YEAR = " a year"
_A_DAY = " a day"
_WHOLE_PERIOD = " whole period"
# What each measure is drawn as, and over what time.
_DRAWN_AS: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "variance": ("volatility", _A_YEAR),
        "semi_variance": ("semi-deviation", _A_YEAR),
        "standard_deviation": ("volatility", _A_YEAR),
        "semi_deviation": ("semi-deviation", _A_YEAR),
        "mean_absolute_deviation": ("mean absolute deviation", _A_DAY),
        "first_lower_partial_moment": ("lower partial moment", _A_DAY),
        "cvar": ("CVaR 95%", _A_DAY),
        "evar": ("EVaR 95%", _A_DAY),
        "worst_realization": ("worst realisation", _A_DAY),
        "cdar": ("CDaR 95%", _WHOLE_PERIOD),
        "max_drawdown": ("max drawdown", _WHOLE_PERIOD),
        "average_drawdown": ("average drawdown", _WHOLE_PERIOD),
        "edar": ("EDaR 95%", _WHOLE_PERIOD),
        "ulcer_index": ("ulcer index", _WHOLE_PERIOD),
        _GINI: ("Gini mean difference", _A_DAY),
    }
)
_RETURN_AXIS = f"average return, %{_A_YEAR}"

_NAME_DOT = "•"
_NOW_MARK = "N"
_COMPUTING = "computing…"
_UNCOMPUTED = "could not be computed"
_NOT_OFFERED = "Gini mean difference is not offered here; press z for another measure."
_NO_LIMITS = "none (long only)"
_STORE_FAILED = (
    "The store cannot be reached: no rows are drawn and choices cannot be saved; "
    "press r to try again."
)
_STORE_UNREADABLE = (
    "The saved rows cannot be read: none are drawn and choices cannot be saved."
)

# A letter closer than this to another, or to the selected point, as a share of the
# drawn span across and up, would be written over it.
_NEAR_ACROSS = 0.04
_NEAR_UP = 0.12
# A row this little over the curve is on it: the solver and the drawing both round.
_RETURN_TOLERANCE = 1e-3
_RISK_TOLERANCE = 1e-2
_NUMBER_COLUMN = 4
_FIGURE_COLUMN = 8
_LABEL_COLUMNS = (10, 24)
_DAILY_DECIMALS = 2


class Addition(str, Enum):
    """What can be drawn beside the main curve."""

    WITHOUT_LIMITS = "without_limits"
    HELD_OUT = "held_out"
    BY_ESTIMATE = "by_estimate"


_KINDS_OF: Mapping[Addition, tuple[CurveKind, ...]] = MappingProxyType(
    {
        Addition.WITHOUT_LIMITS: (CurveKind.WITHOUT_LIMITS,),
        Addition.HELD_OUT: (CurveKind.HELD_OUT,),
        Addition.BY_ESTIMATE: (CurveKind.SAMPLE, CurveKind.LEDOIT_WOLF, CurveKind.EW),
    }
)


class _Look(NamedTuple):
    letter: str
    style: str
    name: str


_LOOKS: Mapping[CurveKind, _Look] = MappingProxyType(
    {
        CurveKind.LIMITS: _Look("M", "price", "your limits"),
        CurveKind.WITHOUT_LIMITS: _Look("W", "benchmark", "without limits"),
        CurveKind.HELD_OUT: _Look("H", "heat:-4", "held out"),
        CurveKind.SAMPLE: _Look("S", "up", "sample estimates"),
        CurveKind.LEDOIT_WOLF: _Look("L", "down", "Ledoit-Wolf"),
        CurveKind.EW: _Look("E", "volume", "exponentially weighted"),
    }
)


class Figure(NamedTuple):
    """Where a portfolio sits: its risk and its average return a year, as fractions."""

    risk: float
    annual_return: float


class Dots(NamedTuple):
    """The single points that need no curve.

    Attributes:
        frame: The data everything is measured on.
        names: One point a name, each held alone.
        now: The source's own weights; ``None`` without any.
    """

    frame: Frame
    names: tuple[Figure, ...]
    now: Figure | None


class RowPoint(NamedTuple):
    """One row of OPT as this screen places it.

    Attributes:
        result: What was computed of the row; ``None`` when that failed here.
        point: Where it sits; ``None`` when it holds nothing.
    """

    result: RowResult | None
    point: Figure | None


class CurveLine(NamedTuple):
    """One curve to be drawn; ``curve`` is ``None`` while it is computed."""

    kind: CurveKind
    curve: Curve | None


class RowLine(NamedTuple):
    """One row of the list; ``computed`` is ``None`` while it is computed."""

    number: str
    label: str
    computed: RowPoint | None


class Shown(NamedTuple):
    """What the screen shows of one choice.

    Attributes:
        frame: The data everything is measured on.
        curves: The curves asked for, the main one first.
        names: One point a name.
        now: The source's own weights; ``None`` without any.
        rows: The saved rows.
    """

    frame: Frame
    curves: tuple[CurveLine, ...]
    names: tuple[Figure, ...]
    now: Figure | None
    rows: tuple[RowLine, ...]

    @property
    def period(self) -> Period:
        """The span everything is measured on."""
        return self.frame.period


class ChartParts(NamedTuple):
    """What the chart is built from, in percent.

    Attributes:
        curves: ``(label, style, points)`` per curve, the main one last so that it
            wins a cell it shares.
        marks: ``(glyph, x, y)`` per single point, the least important first.
        selected: The point under the cursor, or ``None``.
    """

    curves: tuple[tuple[str, str, tuple[tuple[float, float], ...]], ...]
    marks: tuple[tuple[str, float, float], ...]
    selected: tuple[float, float] | None


class LegendEntry(NamedTuple):
    """One curve as the legend names it: its letter, its colour's key and words."""

    letter: str
    style: str
    words: str


# --- what is computed -------------------------------------------------------------


def frontier_row(choice: FrontierChoice, profile: Mapping[str, SettingValue]) -> OptRow:
    """Return the optimiser row whose settings the main curve is computed with.

    Args:
        choice: The saved risk measure and the limits changed from the profile's.
        profile: What the header portfolio's profile sets on a row.

    Returns:
        A mean-risk row, as the computation builds it, which the limits form and the
        rules of which limits act can both read.
    """
    estimates = (
        (key, profile[key])
        for key in ("returns_method", "risk_method")
        if key in profile
    )
    settings = (
        ("objective", "maximize_ratio"),
        ("risk_measure", choice.risk_measure),
        *estimates,
        *choice.limits,
    )
    return OptRow(Optimiser.MEAN_RISK, "the frontier", settings=settings)


def limits_of(row: OptRow) -> tuple[tuple[str, SettingValue], ...]:
    """Return the limits a typed row changes, which are what is saved of it.

    Args:
        row: What the limits form gave back.

    Returns:
        ``(key, value)`` for each of :data:`FRONT_LIMITS` the row holds.
    """
    return tuple((key, value) for key, value in row.settings if key in FRONT_LIMITS)


def most_names_applies(
    choice: FrontierChoice,
    profile: Mapping[str, SettingValue],
    context: RowContext,
) -> bool:
    """Say whether the main curve is solved with a limit that leaves some name out.

    Args:
        choice: The saved risk measure and limits.
        profile: What the header portfolio's profile sets on a row.
        context: What decides which settings act.

    Returns:
        ``True`` only when the measure lets names be counted and the limit is under
        the number of names.
    """
    row = frontier_row(choice, profile)
    values = row_values(row, profile)
    if "most_names" in greyed(row.optimiser, values, context):
        return False
    most = values.get("most_names")
    return isinstance(most, int) and most < context.names


def additions_on(
    toggled: Mapping[Addition, bool], most_names: bool
) -> frozenset[Addition]:
    """Say which additions are drawn.

    Args:
        toggled: What the owner switched on or off in this session.
        most_names: Whether :func:`most_names_applies`.

    Returns:
        The additions. Without limits starts on; held out starts on unless most
        names applies, since its curve then takes as long as the main one; by
        estimate starts off.
    """
    starting = {
        Addition.WITHOUT_LIMITS: True,
        Addition.HELD_OUT: not most_names,
        Addition.BY_ESTIMATE: False,
    }
    return frozenset(each for each, on in {**starting, **toggled}.items() if on)


def curve_kinds(on: frozenset[Addition]) -> tuple[CurveKind, ...]:
    """Return the curves asked for, the main one first.

    Args:
        on: The additions drawn.

    Returns:
        The kinds in the order they are computed and listed.
    """
    added = (kind for each in Addition if each in on for kind in _KINDS_OF[each])
    return (CurveKind.LIMITS, *added)


def curve_refusal(
    kind: CurveKind, measure: str, names: int, most_names: bool
) -> str | None:
    """Say why a curve is not computed at all.

    Args:
        kind: Which curve.
        measure: The risk measure chosen.
        names: How many names it would be computed on.
        most_names: Whether :func:`most_names_applies`.

    Returns:
        The reason, or ``None`` when the curve is computed.
    """
    if measure not in MEASURES:
        return _NOT_OFFERED
    most = _most_names_for(measure)
    if names > most:
        words = MEASURE_WORDS[measure]
        return f"Not computed for {words} above {most} names; there are {names}."
    limited = most_names and kind is not CurveKind.WITHOUT_LIMITS
    if limited and names > _MOST_WITH_A_NAME_LIMIT:
        return (
            f"Not computed with a most-names limit above {_MOST_WITH_A_NAME_LIMIT} "
            f"names. To lift it, press c (Limits) and type {names} as Most names."
        )
    return None


def _most_names_for(measure: str) -> int:
    if measure in _TAIL_MEASURES:
        return _MOST_ON_A_TAIL_MEASURE
    if measure in _COVARIANCE_MEASURES:
        return _MOST_ON_A_COVARIANCE_MEASURE
    return _MOST_ON_ANY_OTHER


# --- the cursor -------------------------------------------------------------------


def walked(cursor: int, step: int, count: int) -> int:
    """Move a place along ``count`` points without leaving them.

    Args:
        cursor: The place now, which may be past the end.
        step: How far to move.
        count: How many points there are.

    Returns:
        The new place; 0 without any point.
    """
    return max(0, min(cursor + step, count - 1))


def point_at(points: Sequence[CurvePoint], x: float) -> int:
    """Return the place of the point nearest in risk to a click.

    Args:
        points: The main curve's points, at least one.
        x: Where the chart was clicked, in percent.

    Returns:
        The place in ``points``.
    """
    return min(
        range(len(points)),
        key=lambda at: abs(points[at].risk * PERCENT_FACTOR - x),
    )


def main_points(shown: Shown) -> tuple[CurvePoint, ...]:
    """Return the points of the main curve, which the cursor walks.

    Args:
        shown: What the screen shows.

    Returns:
        The points in the order of the curve; empty while it has none.
    """
    first = shown.curves[0] if shown.curves else None
    if first is None or first.kind is not CurveKind.LIMITS or first.curve is None:
        return ()
    return first.curve.points


# --- the chart --------------------------------------------------------------------


def axis_labels(measure: str) -> tuple[str, str]:
    """Name what each axis measures and over what time.

    Args:
        measure: The risk measure chosen.

    Returns:
        The words across and up.
    """
    words, span = _DRAWN_AS[measure]
    return f"{words}, %{span}", _RETURN_AXIS


def _percent_point(risk: float, annual_return: float) -> tuple[float, float]:
    # Rounding drops the noise of the multiplication, which would move a mark a cell.
    return round(risk * PERCENT_FACTOR, 10), round(annual_return * PERCENT_FACTOR, 10)


def chart_parts(shown: Shown, cursor: int) -> ChartParts:
    """Return what the chart draws.

    Args:
        shown: What the screen shows.
        cursor: The place on the main curve.

    Returns:
        The curves with points, the single points and curve letters, and the
        selected point.
    """
    main = main_points(shown)
    selected = None
    if main:
        at = main[walked(cursor, 0, len(main))]
        selected = _percent_point(at.risk, at.annual_return)
    drawn = [
        (
            _LOOKS[line.kind],
            tuple(_percent_point(p.risk, p.annual_return) for p in line.curve.points),
        )
        for line in shown.curves
        if line.curve is not None and line.curve.points
    ]
    curves = tuple((look.name, look.style, points) for look, points in reversed(drawn))
    return ChartParts(
        curves, (*_single_marks(shown), *_letters(drawn, selected)), selected
    )


def _single_marks(shown: Shown) -> tuple[tuple[str, float, float], ...]:
    marks = [(_NAME_DOT, *_percent_point(*name)) for name in shown.names]
    marks += [
        (row.number, *_percent_point(*row.computed.point))
        for row in shown.rows
        if row.computed is not None and row.computed.point is not None
    ]
    if shown.now is not None:
        marks.append((_NOW_MARK, *_percent_point(*shown.now)))
    return tuple(marks)


def _letters(
    drawn: Sequence[tuple[_Look, tuple[tuple[float, float], ...]]],
    selected: tuple[float, float] | None,
) -> list[tuple[str, float, float]]:
    """Put each curve's letter at its right end, clear of the ones placed before."""
    every = [point for _, points in drawn for point in points]
    if not every:
        return []
    across, up = zip(*every, strict=True)
    reach = (
        (max(across) - min(across)) * _NEAR_ACROSS,
        (max(up) - min(up)) * _NEAR_UP,
    )
    taken = [] if selected is None else [selected]
    placed = []
    for look, points in drawn:
        x, y = _clear_end(points, taken, reach)
        taken.append((x, y))
        placed.append((look.letter, x, y))
    # The main curve's letter last, so that it wins a cell.
    return placed[::-1]


def _clear_end(
    points: Sequence[tuple[float, float]],
    taken: Sequence[tuple[float, float]],
    reach: tuple[float, float],
) -> tuple[float, float]:
    from_the_right = sorted(points, key=lambda point: -point[0])
    for x, y in from_the_right:
        near = any(
            abs(x - other_x) <= reach[0] and abs(y - other_y) <= reach[1]
            for other_x, other_y in taken
        )
        if not near:
            return x, y
    return from_the_right[0]


def legend_entries(shown: Shown) -> tuple[LegendEntry, ...]:
    """Name every curve asked for, the main one first.

    Args:
        shown: What the screen shows.

    Returns:
        One entry a curve, whose words say when it is computing or not drawn.
    """
    entries = []
    for line in shown.curves:
        look = _LOOKS[line.kind]
        words = _curve_name(line.kind, shown.frame)
        if line.curve is None:
            words = f"{words}, {_COMPUTING}"
        elif not line.curve.points:
            words = f"{words}, not drawn"
        entries.append(LegendEntry(look.letter, look.style, words))
    return tuple(entries)


def _curve_name(kind: CurveKind, frame: Frame) -> str:
    if kind is CurveKind.HELD_OUT:
        return held_out_heading(frame.days, frame.periods)
    return _LOOKS[kind].name


# --- words ------------------------------------------------------------------------


def settings_lines(
    choice: FrontierChoice,
    profile: Mapping[str, SettingValue],
    context: RowContext,
    width: int,
) -> tuple[str, ...]:
    """Say the risk measure and the limits that act on the main curve.

    Args:
        choice: The saved risk measure and limits.
        profile: What the header portfolio's profile sets on a row.
        context: What decides which settings act.
        width: The width of a line.

    Returns:
        The lines. A limit that does not act is not listed as if it did.
    """
    row = frontier_row(choice, profile)
    values = row_values(row, profile)
    unused = greyed(row.optimiser, values, context)
    said = (
        setting_word(key, values[key])
        for key in FRONT_LIMITS
        if key in values and key not in unused
    )
    limits = ", ".join(word for word in said if word) or _NO_LIMITS
    items = [f"Risk measure: {MEASURE_WORDS[choice.risk_measure]}", f"limits: {limits}"]
    budget = values["budget"]
    if isinstance(budget, float) and budget < 1:
        items.append(f"invests {budget * PERCENT_FACTOR:g}%")
    return tuple(packed(items, PART_GAP, width))


def _risk_text(measure: str, risk: float) -> str:
    # A day's figure is small, so one decimal would round two points to the same.
    if _DRAWN_AS[measure][1] == _A_DAY:
        return f"{risk * PERCENT_FACTOR:.{_DAILY_DECIMALS}f}%"
    return percent(risk)


def point_lines(
    shown: Shown,
    cursor: int,
    measure: str,
    barred: frozenset[str],
    width: int,
) -> tuple[str, ...]:
    """Spell out the point of the main curve under the cursor.

    Args:
        shown: What the screen shows.
        cursor: The place on the main curve.
        measure: The risk measure chosen.
        barred: Names the mandate bars, which are marked among the weights.
        width: The width of a line.

    Returns:
        Its place, figures and weights, largest first; empty without a main curve.
    """
    main = main_points(shown)
    if not main:
        return ()
    at = walked(cursor, 0, len(main))
    point = main[at]
    words, span = _DRAWN_AS[measure]
    figures = [
        f"Point {at + 1} of {len(main)}",
        f"{words} {_risk_text(measure, point.risk)}{span}",
        f"average return {percent(point.annual_return)}{_A_YEAR}",
    ]
    return (
        *packed(figures, PART_GAP, width),
        *weight_lines(point.weights, barred, width),
    )


def above_line(shown: Shown) -> str:
    """Say which rows lie above the main curve, and why a row can.

    Args:
        shown: What the screen shows.

    Returns:
        The sentence, or an empty string when no row does.
    """
    main = main_points(shown)
    above = ", ".join(
        f"({row.number})"
        for row in shown.rows
        if main
        and row.computed is not None
        and row.computed.point is not None
        and _is_above(main, row.computed.point)
    )
    if not above:
        return ""
    return (
        f"Above the curve: {above}; looser limits, other estimates or history can do "
        "that."
    )


def _is_above(curve: Sequence[CurvePoint], point: Figure) -> bool:
    """Say whether a point returns more than the curve does at its risk."""
    risk = point.risk * (1 + _RISK_TOLERANCE)
    reached = [each.annual_return for each in curve if each.risk <= risk]
    for first, second in pairwise(curve):
        low, high = sorted((first.risk, second.risk))
        if low < high and low <= risk <= high:
            share = (risk - first.risk) / (second.risk - first.risk)
            rise = second.annual_return - first.annual_return
            reached.append(first.annual_return + share * rise)
    # Nothing reached means less risk than the least risky portfolio of the curve.
    return not reached or point.annual_return > max(reached) + _RETURN_TOLERANCE


def status_lines(shown: Shown, width: int) -> tuple[str, ...]:
    """Say why a curve is not drawn and what to know about the ones that are.

    Args:
        shown: What the screen shows.
        width: The width of a line.

    Returns:
        The lines, each naming the curves it is about by letter.
    """
    sentences = []
    notes: dict[str, list[str]] = {}
    for line in shown.curves:
        if line.curve is None:
            continue
        letter = _LOOKS[line.kind].letter
        if line.curve.reason is not None:
            name = _curve_name(line.kind, shown.frame)
            sentences.append(f"{letter} {name}: {line.curve.reason}")
        for note in line.curve.notes:
            notes.setdefault(note, []).append(letter)
    sentences += [f"{', '.join(letters)}: {note}" for note, letters in notes.items()]
    return _wrapped(sentences, width)


def _wrapped(sentences: Iterable[str], width: int) -> tuple[str, ...]:
    return tuple(text for each in sentences for text in wrap_text(each, width))


def list_lines(shown: Shown, measure: str, width: int) -> tuple[str, ...]:
    """List the source's own weights and every row with its figures.

    The chart's marks can hide each other; this list hides none.

    Args:
        shown: What the screen shows.
        measure: The risk measure chosen.
        width: The width of a line.

    Returns:
        A heading and one line each, none wider than ``width``.
    """
    room = width - _NUMBER_COLUMN - 2 * _FIGURE_COLUMN
    label_width = max(_LABEL_COLUMNS[0], min(_LABEL_COLUMNS[1], room))
    head = _list_head("#", "Row", label_width)
    lines = [f"{head}{'Risk':>{_FIGURE_COLUMN}}{'Return':>{_FIGURE_COLUMN}}"]
    if shown.now is not None:
        head = _list_head(NOW_NUMBER, NOW_LABEL, label_width)
        lines.append(head + _list_figures(measure, shown.now))
    for row in shown.rows:
        head = _list_head(row.number, row.label, label_width)
        lines.append(head + _list_tail(row.computed, measure, width - len(head)))
    return tuple(lines)


def _list_head(number: str, label: str, label_width: int) -> str:
    cut = one_line(label, label_width - 1)
    return f"{number:<{_NUMBER_COLUMN}}{cut:<{label_width}}"


def _list_figures(measure: str, point: Figure) -> str:
    risk = _risk_text(measure, point.risk)
    gained = percent(point.annual_return)
    return f"{risk:>{_FIGURE_COLUMN}}{gained:>{_FIGURE_COLUMN}}"


def _list_tail(computed: RowPoint | None, measure: str, room: int) -> str:
    if computed is None:
        return f"  {_COMPUTING}"
    if computed.point is not None:
        return _list_figures(measure, computed.point)
    reason = None if computed.result is None else computed.result.reason
    return f"  {one_line(reason or _UNCOMPUTED, room - 2)}"


def marks_line(shown: Shown) -> str:
    """Say what the single marks of the chart stand for.

    Args:
        shown: What the screen shows.

    Returns:
        The line, or an empty string when no single point is drawn.
    """
    numbers = [
        row.number
        for row in shown.rows
        if row.computed is not None and row.computed.point is not None
    ]
    items = []
    if len(numbers) > 1:
        items.append(f"{numbers[0]}-{numbers[-1]} rows")
    elif numbers:
        items.append(f"{numbers[0]} a row")
    if shown.now is not None:
        items.append(f"{_NOW_MARK} {NOW_LABEL.lower()}")
    if shown.names:
        items.append(f"{_NAME_DOT} a name")
    return PART_GAP.join(items)


def store_sentence(readable: bool, store_failed: bool) -> str:
    """Say what the screen cannot do for want of the saved rows.

    Args:
        readable: Whether the stored record can be read.
        store_failed: Whether the store could not be reached.

    Returns:
        The sentence, or an empty string when rows and choices work.
    """
    if store_failed:
        return _STORE_FAILED
    return "" if readable else _STORE_UNREADABLE
