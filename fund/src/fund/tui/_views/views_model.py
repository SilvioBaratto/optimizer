"""The text of the VIEWS screen: the typed views, the refusal, the table and the notes.

Figures come from a :class:`~fund.lab_views_book.ViewsAnalysis`, which carries the views
and the method they were computed with, so nothing here can describe one choice with the
figures of another. Tickers and sector names come from the database or from a list the
user typed, so each is folded to a line and stripped of control characters; Rich markup
stays literal and is drawn with markup off. The module is pure: it imports no Textual,
no ``sqlalchemy``, no ``fund.observe`` module and no reader.
"""

from __future__ import annotations

import textwrap
from collections.abc import Collection, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from fund.lab_types import (
    Relation,
    Subject,
    View,
    ViewKind,
    ViewMethod,
    ViewRefusal,
    ViewStart,
    black_litterman_allows,
)
from fund.tui._views.analysis_model import PART_GAP, PERCENT_FACTOR, percent
from fund.tui._views.anr_actions import one_line
from fund.tui._views.est_model import RETURN_LABELS, RISK_LABELS
from fund.tui._views.lab_model import PriceColumns, flat_line, shared_sentence
from fund.tui._views.stored_text import CURSOR_WIDTH, Column, table_lines
from fund.tui._views.views_form_model import PERCENT_KINDS, TIMES

if TYPE_CHECKING:
    from fund.lab_types import ViewResult, YearFigures
    from fund.lab_views_book import ViewsAnalysis

__all__ = [
    "SAVED_HEADINGS",
    "ViewLine",
    "figure_lines",
    "footnotes",
    "inactive_reason",
    "missing_sentence",
    "refusal_sentence",
    "view_lines",
    "view_sentence",
    "working_sentence",
]

# By whether the views are saved: the line above them.
SAVED_HEADINGS: Mapping[bool, str] = MappingProxyType(
    {
        True: "Views, saved with the list:",
        False: "Views, not saved: they last until the cockpit closes.",
    }
)
_NO_VIEWS: Mapping[bool, str] = MappingProxyType(
    {
        True: "No views yet: press c to add one. Those of a list are saved with it.",
        False: (
            "No views yet: press c to add one. These are not saved: they last until "
            "the cockpit closes."
        ),
    }
)

_NAME_CHARS = 32
_TABLE_NAME_CHARS = 16
_CURSOR_MARK = "▸ "
_RELATION_WORDS = MappingProxyType(
    {
        Relation.IS: "is",
        Relation.AT_LEAST: "is at least",
        Relation.AT_MOST: "is at most",
    }
)
_MARGIN_WORDS = MappingProxyType(
    {
        Relation.IS: "by",
        Relation.AT_LEAST: "by at least",
        Relation.AT_MOST: "by at most",
    }
)
_FIGURE_WORDS = MappingProxyType(
    {
        ViewKind.RETURN: "return",
        ViewKind.VOLATILITY: "volatility",
        ViewKind.CORRELATION: "correlation",
        ViewKind.SKEW: "skew of daily returns",
        ViewKind.KURTOSIS: "kurtosis of daily returns",
        ViewKind.VALUE_AT_RISK: "value at risk (1 day, 95%)",
        ViewKind.SHORTFALL: "expected shortfall (1 day, 95%)",
    }
)
_YEARLY = frozenset({ViewKind.RETURN, ViewKind.VOLATILITY})
_LOSSES = frozenset({ViewKind.VALUE_AT_RISK, ViewKind.SHORTFALL})
_SHAPES = frozenset({ViewKind.SKEW, ViewKind.KURTOSIS})

_FAILED_VIEWS = "The views could not be applied to these days and names."
_FAILED_PLAIN = "These figures could not be worked out from these days and names."
_NO_WEIGHT = "no name kept has a weight: no figures"
_NO_MOVEMENT = "no price moved in these days, so there are no figures"
_CANNOT_CARRY = "these names cannot carry it"

_DIFFERENCE = (
    "Entropy pooling re-weights the days of history until the views hold; "
    "Black-Litterman moves the estimate part of the way towards them."
)
_PLAIN_HISTORY = "Before is plain history, every day counting the same."
_OWN_UNCERTAINTY = (
    "Black-Litterman adds its own uncertainty to the risk estimate, so volatility "
    "rises a little even for names no view touches."
)
_DAILY_SHAPES = (
    "Skew and kurtosis are of daily returns; a normal distribution has kurtosis 3."
)
_SECTOR_MEANS = "A sector stands for the plain average of its names."
_EQUAL_WEIGHTS = "Equilibrium returns use equal weights: a list has none."
_HELD_WEIGHTS = "Equilibrium returns are worked from the source's weights."


class ViewLine(NamedTuple):
    """One line of the list of typed views.

    Attributes:
        text: The line, the cursor's mark included.
        view: Position of the view the line belongs to; ``None`` for a heading.
        dim: Whether the view is not applied, which the words say too.
    """

    text: str
    view: int | None
    dim: bool = False


def _side(subject: Subject) -> str:
    name = one_line(subject.name, _NAME_CHARS)
    return f"{name} (sector)" if subject.is_sector else name


def _typed(view: View) -> str:
    if view.times_current:
        return f"{view.value:g} {TIMES} before"
    if view.kind in PERCENT_KINDS:
        return f"{view.value * PERCENT_FACTOR:g}%"
    return f"{view.value:g}"


def view_sentence(view: View) -> str:
    """Write a view as a sentence, such as ``AAA beats BBB by 2% a year``.

    Args:
        view: The view.

    Returns:
        The sentence, its names cleaned for display.
    """
    subject, value = _side(view.subject), _typed(view)
    if view.kind in _YEARLY and not view.times_current:
        value = f"{value} a year"
    elif view.kind in _LOSSES and not view.times_current:
        value = f"a loss of {value}"
    other = None if view.other is None else _side(view.other)
    if view.kind is ViewKind.RETURN and other is not None:
        return f"{subject} beats {other} {_MARGIN_WORDS[view.relation]} {value}"
    if view.kind is ViewKind.CORRELATION and other is not None:
        subject = f"{subject} and {other}"
    words = _FIGURE_WORDS[view.kind]
    return f"{subject} {words} {_RELATION_WORDS[view.relation]} {value}"


def _figure(kind: ViewKind, value: float) -> str:
    if kind in PERCENT_KINDS:
        return percent(value)
    # Adding zero keeps a rounded nothing from reading "-0.00".
    return f"{round(value, 2) + 0.0:.2f}"


def _missing_side(
    side: Subject,
    analysis: ViewsAnalysis,
    unpriced: Collection[str],
    sectors: Mapping[str, str],
) -> str:
    """Say why one side of a view has no figures, or nothing when it has."""
    label = one_line(side.name, _NAME_CHARS)
    if side.is_sector:
        covered = any(sectors.get(name) == side.name for name in analysis.names)
        return "" if covered else f"no analysed name is in {label}"
    reasons = (
        (analysis.names, ""),
        (analysis.period.dropped, f"{label} is left out"),
        (analysis.flat, f"{label} never moves"),
        (unpriced, f"{label} has no usable prices"),
    )
    for names, why in reasons:
        if side.name in names:
            return why
    return f"{label} is not in the source"


def inactive_reason(
    view: View,
    analysis: ViewsAnalysis,
    unpriced: Collection[str],
    sectors: Mapping[str, str],
) -> str:
    """Say why a view is not applied to the source.

    Args:
        view: A view the computation left out.
        analysis: The figures it was left out of.
        unpriced: Names of the source without usable prices.
        sectors: Sector of each ticker that has one.

    Returns:
        A few words that finish ``not applied:``.
    """
    sides = (side for side in (view.subject, view.other) if side is not None)
    missing = (_missing_side(side, analysis, unpriced, sectors) for side in sides)
    return next((why for why in missing if why), _CANNOT_CARRY)


def _measured(index: int, view: View, result: ViewResult) -> list[str]:
    """Give the parts of a view's line that say what became of it."""
    before, after = result.viewed[index]
    parts = []
    if before is not None:
        figures = f"before {_figure(view.kind, before)}"
        if after is not None:
            figures += f", after {_figure(view.kind, after)}"
        parts.append(figures)
    if index in result.unmet:
        parts.append("cannot hold")
    refused = result.refusal is ViewRefusal.NEEDS_ENTROPY_POOLING
    if refused and not black_litterman_allows([view]):
        parts.append("not for Black-Litterman")
    return parts


def _block(
    number: int, sentence: str, parts: Sequence[str], *, marked: bool, width: int
) -> list[str]:
    head = f"{number}  "
    lines = textwrap.wrap(
        head + PART_GAP.join((sentence, *parts)),
        width=max(width - CURSOR_WIDTH, len(head) + 1),
        subsequent_indent=" " * len(head),
    )
    first = _CURSOR_MARK if marked else " " * CURSOR_WIDTH
    return [first + lines[0], *(" " * CURSOR_WIDTH + line for line in lines[1:])]


def view_lines(
    views: Sequence[View],
    analysis: ViewsAnalysis | None,
    sectors: Mapping[str, str],
    *,
    cursor: int,
    width: int,
    saved: bool,
    unpriced: Collection[str] = (),
) -> tuple[ViewLine, ...]:
    """Lay the typed views out, each with its figure before and after.

    Args:
        views: The views of the source, in the order they were added.
        analysis: The figures computed with exactly these views, or ``None`` while
            they are not there, which shows the views alone.
        sectors: Sector of each ticker that has one.
        cursor: Position of the view under the cursor.
        width: The most columns a line may take.
        saved: Whether the views are saved, which the first line says.
        unpriced: Names of the source without usable prices.

    Returns:
        The lines: a heading, then the lines of each view.
    """
    if not views:
        wrapped = textwrap.wrap(_NO_VIEWS[saved], width=width)
        return tuple(ViewLine(text, None) for text in wrapped)
    lines = [ViewLine(SAVED_HEADINGS[saved], None)]
    result = None if analysis is None else analysis.result
    for index, view in enumerate(views):
        parts: list[str] = []
        dim = False
        if analysis is not None and result is not None:
            dim = index in result.inactive
            if dim:
                why = inactive_reason(view, analysis, unpriced, sectors)
                parts = [f"not applied: {why}"]
            else:
                parts = _measured(index, view, result)
        block = _block(
            index + 1,
            view_sentence(view),
            parts,
            marked=index == cursor,
            width=width,
        )
        lines.extend(ViewLine(text, index, dim) for text in block)
    return tuple(lines)


def _named(positions: Sequence[int]) -> str:
    """Name views by their numbers on screen, such as ``views 1 and 3``."""
    numbers = [str(position + 1) for position in positions]
    if len(numbers) == 1:
        return f"view {numbers[0]}"
    return f"views {', '.join(numbers[:-1])} and {numbers[-1]}"


def _not_for_black_litterman(analysis: ViewsAnalysis, result: ViewResult) -> str:
    positions = [
        index
        for index, view in enumerate(analysis.views)
        if index not in result.inactive and not black_litterman_allows([view])
    ]
    return (
        'Black-Litterman takes only return views that say "is", not '
        f"{_named(positions)}: press m for entropy pooling."
    )


def refusal_sentence(analysis: ViewsAnalysis) -> str:
    """Say in one sentence why there are no figures with the views applied.

    Args:
        analysis: The figures computed.

    Returns:
        The sentence, naming the views concerned by their numbers, or an empty string
        when nothing was refused.
    """
    result = analysis.result
    if result is None or result.refusal is None:
        return ""
    if result.refusal is ViewRefusal.NEEDS_ENTROPY_POOLING:
        return _not_for_black_litterman(analysis, result)
    if result.refusal is ViewRefusal.FAILED:
        applied = len(analysis.views) > len(result.inactive)
        return _FAILED_VIEWS if applied else _FAILED_PLAIN
    named = _named(result.unmet).capitalize()
    one = len(result.unmet) == 1
    if result.refusal is ViewRefusal.BEYOND_HISTORY:
        return (
            f"{named} {'goes' if one else 'go'} beyond anything in the history, so no "
            f"weighting of these days can meet {'it' if one else 'them'}."
        )
    return f"{named} cannot hold{'' if one else ' together'} with this history."


def missing_sentence(book: PriceColumns, analysis: ViewsAnalysis) -> str:
    """Say why figures are missing, with the views applied or altogether.

    Args:
        book: What was read about the source.
        analysis: The figures computed from it.

    Returns:
        The sentence, or an empty string when nothing is missing.
    """
    if sentence := shared_sentence(book, analysis.period):
        return sentence
    if analysis.result is None:
        return _NO_WEIGHT
    if not analysis.names:
        return f"{_NO_MOVEMENT}. {flat_line(analysis.flat)}"
    return refusal_sentence(analysis)


def figure_lines(analysis: ViewsAnalysis, *, width: int) -> tuple[str, ...]:
    """Lay out each name's return and volatility a year, before and after.

    Args:
        analysis: The figures computed.
        width: The most columns a line may take.

    Returns:
        Under entropy pooling with views applied, how many days still count; then the
        table, with a portfolio row when the source has weights. The "after" columns
        are there only when a view was applied and nothing was refused. None without
        figures.
    """
    result = analysis.result
    if result is None or not result.before:
        return ()
    applied = len(analysis.views) > len(result.inactive)
    after = result.after if applied else None
    days: tuple[str, ...] = ()
    if after is not None and result.effective_days is not None:
        counted = round(result.effective_days)
        days = (f"Days that still count: {counted} of {analysis.period.days}", "")
    labels = [one_line(name, _TABLE_NAME_CHARS) for name in result.before]
    before = list(result.before.values())
    changed = None if after is None else [after[name] for name in result.before]
    if result.portfolio_before is not None:
        labels.append("Portfolio")
        before.append(result.portfolio_before)
        if changed is not None and result.portfolio_after is not None:
            changed.append(result.portfolio_after)
    columns = [Column("A year", tuple(labels)), *_figure_columns(before, changed)]
    return (*days, *table_lines(columns, width))


def _figure_columns(
    before: Sequence[YearFigures], after: Sequence[YearFigures] | None
) -> list[Column]:
    columns = []
    for heading, attribute in (
        ("Return", "annual_return"),
        ("Volatility", "volatility"),
    ):
        for title, figures in ((heading, before), ("after", after)):
            if figures is not None:
                cells = tuple(percent(getattr(each, attribute)) for each in figures)
                columns.append(Column(title, cells, right=True))
    return columns


def _start_notes(
    start: ViewStart, marks: tuple[str, str, bool], listed: bool
) -> list[str]:
    """Say which estimates Black-Litterman starts from."""
    risk = RISK_LABELS[marks[1]]
    if start is ViewStart.EQUILIBRIUM:
        return [
            f"Before is where it starts: equilibrium return and {risk} risk.",
            _EQUAL_WEIGHTS if listed else _HELD_WEIGHTS,
        ]
    origin = "the default" if marks[2] else "as this run's candidates"
    expected = RETURN_LABELS[marks[0]]
    return [f"Before is where it starts: {expected} return and {risk} risk, {origin}."]


def footnotes(
    analysis: ViewsAnalysis, marks: tuple[str, str, bool], *, listed: bool
) -> tuple[str, ...]:
    """Say what a reader of the figures needs to know beyond them.

    Args:
        analysis: The figures shown.
        marks: As :func:`fund.lab_estimates.candidate_marks` returns them.
        listed: Whether the source is a saved list, which has no weights.

    Returns:
        One sentence per entry.
    """
    notes = [_DIFFERENCE]
    if analysis.method is ViewMethod.ENTROPY_POOLING:
        notes.append(_PLAIN_HISTORY)
    else:
        notes += [*_start_notes(analysis.start, marks, listed), _OWN_UNCERTAINTY]
    if any(view.kind in _SHAPES for view in analysis.views):
        notes.append(_DAILY_SHAPES)
    sides = (side for view in analysis.views for side in (view.subject, view.other))
    if any(side is not None and side.is_sector for side in sides):
        notes.append(_SECTOR_MEANS)
    if flat := flat_line(analysis.flat):
        notes.append(flat)
    return tuple(notes)


def _counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def working_sentence(names: int, views: int, method: ViewMethod) -> str:
    """Say what is being worked out.

    Args:
        names: How many names are analysed.
        views: How many views are typed.
        method: How they are applied.

    Returns:
        The sentence; under entropy pooling it says that the wait can be long, since a
        view its first solver misses is tried by a slower one.
    """
    if not views:
        return f"working out the figures of {_counted(names, 'name')}…"
    applying = f"applying {_counted(views, 'view')} to {_counted(names, 'name')}"
    if method is ViewMethod.BLACK_LITTERMAN:
        return f"{applying} by Black-Litterman…"
    return f"{applying} by entropy pooling; this can take 20 seconds…"
