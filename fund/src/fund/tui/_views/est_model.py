"""The text of the EST screen: its method names, its two tables and its notes.

:func:`estimate_rows` lays volatility a year and then return a year out by method. A
method behind the candidates carries ``*``; one without figures says why in its column
and in a sentence under its table. Columns that do not fit beside each other go on into
further blocks under the same names, so a narrow panel gives up no figure.

Tickers come from the database or from a list the user typed, so each is folded to a
line and stripped of control characters here; Rich markup stays literal and is drawn
with markup off. The module is pure: it imports no Textual, no ``sqlalchemy``, no
``fund.observe`` module and no reader.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

from fund.lab_types import (
    NEEDS_SHARED_DAYS,
    RETURN_METHODS,
    RISK_METHODS,
    SLOW_LIMITS,
    EstAnalysis,
    Estimates,
)
from fund.tui._views.analysis_model import NO_FIGURE, percent
from fund.tui._views.anr_actions import one_line
from fund.tui._views.lab_model import PriceColumns, flat_line, shared_sentence
from fund.tui._views.stored_text import COLUMN_GAP, Column, table_lines, wrap_text

__all__ = [
    "RETURN_LABELS",
    "RISK_LABELS",
    "MethodChoice",
    "estimate_rows",
    "figure_notes",
    "greyed_methods",
    "greyed_notes",
    "mark_note",
    "method_label",
    "missing_sentence",
    "working_sentence",
]

RETURN_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "empirical": "sample",
        "shrunk": "shrunk",
        "ew": "EW",
        "equilibrium": "equilibrium",
    }
)
RISK_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "empirical": "sample",
        "ledoit_wolf": "Ledoit-Wolf",
        "oas": "OAS",
        "shrunk": "shrunk",
        "ew": "EW",
        "regime_adjusted_ew": "regime EW",
        "gerber": "Gerber",
        "graphical_lasso_cv": "graphical lasso",
        "denoise": "denoised",
        "detone": "detoned",
    }
)

_TICKER_CHARS = 16
_VOLATILITY_TITLE = "Volatility a year"
_RETURN_TITLE = "Return a year"
_PORTFOLIO = "Portfolio"
_CORRELATION = "Average correlation"
_NEEDS_CELL = "needs 40"
_FAILED_CELL = "not computed"
# Two spreads that differ by less than this differ by rounding alone.
_SPREAD_ROUNDING = 1e-9
_EQUAL_WEIGHTS = "Equilibrium returns use equal weights: a list has none."
_WIDER_SHRUNK = (
    "The shrunk return spreads the names further apart than the sample average does: "
    "the library sets no limit on that shrinkage."
)
_NO_WEIGHT = "no name kept has a weight: no figures"
_NO_MOVEMENT = "no price moved in these days, so there are no figures"
_NO_METHOD = "no method is switched on; press m to choose"


class MethodChoice(NamedTuple):
    """The methods switched on, each kind in the library's order.

    Attributes:
        returns: Values of ``RETURN_METHODS``.
        risks: Values of ``RISK_METHODS``.
    """

    returns: tuple[str, ...] = ("empirical",)
    risks: tuple[str, ...] = ("empirical", "ledoit_wolf", "ew")

    def toggling(self, method: str, *, risk: bool) -> MethodChoice:
        """Return the choice with one method switched the other way.

        Args:
            method: A value of ``RISK_METHODS`` or ``RETURN_METHODS``.
            risk: Whether it is a risk method.

        Returns:
            The new choice.
        """
        order = RISK_METHODS if risk else RETURN_METHODS
        switched = set(self.risks if risk else self.returns) ^ {method}
        kept = tuple(each for each in order if each in switched)
        return self._replace(risks=kept) if risk else self._replace(returns=kept)


class _MethodColumn(NamedTuple):
    heading: str
    cells: tuple[str, ...]


class _Table(NamedTuple):
    title: str
    rows: tuple[str, ...]
    columns: tuple[_MethodColumn, ...]
    failures: tuple[str, ...]


def method_label(method: str, *, risk: bool, marks: tuple[str, str, bool]) -> str:
    """Name a method, with ``*`` on the one behind the candidates.

    Args:
        method: A value of ``RISK_METHODS`` or ``RETURN_METHODS``.
        risk: Whether it is a risk method.
        marks: As :func:`fund.lab_estimates.candidate_marks` returns them.

    Returns:
        The label.
    """
    label = (RISK_LABELS if risk else RETURN_LABELS)[method]
    marked = marks[1] if risk else marks[0]
    return f"{label}*" if method == marked else label


def mark_note(default: bool) -> str:
    """Say what ``*`` stands for.

    Args:
        default: Whether the marked methods are the default, not a run's own choice.

    Returns:
        The legend; only a run's own choice is called the candidates'.
    """
    return "* the default" if default else "* used by this run's candidates"


def estimate_rows(
    estimates: Estimates, marks: tuple[str, str, bool], *, width: int
) -> tuple[str, ...]:
    """Lay the figures of the methods out as two tables.

    Volatility a year comes first, with the average correlation, then return a year,
    each with a portfolio row when the source has weights. Methods are in the library's
    order, and those that failed are among them.

    Args:
        estimates: The figures, of the methods that were asked for.
        marks: As :func:`fund.lab_estimates.candidate_marks` returns them.
        width: The most columns a line may take.

    Returns:
        The lines, no wider than ``width`` unless one column alone is; none when no
        method has a column.
    """
    held = bool(estimates.portfolio_return or estimates.portfolio_volatility)
    tables = [
        table
        for table in (
            _risk_table(estimates, marks, held, width),
            _return_table(estimates, marks, held, width),
        )
        if table.columns
    ]
    label_width = max(
        (len(label) for table in tables for label in (table.title, *table.rows)),
        default=0,
    )
    lines: list[str] = []
    for table in tables:
        if lines:
            lines.append("")
        lines.extend(_drawn(table, label_width, width))
    return tuple(lines)


def figure_notes(estimates: Estimates, *, listed: bool) -> tuple[str, ...]:
    """Say what a reader of the figures needs to know beyond them.

    Args:
        estimates: The figures shown.
        listed: Whether the source is a saved list, which has no weights.

    Returns:
        One sentence per line, none when there is nothing to say.
    """
    notes = []
    if listed and "equilibrium" in estimates.returns_by_method:
        notes.append(_EQUAL_WEIGHTS)
    if _shrunk_spreads_wider(estimates):
        notes.append(_WIDER_SHRUNK)
    if flat := flat_line(estimates.flat):
        notes.append(flat)
    return tuple(notes)


def greyed_methods(names: int) -> frozenset[str]:
    """Return the risk methods too slow for a number of names.

    Args:
        names: How many names are analysed.

    Returns:
        The values of ``RISK_METHODS`` not to compute.
    """
    return frozenset(
        method for method in RISK_METHODS if names > SLOW_LIMITS.get(method, names)
    )


def greyed_notes(names: int) -> tuple[str, ...]:
    """Say why each greyed risk method cannot be switched on.

    Args:
        names: How many names are analysed.

    Returns:
        One sentence per greyed method.
    """
    greyed = greyed_methods(names)
    return tuple(
        f"⊘ {RISK_LABELS[method]}: too slow above {SLOW_LIMITS[method]} names"
        for method in RISK_METHODS
        if method in greyed
    )


def missing_sentence(book: PriceColumns, analysis: EstAnalysis) -> str:
    """Say why there are no figures.

    Args:
        book: What was read about the source.
        analysis: The figures computed from it.

    Returns:
        The sentence, or an empty string when there are figures to draw.
    """
    if sentence := shared_sentence(book, analysis.period):
        return sentence
    figures = analysis.figures
    if figures is None:
        return _NO_WEIGHT
    if not figures.names:
        return f"{_NO_MOVEMENT}. {flat_line(figures.flat)}"
    asked = (figures.returns_by_method, figures.volatility_by_method, figures.failed)
    return "" if any(asked) else _NO_METHOD


def working_sentence(names: int, methods: int) -> str:
    """Say what is being worked out.

    Args:
        names: How many names are analysed.
        methods: How many methods are switched on, of both kinds.

    Returns:
        The sentence.
    """
    return (
        f"calculating the estimates of {_counted(names, 'name')} "
        f"under {_counted(methods, 'method')}…"
    )


def _risk_table(
    estimates: Estimates, marks: tuple[str, str, bool], held: bool, width: int
) -> _Table:
    paired = bool(estimates.average_correlation)
    shown = _asked(RISK_METHODS, estimates.volatility_by_method, estimates.risk_failure)
    columns = []
    for method in shown:
        summary = []
        if held:
            summary.append(percent(estimates.portfolio_volatility.get(method)))
        if paired:
            summary.append(_correlation(estimates.average_correlation.get(method)))
        columns.append(
            _column(
                method_label(method, risk=True, marks=marks),
                estimates.names,
                estimates.volatility_by_method.get(method, {}),
                summary,
                estimates.risk_failure(method),
            )
        )
    rows = _row_labels(estimates.names, (held, _PORTFOLIO), (paired, _CORRELATION))
    failures = _failures(shown, RISK_LABELS, estimates.risk_failure, width)
    return _Table(_VOLATILITY_TITLE, rows, tuple(columns), failures)


def _return_table(
    estimates: Estimates, marks: tuple[str, str, bool], held: bool, width: int
) -> _Table:
    shown = _asked(
        RETURN_METHODS, estimates.returns_by_method, estimates.return_failure
    )
    columns = tuple(
        _column(
            method_label(method, risk=False, marks=marks),
            estimates.names,
            estimates.returns_by_method.get(method, {}),
            [percent(estimates.portfolio_return.get(method))] if held else [],
            estimates.return_failure(method),
        )
        for method in shown
    )
    rows = _row_labels(estimates.names, (held, _PORTFOLIO))
    failures = _failures(shown, RETURN_LABELS, estimates.return_failure, width)
    return _Table(_RETURN_TITLE, rows, columns, failures)


def _asked(
    methods: Sequence[str],
    figures: Mapping[str, object],
    failure_of: Callable[[str], str | None],
) -> tuple[str, ...]:
    return tuple(
        method
        for method in methods
        if method in figures or failure_of(method) is not None
    )


def _row_labels(names: Sequence[str], *summary: tuple[bool, str]) -> tuple[str, ...]:
    tickers = tuple(one_line(name, _TICKER_CHARS) for name in names)
    return (*tickers, *(label for wanted, label in summary if wanted))


def _column(
    heading: str,
    names: Sequence[str],
    by_name: Mapping[str, float],
    summary: Sequence[str],
    failure: str | None,
) -> _MethodColumn:
    if failure is not None:
        why = _NEEDS_CELL if failure == NEEDS_SHARED_DAYS else _FAILED_CELL
        return _MethodColumn(heading, (why,) * (len(names) + len(summary)))
    figures = (percent(by_name[name]) for name in names)
    return _MethodColumn(heading, (*figures, *summary))


def _correlation(figure: float | None) -> str:
    # Adding zero keeps a rounded nothing from reading "-0.00".
    return NO_FIGURE if figure is None else f"{round(figure, 2) + 0.0:.2f}"


def _failures(
    methods: Sequence[str],
    labels: Mapping[str, str],
    failure_of: Callable[[str], str | None],
    width: int,
) -> tuple[str, ...]:
    named: dict[str, list[str]] = {}
    for method in methods:
        if (why := failure_of(method)) is not None:
            named.setdefault(why, []).append(labels[method])
    return tuple(
        line
        for why, methods_named in named.items()
        for line in wrap_text(f"{', '.join(methods_named)}: {why}", width)
    )


def _drawn(table: _Table, label_width: int, width: int) -> tuple[str, ...]:
    title = table.title.ljust(label_width)
    lines: list[str] = []
    for block in _blocks(table.columns, width - label_width):
        columns = (
            Column(title, table.rows),
            *(Column(each.heading, each.cells, right=True) for each in block),
        )
        if lines:
            lines.append("")
        lines.extend(table_lines(columns, width))
    return (*lines, *table.failures)


def _blocks(
    columns: Sequence[_MethodColumn], room: int
) -> tuple[list[_MethodColumn], ...]:
    """Share the columns into runs that each fit beside the names."""
    blocks: list[list[_MethodColumn]] = [[]]
    used = 0
    for column in columns:
        taken = COLUMN_GAP + max(len(column.heading), *map(len, column.cells))
        if blocks[-1] and used + taken > room:
            blocks.append([])
            used = 0
        blocks[-1].append(column)
        used += taken
    return tuple(blocks)


def _shrunk_spreads_wider(estimates: Estimates) -> bool:
    sample = estimates.returns_by_method.get("empirical")
    shrunk = estimates.returns_by_method.get("shrunk")
    if not sample or not shrunk:
        return False
    return _spread(shrunk) > _spread(sample) + _SPREAD_ROUNDING


def _spread(by_name: Mapping[str, float]) -> float:
    return max(by_name.values()) - min(by_name.values())


def _counted(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
