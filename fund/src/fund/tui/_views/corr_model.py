"""The text and the cells of the CORR screen.

A cell carries what can be read without colour: two shade characters that darken with
the size of the figure, the first of them a minus sign for a negative one. Its share of
the scale is left for the widget to colour. Tickers come from the database or from a
list the user typed, so every one is folded to a line and stripped of control characters
here; Rich markup stays literal and is drawn with markup off.

The module is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe`` module
and no reader.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fund.analysis_types import MIN_SHARED_DAYS
from fund.lab_types import (
    SLOW_LIMITS,
    CorrAnalysis,
    CorrFigure,
    CorrView,
    Grouping,
    Similarity,
)
from fund.text_safety import strip_control
from fund.tui._views.anr_actions import one_line
from fund.tui._views.lab_model import PriceColumns, shared_sentence

__all__ = [
    "CELL_WIDTH",
    "HeatCell",
    "HeatRow",
    "effective_similarity",
    "flat_line",
    "group_line",
    "group_lines",
    "heat_rows",
    "missing_sentence",
    "next_similarity",
    "readout",
    "readout_lines",
    "rows_that_fit",
    "settings_line",
    "similarity_notes",
    "tree_width",
    "working_sentence",
]

CELL_WIDTH = 2
# A label is cut to this many characters, the count of a group's other names included.
_LABEL_CHARS = 14
_SHADES = "░▒▓█"
_NO_CELL = "··"
_MIN_ROWS = 2
_MIN_TREE, _MAX_TREE = 4, 16
# The tree gets about an eighth of the screen's width.
_TREE_SHARE = 8
# The cursor's mark before a label and the space after it.
_LABEL_MARGINS = 2

_CHOSEN, _UNCHOSEN = "● ", "  "
_BETWEEN = "×"  # noqa: RUF001 - a multiplication sign, not the letter
# The longest readout there can be: two labels at their longest and the wordiest
# figure.
_LONGEST_READOUT = (
    f"{'X' * _LABEL_CHARS} {_BETWEEN} {'X' * _LABEL_CHARS}"
    "   average covariance a year +0.0000"
)
_GROUP_NOTE = "Inside a group of {held} names; ⌫ goes back"
_GREYED = "⊘ "
_FIGURE_WORDS = {
    CorrFigure.CORRELATION: "Correlation",
    CorrFigure.COVARIANCE: "Covariance",
}
_PLURAL_FIGURES = {
    CorrFigure.CORRELATION: "correlations",
    CorrFigure.COVARIANCE: "covariances",
}
_SIMILARITY_WORDS = {
    Similarity.PEARSON: "Pearson",
    Similarity.KENDALL: "Kendall",
    Similarity.SPEARMAN: "Spearman",
    Similarity.COVARIANCE: "Gerber covariance",
    Similarity.DISTANCE_CORRELATION: "Distance correlation",
    Similarity.MUTUAL_INFORMATION: "Mutual information",
}
_GROUPING_WORDS = {
    Grouping.WARD: "Ward",
    Grouping.SINGLE: "single",
    Grouping.COMPLETE: "complete",
    Grouping.AVERAGE: "average",
    Grouping.WEIGHTED: "weighted",
    Grouping.CENTROID: "centroid",
    Grouping.MEDIAN: "median",
}
_SIGNLESS = frozenset({Similarity.DISTANCE_CORRELATION, Similarity.MUTUAL_INFORMATION})
_TWO_NAMES = "a correlation needs at least two names with prices"
_TWO_MOVING = "a correlation needs at least two names whose price moves"


@dataclass(frozen=True)
class HeatCell:
    """One cell of the heatmap.

    Attributes:
        text: The two characters it shows.
        share: The figure as a share of the scale, from -1 to 1; ``None`` without a
            figure.
    """

    text: str
    share: float | None


@dataclass(frozen=True)
class HeatRow:
    """One row of the heatmap.

    Attributes:
        tree: The row's line of the grouping tree.
        label: The ticker, or a group's first ticker and how many more it holds.
        group: Whether the row stands for more than one name, so it can be opened.
        cells: The cells, in the order of the rows.
    """

    tree: str
    label: str
    group: bool
    cells: tuple[HeatCell, ...]


def heat_rows(view: CorrView, figure: CorrFigure) -> tuple[HeatRow, ...]:
    """Lay a level of the heatmap out as rows of cells.

    A correlation is measured against 1, so two sources compare; a covariance has no
    fixed bound and is measured against the largest one on screen.

    Args:
        view: The level to draw.
        figure: What its cells hold.

    Returns:
        One row per label of ``view``.
    """
    peak = 1.0
    if figure is CorrFigure.COVARIANCE:
        figures = (abs(v) for row in view.cells for v in row if v is not None)
        peak = max(figures, default=0.0)
    trees = view.tree or ("",) * len(view.labels)
    return tuple(
        HeatRow(
            tree,
            _label(members),
            len(members) > 1,
            tuple(_cell(value, peak) for value in cells),
        )
        for tree, members, cells in zip(trees, view.members, view.cells, strict=True)
    )


def readout(view: CorrView, row: int, column: int, figure: CorrFigure) -> str:
    """Name the two sides of a cell and say its signed figure.

    Args:
        view: The level on screen.
        row: The cell's row.
        column: The cell's column.
        figure: What the cells hold.

    Returns:
        The line; a figure between or within groups is called an average.
    """
    value = view.cells[row][column]
    covariance = figure is CorrFigure.COVARIANCE
    kind = "covariance a year" if covariance else "correlation"
    if max(len(view.members[row]), len(view.members[column])) > 1:
        kind = f"average {kind}"
    number = "—" if value is None else format(value, "+.4f" if covariance else "+.2f")
    one, other = _label(view.members[row]), _label(view.members[column])
    within = row == column and len(view.members[row]) > 1
    sides = f"within {one}" if within else f"{one} {_BETWEEN} {other}"
    return f"{sides}   {kind} {number}"


def settings_line(
    figure: CorrFigure, similarity: Similarity, grouping: Grouping, width: int
) -> str:
    """Say what the cells hold and how the names are ordered.

    Args:
        figure: What the cells hold, which carries the mark.
        similarity: The similarity the tree is built with.
        grouping: The way the tree joins names.
        width: The columns there are.

    Returns:
        The line, or two when one is too long, broken between the figure and the
        methods.
    """
    figures = "  ".join(
        f"{_CHOSEN if each is figure else _UNCHOSEN}{words}"
        for each, words in _FIGURE_WORDS.items()
    )
    methods = (
        f"Similarity: {_SIMILARITY_WORDS[similarity]}"
        f"   Grouping: {_GROUPING_WORDS[grouping]}"
    )
    line = f"{figures}   {methods}"
    return line if len(line) <= width else f"{figures}\n{methods}"


def effective_similarity(chosen: Similarity, names: int) -> Similarity:
    """Return the similarity to use for a number of names.

    Args:
        chosen: The similarity the user picked.
        names: How many names are analysed.

    Returns:
        ``chosen``, or Pearson when it is too slow for that many names.
    """
    limit = SLOW_LIMITS.get(chosen)
    return Similarity.PEARSON if limit is not None and names > limit else chosen


def next_similarity(current: Similarity, names: int) -> Similarity:
    """Return the similarity after the one in use, skipping the greyed ones.

    Args:
        current: The similarity in use.
        names: How many names are analysed.

    Returns:
        The next one that can be used with that many names, going round.
    """
    order = list(Similarity)
    after = order.index(current) + 1
    ring = order[after:] + order[:after]
    return next(each for each in ring if effective_similarity(each, names) is each)


def similarity_notes(chosen: Similarity, names: int) -> tuple[str, ...]:
    """Say which similarities are greyed and what the one in use cannot show.

    Args:
        chosen: The similarity the user picked.
        names: How many names are analysed.

    Returns:
        One sentence per line, none when there is nothing to say.
    """
    used = effective_similarity(chosen, names)
    notes = []
    for similarity in Similarity:
        limit = SLOW_LIMITS.get(similarity)
        if limit is None or names <= limit:
            continue
        note = f"{_GREYED}{_SIMILARITY_WORDS[similarity]}: too slow above {limit} names"
        if similarity is chosen:
            note += f", so {_SIMILARITY_WORDS[used]} is used"
        notes.append(note)
    if used in _SIGNLESS:
        notes.append(
            f"{_SIMILARITY_WORDS[used]} ignores the sign: "
            "opposite movements look alike."
        )
    return tuple(notes)


def flat_line(flat: Sequence[str]) -> str:
    """Name the names whose price never moved.

    Args:
        flat: Their tickers.

    Returns:
        The sentence, or an empty string when there are none.
    """
    named = ", ".join(strip_control(ticker) for ticker in flat)
    return f"No movement: {named}" if named else ""


def group_line(view: CorrView) -> str:
    """Say that a group is open and how to leave it.

    Args:
        view: The level on screen.

    Returns:
        The sentence, or an empty string at the top level.
    """
    if not view.path:
        return ""
    held = sum(len(members) for members in view.members)
    return _GROUP_NOTE.format(held=held)


def missing_sentence(book: PriceColumns, analysis: CorrAnalysis) -> str:
    """Say why there is no heatmap.

    Args:
        book: What was read about the source.
        analysis: The figures computed from it.

    Returns:
        The sentence, or an empty string when there is a heatmap to draw.
    """
    period, view = analysis.period, analysis.view
    priced = {str(ticker) for ticker in book.prices.columns}
    if not priced or priced <= set(period.dropped):
        return shared_sentence(book, period)
    if analysis.names < _MIN_ROWS:
        return _TWO_NAMES
    if period.days < MIN_SHARED_DAYS:
        return _too_short(period.limiters)
    if view is not None and len(view.labels) < _MIN_ROWS:
        return f"{_TWO_MOVING}. {flat_line(view.flat)}"
    return ""


def working_sentence(
    names: int, figure: CorrFigure, similarity: Similarity, grouping: Grouping
) -> str:
    """Say what is being worked out.

    Args:
        names: How many names are analysed.
        figure: What the cells will hold.
        similarity: The similarity the tree is built with.
        grouping: The way the tree joins names.

    Returns:
        The sentence.
    """
    return (
        f"calculating the {_PLURAL_FIGURES[figure]} of {names} names "
        f"({_SIMILARITY_WORDS[similarity]}, {_GROUPING_WORDS[grouping]})…"
    )


def tree_width(width: int) -> int:
    """Return the columns the grouping tree takes on a screen of ``width``."""
    return max(_MIN_TREE, min(_MAX_TREE, width // _TREE_SHARE))


def rows_that_fit(room: int, width: int, names: int) -> int:
    """Return how many rows a heatmap can draw.

    Args:
        room: Screen rows left for the rows of the heatmap.
        width: Columns of the screen.
        names: How many names are analysed.

    Returns:
        The rows that fit in ``room`` and whose columns fit beside the tree and the
        labels, no more than there are names and never under two.
    """
    beside = tree_width(width) + _LABEL_CHARS + _LABEL_MARGINS
    across = (width - beside) // CELL_WIDTH
    return max(_MIN_ROWS, min(room, across, names))


def readout_lines(width: int) -> int:
    """Return the lines to keep for the readout, whichever cell is chosen.

    Args:
        width: Columns of the screen.

    Returns:
        The lines the longest readout there can be takes at that width.
    """
    return _wrapped_lines(_LONGEST_READOUT, width)


def group_lines(width: int) -> int:
    """Return the lines the note about an open group takes.

    Args:
        width: Columns of the screen.

    Returns:
        The lines at that width.
    """
    # Three digits: more names than a source can hold.
    return _wrapped_lines(_GROUP_NOTE.format(held=999), width)


def _wrapped_lines(text: str, width: int) -> int:
    return -(-len(text) // max(width, 1))


def _label(members: Sequence[str]) -> str:
    more = f" +{len(members) - 1}" if len(members) > 1 else ""
    return f"{one_line(members[0], _LABEL_CHARS - len(more))}{more}"


def _cell(value: float | None, peak: float) -> HeatCell:
    if value is None:
        return HeatCell(_NO_CELL, None)
    share = 0.0 if peak == 0 else max(-1.0, min(1.0, value / peak))
    shade = _SHADES[min(int(abs(share) * len(_SHADES)), len(_SHADES) - 1)]
    text = f"-{shade}" if value < 0 else shade * CELL_WIDTH
    return HeatCell(text, share)


def _too_short(limiters: Sequence[str]) -> str:
    named = ", ".join(strip_control(ticker) for ticker in limiters)
    limited = f", limited by {named}" if named else ""
    return f"fewer than {MIN_SHARED_DAYS} shared days{limited}: no figures"
