"""The rules of the form that types a view: what each kind of figure allows.

A figure is typed as a person reads it, in percent for return, volatility and the two
tail losses, and kept as a fraction, which is what the computation takes; a multiple of
the figure "before" is kept as typed. The module is pure: it imports no Textual, no
``sqlalchemy``, no ``fund.observe`` module and no reader.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple

from fund.lab_types import TAIL_CONFIDENCE, Relation, Subject, View, ViewKind
from fund.tui._views.analysis_model import PERCENT_FACTOR
from fund.tui._views.anr_actions import one_line

__all__ = [
    "KIND_OPTIONS",
    "PERCENT_KINDS",
    "TIMES",
    "FormError",
    "FormNames",
    "form_names",
    "kind_hint",
    "multiple_allowed",
    "other_options",
    "relation_options",
    "subject_options",
    "typed_view",
    "unit_words",
]

TIMES = "×"  # noqa: RUF001 - a multiplication sign, not the letter
# Kinds typed as a percentage and kept as a fraction.
PERCENT_KINDS = frozenset(
    {
        ViewKind.RETURN,
        ViewKind.VOLATILITY,
        ViewKind.VALUE_AT_RISK,
        ViewKind.SHORTFALL,
    }
)
KIND_OPTIONS: tuple[tuple[str, ViewKind], ...] = (
    ("Return", ViewKind.RETURN),
    ("Volatility", ViewKind.VOLATILITY),
    ("Correlation", ViewKind.CORRELATION),
    ("Skew", ViewKind.SKEW),
    ("Kurtosis", ViewKind.KURTOSIS),
    ("Value at risk", ViewKind.VALUE_AT_RISK),
    ("Expected shortfall", ViewKind.SHORTFALL),
)
_RELATION_OPTIONS: tuple[tuple[str, Relation], ...] = (
    ("is", Relation.IS),
    ("at least", Relation.AT_LEAST),
    ("at most", Relation.AT_MOST),
)
_NOT_NEGATIVE = frozenset(
    {ViewKind.VOLATILITY, ViewKind.VALUE_AT_RISK, ViewKind.SHORTFALL}
)
_TAIL_LEVEL = f"{TAIL_CONFIDENCE:.0%}"
_TAIL_DAYS = f"1 day in {round(1 / (1 - TAIL_CONFIDENCE))}"
_HINTS = {
    ViewKind.RETURN: "Compared with another: the first beats the second by the figure.",
    ViewKind.VOLATILITY: "",
    ViewKind.CORRELATION: "",
    ViewKind.SKEW: "Of daily returns.",
    ViewKind.KURTOSIS: "Of daily returns; a normal distribution has 3.",
    ViewKind.VALUE_AT_RISK: (
        f"One day, {_TAIL_LEVEL}: the loss that {_TAIL_DAYS} goes beyond."
    ),
    ViewKind.SHORTFALL: (
        f"One day, {_TAIL_LEVEL}: the average loss of the worst {_TAIL_DAYS}."
    ),
}
_SECTOR_HINT = "A sector: the plain average of its names."
_NOTHING = "(nothing)"
_PICK = "(pick a name)"
_NAME_CHARS = 32


class FormError(ValueError):
    """What was typed gives no view; the message is one sentence for the user."""


class FormNames(NamedTuple):
    """What a view can be typed on.

    Attributes:
        names: Tickers of the analysed names.
        sectors: How many analysed names each sector covers; a sector without one is
            absent.
    """

    names: tuple[str, ...]
    sectors: Mapping[str, int]


def form_names(names: Sequence[str], sectors: Mapping[str, str]) -> FormNames:
    """Collect the names and sectors a view can be typed on.

    Args:
        names: Tickers of the analysed names.
        sectors: Sector of each ticker that has one.

    Returns:
        The names and, by sector name, how many of them each sector covers.
    """
    covered = Counter(sectors[name] for name in names if name in sectors)
    return FormNames(tuple(names), dict(sorted(covered.items())))


def _name_options(names: Sequence[str]) -> list[tuple[str, Subject]]:
    return [(one_line(name, _NAME_CHARS), Subject(name)) for name in names]


def _sector_options(sectors: Mapping[str, int]) -> list[tuple[str, Subject]]:
    return [
        (
            f"{one_line(sector, _NAME_CHARS)} (sector, {count} "
            f"name{'' if count == 1 else 's'})",
            Subject(sector, is_sector=True),
        )
        for sector, count in sectors.items()
    ]


def subject_options(kind: ViewKind, source: FormNames) -> list[tuple[str, Subject]]:
    """Return what a view of one kind can be about; only a return takes a sector.

    Args:
        kind: The figure the view is about.
        source: What the source holds.

    Returns:
        ``(label, subject)`` pairs, names first.
    """
    options = _name_options(source.names)
    if kind is ViewKind.RETURN:
        options += _sector_options(source.sectors)
    return options


def other_options(
    kind: ViewKind, subject: Subject, source: FormNames
) -> list[tuple[str, Subject | None]]:
    """Return what the subject of a view can be set against.

    Args:
        kind: The figure the view is about.
        subject: What the view is about, which is not offered again.
        source: What the source holds.

    Returns:
        ``(label, other)`` pairs, the first of them for none; an empty list for a kind
        that takes no second side.
    """
    if kind is ViewKind.RETURN:
        first, offered = (_NOTHING, None), subject_options(kind, source)
    elif kind is ViewKind.CORRELATION:
        first, offered = (_PICK, None), _name_options(source.names)
    else:
        return []
    return [first, *((label, each) for label, each in offered if each != subject)]


def relation_options(kind: ViewKind) -> list[tuple[str, Relation]]:
    """Return how a view of one kind can hold its figure; a shortfall only "is"."""
    offered = _RELATION_OPTIONS[:1] if kind is ViewKind.SHORTFALL else _RELATION_OPTIONS
    return list(offered)


def multiple_allowed(kind: ViewKind, other: Subject | None) -> bool:
    """Say whether the figure may be typed as a multiple of the one "before".

    Args:
        kind: The figure the view is about.
        other: What the subject is set against, or ``None``.

    Returns:
        ``False`` only for a return view that compares two sides.
    """
    return kind is not ViewKind.RETURN or other is None


def unit_words(kind: ViewKind, times_current: bool) -> str:
    """Say in which units the figure is typed.

    Args:
        kind: The figure the view is about.
        times_current: Whether a multiple is typed.
    """
    if times_current:
        return f"{TIMES} before"
    if kind in (ViewKind.RETURN, ViewKind.VOLATILITY):
        return "% a year"
    if kind in PERCENT_KINDS:
        return "% loss"
    return "-1 to 1" if kind is ViewKind.CORRELATION else "number"


def kind_hint(kind: ViewKind, *, sector: bool) -> str:
    """Say what there is to know about a figure before typing it.

    Args:
        kind: The figure the view is about.
        sector: Whether the view is about a sector.

    Returns:
        The sentences that apply, or an empty string.
    """
    parts = (_SECTOR_HINT if sector else "", _HINTS[kind])
    return " ".join(part for part in parts if part)


def typed_view(
    kind: ViewKind,
    subject: Subject,
    relation: Relation,
    typed: str,
    *,
    other: Subject | None = None,
    times_current: bool = False,
) -> View:
    """Turn what the form holds into a view.

    Args:
        kind: The figure the view is about.
        subject: Whose figure it is.
        relation: Whether the figure is, is at least or is at most the one typed.
        typed: The text of the value field.
        other: What a return is compared with, or the second name of a correlation.
        times_current: Whether ``typed`` multiplies the figure "before".

    Returns:
        The view, its value a fraction for a percentage typed.

    Raises:
        FormError: The text is no figure the kind takes, a correlation has no second
            name, or a comparison was given a multiple.
    """
    if kind is ViewKind.CORRELATION and other is None:
        raise FormError("A correlation needs a second name.")
    if times_current and not multiple_allowed(kind, other):
        raise FormError("A comparison takes a figure, not a multiple.")
    figure = _figure(kind, typed, times_current)
    return View(kind, subject, relation, figure, other, times_current)


def _figure(kind: ViewKind, typed: str, times_current: bool) -> float:
    percent = kind in PERCENT_KINDS and not times_current
    text = typed.strip()
    if percent:
        text = text.removesuffix("%").strip()
    try:
        figure = float(text)
    except ValueError:
        figure = math.nan
    if not math.isfinite(figure):
        raise FormError("Type a number, such as 8 or -3.5.")
    if figure < 0 and kind in _NOT_NEGATIVE:
        raise FormError("This figure cannot be below zero.")
    if kind is ViewKind.CORRELATION and not times_current and abs(figure) > 1:
        raise FormError("A correlation lies between -1 and 1.")
    return figure / PERCENT_FACTOR if percent else figure
