"""The rules of the form that adds or changes an optimiser row.

A control holds what the owner reads: a percentage as a percentage, a sector limit or a
risk budget as ``name share`` pairs. Only what the owner changed from what the row
showed when the form opened is stored, so everything else keeps following the profile or
the defaults. A setting that does not act on the row is greyed with the reason
(:func:`fund.opt_rules.greyed`) and takes no input, and what the row already stored for
it is kept, since another source may use it.

The module is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe`` module
and no reader.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import NamedTuple

from fund.lab_types import RETURN_METHODS, RISK_METHODS
from fund.opt_rules import RowContext, greyed, row_values, settings_of
from fund.opt_types import (
    LABEL_CHARS,
    MIN_STACK_MEMBERS,
    OBJECTIVES,
    RADIUS_RANGE,
    RISK_MEASURES,
    Optimiser,
    OptRow,
    SettingValue,
)
from fund.text_safety import clean_label
from fund.tui._views.analysis_model import PERCENT_FACTOR
from fund.tui._views.anr_actions import one_line
from fund.tui._views.corr_model import GROUPING_WORDS, SIMILARITY_WORDS
from fund.tui._views.est_model import RETURN_LABELS, RISK_LABELS
from fund.tui._views.opt_model import (
    MEASURE_WORDS,
    OBJECTIVE_WORDS,
    OPTIMISER_WORDS,
    VIEW_METHOD_WORDS,
    VIEW_START_WORDS,
)

__all__ = [
    "ALWAYS_EDITABLE",
    "OPTIMISER_NAMES",
    "SECTOR_NAMES",
    "Field",
    "FieldKind",
    "FormError",
    "FormSource",
    "MemberChoice",
    "RowForm",
    "member_choices",
    "takes_input",
]

# Greyed for the value chosen while another value would act, so the owner must be able
# to pick that other one.
ALWAYS_EDITABLE = frozenset({"views_method", "similarity", "risk_method"})

# The names a listing's sector is stored under; a test holds them equal to the fund's.
SECTOR_NAMES = (
    "Basic Materials",
    "Communication Services",
    "Consumer Cyclical",
    "Consumer Defensive",
    "Energy",
    "Financial Services",
    "Healthcare",
    "Industrials",
    "Real Estate",
    "Technology",
    "Utilities",
)

OPTIMISER_NAMES: Mapping[Optimiser, str] = MappingProxyType(
    {each: words[0].upper() + words[1:] for each, words in OPTIMISER_WORDS.items()}
)

_NAME_WIDTH = 32
_YEARLY_RISKS = frozenset(
    {"variance", "semi_variance", "standard_deviation", "semi_deviation"}
)
_DRAWDOWNS = frozenset(
    {"cdar", "max_drawdown", "average_drawdown", "edar", "ulcer_index"}
)


class FieldKind(Enum):
    """How a setting is typed."""

    CHOICE = "choice"
    FLAG = "flag"
    PERCENT = "percent"
    NUMBER = "number"
    COUNT = "count"
    SHARES = "shares"


@dataclass(frozen=True)
class Field:
    """One setting as the form asks for it.

    Attributes:
        key: The setting's key.
        label: What the field is called.
        kind: How its value is typed.
        unit: What the figure typed counts in.
        choices: ``(words, value)`` for a choice; the value ``""`` stands for none.
        low: The least figure taken, in the unit typed.
        high: The most.
        above_low: Whether ``low`` itself is refused.
        example: What to show when the figure typed cannot be read.
    """

    key: str
    label: str
    kind: FieldKind
    unit: str = ""
    choices: tuple[tuple[str, str], ...] = ()
    low: float = -math.inf
    high: float = math.inf
    above_low: bool = False
    example: str = ""

    def takes(self, figure: float) -> bool:
        """Say whether a figure lies inside the field's bounds."""
        above = figure > self.low if self.above_low else figure >= self.low
        return above and figure <= self.high

    def bounds_words(self) -> str:
        """Say which figures the field takes."""
        lower = "above" if self.above_low else "at least"
        upper = "" if self.high == math.inf else f" and at most {self.high:g}"
        return f"must be {lower} {self.low:g}{upper}"


def _choices(words: Mapping[str, str], values: Sequence[str]) -> tuple:
    return tuple((words[value], value) for value in values)


def _choice(key: str, label: str, choices: tuple[tuple[str, str], ...]) -> Field:
    return Field(key, label, FieldKind.CHOICE, choices=choices)


def _percent(key: str, label: str, example: str, **bounds: object) -> Field:
    limits = {"low": 0.0, "high": 100.0, "unit": "%", **bounds}
    return Field(key, label, FieldKind.PERCENT, example=example, **limits)


def _number(key: str, label: str, example: str, **bounds: object) -> Field:
    limits = {"low": 0.0, **bounds}
    return Field(key, label, FieldKind.NUMBER, example=example, **limits)


def _shares(key: str, label: str, example: str, **bounds: object) -> Field:
    limits = {"low": 0.0, "high": 100.0, **bounds}
    return Field(key, label, FieldKind.SHARES, "%", example=example, **limits)


_OBJECTIVE_CHOICES = _choices(OBJECTIVE_WORDS, OBJECTIVES)
_MEASURE_CHOICES = _choices(MEASURE_WORDS, RISK_MEASURES)
_SECTOR_EXAMPLE = "Energy 20, Technology 35"
_ALL_FIELDS = (
    _choice("objective", "Objective", _OBJECTIVE_CHOICES),
    _choice("risk_measure", "Risk measure", _MEASURE_CHOICES),
    _number("risk_aversion", "Risk aversion", "2.5", above_low=True),
    _percent("tail_level", "Tail confidence", "95", above_low=True, high=99.9),
    _percent("floor", "Floor per name", "2"),
    _percent("cap", "Cap per name", "10", above_low=True),
    Field("most_names", "Most names", FieldKind.COUNT),
    _shares("sector_caps", "Sector caps", _SECTOR_EXAMPLE),
    _shares("sector_floors", "Sector floors", _SECTOR_EXAMPLE),
    _percent("cost", "Transaction cost", "0.2", unit="% a trade"),
    _number("holding_years", "Holding period", "1", unit="years", above_low=True),
    _percent("turnover", "Most change per name", "20", unit="% a name"),
    _percent("tracking_error", "Tracking error", "3", unit="% a year", above_low=True),
    _number("l1", "L1 penalty", "0.01"),
    _number("l2", "L2 penalty", "0.01"),
    _percent("risk_free_rate", "Risk-free rate", "3", unit="% a year", low=-50.0),
    _percent("most_risk", "Most risk", "15", above_low=True, high=1000.0),
    _percent(
        "least_return",
        "Least return",
        "5",
        unit="% a year",
        low=-100.0,
        high=1000.0,
    ),
    _choice(
        "returns_method",
        "Return estimate",
        _choices(RETURN_LABELS, RETURN_METHODS),
    ),
    _choice("risk_method", "Risk estimate", _choices(RISK_LABELS, RISK_METHODS)),
    _choice(
        "views_method",
        "Your views",
        (("not used", ""), *((w, v) for v, w in VIEW_METHOD_WORDS.items())),
    ),
    _choice(
        "views_start",
        "Views start from",
        tuple((words, value) for value, words in VIEW_START_WORDS.items()),
    ),
    _percent("mu_confidence", "Return confidence", "95", above_low=True, high=99.9),
    Field("risk_uncertain", "Risk is uncertain too", FieldKind.FLAG),
    _shares("budgets", "Risk budgets", "AAA.MI 40, BBB.MI 20", above_low=True),
    _percent(
        "radius",
        "Radius",
        "0.05",
        low=RADIUS_RANGE[0] * PERCENT_FACTOR,
        high=RADIUS_RANGE[1] * PERCENT_FACTOR,
    ),
    _choice(
        "similarity",
        "Similarity",
        tuple((words, each.value) for each, words in SIMILARITY_WORDS.items()),
    ),
    _choice(
        "grouping",
        "Grouping",
        tuple((words, each.value) for each, words in GROUPING_WORDS.items()),
    ),
    _number("gamma", "Gamma", "0.5", high=1.0),
    Field("keep_monotonic", "Keep monotonic", FieldKind.FLAG),
    _choice("inner_objective", "Inside groups", _OBJECTIVE_CHOICES),
    _choice("inner_measure", "Inside measure", _MEASURE_CHOICES),
    _choice("outer_objective", "Across groups", _OBJECTIVE_CHOICES),
    _choice("outer_measure", "Across measure", _MEASURE_CHOICES),
    _number("half_life", "Half-life", "60", unit="days", above_low=True),
)
_FIELDS: Mapping[str, Field] = MappingProxyType({f.key: f for f in _ALL_FIELDS})
# A stack has no groups: these two say how its members are combined.
_STACKING_LABELS: Mapping[str, str] = MappingProxyType(
    {"outer_objective": "Combine to", "outer_measure": "Combine on"}
)


class FormError(ValueError):
    """What was typed gives no row; the message is one sentence for the user.

    Attributes:
        key: The setting at fault, or ``None`` when it is no single one.
    """

    def __init__(self, message: str, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key


class FormSource(NamedTuple):
    """What the form needs to know about the source on screen.

    Attributes:
        context: What decides which settings act on a row.
        profile: What the header portfolio's profile sets on a row.
        tickers: The names of the source, to spell a typed budget's name.
        sectors: The sectors its names are stored in.
    """

    context: RowContext
    profile: Mapping[str, SettingValue]
    tickers: tuple[str, ...] = ()
    sectors: tuple[str, ...] = ()


class MemberChoice(NamedTuple):
    """One row a stacking row can combine.

    Attributes:
        words: What the box is labelled.
        row: The row, or the copy the stack already holds.
        chosen: Whether the stack holds it now.
    """

    words: str
    row: OptRow
    chosen: bool


def member_choices(
    row: OptRow, others: Sequence[tuple[str, OptRow]]
) -> tuple[MemberChoice, ...]:
    """Offer the rows a stacking row can combine.

    The members it holds come first, so that leaving the boxes alone gives the same
    tuple back. A member whose row was changed or removed since is still offered, as
    the copy the stack holds.

    Args:
        row: The stacking row.
        others: ``(number, row)`` for every other row of the list.

    Returns:
        The choices.
    """
    unmatched = list(others)
    held = []
    for member in row.members:
        found = next((each for each in unmatched if each[1] == member), None)
        label = one_line(member.label, _NAME_WIDTH)
        if found is None:
            words = f"{label} (kept copy)"
        else:
            unmatched.remove(found)
            words = f"{found[0]} {label}"
        held.append(MemberChoice(words, member, True))
    offered = (
        MemberChoice(f"{number} {one_line(other.label, _NAME_WIDTH)}", other, False)
        for number, other in unmatched
    )
    return (*held, *offered)


def takes_input(key: str, reasons: Mapping[str, str]) -> bool:
    """Say whether a field can be typed in.

    Args:
        key: The field's setting.
        reasons: :meth:`RowForm.reasons`.
    """
    return key not in reasons or key in ALWAYS_EDITABLE


def _figure_text(figure: float) -> str:
    # Ten digits drop the noise of multiplying a fraction by a hundred.
    return f"{figure:.10g}"


def _shown(field: Field, value: SettingValue | None) -> str | bool:
    """Return what a control holds for a value."""
    if field.kind is FieldKind.FLAG:
        return bool(value)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, tuple):
        return ", ".join(
            f"{name} {_figure_text(share * PERCENT_FACTOR)}" for name, share in value
        )
    scale = PERCENT_FACTOR if field.kind is FieldKind.PERCENT else 1
    return _figure_text(value * scale)


def _figure(field: Field, text: str, example: str) -> float:
    """Read a figure typed in a field's unit and inside its bounds."""
    if field.kind in (FieldKind.PERCENT, FieldKind.SHARES):
        text = text.removesuffix("%").strip()
    try:
        figure = float(text)
    except ValueError:
        figure = math.nan
    if not math.isfinite(figure):
        raise FormError(f"{field.label}: type a number, such as {example}.", field.key)
    if not field.takes(figure):
        raise FormError(f"{field.label}: {field.bounds_words()}.", field.key)
    return figure


def _count(field: Field, text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        message = f"{field.label}: type a whole number, 1 or more."
        raise FormError(message, field.key)
    return int(text)


def _folded(name: str) -> str:
    return " ".join(name.replace("_", " ").replace("-", " ").split()).casefold()


def _same(value: SettingValue, base: SettingValue | None) -> bool:
    if isinstance(value, float) and isinstance(base, int | float):
        return math.isclose(value, base)
    return value == base


def _spelled(field: Field, name: str, source: FormSource) -> str:
    """Return a typed name as it is stored, so that it matches what it limits."""
    budgets = field.key == "budgets"
    known = source.tickers if budgets else (*SECTOR_NAMES, *source.sectors)
    wanted = _folded(name)
    found = next((each for each in known if _folded(each) == wanted), None)
    if found is not None:
        return found
    # A budget for a name of another source is kept; the row says it is not held.
    if budgets:
        return name.upper()
    message = (
        f"{field.label}: {name} is not a sector; type a name such as Energy or "
        "Technology."
    )
    raise FormError(message, field.key)


def _pair(field: Field, part: str, source: FormSource) -> tuple[str, float]:
    name, _space, share = part.rpartition(" ")
    name = clean_label(name, LABEL_CHARS)
    if not name:
        message = f"{field.label}: type a name and a share, as {field.example}."
        raise FormError(message, field.key)
    fraction = _figure(field, share, "20") / PERCENT_FACTOR
    return _spelled(field, name, source), fraction


def _pairs(
    field: Field, text: str, source: FormSource
) -> tuple[tuple[str, float], ...] | None:
    parts = (part.strip() for part in text.split(","))
    pairs = tuple(_pair(field, part, source) for part in parts if part)
    if len({name for name, _share in pairs}) != len(pairs):
        raise FormError(f"{field.label}: a name is typed twice.", field.key)
    return pairs or None


def _read(field: Field, typed: str | bool, source: FormSource) -> SettingValue | None:
    """Read one control; ``None`` for a blank one."""
    if field.kind is FieldKind.FLAG:
        return bool(typed)
    text = str(typed).strip()
    if not text:
        return None
    if field.kind is FieldKind.CHOICE:
        return text
    if field.kind is FieldKind.SHARES:
        return _pairs(field, text, source)
    if field.kind is FieldKind.COUNT:
        return _count(field, text)
    figure = _figure(field, text, field.example)
    return figure / PERCENT_FACTOR if field.kind is FieldKind.PERCENT else figure


class RowForm:
    """One row being typed: what its controls hold and the row they give.

    Args:
        row: The row to change, or a new one with no settings.
        source: The source on screen.
        keys: The settings asked for; ``None`` for all the optimiser's. The others
            keep what the row holds.

    Attributes:
        fields: The settings asked for, in form order.
        opening: What each control holds when the form opens, by setting: the text of
            a figure, the value of a choice or whether a box is ticked.
    """

    def __init__(
        self,
        row: OptRow,
        source: FormSource,
        keys: Sequence[str] | None = None,
    ) -> None:
        self.row = row
        self.source = source
        # What the row would be computed with had the owner changed nothing.
        self._base = row_values(replace(row, settings=()), source.profile)
        self._opened = row_values(row, source.profile)
        self.fields = tuple(
            self._field(key)
            for key in settings_of(row.optimiser)
            if keys is None or key in keys
        )
        self.opening: Mapping[str, str | bool] = MappingProxyType(
            {f.key: _shown(f, self._opened.get(f.key)) for f in self.fields}
        )

    def reasons(self, typed: Mapping[str, str | bool]) -> dict[str, str]:
        """Say which fields are greyed with what is typed now, and why.

        Args:
            typed: What each control holds, by setting. A figure that cannot be read
                leaves the row's value in its place.

        Returns:
            The reason by setting key, for the fields that have one.
        """
        unused = greyed(self.row.optimiser, self._values(typed), self.source.context)
        return {f.key: unused[f.key] for f in self.fields if f.key in unused}

    def unit_of(self, field: Field, typed: Mapping[str, str | bool]) -> str:
        """Return the unit of a field; that of the most risk follows the measure.

        Args:
            field: One of :attr:`fields`.
            typed: What each control holds.
        """
        if field.key != "most_risk":
            return field.unit
        measure = self._values(typed).get("risk_measure")
        if measure in _YEARLY_RISKS:
            return "% volatility a year"
        return "% drawdown" if measure in _DRAWDOWNS else "% a day"

    def hint(self, field: Field) -> str:
        """Say how a list of names and shares is typed; empty for any other field.

        Args:
            field: One of :attr:`fields`.
        """
        if field.kind is not FieldKind.SHARES:
            return ""
        example = f"As: {field.example}."
        if field.key == "budgets":
            return f"{example} The other names share what is left."
        held = ", ".join(one_line(name, _NAME_WIDTH) for name in self.source.sectors)
        return f"{example} Held here: {held}." if held else example

    def row_from(
        self,
        label: str,
        typed: Mapping[str, str | bool],
        members: Sequence[OptRow] = (),
    ) -> OptRow:
        """Turn what the form holds into a row.

        Args:
            label: The text of the label field; blank takes the optimiser's name.
            typed: What each control holds, by setting.
            members: The rows a stacking row combines.

        Returns:
            The row, holding only the settings that differ from the profile's and the
            defaults.

        Raises:
            FormError: A figure cannot be read or is out of bounds, a name is not a
                sector, the floor is above the cap, or a stack has under two members.
        """
        optimiser = self.row.optimiser
        if optimiser is Optimiser.STACKING and len(members) < MIN_STACK_MEMBERS:
            raise FormError("A stack needs two or more member rows.")
        typed_row = replace(
            self.row,
            label=clean_label(label, LABEL_CHARS) or OPTIMISER_NAMES[optimiser],
            settings=self._settings(typed),
            members=tuple(members),
        )
        self._check_floor_and_cap(typed_row, self.reasons(typed))
        return typed_row

    def _field(self, key: str) -> Field:
        field = _FIELDS[key]
        if self.row.optimiser is not Optimiser.STACKING or key not in _STACKING_LABELS:
            return field
        return replace(field, label=_STACKING_LABELS[key])

    def _changed(self, typed: Mapping[str, str | bool]) -> tuple[Field, ...]:
        return tuple(f for f in self.fields if typed[f.key] != self.opening[f.key])

    def _values(self, typed: Mapping[str, str | bool]) -> dict[str, SettingValue]:
        """Return the row's values with what is typed, as far as it can be read."""
        values = dict(self._opened)
        for field in self._changed(typed):
            try:
                value = _read(field, typed[field.key], self.source)
            except FormError:
                continue
            if value is None:
                value = self._base.get(field.key)
            if value is None:
                values.pop(field.key, None)
            else:
                values[field.key] = value
        return values

    def _settings(
        self, typed: Mapping[str, str | bool]
    ) -> tuple[tuple[str, SettingValue], ...]:
        stored = dict(self.row.settings)
        reasons = self.reasons(typed)
        for field in self._changed(typed):
            if not takes_input(field.key, reasons):
                continue
            value = _read(field, typed[field.key], self.source)
            if value is None or _same(value, self._base.get(field.key)):
                stored.pop(field.key, None)
            else:
                stored[field.key] = value
        return tuple(stored.items())

    def _check_floor_and_cap(self, row: OptRow, reasons: Mapping[str, str]) -> None:
        if "floor" not in self.opening or "floor" in reasons or "cap" in reasons:
            return
        values = row_values(row, self.source.profile)
        if values["floor"] > values["cap"]:
            raise FormError("Floor per name is above the cap per name.", "floor")
