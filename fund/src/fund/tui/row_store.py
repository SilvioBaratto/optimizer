"""The optimiser screen's rows, kept as one record in the LangGraph store.

The rows are the owner's own settings, not fund data, so they follow the saved lists
(:mod:`fund.tui.list_store`): the LangGraph store, no ``fund.actions`` path and no audit
row. A record that cannot be read is reported and never written over, because what it
holds could not be put back.

The store is any object with the LangGraph ``put`` / ``get`` methods, so importing this
module pulls no ``langgraph``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NamedTuple

from fund.lab_types import (
    RETURN_METHODS,
    RISK_METHODS,
    Grouping,
    Similarity,
    ViewMethod,
    ViewStart,
)
from fund.opt_rules import settings_of
from fund.opt_types import (
    MAX_ROWS,
    OBJECTIVES,
    RISK_MEASURES,
    FrontierChoice,
    Optimiser,
    OptRow,
    SettingValue,
    starting_rows,
)
from fund.tui.workspace.layout import NAME_CHARS, clean_label

__all__ = [
    "UNREADABLE_ROWS",
    "RowStore",
    "RowsOutcome",
    "SavedRows",
    "apply_row_change",
    "read_saved_rows",
]

logger = logging.getLogger(__name__)

_NAMESPACE = ("workspace", "optimiser")
_KEY = "rows"
# A record of any other number is reported and left alone. A new setting or choice needs
# no new number, since a program that does not know it reports the record anyway.
_VERSION = 1

_UNREADABLE = "Not saved: the stored rows cannot be read, so they are left as they are."
_UNREACHABLE = "Not saved: the store cannot be reached."
_NOT_SAVED = "The change was not saved."
_TOO_MANY = f"Not saved: at most {MAX_ROWS} rows."


@dataclass(frozen=True)
class SavedRows:
    """The rows as the store holds them.

    Attributes:
        rows: The rows in the order listed; empty when they cannot be read.
        frontier: What the frontier screen computes its main curve with.
        readable: ``False`` when what is stored cannot be read or reached; such a
            value is never saved.
    """

    rows: tuple[OptRow, ...]
    frontier: FrontierChoice
    readable: bool = True


UNREADABLE_ROWS = SavedRows((), FrontierChoice(), readable=False)


class RowsOutcome(NamedTuple):
    """What one change brought back.

    Attributes:
        refusal: Why it was not made, in words for the user, or ``None`` when it was.
        saved: The rows as read after it; ``None`` when the store failed.
    """

    refusal: str | None
    saved: SavedRows | None


class RowStore:
    """The optimiser rows of one user.

    No method raises. A stored name or label is cleaned of control characters and cut
    to :data:`~fund.tui.workspace.layout.NAME_CHARS`, so the one read back may differ
    from the one given.

    Args:
        store: A LangGraph store (``put`` / ``get``), shared with the rest of the app.
    """

    def __init__(self, store: Any) -> None:
        self._store = store

    def load(self) -> SavedRows | None:
        """Read the rows.

        Returns:
            What is stored, or the starting rows when nothing is;
            :data:`UNREADABLE_ROWS` when the record cannot be read; ``None`` when the
            store failed.
        """
        try:
            item = self._store.get(_NAMESPACE, _KEY)
        except Exception as error:
            _warn("read the rows", error)
            return None
        if item is None:
            return SavedRows(starting_rows(), FrontierChoice())
        return _readable(item.value)

    def save(self, saved: SavedRows) -> bool:
        """Replace the stored rows.

        Returns:
            ``True`` when they were saved. ``False``, with the record left as it is,
            when the stored one cannot be read, ``saved`` was read from one that could
            not be, ``saved`` could not be read back (more than ``MAX_ROWS`` rows, or
            a setting its optimiser does not have) or the store failed.
        """
        kept = self.load()
        if not saved.readable or kept is None or not kept.readable:
            return False
        try:
            record = _record_of(saved)
            _saved_from_record(record)
            # A store configured for semantic search would otherwise send the record
            # to an embedding model; it is only ever read back by key.
            self._store.put(_NAMESPACE, _KEY, record, index=False)
        except Exception as error:
            _warn("save the rows", error)
            return False
        return True


def read_saved_rows(store: Any) -> SavedRows | None:
    """Read the rows from a store that may be missing.

    Args:
        store: The LangGraph store, or ``None``.

    Returns:
        What :meth:`RowStore.load` gives; ``None`` without a store.
    """
    return None if store is None else RowStore(store).load()


def apply_row_change(
    store: Any, change: Callable[[SavedRows], SavedRows]
) -> RowsOutcome:
    """Change the rows the store holds now, and read them as they are after it.

    Args:
        store: The LangGraph store, or ``None``, which saves nothing.
        change: Gives the rows wanted from the rows held. It is not called when those
            cannot be read, and one that raises changes nothing.

    Returns:
        The outcome.
    """
    rows = None if store is None else RowStore(store)
    kept = None if rows is None else rows.load()
    if rows is None or kept is None:
        return RowsOutcome(_UNREACHABLE, None)
    refusal = _refused_change(rows, kept, change)
    return RowsOutcome(refusal, rows.load())


def _refused_change(
    rows: RowStore, kept: SavedRows, change: Callable[[SavedRows], SavedRows]
) -> str | None:
    """Make the change and return ``None``, or say why it was not made."""
    if not kept.readable:
        return _UNREADABLE
    try:
        wanted = change(kept)
    except Exception:
        # On the thread that writes, an exception would otherwise go unseen.
        logger.warning("optimiser row store: a change failed", exc_info=True)
        return _NOT_SAVED
    if len(wanted.rows) > MAX_ROWS:
        return _TOO_MANY
    return None if rows.save(wanted) else _NOT_SAVED


def _warn(action: str, error: Exception) -> None:
    logger.warning(
        "optimiser row store: could not %s (%s: %s)",
        action,
        type(error).__name__,
        error,
    )


def _record_of(saved: SavedRows) -> dict[str, Any]:
    return {
        "version": _VERSION,
        "rows": [_row_record(row) for row in saved.rows],
        "frontier": {
            "risk_measure": saved.frontier.risk_measure,
            "limits": _values_record(saved.frontier.limits),
        },
    }


def _row_record(row: OptRow) -> dict[str, Any]:
    return {
        "optimiser": row.optimiser.value,
        "label": row.label,
        "settings": _values_record(row.settings),
        "starting": row.starting,
        "members": [_row_record(member) for member in row.members],
    }


def _values_record(values: tuple[tuple[str, SettingValue], ...]) -> list[list[Any]]:
    # Pairs, not an object: the live store does not keep the order of an object's keys.
    return [
        [key, [list(share) for share in value] if isinstance(value, tuple) else value]
        for key, value in values
    ]


def _readable(record: object) -> SavedRows:
    try:
        return _saved_from_record(record)
    except (ArithmeticError, LookupError, RecursionError, TypeError, ValueError) as err:
        _warn("read the stored record", err)
        return UNREADABLE_ROWS


def _saved_from_record(record: object) -> SavedRows:
    fields = _fields(record, ("version", "rows", "frontier"))
    # ``True`` equals 1, so the type is checked too.
    if type(fields["version"]) is not int or fields["version"] != _VERSION:
        raise ValueError("the record is of another version")
    rows = tuple(_row_from_record(row) for row in _items(fields["rows"]))
    if len(rows) > MAX_ROWS:
        raise ValueError("more rows than the screen takes")
    return SavedRows(rows, _frontier_from_record(fields["frontier"]))


def _row_from_record(record: object) -> OptRow:
    fields = _fields(record, ("optimiser", "label", "settings", "starting", "members"))
    optimiser = Optimiser(fields["optimiser"])
    members = tuple(_row_from_record(row) for row in _items(fields["members"]))
    if members and optimiser is not Optimiser.STACKING:
        raise ValueError("only a stacking row has members")
    starting = fields["starting"]
    if starting is not None and _STARTING_OPTIMISERS.get(starting) is not optimiser:
        raise ValueError("not a starting row of this optimiser")
    return OptRow(
        optimiser,
        _stored_name(fields["label"]),
        _values_from_record(fields["settings"], settings_of(optimiser)),
        starting,
        members,
    )


def _frontier_from_record(record: object) -> FrontierChoice:
    fields = _fields(record, ("risk_measure", "limits"))
    if fields["risk_measure"] not in RISK_MEASURES:
        raise ValueError("not a risk measure")
    return FrontierChoice(
        fields["risk_measure"],
        _values_from_record(fields["limits"], _FRONTIER_LIMITS),
    )


def _values_from_record(
    record: object, allowed: tuple[str, ...]
) -> tuple[tuple[str, SettingValue], ...]:
    pairs = tuple(_pairs(record))
    _reject_repeats(key for key, _value in pairs)
    # A setting that is not the row's would be silently ignored by the computation.
    if any(key not in allowed for key, _value in pairs):
        raise ValueError("a stored setting does not belong here")
    return tuple((key, _VALUE_READERS[key](value)) for key, value in pairs)


def _fields(record: object, names: tuple[str, ...]) -> Mapping[str, Any]:
    if not isinstance(record, Mapping) or set(record) != set(names):
        raise TypeError("a stored object does not have the fields of this version")
    return record


def _items(value: object) -> list[Any] | tuple[Any, ...]:
    if not isinstance(value, list | tuple):
        raise TypeError("a stored list is not a list")
    return value


def _pairs(value: object) -> Iterator[tuple[Any, Any]]:
    for pair in _items(value):
        # Without the check, text of two characters would unpack as a pair.
        first, second = _items(pair)
        yield first, second


def _reject_repeats(names: Iterable[object]) -> None:
    listed = tuple(names)
    if len(set(listed)) != len(listed):
        raise ValueError("a stored name is given twice")


def _stored_name(value: object) -> str:
    text = clean_label(value, NAME_CHARS)
    if not text:
        raise ValueError("a stored name is empty or not text")
    return text


def _number(value: object) -> float:
    # A flag is an int to Python.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError("a stored setting is not a number")
    if not math.isfinite(value):
        raise ValueError("a stored setting is not finite")
    return value


def _count(value: object) -> int:
    if type(value) is not int:
        raise TypeError("a stored setting is not a whole number")
    return value


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("a stored setting is not yes or no")
    return value


def _shares(value: object) -> tuple[tuple[str, float], ...]:
    shares = tuple(
        (_stored_name(name), _number(share)) for name, share in _pairs(value)
    )
    _reject_repeats(name for name, _share in shares)
    return shares


def _one_of(choices: Iterable[str]) -> Callable[[object], str]:
    allowed = tuple(choices)

    def read(value: object) -> str:
        if not isinstance(value, str) or value not in allowed:
            raise ValueError("a stored choice is not one there is")
        return value

    return read


_NUMBER_SETTINGS = (
    "risk_aversion",
    "tail_level",
    "floor",
    "cap",
    "cost",
    "holding_years",
    "turnover",
    "tracking_error",
    "l1",
    "l2",
    "risk_free_rate",
    "most_risk",
    "least_return",
    "mu_confidence",
    "radius",
    "gamma",
    "half_life",
)
_VALUE_READERS: Mapping[str, Callable[[object], SettingValue]] = MappingProxyType(
    {
        **dict.fromkeys(_NUMBER_SETTINGS, _number),
        **dict.fromkeys(("budgets", "sector_caps", "sector_floors"), _shares),
        **dict.fromkeys(("risk_uncertain", "keep_monotonic"), _flag),
        **dict.fromkeys(
            ("objective", "inner_objective", "outer_objective"), _one_of(OBJECTIVES)
        ),
        **dict.fromkeys(
            ("risk_measure", "inner_measure", "outer_measure"), _one_of(RISK_MEASURES)
        ),
        "most_names": _count,
        "returns_method": _one_of(RETURN_METHODS),
        "risk_method": _one_of(RISK_METHODS),
        "views_method": _one_of(method.value for method in ViewMethod),
        "views_start": _one_of(start.value for start in ViewStart),
        "similarity": _one_of(choice.value for choice in Similarity),
        "grouping": _one_of(choice.value for choice in Grouping),
    }
)
# The limits the frontier screen lets the owner change.
_FRONTIER_LIMITS = ("floor", "cap", "most_names", "sector_caps", "sector_floors")
_STARTING_OPTIMISERS: Mapping[str | None, Optimiser] = MappingProxyType(
    {row.starting: row.optimiser for row in starting_rows()}
)
