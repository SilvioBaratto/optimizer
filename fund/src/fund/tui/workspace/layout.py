"""Workspace layouts: how many panels, which function each hosts, and size fitting.

A :class:`LayoutSpec` is the saved shape of the workspace. It is plain data so the shell
can keep it in the LangGraph store as JSON; :func:`layout_from_record` is the only way a
stored record becomes a layout and it never trusts the record.

Stdlib plus ``fund.text_safety`` and the registry only, so the package stays free of
``deepagents``, ``langgraph``, ``optimizer`` and ``skfolio`` (guard:
``test_import_workspace_is_light``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from fund.text_safety import strip_control
from fund.tui.workspace.registry import FUNCTIONS, LEGACY_KEYS

# A singleton function is open in at most one panel, so a repeated key is repaired.
_SINGLETON_KEYS = frozenset(
    function.key for function in FUNCTIONS if function.singleton
)

__all__ = [
    "DEFAULT_LAYOUT",
    "NAME_CHARS",
    "SLOT_COUNT",
    "TICKER_CHARS",
    "Arrangement",
    "LayoutSpec",
    "clean_label",
    "fit_arrangement",
    "layout_from_record",
    "layout_to_record",
]

# The same bound applies wherever a layout name is accepted, so it is shared with the
# store, which names its keys after the layout.
NAME_CHARS = 40
# Shared with the workspace, which cleans a ticker it is handed the way a stored one is.
TICKER_CHARS = 24
_FALLBACK_NAME = "layout"


class Arrangement(str, Enum):
    """How the workspace divides its area into panels."""

    ONE = "one"
    SIDE_BY_SIDE = "side"
    STACKED = "stacked"
    FOUR = "four"


SLOT_COUNT: dict[Arrangement, int] = {
    Arrangement.ONE: 1,
    Arrangement.SIDE_BY_SIDE: 2,
    Arrangement.STACKED: 2,
    Arrangement.FOUR: 4,
}

# Smallest terminal, as (columns, rows), at which each arrangement stays readable.
_MINIMUM_SIZE: dict[Arrangement, tuple[int, int]] = {
    Arrangement.ONE: (0, 0),
    Arrangement.SIDE_BY_SIDE: (100, 0),
    Arrangement.STACKED: (60, 30),
    Arrangement.FOUR: (160, 40),
}

# What to try, in order, before settling for one panel. Only a four-panel request steps
# down through the two-panel forms; a two-panel request goes straight to one panel
# because the other two-panel form would be a different layout, not a smaller one.
_DEGRADATION: dict[Arrangement, tuple[Arrangement, ...]] = {
    Arrangement.ONE: (),
    Arrangement.SIDE_BY_SIDE: (Arrangement.SIDE_BY_SIDE,),
    Arrangement.STACKED: (Arrangement.STACKED,),
    Arrangement.FOUR: (
        Arrangement.FOUR,
        Arrangement.SIDE_BY_SIDE,
        Arrangement.STACKED,
    ),
}


@dataclass(frozen=True)
class LayoutSpec:
    """The saved shape of a workspace.

    Attributes:
        name: Label the user gave the layout, at most 40 characters, no control
            characters.
        arrangement: How the area is divided.
        slots: Function key hosted by each panel, one per panel of the arrangement.
        linked: Per panel, whether it follows the workspace ticker. Same length as
            ``slots``.
        ticker: Instrument the workspace is pointed at, or ``None`` for none.
    """

    name: str
    arrangement: Arrangement
    slots: tuple[str, ...]
    linked: tuple[bool, ...]
    ticker: str | None


DEFAULT_LAYOUT = LayoutSpec("default", Arrangement.ONE, ("posture",), (True,), None)


def fit_arrangement(requested: Arrangement, width: int, height: int) -> Arrangement:
    """Choose the arrangement that fits a terminal of the given size.

    Args:
        requested: The arrangement the user asked for.
        width: Terminal width in columns.
        height: Terminal height in rows.

    Returns:
        ``requested`` when the terminal is large enough for it. Otherwise the largest
        smaller arrangement that fits, ending at :attr:`Arrangement.ONE`, which fits
        any size. Only a four-panel request is offered the two-panel forms; a
        two-panel request that does not fit becomes one panel.
    """
    for candidate in _DEGRADATION[requested]:
        minimum_width, minimum_height = _MINIMUM_SIZE[candidate]
        if width >= minimum_width and height >= minimum_height:
            return candidate
    return Arrangement.ONE


def layout_to_record(layout: LayoutSpec) -> dict[str, Any]:
    """Convert a layout to a JSON-safe record for storage.

    Args:
        layout: The layout to store.

    Returns:
        A dict of JSON primitives and lists that :func:`layout_from_record` reads back
        to an equal layout.
    """
    return {
        "name": layout.name,
        "arrangement": layout.arrangement.value,
        "slots": list(layout.slots),
        "linked": list(layout.linked),
        "ticker": layout.ticker,
    }


def layout_from_record(record: object, known_keys: frozenset[str]) -> LayoutSpec | None:
    """Rebuild a layout from a stored record, repairing what can be repaired.

    The record may come from an older cockpit or from a hand-edited store, so nothing
    in it is trusted. Text loses its control characters and is clipped. The slots are
    cut or filled to the arrangement's panel count; a slot that is not a known
    function, or that repeats a legacy view (each is open in at most one panel), is
    replaced by the first legacy view not yet in use. ``linked`` is cut or padded with
    ``True`` to match.

    Args:
        record: The stored value, normally the output of :func:`layout_to_record`.
        known_keys: Function keys the workspace can open.

    Returns:
        The layout, or ``None`` when the record has no valid arrangement or no list of
        slots, so the caller can fall back to a default.
    """
    if not isinstance(record, dict):
        return None
    arrangement = _parse_arrangement(record.get("arrangement"))
    raw_slots = record.get("slots")
    if arrangement is None or not isinstance(raw_slots, (list, tuple)):
        return None
    count = SLOT_COUNT[arrangement]
    return LayoutSpec(
        name=clean_label(record.get("name"), NAME_CHARS) or _FALLBACK_NAME,
        arrangement=arrangement,
        slots=_repair_slots(raw_slots, count, known_keys),
        linked=_repair_linked(record.get("linked"), count),
        ticker=clean_label(record.get("ticker"), TICKER_CHARS) or None,
    )


def _parse_arrangement(value: object) -> Arrangement | None:
    if not isinstance(value, str):
        return None
    try:
        return Arrangement(value)
    except ValueError:
        return None


def clean_label(value: object, limit: int) -> str:
    """Make untrusted text safe for use as a one-line label.

    Args:
        value: The text to clean; anything that is not a string counts as empty.
        limit: The most characters to keep.

    Returns:
        The text without control characters, with every run of whitespace (line feeds
        and tabs included) collapsed to one space, and cut to ``limit`` characters.
        Empty when nothing printable is left.
    """
    if not isinstance(value, str):
        return ""
    # Line feeds and tabs survive strip_control; splitting on whitespace also removes
    # them so a stored label can never span lines in a panel header. A plain slice, not
    # fund.text_safety.clip: clip appends a note, which would break the length bound.
    return " ".join(strip_control(value).split())[:limit]


def _repair_slots(
    raw_slots: list[Any] | tuple[Any, ...], count: int, known_keys: frozenset[str]
) -> tuple[str, ...]:
    kept: list[str | None] = []
    used: set[str] = set()
    for raw in list(raw_slots)[:count]:
        usable = isinstance(raw, str) and raw in known_keys and raw not in used
        kept.append(raw if usable else None)
        if usable and raw in _SINGLETON_KEYS:
            used.add(raw)
    kept.extend([None] * (count - len(kept)))
    # Holes are filled in a second pass so a valid key later in the record is never
    # taken by the replacement of an earlier damaged one.
    spare = (key for key in LEGACY_KEYS if key not in used)
    return tuple(key if key is not None else next(spare) for key in kept)


def _repair_linked(raw_linked: object, count: int) -> tuple[bool, ...]:
    stored_links = list(raw_linked) if isinstance(raw_linked, (list, tuple)) else []
    kept = [link if isinstance(link, bool) else True for link in stored_links[:count]]
    return tuple(kept + [True] * (count - len(kept)))
