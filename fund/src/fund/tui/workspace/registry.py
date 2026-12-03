"""Function registry of the cockpit workspace.

A workspace panel hosts one *function*: a named screen the user opens by its code. The
ten existing cockpit views are the first ten functions, derived from
:data:`fund.tui.views.VIEW_SPECS` so the sidebar and the registry cannot drift apart.

Stdlib plus ``fund.tui.views`` only: ``fund.tui.views`` is itself agent-stack-free, so
importing this module pulls no ``deepagents``, ``langgraph``, ``optimizer`` or
``skfolio`` (guard: ``test_import_workspace_is_light``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from fund.tui.views import VIEW_SPECS

GROUP_MARKETS = "Markets"
GROUP_PORTFOLIO = "Portfolio"
GROUP_RESEARCH = "Research"
GROUP_ANALYTICS = "Analytics"
GROUP_FUND = "Fund"
GROUP_ADMIN = "Admin"

GROUPS: tuple[str, ...] = (
    GROUP_MARKETS,
    GROUP_PORTFOLIO,
    GROUP_RESEARCH,
    GROUP_ANALYTICS,
    GROUP_FUND,
    GROUP_ADMIN,
)

# Every legacy view sits in Fund except the two operator screens.
_ADMIN_KEYS = frozenset({"data", "stack"})

# A view whose key is not its best command word gets an explicit code; every other
# view uses its upper-cased key.
_CODE_OVERRIDES: dict[str, str] = {"mandate": "CONSTRAINTS"}


class Accepts(str, Enum):
    """What a function can be pointed at when it is opened."""

    NONE = "none"
    INSTRUMENT = "instrument"
    PORTFOLIO = "portfolio"


@dataclass(frozen=True)
class FunctionSpec:
    """One function of the workspace.

    Attributes:
        key: Stable identifier. For a legacy function it is the ``VIEW_SPECS`` key
            and the id fragment of its view (``view-<key>``).
        code: Upper-case word the user types in the command bar to open it.
        title: Human title shown in panel headers and the function list.
        group: One of :data:`GROUPS`.
        accepts: The kind of argument the function can be opened on.
        singleton: True when at most one panel may show the function at a time.
    """

    key: str
    code: str
    title: str
    group: str
    accepts: Accepts
    singleton: bool


def _legacy_function(key: str, title: str) -> FunctionSpec:
    return FunctionSpec(
        key=key,
        code=_CODE_OVERRIDES.get(key, key.upper()),
        title=title,
        group=GROUP_ADMIN if key in _ADMIN_KEYS else GROUP_FUND,
        accepts=Accepts.NONE,
        singleton=True,
    )


FUNCTIONS: tuple[FunctionSpec, ...] = tuple(
    _legacy_function(key, title) for key, title in VIEW_SPECS
)

LEGACY_KEYS: tuple[str, ...] = tuple(key for key, _title in VIEW_SPECS)

_BY_KEY: dict[str, FunctionSpec] = {function.key: function for function in FUNCTIONS}


def get_function(key: str) -> FunctionSpec:
    """Return the function registered under ``key``.

    Args:
        key: A :attr:`FunctionSpec.key`, matched exactly.

    Returns:
        The registered function.

    Raises:
        ValueError: When no function has that key.
    """
    try:
        return _BY_KEY[key]
    except KeyError:
        raise ValueError(f"unknown function: {key}") from None


def find_function(text: str) -> FunctionSpec | None:
    """Resolve what the user typed to a function.

    Args:
        text: A code, key or title, in any case. Surrounding whitespace is ignored.

    Returns:
        The first function (in registry order) whose code, key or title equals
        ``text`` case-insensitively, or ``None`` when nothing matches.
    """
    needle = text.strip().casefold()
    for function in FUNCTIONS:
        names = (function.code, function.key, function.title)
        if needle in (name.casefold() for name in names):
            return function
    return None


def functions_by_group() -> dict[str, tuple[FunctionSpec, ...]]:
    """Group the registry for a function list.

    Returns:
        Mapping of group name to its functions in registry order. Only groups with at
        least one function appear, in :data:`GROUPS` order.
    """
    grouped = {
        group: tuple(function for function in FUNCTIONS if function.group == group)
        for group in GROUPS
    }
    return {group: members for group, members in grouped.items() if members}
