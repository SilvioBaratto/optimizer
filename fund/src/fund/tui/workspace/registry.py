"""Function registry of the cockpit workspace.

A workspace panel hosts one *function*: a named screen the user opens by its code. The
ten existing cockpit views are the first ten functions, derived from
:data:`fund.tui.views.VIEW_SPECS` so the views and the registry cannot drift apart. The
price chart ``GP``, the twelve instrument screens ``SEC``, ``DES``, ``FA``, ``ANR``,
``HDS``, ``INS``, ``OMON``, ``FIL``, ``N``, ``EVT``, ``HOLD`` and ``MIX``, the paper
tickets ``TICKETS``, the market-wide screens ``ECO``, ``FX``, ``MKTS``, ``TOP`` and
``CAL``, the portfolio analysis screens ``RISK`` and ``PORT``, the saved-list screen
``LIST``, the correlation screen ``CORR``, the estimates screen ``EST``, the typed-views
screen ``VIEWS``, the optimiser screen ``OPT`` and the database table list ``TABLE``
follow them; their keys and titles are in
:data:`fund.tui.views.EXTRA_VIEW_SPECS`, which a test keeps equal to this registry.

Stdlib plus ``fund.tui.views`` only: ``fund.tui.views`` is itself agent-stack-free, so
importing this module pulls no ``deepagents``, ``langgraph``, ``optimizer`` or
``skfolio`` (guard: ``test_import_workspace_is_light``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from fund.tui.views import VIEW_SPECS

GROUP_MARKETS = "Markets"
GROUP_MACRO = "Macro"
GROUP_PORTFOLIO = "Portfolio"
GROUP_RESEARCH = "Research"
GROUP_ANALYTICS = "Analytics"
GROUP_FUND = "Fund"
GROUP_ADMIN = "Admin"

GROUPS: tuple[str, ...] = (
    GROUP_MARKETS,
    GROUP_MACRO,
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
class ActionChip:
    """One action a panel offers as a button under its title bar.

    A chip only names the action: pressing it runs the same action, through the same
    checks and confirms, as the key.

    Attributes:
        label: What the button says, such as ``Approve``.
        action: The Textual action string of the binding it mirrors. ``app.`` marks an
            action of the app (``app.decide_approve``); a bare name is an action of the
            function's own view (``follow_live``).
        key_hint: The key that runs the same action, shown beside the label.
    """

    label: str
    action: str
    key_hint: str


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
        actions: The buttons its panel shows under the title bar, one per binding that
            acts on the function's view; empty when it has none.
    """

    key: str
    code: str
    title: str
    group: str
    accepts: Accepts
    singleton: bool
    actions: tuple[ActionChip, ...] = ()


# The chips of each legacy function: its view's own bindings plus the app-level
# bindings that act on it. Help, Quit and the command bar belong to no function, and the
# Daily brief's Escape (a keyboard hop to the menu bar) and its scroll keys need no
# button, because the mouse reaches the menu bar and the wheel scrolls.
_LEGACY_ACTIONS: dict[str, tuple[ActionChip, ...]] = {
    "posture": (
        ActionChip("New portfolio", "app.new_portfolio", "n"),
        ActionChip("Inputs", "app.profile_portfolio", "p"),
        ActionChip("Run now", "app.run_portfolio", "u"),
        ActionChip("Daily brief", "app.open_brief", "d"),
    ),
    "deliberation": (
        ActionChip("Run now", "app.run_portfolio", "u"),
        ActionChip("Barge in", "app.barge_in", "b"),
        ActionChip("Follow live", "follow_live", "f"),
        ActionChip("Expand read-out", "app.expand_readout", "x"),
    ),
    "decisions": (
        ActionChip("Approve", "app.decide_approve", "a"),
        ActionChip("Reject", "app.decide_reject", "r"),
        ActionChip("Edit weights", "app.edit_decision", "e"),
        ActionChip("Steer", "app.steer_decision", "s"),
        ActionChip("Killswitch", "app.decide_killswitch", "k"),
        ActionChip("Re-arm", "app.rearm", "K"),
    ),
    "mandate": (
        ActionChip("Save constraints", "app.save_mandate", "ctrl+s"),
        ActionChip("Override limit", "app.override_guardrail", "o"),
        ActionChip("Remove instruction", "remove_directive", "x"),
    ),
    "audit": (
        ActionChip("Actor filter", "app.audit_cycle_actor", "t"),
        ActionChip("Overrides", "app.audit_toggle_overrides", "f"),
        ActionChip("This portfolio", "app.audit_toggle_scope", "g"),
        ActionChip("Export", "app.export_audit", "e"),
    ),
    "ask": (ActionChip("Export", "app.export_ask", "e"),),
    "brief": (
        ActionChip("Previous day", "prev_day", "←"),
        ActionChip("Next day", "next_day", "→"),
        ActionChip("Deliberation", "app.open_deliberation", "↵"),
        ActionChip("Export", "app.export_brief", "e"),
    ),
    "data": (
        ActionChip("Launch", "app.data_launch", "l"),
        ActionChip("Add instrument", "app.data_add_instrument", "d"),
    ),
    "stack": (
        ActionChip("Start", "app.stack_start", "s"),
        ActionChip("Stop", "app.stack_stop", "h"),
        ActionChip("Migrate", "app.stack_migrate", "m"),
        ActionChip("Setup", "app.stack_setup", "c"),
        ActionChip("Status", "app.stack_status", "i"),
    ),
}


def _legacy_function(key: str, title: str) -> FunctionSpec:
    return FunctionSpec(
        key=key,
        code=_CODE_OVERRIDES.get(key, key.upper()),
        title=title,
        group=GROUP_ADMIN if key in _ADMIN_KEYS else GROUP_FUND,
        accepts=Accepts.NONE,
        singleton=True,
        actions=_LEGACY_ACTIONS.get(key, ()),
    )


# Opened on an instrument, so the command bar can name the listing it shows.
_PRICE_CHART = FunctionSpec(
    key="gp",
    code="GP",
    title="Price chart",
    group=GROUP_MARKETS,
    accepts=Accepts.INSTRUMENT,
    singleton=True,
)

_TABLES = FunctionSpec(
    key="table",
    code="TABLE",
    title="Tables",
    group=GROUP_RESEARCH,
    accepts=Accepts.NONE,
    singleton=True,
)


# A Fund screen, though not one of the legacy views: it shows the header portfolio's
# tickets, so it takes no instrument.
_TICKETS = FunctionSpec(
    key="tickets",
    code="TICKETS",
    title="Tickets",
    group=GROUP_FUND,
    accepts=Accepts.NONE,
    singleton=True,
)


def _instrument_screen(key: str, title: str) -> FunctionSpec:
    """Build a read-only screen of one listing's stored data.

    They follow the workspace ticker like GP, but they act on nothing, so they have no
    action chip: ``Reload`` sits inside the screen itself.
    """
    return FunctionSpec(
        key=key,
        code=key.upper(),
        title=title,
        group=GROUP_MARKETS,
        accepts=Accepts.INSTRUMENT,
        singleton=True,
    )


# After GP, in the order a user reads about a listing: where it stands, what it is, what
# it earns, what the analysts say, who holds it, who trades it, its options, its
# filings, its news, its dated events and, for a fund, what it holds and is made of. The
# keys and titles are written again in :data:`fund.tui.views.EXTRA_VIEW_SPECS`, which a
# test keeps equal to this registry.
_INSTRUMENT_SCREENS: tuple[FunctionSpec, ...] = (
    _instrument_screen("sec", "Security"),
    _instrument_screen("des", "Description"),
    _instrument_screen("fa", "Financials"),
    _instrument_screen("anr", "Analysts"),
    _instrument_screen("hds", "Holders"),
    _instrument_screen("ins", "Insiders"),
    _instrument_screen("omon", "Options"),
    _instrument_screen("fil", "Filings"),
    _instrument_screen("n", "News"),
    _instrument_screen("evt", "Events"),
    _instrument_screen("hold", "Holdings"),
    _instrument_screen("mix", "Exposure"),
)


def _macro_screen(key: str, title: str) -> FunctionSpec:
    """Build a read-only screen of market-wide data, which follows no instrument."""
    return FunctionSpec(
        key=key,
        code=key.upper(),
        title=title,
        group=GROUP_MACRO,
        accepts=Accepts.NONE,
        singleton=True,
    )


# The order of the Macro menu; the keys and titles are written again in
# :data:`fund.tui.views.EXTRA_VIEW_SPECS`.
_MACRO_SCREENS: tuple[FunctionSpec, ...] = (
    _macro_screen("eco", "Economy"),
    _macro_screen("fx", "Currencies"),
    _macro_screen("mkts", "Market summary"),
    _macro_screen("top", "Macro news"),
    _macro_screen("cal", "Calendars"),
)

# One chip per key of the screen; each mirrors a binding of the screens' shared frame.
_ANALYSIS_ACTIONS: tuple[ActionChip, ...] = (
    ActionChip("Source", "next_source", "s"),
    ActionChip("Window", "next_window", "w"),
    ActionChip("Leave it out", "leave_out", "x"),
    ActionChip("Put all back", "put_back", "X"),
    ActionChip("Reload", "reload", "r"),
)


# Of the screens whose weights RISK can show.
_OPEN_ON_RISK = ActionChip("Open on RISK", "open_on_risk", "v")


def _analysis_screen(key: str, title: str, *own: ActionChip) -> FunctionSpec:
    """Build a screen of the header portfolio's figures, which follows no instrument.

    ``own`` are the chips of the keys the screen adds to those of the shared frame.
    """
    return FunctionSpec(
        key=key,
        code=key.upper(),
        title=title,
        group=GROUP_ANALYTICS,
        accepts=Accepts.NONE,
        singleton=True,
        actions=(*_ANALYSIS_ACTIONS, *own),
    )


_ANALYSIS_SCREENS: tuple[FunctionSpec, ...] = (
    _analysis_screen("risk", "Risk", ActionChip("Measure", "switch_measure", "m")),
    _analysis_screen(
        "port",
        "Portfolio analytics",
        ActionChip("Rolling", "next_rolling", "m"),
        ActionChip("Made of", "next_made_of", "c"),
        ActionChip("Earned by", "next_earned_by", "h"),
    ),
)

# LIST describes each name alone, so it has a list chip and none to leave a name out.
_LISTS = FunctionSpec(
    key="list",
    code="LIST",
    title="Lists",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("New list", "new_list", "c"),
        ActionChip("Rename", "rename_list", "m"),
        ActionChip("Delete", "delete_list", "d"),
        ActionChip("Add", "add_name", "+"),
        ActionChip("Add selected", "add_linked", "i"),
        ActionChip("Remove", "remove_name", "-"),
    ),
)

_CORRELATION = FunctionSpec(
    key="corr",
    code="CORR",
    title="Correlation",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Leave it out", "leave_out", "x"),
        ActionChip("Put all back", "put_back", "X"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("Figure", "next_figure", "v"),
        ActionChip("Similarity", "next_similarity", "m"),
        ActionChip("Grouping", "next_grouping", "h"),
        ActionChip("Open group", "open_group", "↵"),
        ActionChip("Back", "close_group", "⌫"),
    ),
)

_ESTIMATES = FunctionSpec(
    key="est",
    code="EST",
    title="Estimates",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Leave it out", "leave_out", "x"),
        ActionChip("Put all back", "put_back", "X"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("Methods", "choose_methods", "m"),
    ),
)

_VIEWS = FunctionSpec(
    key="views",
    code="VIEWS",
    title="Views",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Leave it out", "leave_out", "x"),
        ActionChip("Put all back", "put_back", "X"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("Add view", "add_view", "c"),
        ActionChip("Remove view", "remove_view", "d"),
        ActionChip("Method", "next_method", "m"),
        ActionChip("Start from", "next_start", "z"),
    ),
)

_OPTIMISE = FunctionSpec(
    key="opt",
    code="OPT",
    title="Optimisers",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Leave it out", "leave_out", "x"),
        ActionChip("Put all back", "put_back", "X"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("Add row", "add_row", "c"),
        ActionChip("Edit", "edit_row", "m"),
        ActionChip("Remove", "remove_row", "d"),
        ActionChip("The fund's four", "restore_rows", "h"),
        _OPEN_ON_RISK,
    ),
)

_FRONTIER = FunctionSpec(
    key="front",
    code="FRONT",
    title="Frontier",
    group=GROUP_ANALYTICS,
    accepts=Accepts.NONE,
    singleton=True,
    actions=(
        ActionChip("Source", "next_source", "s"),
        ActionChip("Window", "next_window", "w"),
        ActionChip("List", "choose_list", "l"),
        ActionChip("Leave it out", "leave_out", "x"),
        ActionChip("Put all back", "put_back", "X"),
        ActionChip("Reload", "reload", "r"),
        ActionChip("Previous point", "previous_point", "←"),
        ActionChip("Next point", "next_point", "→"),
        ActionChip("Risk measure", "choose_measure", "z"),
        ActionChip("Limits", "change_limits", "c"),
        ActionChip("Without limits", "toggle_without_limits", "j"),
        ActionChip("Held out", "toggle_held_out", "h"),
        ActionChip("By estimate", "toggle_by_estimate", "m"),
        _OPEN_ON_RISK,
    ),
)

FUNCTIONS: tuple[FunctionSpec, ...] = (
    *(_legacy_function(key, title) for key, title in VIEW_SPECS),
    _PRICE_CHART,
    *_INSTRUMENT_SCREENS,
    _TICKETS,
    *_MACRO_SCREENS,
    *_ANALYSIS_SCREENS,
    _LISTS,
    _CORRELATION,
    _ESTIMATES,
    _VIEWS,
    _OPTIMISE,
    _FRONTIER,
    _TABLES,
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


def chips_for(key: str) -> tuple[ActionChip, ...]:
    """Return the action chips of the function registered under ``key``.

    Args:
        key: A function key. One that is not registered is allowed, so a panel can host
            a view the registry does not know.

    Returns:
        The function's chips, or an empty tuple when it has none or is unknown.
    """
    function = _BY_KEY.get(key)
    return () if function is None else function.actions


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
