"""``fund.tui.workspace.registry``: the function registry behind the workspace.

The registry carries the ten legacy cockpit views as functions, derived from
``VIEW_SPECS`` so the two lists cannot drift, and ``fund.tui.workspace`` must stay
as import-light as ``fund.tui.app``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from fund.tui.views import EXTRA_VIEW_SPECS, VIEW_SPECS
from fund.tui.workspace import (
    FUNCTIONS,
    GROUPS,
    LEGACY_KEYS,
    Accepts,
    FunctionSpec,
    find_function,
    functions_by_group,
    get_function,
)

_LEGACY_COUNT = 10
_EXTRA_COUNT = 28
_FUNCTION_COUNT = _LEGACY_COUNT + _EXTRA_COUNT
_INSTRUMENT_SCREENS = (
    ("sec", "SEC", "Security"),
    ("des", "DES", "Description"),
    ("fa", "FA", "Financials"),
    ("anr", "ANR", "Analysts"),
    ("hds", "HDS", "Holders"),
    ("ins", "INS", "Insiders"),
    ("omon", "OMON", "Options"),
    ("fil", "FIL", "Filings"),
    ("n", "N", "News"),
    ("evt", "EVT", "Events"),
    ("hold", "HOLD", "Holdings"),
    ("mix", "MIX", "Exposure"),
)
_TICKETS = ("tickets", "TICKETS", "Tickets")
_MACRO_SCREENS = (
    ("eco", "ECO", "Economy"),
    ("fx", "FX", "Currencies"),
    ("mkts", "MKTS", "Market summary"),
    ("top", "TOP", "Macro news"),
    ("cal", "CAL", "Calendars"),
)
_ANALYSIS_SCREENS = (
    ("risk", "RISK", "Risk"),
    ("port", "PORT", "Portfolio analytics"),
    ("list", "LIST", "Lists"),
    ("corr", "CORR", "Correlation"),
    ("est", "EST", "Estimates"),
    ("views", "VIEWS", "Views"),
    ("opt", "OPT", "Optimisers"),
    ("front", "FRONT", "Frontier"),
)
_SOURCE_CHIPS = [("next_source", "s"), ("next_window", "w")]
_LEAVE_CHIPS = [("leave_out", "x"), ("put_back", "X")]
_RELOAD_CHIP = ("reload", "r")
_SIMULATED_CHIPS = [*_SOURCE_CHIPS, *_LEAVE_CHIPS, _RELOAD_CHIP]
_ANALYSIS_CHIPS: dict[str, list[tuple[str, str]]] = {
    "risk": [*_SIMULATED_CHIPS, ("switch_measure", "m")],
    "port": [
        *_SIMULATED_CHIPS,
        ("next_rolling", "m"),
        ("next_made_of", "c"),
        ("next_earned_by", "h"),
    ],
    "list": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        _RELOAD_CHIP,
        ("new_list", "c"),
        ("rename_list", "m"),
        ("delete_list", "d"),
        ("add_name", "+"),
        ("add_linked", "i"),
        ("remove_name", "-"),
    ],
    "corr": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        *_LEAVE_CHIPS,
        _RELOAD_CHIP,
        ("next_figure", "v"),
        ("next_similarity", "m"),
        ("next_grouping", "h"),
        ("open_group", "↵"),
        ("close_group", "⌫"),
    ],
    "est": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        *_LEAVE_CHIPS,
        _RELOAD_CHIP,
        ("choose_methods", "m"),
    ],
    "views": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        *_LEAVE_CHIPS,
        _RELOAD_CHIP,
        ("add_view", "c"),
        ("remove_view", "d"),
        ("next_method", "m"),
        ("next_start", "z"),
    ],
    "opt": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        *_LEAVE_CHIPS,
        _RELOAD_CHIP,
        ("add_row", "c"),
        ("edit_row", "m"),
        ("remove_row", "d"),
        ("restore_rows", "h"),
        ("open_on_risk", "v"),
    ],
    "front": [
        *_SOURCE_CHIPS,
        ("choose_list", "l"),
        *_LEAVE_CHIPS,
        _RELOAD_CHIP,
        ("previous_point", "←"),
        ("next_point", "→"),
        ("choose_measure", "z"),
        ("change_limits", "c"),
        ("toggle_without_limits", "j"),
        ("toggle_held_out", "h"),
        ("toggle_by_estimate", "m"),
        ("open_on_risk", "v"),
    ],
}
# TABLE closes the registry, after the Analytics screens.
_AFTER_MACRO_SCREENS = len(_ANALYSIS_SCREENS) + 1
# TICKETS, the Macro screens, the Analytics screens and TABLE follow the instrument
# screens.
_AFTER_INSTRUMENT_SCREENS = 1 + len(_MACRO_SCREENS) + _AFTER_MACRO_SCREENS

_FUND_GROUP_KEYS = [
    "posture",
    "deliberation",
    "decisions",
    "mandate",
    "audit",
    "performance",
    "ask",
    "brief",
    "tickets",
]


def test_registry_keys_match_view_specs_in_order() -> None:
    legacy = FUNCTIONS[: len(VIEW_SPECS)]
    assert tuple(f.key for f in legacy) == tuple(key for key, _ in VIEW_SPECS)
    assert tuple(f.title for f in legacy) == tuple(t for _, t in VIEW_SPECS)
    assert tuple(key for key, _ in VIEW_SPECS) == LEGACY_KEYS
    assert len(LEGACY_KEYS) == _LEGACY_COUNT


def test_registry_lists_gp_after_the_ten_legacy_functions() -> None:
    assert len(FUNCTIONS) == _LEGACY_COUNT + _EXTRA_COUNT
    gp = FUNCTIONS[_LEGACY_COUNT]

    assert gp == FunctionSpec(
        key="gp",
        code="GP",
        title="Price chart",
        group="Markets",
        accepts=Accepts.INSTRUMENT,
        singleton=True,
    )
    assert "gp" not in LEGACY_KEYS
    assert get_function("gp") is gp
    assert find_function("price chart") is gp
    assert tuple((f.key, f.title) for f in FUNCTIONS[_LEGACY_COUNT:]) == (
        EXTRA_VIEW_SPECS
    )


def test_registry_lists_the_instrument_screens_between_gp_and_table() -> None:
    screens = FUNCTIONS[_LEGACY_COUNT + 1 : -_AFTER_INSTRUMENT_SCREENS]

    assert len(FUNCTIONS) == _FUNCTION_COUNT == 38
    assert [function.code for function in FUNCTIONS[_LEGACY_COUNT:]] == [
        "GP",
        "SEC",
        "DES",
        "FA",
        "ANR",
        "HDS",
        "INS",
        "OMON",
        "FIL",
        "N",
        "EVT",
        "HOLD",
        "MIX",
        "TICKETS",
        "ECO",
        "FX",
        "MKTS",
        "TOP",
        "CAL",
        "RISK",
        "PORT",
        "LIST",
        "CORR",
        "EST",
        "VIEWS",
        "OPT",
        "FRONT",
        "TABLE",
    ]
    assert [(f.key, f.code, f.title) for f in screens] == list(_INSTRUMENT_SCREENS)
    for function in screens:
        assert function == FunctionSpec(
            key=function.key,
            code=function.code,
            title=function.title,
            group="Markets",
            accepts=Accepts.INSTRUMENT,
            singleton=True,
        )
        assert function.actions == ()
        assert function.key not in LEGACY_KEYS
        assert get_function(function.key) is function
    screen_specs = EXTRA_VIEW_SPECS[1:-_AFTER_INSTRUMENT_SCREENS]
    assert tuple((f.key, f.title) for f in screens) == screen_specs


def test_the_tickets_screen_is_a_fund_function_that_accepts_no_instrument() -> None:
    tickets = FUNCTIONS[-_AFTER_INSTRUMENT_SCREENS]

    assert tickets == FunctionSpec(
        key="tickets",
        code="TICKETS",
        title="Tickets",
        group="Fund",
        accepts=Accepts.NONE,
        singleton=True,
    )
    assert tickets.actions == ()
    assert "tickets" not in LEGACY_KEYS
    assert get_function("tickets") is tickets
    assert EXTRA_VIEW_SPECS[-_AFTER_INSTRUMENT_SCREENS] == ("tickets", "Tickets")


def test_the_macro_screens_sit_before_table_and_accept_no_instrument() -> None:
    first = -(len(_MACRO_SCREENS) + _AFTER_MACRO_SCREENS)
    macro = FUNCTIONS[first:-_AFTER_MACRO_SCREENS]

    assert [(f.key, f.code, f.title) for f in macro] == list(_MACRO_SCREENS)
    for function in macro:
        assert function == FunctionSpec(
            key=function.key,
            code=function.code,
            title=function.title,
            group="Macro",
            accepts=Accepts.NONE,
            singleton=True,
        )
        assert function.actions == ()
        assert function.key not in LEGACY_KEYS
        assert get_function(function.key) is function
    specs = EXTRA_VIEW_SPECS[first:-_AFTER_MACRO_SCREENS]
    assert tuple((f.key, f.title) for f in macro) == specs


def test_the_analysis_screens_sit_before_table_and_accept_no_instrument() -> None:
    analysis = FUNCTIONS[-_AFTER_MACRO_SCREENS:-1]

    assert [(f.key, f.code, f.title) for f in analysis] == list(_ANALYSIS_SCREENS)
    for function in analysis:
        assert (function.group, function.accepts) == ("Analytics", Accepts.NONE)
        assert function.singleton is True
        chips = [(chip.action, chip.key_hint) for chip in function.actions]
        assert chips == _ANALYSIS_CHIPS[function.key]
        assert function.key not in LEGACY_KEYS
        assert get_function(function.key) is function
    specs = EXTRA_VIEW_SPECS[-_AFTER_MACRO_SCREENS:-1]
    assert tuple((f.key, f.title) for f in analysis) == specs


def test_the_macro_group_sits_between_markets_and_the_rest() -> None:
    assert GROUPS[:2] == ("Markets", "Macro")


def test_instrument_screens_resolve_in_every_spelling() -> None:
    screens = (*_INSTRUMENT_SCREENS, _TICKETS, *_MACRO_SCREENS, *_ANALYSIS_SCREENS)
    for key, code, title in screens:
        function = get_function(key)
        for spelling in (code, code.lower(), title, title.upper(), f" {code} "):
            assert find_function(spelling) is function, spelling


def test_registry_lists_table_last() -> None:
    table = FUNCTIONS[-1]

    assert table == FunctionSpec(
        key="table",
        code="TABLE",
        title="Tables",
        group="Research",
        accepts=Accepts.NONE,
        singleton=True,
    )
    assert FUNCTIONS[-2].key == "front"
    assert "table" not in LEGACY_KEYS
    assert get_function("table") is table


def test_find_function_resolves_table_in_every_spelling() -> None:
    table = get_function("table")

    for spelling in ("TABLE", "table", "Tables", "tables", " Table "):
        assert find_function(spelling) is table, spelling


def test_codes_are_unique_uppercase_and_resolvable() -> None:
    codes = [f.code for f in FUNCTIONS]
    assert len(set(codes)) == len(codes)
    assert all(code == code.upper() for code in codes)

    constraints = find_function("constraints")
    assert constraints is not None
    assert constraints.key == "mandate"
    mandate = find_function("MANDATE")
    assert mandate is not None
    assert mandate.code == "CONSTRAINTS"
    brief = find_function("Daily brief")
    assert brief is not None
    assert brief.key == "brief"
    assert find_function("nope") is None


def test_every_function_has_a_known_group_and_legacy_ones_are_singletons() -> None:
    for function in FUNCTIONS:
        assert function.group in GROUPS
        assert function.singleton is True
    for function in FUNCTIONS[:_LEGACY_COUNT]:
        assert function.accepts is Accepts.NONE

    fund_keys = [f.key for f in FUNCTIONS if f.group == "Fund"]
    assert fund_keys == _FUND_GROUP_KEYS
    assert get_function("data").group == "Admin"
    assert get_function("stack").group == "Admin"


def test_get_function_rejects_an_unknown_key() -> None:
    assert get_function("posture").title == "Posture"
    with pytest.raises(ValueError, match="unknown function: nope"):
        get_function("nope")


def test_functions_by_group_lists_only_non_empty_groups_in_group_order() -> None:
    grouped = functions_by_group()

    assert tuple(grouped) == (
        "Markets",
        "Macro",
        "Research",
        "Analytics",
        "Fund",
        "Admin",
    )
    assert tuple(grouped) == tuple(g for g in GROUPS if g in grouped)
    assert [f.key for f in grouped["Analytics"]] == [
        key for key, _code, _title in _ANALYSIS_SCREENS
    ]
    assert [f.key for f in grouped["Markets"]] == [
        "gp",
        *(key for key, _code, _title in _INSTRUMENT_SCREENS),
    ]
    assert [f.key for f in grouped["Macro"]] == ["eco", "fx", "mkts", "top", "cal"]
    assert [f.key for f in grouped["Research"]] == ["table"]
    assert [f.key for f in grouped["Admin"]] == ["data", "stack"]
    assert sum(len(members) for members in grouped.values()) == len(FUNCTIONS)


def test_import_workspace_is_light() -> None:
    code = (
        "import sys, fund.tui.workspace; "
        "banned = ('deepagents', 'langgraph', 'optimizer', 'skfolio'); "
        "leaked = [name for name in banned if name in sys.modules]; "
        "assert not leaked, f'leaked at import: {leaked}'; "
        "print('ok')"
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
