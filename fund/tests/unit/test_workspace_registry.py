"""``fund.tui.workspace.registry``: the function registry behind the workspace.

The registry carries the ten legacy cockpit views as functions, derived from
``VIEW_SPECS`` so the two lists cannot drift, and ``fund.tui.workspace`` must stay
as import-light as ``fund.tui.app``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from fund.tui.views import VIEW_SPECS
from fund.tui.workspace import (
    FUNCTIONS,
    GROUPS,
    LEGACY_KEYS,
    Accepts,
    find_function,
    functions_by_group,
    get_function,
)

_FUND_GROUP_KEYS = [
    "posture",
    "deliberation",
    "decisions",
    "mandate",
    "audit",
    "performance",
    "ask",
    "brief",
]


def test_registry_keys_match_view_specs_in_order() -> None:
    assert tuple(f.key for f in FUNCTIONS) == tuple(key for key, _ in VIEW_SPECS)
    assert tuple(f.title for f in FUNCTIONS) == tuple(t for _, t in VIEW_SPECS)
    assert tuple(key for key, _ in VIEW_SPECS) == LEGACY_KEYS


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

    assert tuple(grouped) == ("Fund", "Admin")
    assert tuple(grouped) == tuple(g for g in GROUPS if g in grouped)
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
