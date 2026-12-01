"""Guard: the two halves of the cockpit request channel agree on the protocol.

The host half (``ingestion/app/handoff.py``) and the cockpit half
(``fund/src/fund/tui/handoff.py``) cannot share a module, because the import guards keep
``app`` and ``fund`` apart, so each repeats the protocol's constants. The tests below
read both files with ``ast``, never import either, and fail when one side changes a
value the other does not.

Guarded: the exit status, request file name, nonce variable, protocol version, size
cap, request keys, and the action names (the keys of the host's ``HOST_ACTIONS`` table
against the cockpit's ``HOST_ACTION_NAMES``).

Not guarded: the view keys. The cockpit has no view table for the Stack view yet, so
the view keys are compared once that view is registered.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._ast_values import module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HOST = _REPO_ROOT / "ingestion" / "app" / "handoff.py"
_COCKPIT = _REPO_ROOT / "fund" / "src" / "fund" / "tui" / "handoff.py"

# `MappingProxyType({...})` on the host and `frozenset({...})` on the cockpit side wrap
# the literal that holds the names.
_WRAPPERS = frozenset({"MappingProxyType", "frozenset"})


def _literal(path: Path, name: str) -> object:
    """Evaluate the literal assigned to ``name``, unwrapping a one-argument wrapper."""
    value = module_value(path.read_text(encoding="utf-8"), name)
    if (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in _WRAPPERS
    ):
        assert len(value.args) == 1, f"{name} wraps more than one argument"
        value = value.args[0]
    return ast.literal_eval(value)


@pytest.mark.criterion("REQ-ING-042")
@pytest.mark.parametrize(
    "name",
    [
        "HANDOFF_EXIT_STATUS",
        "REQUEST_FILENAME",
        "NONCE_ENV",
        "PROTOCOL_VERSION",
        "MAX_REQUEST_BYTES",
        "REQUEST_KEYS",
    ],
)
def test_the_channel_constants_are_equal_on_both_sides(name: str) -> None:
    """Validates app.handoff and fund.tui.handoff: each protocol constant has the
    same value on the host and in the cockpit."""
    host = _literal(_HOST, name)
    cockpit = _literal(_COCKPIT, name)

    assert host == cockpit
    assert type(host) is type(cockpit)


@pytest.mark.criterion("REQ-ING-042")
def test_the_action_names_are_equal_on_both_sides() -> None:
    """Validates app.handoff.HOST_ACTIONS and fund.tui.handoff.HOST_ACTION_NAMES: the
    cockpit can request exactly the actions the host will run."""
    host_table = _literal(_HOST, "HOST_ACTIONS")
    cockpit_names = _literal(_COCKPIT, "HOST_ACTION_NAMES")

    assert isinstance(host_table, dict)
    assert isinstance(cockpit_names, set)
    assert cockpit_names
    assert set(host_table) == cockpit_names
