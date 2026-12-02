"""Guard: the two halves of the cockpit request channel agree on the protocol.

The host half (``ingestion/app/handoff.py``) and the cockpit half
(``fund/src/fund/tui/handoff.py``) cannot share a module, because the import guards keep
``app`` and ``fund`` apart, so each repeats the protocol's constants. The tests below
read both files with ``ast``, never import either, and fail when one side changes a
value the other does not.

Guarded: the exit status, request file name, nonce variable, protocol version, size
cap, request keys, the action names (the keys of the host's ``HOST_ACTIONS`` table
against the cockpit's ``HOST_ACTION_NAMES``), the view keys (the host's ``VIEW_KEYS``
against the keys of the cockpit's ``VIEW_SPECS``) and the command text the Stack
actions show against the host's ``HOST_ACTIONS`` argv. The supervisor also execs the
cockpit by name and passes it ``--view``: the program name must be a script of
``fund/pyproject.toml`` and the option one that script's ``main`` declares.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import tomllib

from ._ast_values import assignments, module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HOST = _REPO_ROOT / "ingestion" / "app" / "handoff.py"
_SUPERVISOR = _REPO_ROOT / "ingestion" / "app" / "optimizer_cli.py"
_FUND_PYPROJECT = _REPO_ROOT / "fund" / "pyproject.toml"
_FUND_SOURCE = _REPO_ROOT / "fund" / "src"
_TUI = _REPO_ROOT / "fund" / "src" / "fund" / "tui"
_COCKPIT = _TUI / "handoff.py"
_VIEWS = _TUI / "views.py"
_STACK_ACTIONS = _TUI / "_mixins" / "stack.py"

# What a person types to run a host action, in front of the argv the host runs.
_PROGRAM = "portopt"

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


@pytest.mark.criterion("REQ-ING-042")
def test_the_view_keys_are_equal_on_both_sides() -> None:
    """Validates app.handoff.VIEW_KEYS and fund.tui.views.VIEW_SPECS: the host accepts
    exactly the views the cockpit has, so a request names a view that reopens."""
    host_keys = _literal(_HOST, "VIEW_KEYS")
    specs = _literal(_VIEWS, "VIEW_SPECS")

    assert isinstance(host_keys, set)
    assert isinstance(specs, tuple)
    cockpit_keys = [key for key, _title in specs]
    assert len(cockpit_keys) == len(set(cockpit_keys))
    assert host_keys == set(cockpit_keys)


def _string_constants(path: Path) -> dict[str, str]:
    """Map each module-level ``NAME = "text"`` of ``path`` to its text."""
    found: dict[str, str] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        for name, value in assignments(node):
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                found[name] = value.value
    return found


def _command_text_by_action() -> dict[str, str]:
    """Read the ``_COMMANDS`` table of the cockpit's stack actions: host action name to
    the command text its dialog shows, resolving the constants that name the actions."""
    names = _string_constants(_STACK_ACTIONS)
    table = module_value(_STACK_ACTIONS.read_text(encoding="utf-8"), "_COMMANDS")
    assert isinstance(table, ast.Dict)
    shown: dict[str, str] = {}
    for key, value in zip(table.keys, table.values, strict=True):
        assert isinstance(key, ast.Name), "_COMMANDS keys are the action constants"
        shown[names[key.id]] = ast.literal_eval(value)
    return shown


@pytest.mark.criterion("REQ-ING-042")
def test_the_command_text_of_the_stack_actions_is_the_host_argv() -> None:
    """Validates fund.tui._mixins.stack._COMMANDS and app.handoff.HOST_ACTIONS: the
    command a dialog names is what the host runs for that action."""
    host_table = _literal(_HOST, "HOST_ACTIONS")

    assert isinstance(host_table, dict)
    expected = {
        action: " ".join((_PROGRAM, *argv)) for action, argv in host_table.items()
    }
    assert _command_text_by_action() == expected


def _supervisor_constant(name: str) -> str:
    """Return the string the supervisor assigns to the module-level ``name``."""
    value = module_value(_SUPERVISOR.read_text(encoding="utf-8"), name)
    text = ast.literal_eval(value)
    assert isinstance(text, str)
    return text


def _cockpit_entry_point() -> tuple[Path, str]:
    """Resolve the ``fund-tui`` script of ``fund/pyproject.toml`` to its source file
    and function name, without importing ``fund``."""
    scripts = tomllib.loads(_FUND_PYPROJECT.read_text(encoding="utf-8"))["project"][
        "scripts"
    ]
    program = _supervisor_constant("_COCKPIT_PROGRAM")
    assert program in scripts, f"{program!r} is not a script of fund/pyproject.toml"
    module, _, function = scripts[program].partition(":")
    return _FUND_SOURCE / Path(*module.split(".")).with_suffix(".py"), function


def _declared_options(path: Path, function: str) -> set[str]:
    """Collect the option names (``"--view"``) that ``typer.Option`` calls inside
    ``function`` of ``path`` declare."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    entry = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == function
    )
    options: set[str] = set()
    for node in ast.walk(entry):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "Option"
        ):
            options.update(
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("--")
            )
    return options


@pytest.mark.criterion("REQ-ING-042")
def test_the_program_the_supervisor_execs_is_a_script_of_the_fund_package() -> None:
    """Validates app.optimizer_cli._COCKPIT_PROGRAM and fund/pyproject.toml: the name
    the supervisor runs in the fund container is a `[project.scripts]` entry, so a
    rename on one side alone fails here and not at the reopen with exit status 2."""
    path, function = _cockpit_entry_point()

    assert path.is_file(), path
    assert function


@pytest.mark.criterion("REQ-ING-044")
def test_the_view_option_the_supervisor_passes_is_declared_by_the_cockpit() -> None:
    """Validates app.optimizer_cli._VIEW_OPTION and the fund-tui entry point: the
    option the supervisor passes to reopen on a view is one the cockpit's command
    declares, so a one-sided rename fails here and not at the reopen."""
    path, function = _cockpit_entry_point()

    assert _supervisor_constant("_VIEW_OPTION") in _declared_options(path, function)
