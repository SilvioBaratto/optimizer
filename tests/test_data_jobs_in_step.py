"""Guard: the data job table repeats what the ingestion CLI defines, and stays equal.

``portopt_db.data_jobs`` cannot import ``app`` (the import guards keep the two apart),
so it repeats the CLI's command names, option flags, fetch modes, the three
classification choice lists and the yfinance period pattern. The tests below read the
table and its sources with ``ast``, never import either, and fail when one side changes
a value the other does not: a rename in the CLI would otherwise surface only when a
cockpit request reaches the child process and is refused there.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._ast_values import assignments, module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TABLE = _REPO_ROOT / "packages" / "portopt-db" / "src" / "portopt_db" / "data_jobs.py"
_CLI = _REPO_ROOT / "ingestion" / "app" / "cli.py"
_ENUMS = (
    _REPO_ROOT / "ingestion" / "app" / "services" / "universe" / "builder" / "enums.py"
)
_YFINANCE_DATA = (
    _REPO_ROOT / "ingestion" / "app" / "schemas" / "market_data" / "yfinance_data.py"
)

_DATA_PANEL = "_DATA_PANEL"
_TABLE_ENTRY = "DataJob"
_ARG_ENTRY = "ArgSpec"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _table_literal(name: str) -> object:
    """Evaluate the literal assigned to ``name`` in the table module."""
    return ast.literal_eval(module_value(_source(_TABLE), name))


def _string_constants(tree: ast.Module) -> dict[str, str]:
    """Map each module-level ``NAME = "text"`` of ``tree`` to its text."""
    found: dict[str, str] = {}
    for node in tree.body:
        for name, value in assignments(node):
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                found[name] = value.value
    return found


def _text(node: ast.expr, constants: dict[str, str]) -> str:
    """Return the text of a string literal, or of the constant a name refers to."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    assert isinstance(node, ast.Name), ast.dump(node)
    return constants[node.id]


def _keyword(call: ast.Call, name: str) -> ast.expr:
    """Return the value passed to the keyword ``name`` of ``call``."""
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    raise AssertionError(f"{ast.unparse(call.func)} has no {name}= keyword")


def _is_call_of(node: ast.expr, name: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    )


def _table_options() -> dict[str, list[tuple[str, str]]]:
    """Map each job name of the table to its ``(key, flag)`` pairs, in table order."""
    tree = ast.parse(_source(_TABLE))
    constants = _string_constants(tree)
    specs: dict[str, tuple[str, str]] = {}
    for node in tree.body:
        for name, value in assignments(node):
            if isinstance(value, ast.Call) and _is_call_of(value, _ARG_ENTRY):
                key = _text(_keyword(value, "key"), constants)
                flag = _text(_keyword(value, "flag"), constants)
                specs[name] = (key, flag)
    jobs = module_value(_source(_TABLE), "DATA_JOBS")
    assert isinstance(jobs, ast.Tuple)
    options: dict[str, list[tuple[str, str]]] = {}
    for entry in jobs.elts:
        assert isinstance(entry, ast.Call) and _is_call_of(entry, _TABLE_ENTRY)
        args = _keyword(entry, "args")
        assert isinstance(args, ast.Tuple)
        job_name = _text(_keyword(entry, "name"), constants)
        options[job_name] = [specs[_text_of_name(arg)] for arg in args.elts]
    return options


def _text_of_name(node: ast.expr) -> str:
    assert isinstance(node, ast.Name), ast.dump(node)
    return node.id


def _is_data_command(decorator: ast.expr) -> bool:
    """Whether ``decorator`` is ``@app.command(..., rich_help_panel=_DATA_PANEL)``."""
    return (
        isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "command"
        and any(
            keyword.arg == "rich_help_panel"
            and isinstance(keyword.value, ast.Name)
            and keyword.value.id == _DATA_PANEL
            for keyword in decorator.keywords
        )
    )


def _command_name(function: ast.FunctionDef, decorator: ast.Call) -> str:
    """Return the name Typer gives the command: ``name=``, else the function's name."""
    for keyword in decorator.keywords:
        if keyword.arg == "name":
            return ast.literal_eval(keyword.value)
    return function.name.replace("_", "-")


def _cli_data_commands() -> list[tuple[str, ast.FunctionDef]]:
    """List ``(command name, function)`` for each Data command, in CLI order."""
    found: list[tuple[str, ast.FunctionDef]] = []
    for node in ast.parse(_source(_CLI)).body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if isinstance(decorator, ast.Call) and _is_data_command(decorator):
                found.append((_command_name(node, decorator), node))
    return found


@pytest.mark.criterion("REQ-ING-047")
def test_the_job_names_are_the_data_panel_commands() -> None:
    """Validates portopt_db.data_jobs.DATA_JOB_NAMES: the table lists exactly the
    commands the CLI files under its Data panel, in the order it defines them."""
    cli_names = tuple(name for name, _function in _cli_data_commands())

    assert cli_names
    assert tuple(_table_options()) == cli_names


def _long_option(parameter: str, call: ast.Call) -> str:
    """Return the long option Typer builds for ``parameter`` from its ``Option`` call.

    That is the first ``--x`` string the call names (the part before ``/``), else
    ``--<parameter>`` with dashes for underscores."""
    declared = [
        argument.value
        for argument in call.args
        if isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
        and argument.value.startswith("--")
    ]
    if declared:
        return declared[0].split("/")[0]
    return "--" + parameter.replace("_", "-")


def _cli_options(function: ast.FunctionDef) -> list[tuple[str, str]]:
    """List ``(parameter, flag)`` of a command, with ``""`` for the positional."""
    found: list[tuple[str, str]] = []
    for parameter, default in zip(
        function.args.args, function.args.defaults, strict=True
    ):
        assert isinstance(default, ast.Call)
        assert isinstance(default.func, ast.Attribute)
        if default.func.attr == "Argument":
            found.append((parameter.arg, ""))
        else:
            found.append((parameter.arg, _long_option(parameter.arg, default)))
    return found


@pytest.mark.criterion("REQ-ING-047")
def test_the_argument_keys_and_flags_are_the_cli_options() -> None:
    """Validates portopt_db.data_jobs.ArgSpec: each job takes the parameters of its
    CLI command under the same names and the same long options, so a built argv is
    one the command accepts."""
    cli = {name: _cli_options(function) for name, function in _cli_data_commands()}

    assert _table_options() == cli


def _enum_values(class_name: str) -> tuple[str, ...]:
    """Return the member values of the enum ``class_name`` in the builder's enums."""
    tree = ast.parse(_source(_ENUMS))
    enum = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return tuple(
        ast.literal_eval(value)
        for statement in enum.body
        for _name, value in assignments(statement)
    )


@pytest.mark.criterion("REQ-ING-047")
@pytest.mark.parametrize(
    ("constant", "enum"),
    [
        ("ASSET_CLASSES", "AssetClass"),
        ("FI_SUBCLASSES", "FiSubclass"),
        ("DURATION_BUCKETS", "DurationBucket"),
    ],
)
def test_the_choice_lists_equal_the_ingestion_enums(constant: str, enum: str) -> None:
    """Validates portopt_db.data_jobs.ASSET_CLASSES, FI_SUBCLASSES and
    DURATION_BUCKETS: each list holds the member values of the ingestion enum the
    CLI checks the option against, so a form offers what the command accepts."""
    values = _enum_values(enum)

    assert values
    assert _table_literal(constant) == values


@pytest.mark.criterion("REQ-ING-047")
def test_the_fetch_modes_are_the_cli_modes() -> None:
    """Validates portopt_db.data_jobs.FETCH_MODES: the list holds the member values of
    the CLI's `FetchMode`, the type of `yfinance --mode`."""
    cli = ast.parse(_source(_CLI))
    mode = next(
        node
        for node in cli.body
        if isinstance(node, ast.ClassDef) and node.name == "FetchMode"
    )
    values = tuple(
        ast.literal_eval(value)
        for statement in mode.body
        for _name, value in assignments(statement)
    )

    assert values
    assert _table_literal("FETCH_MODES") == values


@pytest.mark.criterion("REQ-ING-047")
def test_the_period_pattern_is_the_ingestion_pattern() -> None:
    """Validates portopt_db.data_jobs.PERIOD_PATTERN: the table accepts the same
    yfinance periods as the request model the child validates with."""
    ingestion = ast.literal_eval(
        module_value(_source(_YFINANCE_DATA), "PERIOD_PATTERN")
    )

    assert ingestion
    assert _table_literal("PERIOD_PATTERN") == ingestion
