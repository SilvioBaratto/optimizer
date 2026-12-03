"""Guard: the data job table repeats what the ingestion CLI defines, and stays equal.

``portopt_db.data_jobs`` cannot import ``app`` (the import guards keep the two apart),
so it repeats the CLI's command names, option keys and flags, which commands take
``--detach``, fetch modes, the three classification choice lists, the yfinance period
pattern and the job type each scheduler step claims. The tests below read the table
and its sources with ``ast``, never import either, and fail when one side changes a
value the other does not: a rename in the CLI would otherwise surface only when a
cockpit request reaches the child process and is refused there.

Defaults, the bounds of ``workers`` and the table's own limits on text (the ticker,
ISIN and date-range patterns, lengths) are not pinned: the CLI has no counterpart.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ._ast_values import assignments, module_value

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TABLE = _REPO_ROOT / "packages" / "portopt-db" / "src" / "portopt_db" / "data_jobs.py"
_INGESTION_APP = _REPO_ROOT / "ingestion" / "app"
_CLI = _INGESTION_APP / "cli.py"
_ENUMS = _INGESTION_APP / "services" / "universe" / "builder" / "enums.py"
_YFINANCE_DATA = _INGESTION_APP / "schemas" / "market_data" / "yfinance_data.py"
_SCHEDULER = _INGESTION_APP / "services" / "jobs" / "scheduler.py"

_DATA_PANEL = "_DATA_PANEL"
_TABLE_ENTRY = "DataJob"
_ARG_ENTRY = "ArgSpec"
_SCHEDULER_MODULE = "app.services.jobs.scheduler"
_JOB_SERVICE = "BackgroundJobService"
_STEP_RUNNER = "_run_step"
_ADD_INSTRUMENT = "add-instrument"
_DETACH_FLAG = "--detach"
_DETACH_OPTION = ("detach", _DETACH_FLAG)
_NEGATED_PREFIX = "--no-"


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


def _table_entries() -> tuple[list[ast.Call], dict[str, str]]:
    """Return the ``DataJob(...)`` calls of the table and its string constants."""
    jobs = module_value(_source(_TABLE), "DATA_JOBS")
    assert isinstance(jobs, ast.Tuple)
    entries: list[ast.Call] = []
    for entry in jobs.elts:
        assert isinstance(entry, ast.Call) and _is_call_of(entry, _TABLE_ENTRY)
        entries.append(entry)
    return entries, _string_constants(ast.parse(_source(_TABLE)))


def _optional_keyword(call: ast.Call, name: str) -> ast.expr | None:
    """Return the value passed to the keyword ``name`` of ``call``, or ``None``."""
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _job_args() -> dict[str, list[tuple[str, str, bool]]]:
    """Map each job name of the table to its ``(key, flag, negatable)`` triples."""
    tree = ast.parse(_source(_TABLE))
    entries, constants = _table_entries()
    specs: dict[str, tuple[str, str, bool]] = {}
    for node in tree.body:
        for name, value in assignments(node):
            if isinstance(value, ast.Call) and _is_call_of(value, _ARG_ENTRY):
                negatable = _optional_keyword(value, "negatable")
                specs[name] = (
                    _text(_keyword(value, "key"), constants),
                    _text(_keyword(value, "flag"), constants),
                    negatable is not None and ast.literal_eval(negatable),
                )
    options: dict[str, list[tuple[str, str, bool]]] = {}
    for entry in entries:
        args = _keyword(entry, "args")
        assert isinstance(args, ast.Tuple)
        job_name = _text(_keyword(entry, "name"), constants)
        options[job_name] = [specs[_name_of(arg)] for arg in args.elts]
    return options


def _table_options() -> dict[str, list[tuple[str, str]]]:
    """Map each job name of the table to its ``(key, flag)`` pairs, in table order."""
    return {
        job_name: [(key, flag) for key, flag, _negatable in specs]
        for job_name, specs in _job_args().items()
    }


def _table_detachable() -> dict[str, bool]:
    """Map each job name of the table to whether it may run detached."""
    entries, constants = _table_entries()
    return {
        _text(_keyword(entry, "name"), constants): ast.literal_eval(
            _keyword(entry, "detachable")
        )
        for entry in entries
    }


def _table_slots() -> dict[str, str | None]:
    """Map each job name of the table to the job slot it declares."""
    entries, constants = _table_entries()
    return {
        _text(_keyword(entry, "name"), constants): ast.literal_eval(
            _keyword(entry, "slot")
        )
        for entry in entries
    }


def _name_of(node: ast.expr) -> str:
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


def _declared_options(call: ast.Call) -> list[str]:
    """Return the ``--x`` strings an ``Option`` call names, any ``/`` unsplit."""
    return [
        argument.value
        for argument in call.args
        if isinstance(argument, ast.Constant)
        and isinstance(argument.value, str)
        and argument.value.startswith("--")
    ]


def _long_option(parameter: str, call: ast.Call) -> str:
    """Return the long option Typer builds for ``parameter`` from its ``Option`` call.

    That is the first ``--x`` string the call names (the part before ``/``), else
    ``--<parameter>`` with dashes for underscores."""
    declared = _declared_options(call)
    if declared:
        return declared[0].split("/")[0]
    return "--" + parameter.replace("_", "-")


def _typer_parameters(function: ast.FunctionDef) -> list[tuple[ast.arg, ast.Call]]:
    """List the parameters of a command that Typer reads from a default.

    A parameter with no default, such as ``ctx: typer.Context``, is Typer's own
    injection and carries no option or argument."""
    arguments = function.args.args
    parameters = arguments[len(arguments) - len(function.args.defaults) :]
    found: list[tuple[ast.arg, ast.Call]] = []
    for parameter, default in zip(parameters, function.args.defaults, strict=True):
        assert isinstance(default, ast.Call)
        assert isinstance(default.func, ast.Attribute)
        found.append((parameter, default))
    return found


def _is_positional(call: ast.Call) -> bool:
    assert isinstance(call.func, ast.Attribute)
    return call.func.attr == "Argument"


def _cli_options(function: ast.FunctionDef) -> list[tuple[str, str]]:
    """List ``(parameter, flag)`` of a command, with ``""`` for the positional."""
    return [
        (
            parameter.arg,
            "" if _is_positional(call) else _long_option(parameter.arg, call),
        )
        for parameter, call in _typer_parameters(function)
    ]


def _option_names(parameter: ast.arg, call: ast.Call) -> set[str]:
    """Return every long option Typer builds for ``parameter`` from its ``Option`` call.

    Each name the call declares, with both sides of a ``--x/--no-x`` pair; when it
    declares none, ``--<parameter>``, and for a ``bool`` the ``--no-`` form as well."""
    declared = _declared_options(call)
    if declared:
        return {name for item in declared for name in item.split("/")}
    flag = "--" + parameter.arg.replace("_", "-")
    annotation = parameter.annotation
    if isinstance(annotation, ast.Name) and annotation.id == "bool":
        return {flag, _NEGATED_PREFIX + flag.removeprefix("--")}
    return {flag}


def _cli_flags(function: ast.FunctionDef) -> tuple[set[str], set[str]]:
    """Return the long options and the positional parameter names of a command."""
    flags: set[str] = set()
    positionals: set[str] = set()
    for parameter, call in _typer_parameters(function):
        if _is_positional(call):
            positionals.add(parameter.arg)
        else:
            flags |= _option_names(parameter, call)
    return flags, positionals


def _table_flags(specs: list[tuple[str, str, bool]]) -> set[str]:
    """Return the options a job's ``ArgSpec`` entries make the CLI accept."""
    flags: set[str] = set()
    for _key, flag, negatable in specs:
        if flag:
            flags.add(flag)
        if flag and negatable:
            flags.add(_NEGATED_PREFIX + flag.removeprefix("--"))
    return flags


@pytest.mark.criterion("REQ-ING-047")
def test_the_argument_keys_and_flags_are_the_cli_options() -> None:
    """Validates portopt_db.data_jobs.ArgSpec: each job takes the parameters of its
    CLI command under the same names and the same long options, so a built argv is
    one the command accepts."""
    cli = {
        name: [pair for pair in _cli_options(function) if pair != _DETACH_OPTION]
        for name, function in _cli_data_commands()
    }

    assert _table_options() == cli


@pytest.mark.criterion("REQ-ING-051")
def test_each_job_commands_flags_equal_its_arg_spec() -> None:
    """Validates portopt_db.data_jobs.ArgSpec and DataJob.detachable: the long
    options a data command declares are exactly those of its arguments (with the
    ``--no-`` form of a negatable one) plus ``--detach`` when the job may run
    detached, and its positional parameter has the key of the table's positional.
    ``add-instrument`` has no ``--detach``."""
    specs = _job_args()
    detachable = _table_detachable()
    commands = dict(_cli_data_commands())

    assert tuple(commands) == tuple(specs)
    assert {name for name, allowed in detachable.items() if not allowed} == {
        _ADD_INSTRUMENT
    }
    for name, function in commands.items():
        flags, positionals = _cli_flags(function)
        expected = _table_flags(specs[name])
        if detachable[name]:
            expected.add(_DETACH_FLAG)
        assert flags == expected, name
        assert positionals == {key for key, flag, _ in specs[name] if not flag}, name
    assert _DETACH_FLAG not in _cli_flags(commands[_ADD_INSTRUMENT])[0]


def _class_values(path: Path, class_name: str) -> tuple[str, ...]:
    """Return the member values of the enum ``class_name`` defined in ``path``."""
    tree = ast.parse(_source(path))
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
    ("constant", "path", "enum"),
    [
        pytest.param("ASSET_CLASSES", _ENUMS, "AssetClass", id="asset-class"),
        pytest.param("FI_SUBCLASSES", _ENUMS, "FiSubclass", id="fi-subclass"),
        pytest.param("DURATION_BUCKETS", _ENUMS, "DurationBucket", id="duration"),
        pytest.param("FETCH_MODES", _CLI, "FetchMode", id="fetch-mode"),
    ],
)
def test_the_choice_lists_equal_the_ingestion_enums(
    constant: str, path: Path, enum: str
) -> None:
    """Validates portopt_db.data_jobs.ASSET_CLASSES, FI_SUBCLASSES, DURATION_BUCKETS
    and FETCH_MODES: each list holds the member values of the ingestion enum the CLI
    checks the option against, so a form offers what the command accepts."""
    values = _class_values(path, enum)

    assert values
    assert _table_literal(constant) == values


@pytest.mark.criterion("REQ-ING-047")
def test_the_period_pattern_is_the_ingestion_pattern() -> None:
    """Validates portopt_db.data_jobs.PERIOD_PATTERN: the table accepts the same
    yfinance periods as the request model the child validates with."""
    ingestion = ast.literal_eval(
        module_value(_source(_YFINANCE_DATA), "PERIOD_PATTERN")
    )

    assert ingestion
    assert _table_literal("PERIOD_PATTERN") == ingestion


def _scheduler_job_types(tree: ast.Module) -> dict[str, str]:
    """Map each module-level job service of the scheduler to its ``job_type``."""
    found: dict[str, str] = {}
    for node in tree.body:
        for name, value in assignments(node):
            if isinstance(value, ast.Call) and _is_call_of(value, _JOB_SERVICE):
                found[name] = ast.literal_eval(_keyword(value, "job_type"))
    return found


def _scheduler_step_services(tree: ast.Module) -> dict[str, str]:
    """Map each ``run_*_step`` function to the job service its ``_run_step`` uses."""
    found: dict[str, str] = {}
    for node in tree.body:
        if not (
            isinstance(node, ast.FunctionDef)
            and node.name.startswith("run_")
            and node.name.endswith("_step")
        ):
            continue
        runs = [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call) and _is_call_of(call, _STEP_RUNNER)
        ]
        assert len(runs) == 1, f"{node.name} must call {_STEP_RUNNER} once"
        found[node.name] = _name_of(runs[0].args[1])
    return found


def _imported_steps(function: ast.FunctionDef) -> list[str]:
    """List the ``run_*_step`` names a command imports from the scheduler module."""
    return [
        alias.name
        for node in ast.walk(function)
        if isinstance(node, ast.ImportFrom) and node.module == _SCHEDULER_MODULE
        for alias in node.names
        if alias.name.endswith("_step")
    ]


@pytest.mark.criterion("REQ-ING-047")
def test_the_slots_are_the_job_types_the_steps_claim() -> None:
    """Validates portopt_db.data_jobs.DataJob.slot: for each command that claims a
    job slot, the table's slot equals the `job_type` of the job service the
    command's scheduler step runs under, so a request row and the scheduler's own run
    contend for the same slot."""
    scheduler = ast.parse(_source(_SCHEDULER))
    job_types = _scheduler_job_types(scheduler)
    services = _scheduler_step_services(scheduler)
    slotted = {name: slot for name, slot in _table_slots().items() if slot}
    steps = {name: _imported_steps(function) for name, function in _cli_data_commands()}

    assert slotted
    for name, slot in slotted.items():
        assert len(steps[name]) == 1, f"{name} must import exactly one step"
        assert job_types[services[steps[name][0]]] == slot, name
