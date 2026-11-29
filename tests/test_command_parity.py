"""Guard: every user action exists as a typed command and in the cockpit.

``tests/command_parity.toml`` lists each action once: the command typed after
``portopt`` and the cockpit view and key that do the same thing. The tests below read
the two CLIs and the cockpit with ``ast`` and never import ``app`` or ``fund``, which
the root suite does not depend on. They fail when a command or a view is missing from
the manifest, when the manifest names something that no longer exists, and when the
number of known gaps changes without ``MAX_GAPS`` following it.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MANIFEST = Path(__file__).with_name("command_parity.toml")
_PORTOPT_CLI = _REPO_ROOT / "ingestion" / "app" / "cli.py"
_FUND_CLI = _REPO_ROOT / "fund" / "src" / "fund" / "cli.py"
_TUI = _REPO_ROOT / "fund" / "src" / "fund" / "tui"
_VIEWS_MODULE = _TUI / "views.py"
_APP_MODULE = _TUI / "app.py"
_VIEW_MODULES = _TUI / "_views"

# The host command that forwards to the fund CLI inside the container, and the class
# whose bindings are live in every cockpit view.
_FUND_GROUP = "fund"
_APP_CLASS = "ShellApp"

# Names the extractors look for in the code under test.
_TYPER = "Typer"
_ADD_TYPER = "add_typer"
_COMMAND = "command"
_PANEL_KEYWORD = "rich_help_panel"
_BINDINGS = "BINDINGS"
_VIEW_SPECS = "VIEW_SPECS"
_VIEW_CLASSES = "_VIEW_CLASSES"

_ACTION_TEXT_KEYS = ("id", "portopt", "cockpit", "runs", "gap", "exempt")
_VIEW_TEXT_KEYS = ("key", "portopt", "gap")
_RUNS_VALUES = frozenset({"host", "container"})

# The number of non-empty ``gap`` fields in the manifest. It is exact on purpose: the
# change that closes a gap lowers it, so progress is recorded and a new gap cannot
# slip in unnoticed.
MAX_GAPS = 31

Entry = dict[str, Any]


# --- source extractors (ast only, no imports of the code under test) ----------------


def _assignments(node: ast.stmt) -> Iterator[tuple[str, ast.expr]]:
    """Yield ``(name, value)`` for ``NAME = value`` and ``NAME: T = value``."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                yield target.id, node.value
    elif (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    ):
        yield node.target.id, node.value


def _text(node: ast.expr | None, constants: dict[str, str]) -> str | None:
    """Resolve a string literal, or a module constant holding one, to its text."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def _string_constants(tree: ast.Module) -> dict[str, str]:
    """Map every module-level ``NAME = "text"`` to its text."""
    found: dict[str, str] = {}
    for node in tree.body:
        for name, value in _assignments(node):
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                found[name] = value.value
    return found


def _callee(func: ast.expr) -> str | None:
    """Name the function a call reaches, whether written ``f(...)`` or ``m.f(...)``."""
    if isinstance(func, ast.Attribute):
        return func.attr
    return func.id if isinstance(func, ast.Name) else None


def _typer_variables(tree: ast.Module) -> set[str]:
    """Name the module-level variables bound to ``typer.Typer(...)``."""
    return {
        name
        for node in tree.body
        for name, value in _assignments(node)
        if isinstance(value, ast.Call) and _callee(value.func) == _TYPER
    }


def _keyword(call: ast.Call | None, name: str) -> ast.expr | None:
    """Return the value of the keyword argument ``name`` of ``call``, if given."""
    if call is None:
        return None
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def _mounts(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Map each sub-app variable to ``(parent variable, word typed before it)``.

    ``parent.add_typer(child, name="mandate")`` is how Typer nests a group; the
    group's commands are typed ``mandate <command>``.
    """
    mounts: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _callee(node.func) == _ADD_TYPER):
            continue
        parent = node.func.value if isinstance(node.func, ast.Attribute) else None
        child = node.args[0] if node.args else None
        word = _text(_keyword(node, "name"), {})
        if isinstance(parent, ast.Name) and isinstance(child, ast.Name) and word:
            mounts[child.id] = (parent.id, word)
    return mounts


def _prefix(variable: str, mounts: dict[str, tuple[str, str]]) -> list[str]:
    """List the words typed before the commands of ``variable``, outermost first."""
    words: list[str] = []
    while variable in mounts and len(words) <= len(mounts):
        variable, word = mounts[variable]
        words.insert(0, word)
    return words


def _command_decorators(
    function: ast.FunctionDef | ast.AsyncFunctionDef, typers: set[str]
) -> Iterator[tuple[str, ast.Call | None]]:
    """Yield ``(app variable, call)`` for each ``@app.command`` on ``function``.

    The call is ``None`` for the bare ``@app.command`` form.
    """
    for decorator in function.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        target = call.func if call is not None else decorator
        if (
            isinstance(target, ast.Attribute)
            and target.attr == _COMMAND
            and isinstance(target.value, ast.Name)
            and target.value.id in typers
        ):
            yield target.value.id, call


def _command_name(
    function: str, call: ast.Call | None, constants: dict[str, str]
) -> str:
    """Return the name Typer gives a command: explicit, else the function name."""
    explicit = _text(_keyword(call, "name"), constants)
    if explicit is None and call is not None and call.args:
        explicit = _text(call.args[0], constants)
    return explicit or function.lower().replace("_", "-")


def _command_panels(source: str) -> dict[str, str | None]:
    """Map each command a Typer module registers to its help panel, or ``None``.

    Commands of a sub-app carry the group word: ``mandate set``. Only variables
    bound to ``typer.Typer(...)`` count, so ``@other.command`` is not a command.

    Args:
        source: Python source of a module that builds Typer apps.

    Returns:
        Command as typed (without the program name) to its ``rich_help_panel``.
    """
    tree = ast.parse(source)
    constants = _string_constants(tree)
    typers = _typer_variables(tree)
    mounts = _mounts(tree)
    found: dict[str, str | None] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for variable, call in _command_decorators(node, typers):
            name = _command_name(node.name, call, constants)
            command = " ".join([*_prefix(variable, mounts), name])
            found[command] = _text(_keyword(call, _PANEL_KEYWORD), constants)
    return found


def _first_argument(item: ast.expr) -> str | None:
    """Return the key of one ``BINDINGS`` item: a tuple head or ``Binding(...)``."""
    head: ast.expr | None = None
    if isinstance(item, ast.Tuple | ast.List) and item.elts:
        head = item.elts[0]
    elif isinstance(item, ast.Call):
        head = item.args[0] if item.args else _keyword(item, "key")
    if isinstance(head, ast.Constant) and isinstance(head.value, str):
        return head.value
    return None


def _binding_keys(value: ast.expr) -> set[str]:
    """Return every key a ``BINDINGS`` list binds, splitting ``"a,b"`` pairs."""
    keys: set[str] = set()
    for item in getattr(value, "elts", []):
        text = _first_argument(item)
        if text is not None:
            keys.update(part.strip() for part in text.split(","))
    return keys


def _class_bindings(source: str) -> dict[str, set[str]]:
    """Map each top-level class to the keys of its own ``BINDINGS``.

    A class with no ``BINDINGS`` assignment in its body is left out.
    """
    found: dict[str, set[str]] = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            for name, value in _assignments(statement):
                if name == _BINDINGS:
                    found[node.name] = _binding_keys(value)
    return found


def _module_value(source: str, name: str) -> ast.expr:
    """Return the value assigned to the module-level ``name``."""
    for node in ast.parse(source).body:
        for target, value in _assignments(node):
            if target == name:
                return value
    raise AssertionError(f"{name} is not assigned at module level")


def _view_keys(source: str) -> list[str]:
    """Return the view keys of ``VIEW_SPECS``, a sequence of ``(key, title)`` pairs."""
    value = _module_value(source, _VIEW_SPECS)
    return [
        key
        for pair in getattr(value, "elts", [])
        if (key := _first_argument(pair)) is not None
    ]


def _view_classes(source: str) -> dict[str, str]:
    """Map each view key to the class named in the ``_VIEW_CLASSES`` dict."""
    value = _module_value(source, _VIEW_CLASSES)
    assert isinstance(value, ast.Dict), f"{_VIEW_CLASSES} is no longer a dict literal"
    return {
        key.value: view.id
        for key, view in zip(value.keys, value.values, strict=True)
        if isinstance(key, ast.Constant)
        and isinstance(key.value, str)
        and isinstance(view, ast.Name)
    }


# --- what the code says today -------------------------------------------------------


def _read(path: Path) -> str:
    """Read a source file as UTF-8 text."""
    return path.read_text(encoding="utf-8")


def _typed_commands(portopt_source: str, fund_source: str) -> dict[str, str]:
    """Map every command a user can type after ``portopt`` to where it is defined.

    The host's ``fund`` command only forwards to the fund CLI in the container, so
    it stands for that CLI's commands, each typed ``fund <name>``.
    """
    host = _command_panels(portopt_source)
    assert _FUND_GROUP in host, f"the host CLI no longer registers `{_FUND_GROUP}`"
    typed = {
        name: f"ingestion/app/cli.py, panel {panel}"
        for name, panel in host.items()
        if name != _FUND_GROUP
    }
    for name in _command_panels(fund_source):
        typed[f"{_FUND_GROUP} {name}"] = "fund/src/fund/cli.py"
    return typed


def _cockpit_keys() -> dict[str, set[str]]:
    """Map each cockpit view key to the keys live in it.

    A view answers to the keys the app binds for every view plus its own. Whether a
    handler then refuses to act off its view is a runtime guard that a static read
    cannot see.
    """
    views_source = _read(_VIEWS_MODULE)
    app_keys = _class_bindings(_read(_APP_MODULE)).get(_APP_CLASS)
    assert app_keys, f"{_APP_CLASS}.{_BINDINGS} not found in {_APP_MODULE.name}"
    own: dict[str, set[str]] = {}
    for module in sorted(_VIEW_MODULES.glob("*.py")):
        own.update(_class_bindings(_read(module)))
    classes = _view_classes(views_source)
    return {
        key: app_keys | own.get(classes.get(key, ""), set())
        for key in _view_keys(views_source)
    }


# --- the manifest -------------------------------------------------------------------


def _manifest() -> tuple[list[Entry], list[Entry]]:
    """Load the ``[[action]]`` and ``[[view]]`` tables of the manifest."""
    data = tomllib.loads(_read(_MANIFEST))
    return data.get("action", []), data.get("view", [])


def _text_field(entry: Entry, key: str) -> str:
    """Return a manifest field stripped, or ``""`` when it is absent or not text."""
    value = entry.get(key)
    return value.strip() if isinstance(value, str) else ""


def _listed_commands(actions: list[Entry], views: list[Entry]) -> set[str]:
    """Return every non-empty ``portopt`` value in the manifest."""
    return {
        command
        for entry in [*actions, *views]
        if (command := _text_field(entry, "portopt"))
    }


def _reason_problems(label: str, entry: Entry) -> list[str]:
    """Check that an action explains a missing side, and never both ways at once."""
    gap, exempt = _text_field(entry, "gap"), _text_field(entry, "exempt")
    if gap and exempt:
        return [f"{label}: has a gap and an exemption; keep only one"]
    both_sides = _text_field(entry, "portopt") and _text_field(entry, "cockpit")
    if gap or exempt or both_sides:
        return []
    return [
        f"{label}: lacks a portopt command or a cockpit place; fill both, "
        "or state in `gap` what is missing and which part adds it, or in "
        "`exempt` why it never will exist"
    ]


def _action_problems(entry: Entry) -> list[str]:
    """Describe what is wrong with one ``[[action]]`` table, or return nothing."""
    label = f"action {entry.get('id', '<no id>')!r}"
    bad = [key for key in _ACTION_TEXT_KEYS if not isinstance(entry.get(key), str)]
    if bad:
        return [f'{label}: {bad} must be present and text (use "" for none)']
    problems = _reason_problems(label, entry)
    if entry["runs"] not in _RUNS_VALUES:
        problems.append(f"{label}: runs must be 'host' or 'container'")
    return problems


def _view_problems(entry: Entry) -> list[str]:
    """Describe what is wrong with one ``[[view]]`` table, or return nothing."""
    label = f"view {entry.get('key', '<no key>')!r}"
    bad = [key for key in _VIEW_TEXT_KEYS if not isinstance(entry.get(key), str)]
    if bad:
        return [f'{label}: {bad} must be present and text (use "" for none)']
    if not (_text_field(entry, "portopt") or _text_field(entry, "gap")):
        return [f"{label}: has no portopt command; state in `gap` what adds one"]
    return []


def _place_problem(label: str, place: str, keys: dict[str, set[str]]) -> str | None:
    """Return why a ``cockpit`` value names no real view or key, else ``None``."""
    view, has_key, key = place.partition(":")
    if view not in keys:
        return f"{label}: cockpit {place!r} names no view; the views are {sorted(keys)}"
    if has_key and key not in keys[view]:
        return (
            f"{label}: cockpit {place!r} names a key that is not bound in view "
            f"{view!r}; the keys live there are {sorted(keys[view])}"
        )
    return None


def _gap_count(actions: list[Entry], views: list[Entry]) -> int:
    """Count the manifest entries whose ``gap`` is non-empty."""
    return sum(1 for entry in [*actions, *views] if _text_field(entry, "gap"))


# --- tests: the manifest against the code -------------------------------------------


@pytest.mark.criterion("REQ-ING-039")
def test_every_portopt_command_is_in_the_manifest() -> None:
    """Validates ``tests/command_parity.toml`` lists every command of
    ``ingestion/app/cli.py`` and of ``fund/src/fund/cli.py`` (as ``fund <name>``) as
    a ``portopt`` value, and that each ``portopt`` value names a real command."""
    actions, views = _manifest()
    typed = _typed_commands(_read(_PORTOPT_CLI), _read(_FUND_CLI))
    assert typed, "no command found: the extractor no longer reads the CLI files"
    listed = _listed_commands(actions, views)
    missing = {name: where for name, where in typed.items() if name not in listed}
    stale = sorted(listed - set(typed))
    assert not missing and not stale, (
        "tests/command_parity.toml and the commands differ.\n"
        f"  commands with no manifest entry: {missing}\n"
        "    add an [[action]] with portopt = '<command>', the cockpit place of the "
        "same action (or a gap naming the part that adds one) and runs\n"
        f"  portopt values that are no command: {stale}\n"
        "    the command was renamed or removed: fix or delete the entry"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_cockpit_view_is_accounted_for() -> None:
    """Validates every view key of ``VIEW_SPECS`` in ``fund/src/fund/tui/views.py``
    appears in a ``cockpit`` value of ``tests/command_parity.toml`` or as a
    ``[[view]]``, and that every ``[[view]]`` key is a real view."""
    actions, views = _manifest()
    keys = _view_keys(_read(_VIEWS_MODULE))
    assert keys, "VIEW_SPECS is empty or unreadable"
    placed = {_text_field(a, "cockpit").partition(":")[0] for a in actions}
    listed = {_text_field(view, "key") for view in views}
    missing = [key for key in keys if key not in placed | listed]
    stale = sorted(listed - set(keys))
    assert not missing and not stale, (
        "tests/command_parity.toml and the cockpit views differ.\n"
        f"  views with no entry: {missing}\n"
        "    point an [[action]] cockpit at '<view>:<key>', or list the view as a "
        "[[view]] with the `portopt` command that reads the same data (or a gap)\n"
        f"  [[view]] keys that are no view: {stale}"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_gap_and_exemption_has_a_reason() -> None:
    """Validates every ``[[action]]`` and ``[[view]]`` of
    ``tests/command_parity.toml`` has text fields, never a gap and an exemption on
    one entry, and, with neither, a ``portopt`` command and a cockpit place."""
    actions, views = _manifest()
    assert actions, "the manifest has no [[action]] table"
    problems = [p for entry in actions for p in _action_problems(entry)]
    problems += [p for entry in views for p in _view_problems(entry)]
    assert not problems, "\n".join(["tests/command_parity.toml:", *problems])


@pytest.mark.criterion("REQ-ING-039")
def test_the_gap_count_cannot_grow() -> None:
    """Validates the number of non-empty ``gap`` fields in
    ``tests/command_parity.toml`` equals ``MAX_GAPS``: it cannot grow, and a change
    that closes a gap must lower the constant."""
    actions, views = _manifest()
    gaps = _gap_count(actions, views)
    assert gaps <= MAX_GAPS, (
        f"{gaps} gaps in tests/command_parity.toml, above MAX_GAPS={MAX_GAPS}: give "
        "the new action both a portopt command and a cockpit place, or close "
        "another gap in the same change"
    )
    assert gaps == MAX_GAPS, (
        f"{gaps} gaps in tests/command_parity.toml, below MAX_GAPS={MAX_GAPS}: "
        f"lower MAX_GAPS to {gaps} in tests/test_command_parity.py to record it"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_the_manifest_ids_are_unique() -> None:
    """Validates the ``id`` of every ``[[action]]`` and the ``key`` of every
    ``[[view]]`` in ``tests/command_parity.toml`` is non-empty and used once."""
    actions, views = _manifest()
    ids = Counter(_text_field(entry, "id") for entry in actions)
    keys = Counter(_text_field(entry, "key") for entry in views)
    repeated = sorted(name for name, n in [*ids.items(), *keys.items()] if n > 1)
    assert not repeated and "" not in ids and "" not in keys, (
        f"tests/command_parity.toml: ids used twice or empty: {repeated}; "
        "give each [[action]] a unique dotted id and each [[view]] a unique key"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_cockpit_place_names_a_real_view_and_key() -> None:
    """Validates every ``cockpit`` value of ``tests/command_parity.toml`` names a view
    of ``VIEW_SPECS`` and, for ``<view>:<key>``, a key in the app's ``BINDINGS`` or
    that view's own ``BINDINGS``."""
    actions, _ = _manifest()
    keys = _cockpit_keys()
    problems = [
        problem
        for entry in actions
        if (place := _text_field(entry, "cockpit"))
        and (problem := _place_problem(f"action {entry.get('id')!r}", place, keys))
    ]
    assert not problems, "\n".join(["tests/command_parity.toml:", *problems])


# --- tests: the extractors on small sources -----------------------------------------

_TYPER_SOURCE = """
import typer

_DATA = "Data"
app = typer.Typer()
group: typer.Typer = typer.Typer()
app.add_typer(group, name="mandate")
not_an_app = object()


@app.command(rich_help_panel=_DATA)
def refetch_all(): ...

@app.command
def bare(): ...

@app.command("nav-mark")
def renamed(): ...

@app.command(name="fund", rich_help_panel="Fund")
def passthrough(): ...

@app.command(help="text", rich_help_panel=_DATA)
async def with_help(): ...

@group.command("set")
def mandate_set(): ...

@group.command()
def show(): ...

@app.callback()
def start_here(): ...

@not_an_app.command()
def foreign(): ...
"""


@pytest.mark.criterion("REQ-ING-039")
def test_the_command_extractor_reads_every_decorator_form() -> None:
    """Validates the extractor of ``tests/test_command_parity.py`` reads bare,
    named, keyword-named and panel-tagged ``@app.command`` forms and sub-apps, and
    skips callbacks and decorators on objects that are no Typer."""
    assert _command_panels(_TYPER_SOURCE) == {
        "refetch-all": "Data",
        "bare": None,
        "nav-mark": None,
        "fund": "Fund",
        "with-help": "Data",
        "mandate set": None,
        "mandate show": None,
    }


_COCKPIT_SOURCE = '''
VIEW_SPECS: tuple[tuple[str, str], ...] = (
    ("posture", "Posture"),
    ("mandate", "Constraints"),
)
_VIEW_CLASSES: dict[str, type] = {"posture": PostureView, "mandate": MandateView}


class PostureView:
    """The roster."""

    BINDINGS: ClassVar[list] = [("d", "app.open_brief", "Brief")]


class MandateView:
    """The settings."""

    BINDINGS = [Binding("up", "x", "Up"), Binding(key="x", action="y"), ("a,b", "c")]


class NoBindings:
    """A class that binds no key."""
'''


@pytest.mark.criterion("REQ-ING-039")
def test_the_cockpit_extractors_read_views_and_bindings() -> None:
    """Validates the extractors of ``tests/test_command_parity.py`` read an annotated
    ``VIEW_SPECS``, the ``_VIEW_CLASSES`` map and ``BINDINGS`` written as tuples,
    ``Binding(...)`` calls and comma-separated keys."""
    assert _view_keys(_COCKPIT_SOURCE) == ["posture", "mandate"]
    assert _view_classes(_COCKPIT_SOURCE) == {
        "posture": "PostureView",
        "mandate": "MandateView",
    }
    assert _class_bindings(_COCKPIT_SOURCE) == {
        "PostureView": {"d"},
        "MandateView": {"up", "x", "a", "b"},
    }


@pytest.mark.criterion("REQ-ING-039")
def test_the_action_checks_name_each_problem() -> None:
    """Validates the action checks of ``tests/test_command_parity.py`` flag a gap with
    an exemption, a half-filled entry, a bad ``runs`` value and missing fields, and
    accept a complete entry and an exempt one."""
    full = {
        "id": "a.b",
        "portopt": "x",
        "cockpit": "v:k",
        "runs": "host",
        "gap": "",
        "exempt": "",
    }
    assert _action_problems(full) == []
    assert _action_problems({**full, "portopt": "", "exempt": "never"}) == []
    assert _action_problems({**full, "gap": "g", "exempt": "e"})
    assert _action_problems({**full, "cockpit": ""})
    assert _action_problems({**full, "runs": "cloud"})
    assert _action_problems({"id": "a.b"})


@pytest.mark.criterion("REQ-ING-039")
def test_the_view_and_place_checks_name_each_problem() -> None:
    """Validates the view and place checks of ``tests/test_command_parity.py`` flag a
    ``[[view]]`` with neither a command nor a gap and a cockpit place that names no
    view or no bound key, and accept the valid forms."""
    assert _view_problems({"key": "v", "portopt": "", "gap": ""})
    assert _view_problems({"key": "v", "portopt": "", "gap": "later"}) == []
    assert _view_problems({"key": "v", "portopt": "x", "gap": ""}) == []
    assert _place_problem("a", "v:z", {"v": {"k"}})
    assert _place_problem("a", "w", {"v": {"k"}})
    assert _place_problem("a", "v:k", {"v": {"k"}}) is None
    assert _place_problem("a", "v", {"v": {"k"}}) is None
