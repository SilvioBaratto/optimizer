"""Guard: every user action exists as a typed command and in the cockpit.

``tests/command_parity.toml`` lists each action once: the command typed after
``portopt``, the cockpit view and key that do the same thing, and the ``ActionKind``
the cockpit applies. The tests below read the two CLIs, the cockpit and the
``ActionKind`` enum with ``ast`` and never import ``app`` or ``fund``, which the root
suite does not depend on.

Guarded, each failing with the entry to add or fix:

- every command of ``ingestion/app/cli.py`` and of ``fund/src/fund/cli.py`` (typed
  ``fund <name>``), and every manifest command that no longer exists;
- every view of ``VIEW_SPECS``, and no view listed twice;
- every ``ActionKind`` member, and every ``kind`` that names no member;
- every cockpit key the manifest names, which must be bound in the app or in that view;
- the reasons: a missing side needs a gap or an exemption, an entry with both sides
  carries neither, and the number of gaps equals ``MAX_GAPS``.

Not guarded:

- a new key binding that no manifest entry names, and a navigation key;
- which view a key acts in: the app-level keys are live in every view and their handlers
  refuse off-view at runtime, so the view of each entry was checked by hand;
- a command written ``app.command("x")(fn)``, defined inside an ``if`` block or mounted
  from a sub-app in another module: the extractors read decorators on module-level
  functions of one file.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest
import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _shown(path: Path) -> str:
    """Name a repository file the way a person looks it up: relative, with slashes."""
    return path.resolve().relative_to(_REPO_ROOT).as_posix()


_MANIFEST = Path(__file__).with_name("command_parity.toml")
_PORTOPT_CLI = _REPO_ROOT / "ingestion" / "app" / "cli.py"
_FUND_SOURCE = _REPO_ROOT / "fund" / "src" / "fund"
_FUND_CLI = _FUND_SOURCE / "cli.py"
_ACTIONS_MODULE = _FUND_SOURCE / "actions.py"
_TUI = _FUND_SOURCE / "tui"
_VIEWS_MODULE = _TUI / "views.py"
_APP_MODULE = _TUI / "app.py"
_VIEW_MODULES = _TUI / "_views"

# Paths as the failure messages print them, so a moved file cannot leave a stale one.
_MANIFEST_NAME = _shown(_MANIFEST)
_THIS_TEST_NAME = _shown(Path(__file__))
_PORTOPT_CLI_NAME = _shown(_PORTOPT_CLI)
_FUND_CLI_NAME = _shown(_FUND_CLI)
_ACTIONS_MODULE_NAME = _shown(_ACTIONS_MODULE)

# The host command that forwards to the fund CLI inside the container, and the class
# whose bindings are live in every cockpit view.
_FUND_GROUP = "fund"
_APP_CLASS = "ShellApp"

# The extractors match these names textually, so a rename in the code under test fails
# one named constant here instead of silently reading nothing.
_TYPER = "Typer"
_ADD_TYPER = "add_typer"
_COMMAND = "command"
_PANEL_KEYWORD = "rich_help_panel"
_NAME_KEYWORD = "name"
_KEY_KEYWORD = "key"
_BINDINGS = "BINDINGS"
_VIEW_SPECS = "VIEW_SPECS"
_VIEW_CLASSES = "_VIEW_CLASSES"
_ACTION_KIND = "ActionKind"

# The manifest is read by these names, and a failure message that names a field must
# name the one the code reads, so every message below builds its field names from here.
_ACTION_TABLE = "action"
_VIEW_TABLE = "view"
_ACTION_HEADER = f"[[{_ACTION_TABLE}]]"
_VIEW_HEADER = f"[[{_VIEW_TABLE}]]"
_ID = "id"
_PORTOPT = "portopt"
_COCKPIT = "cockpit"
_RUNS = "runs"
_GAP = "gap"
_EXEMPT = "exempt"
_KIND = "kind"
_VIEW_KEY = "key"
_PLACE_SEPARATOR = ":"
_NO_ID = f"<no {_ID}>"
_NO_KEY = f"<no {_VIEW_KEY}>"

_ACTION_TEXT_KEYS = (_ID, _PORTOPT, _COCKPIT, _RUNS, _GAP, _EXEMPT, _KIND)
_VIEW_TEXT_KEYS = (_VIEW_KEY, _PORTOPT, _GAP)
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
    return next((arg.value for arg in call.keywords if arg.arg == name), None)


def _mounts(tree: ast.Module) -> dict[str, tuple[str, str]]:
    """Map each sub-app variable to ``(parent variable, word typed before it)``.

    ``parent.add_typer(child, name="mandate")`` is how Typer nests a group; the
    group's commands are typed ``mandate <command>``.
    """
    constants = _string_constants(tree)
    mounts: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _callee(node.func) == _ADD_TYPER):
            continue
        parent = node.func.value if isinstance(node.func, ast.Attribute) else None
        child = node.args[0] if node.args else None
        word = _text(_keyword(node, _NAME_KEYWORD), constants)
        if isinstance(parent, ast.Name) and isinstance(child, ast.Name) and word:
            mounts[child.id] = (parent.id, word)
    return mounts


def _prefix(variable: str, mounts: dict[str, tuple[str, str]]) -> list[str]:
    """List the words typed before the commands of ``variable``, outermost first."""
    words: list[str] = []
    # Typer rejects a mount cycle, but the bound keeps a malformed module from hanging
    # the test instead of failing it.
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
    explicit = _text(_keyword(call, _NAME_KEYWORD), constants)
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


def _first_argument(element: ast.expr) -> str | None:
    """Return the key of one ``BINDINGS`` element: a tuple head or ``Binding(...)``."""
    head: ast.expr | None = None
    if isinstance(element, ast.Tuple | ast.List) and element.elts:
        head = element.elts[0]
    elif isinstance(element, ast.Call):
        head = element.args[0] if element.args else _keyword(element, _KEY_KEYWORD)
    if isinstance(head, ast.Constant) and isinstance(head.value, str):
        return head.value
    return None


def _binding_keys(value: ast.expr) -> set[str]:
    """Return every key a ``BINDINGS`` list binds, splitting ``"a,b"`` pairs."""
    keys: set[str] = set()
    for element in getattr(value, "elts", []):
        text = _first_argument(element)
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


def _action_kinds(source: str) -> set[str]:
    """Return the values of the members of the ``ActionKind`` enum.

    Args:
        source: Python source of the module that defines ``ActionKind``.

    Returns:
        The string each ``MEMBER = "value"`` assignment of the class body carries.
    """
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == _ACTION_KIND:
            return {
                value.value
                for statement in node.body
                for _, value in _assignments(statement)
                if isinstance(value, ast.Constant) and isinstance(value.value, str)
            }
    raise AssertionError(f"class {_ACTION_KIND} is not defined at module level")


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
        name: f"{_PORTOPT_CLI_NAME}, panel {panel}"
        for name, panel in host.items()
        if name != _FUND_GROUP
    }
    for name in _command_panels(fund_source):
        typed[f"{_FUND_GROUP} {name}"] = _FUND_CLI_NAME
    return typed


def _cockpit_keys() -> dict[str, set[str]]:
    """Map each cockpit view key to the keys live in it.

    A view answers to the keys the app binds for every view plus its own. Whether a
    handler then refuses to act off its view is a runtime guard that a static read
    cannot see.
    """
    views_source = _read(_VIEWS_MODULE)
    app_keys = _class_bindings(_read(_APP_MODULE)).get(_APP_CLASS)
    assert app_keys, f"{_APP_CLASS}.{_BINDINGS} not found in {_shown(_APP_MODULE)}"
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
    tables = tomllib.loads(_read(_MANIFEST))
    return tables.get(_ACTION_TABLE, []), tables.get(_VIEW_TABLE, [])


def _text_field(entry: Entry, key: str) -> str:
    """Return a manifest field stripped, or ``""`` when it is absent or not text."""
    value = entry.get(key)
    return value.strip() if isinstance(value, str) else ""


def _listed_commands(actions: list[Entry], views: list[Entry]) -> list[str]:
    """Return every non-empty ``portopt`` value in the manifest, repeats included."""
    return [
        command
        for entry in [*actions, *views]
        if (command := _text_field(entry, _PORTOPT))
    ]


def _repeated(values: Iterable[str]) -> list[str]:
    """Return the non-empty values that occur more than once, sorted."""
    counts = Counter(value for value in values if value)
    return sorted(value for value, count in counts.items() if count > 1)


def _wrong_text_problem(
    label: str, entry: Entry, required: tuple[str, ...]
) -> list[str]:
    """Name the ``required`` fields of ``entry`` that are absent or not text."""
    wrong_type_keys = [key for key in required if not isinstance(entry.get(key), str)]
    if not wrong_type_keys:
        return []
    return [f'{label}: {wrong_type_keys} must be present and text (use "" for none)']


def _action_label(entry: Entry) -> str:
    """Name an ``[[action]]`` entry in a message, even when it has no id."""
    return f"{_ACTION_TABLE} {entry.get(_ID, _NO_ID)!r}"


def _view_label(entry: Entry) -> str:
    """Name a ``[[view]]`` entry in a message, even when it has no key."""
    return f"{_VIEW_TABLE} {entry.get(_VIEW_KEY, _NO_KEY)!r}"


def _closed_gap_problem(label: str) -> str:
    """Return the message for an entry whose command and cockpit place both exist."""
    return (
        f"{label}: the {_PORTOPT} command and the {_COCKPIT} place both exist, so its "
        f"{_GAP} is closed: remove it and lower the limit ({MAX_GAPS=}) in "
        f"{_THIS_TEST_NAME}"
    )


def _complete_entry_problems(label: str, gap: str, exempt: str) -> list[str]:
    """Check that an entry with both sides keeps neither a gap nor an exemption."""
    if gap:
        return [_closed_gap_problem(label)]
    if exempt:
        return [
            f"{label}: the {_PORTOPT} command and the {_COCKPIT} place both exist, so "
            f"{_EXEMPT} explains nothing: remove it"
        ]
    return []


def _reason_problems(label: str, entry: Entry) -> list[str]:
    """Check that an action explains a missing side, and never a complete one."""
    gap, exempt = _text_field(entry, _GAP), _text_field(entry, _EXEMPT)
    both_sides = bool(_text_field(entry, _PORTOPT) and _text_field(entry, _COCKPIT))
    if gap and exempt:
        return [f"{label}: sets {_GAP} and {_EXEMPT}; keep only one"]
    if both_sides:
        return _complete_entry_problems(label, gap, exempt)
    if gap or exempt:
        return []
    return [
        f"{label}: lacks a {_PORTOPT} command or a {_COCKPIT} place; fill both, "
        f"or state in `{_GAP}` what is missing and which part adds it, or in "
        f"`{_EXEMPT}` why it never will exist"
    ]


def _action_problems(entry: Entry) -> list[str]:
    """Describe what is wrong with one ``[[action]]`` table, or return nothing."""
    label = _action_label(entry)
    problems = _wrong_text_problem(label, entry, _ACTION_TEXT_KEYS)
    if problems:
        return problems
    problems = _reason_problems(label, entry)
    if entry[_RUNS] not in _RUNS_VALUES:
        problems.append(f"{label}: {_RUNS} must be one of {sorted(_RUNS_VALUES)}")
    return problems


def _view_problems(entry: Entry) -> list[str]:
    """Describe what is wrong with one ``[[view]]`` table, or return nothing."""
    label = _view_label(entry)
    problems = _wrong_text_problem(label, entry, _VIEW_TEXT_KEYS)
    if problems:
        return problems
    has_command = bool(_text_field(entry, _PORTOPT))
    has_gap = bool(_text_field(entry, _GAP))
    if has_command and has_gap:
        return [_closed_gap_problem(label)]
    if not (has_command or has_gap):
        return [f"{label}: has no {_PORTOPT} command; state in `{_GAP}` what adds one"]
    return []


def _place_problem(label: str, place: str, keys: dict[str, set[str]]) -> str | None:
    """Return why a ``cockpit`` value names no real view or key, else ``None``."""
    view, has_key, key = place.partition(_PLACE_SEPARATOR)
    if view not in keys:
        return (
            f"{label}: {_COCKPIT} {place!r} names no view; the views are {sorted(keys)}"
        )
    if has_key and key not in keys[view]:
        return (
            f"{label}: {_COCKPIT} {place!r} names a key that is not bound in view "
            f"{view!r}; the keys live there are {sorted(keys[view])}"
        )
    return None


def _view_accounting(
    view_keys: list[str], actions: list[Entry], views: list[Entry]
) -> tuple[list[str], list[str], list[str]]:
    """Compare the cockpit views with what the manifest says about them.

    Returns:
        The views no entry covers, the ``[[view]]`` keys that are no view, and the
        views that an ``[[action]]`` places and a ``[[view]]`` lists as well.
    """
    placed = {
        view
        for entry in actions
        if (view := _text_field(entry, _COCKPIT).partition(_PLACE_SEPARATOR)[0])
    }
    listed = {_text_field(entry, _VIEW_KEY) for entry in views}
    missing = [key for key in view_keys if key not in placed | listed]
    return missing, sorted(listed - set(view_keys)), sorted(listed & placed)


def _kind_differences(
    kinds: set[str], actions: list[Entry]
) -> tuple[list[str], dict[str, list[str]]]:
    """Compare the ``ActionKind`` values with the ``kind`` fields of the manifest.

    Returns:
        The values no entry names, and each ``kind`` that names no member with the
        ids of the entries that carry it.
    """
    named: dict[str, list[str]] = {}
    for entry in actions:
        if kind := _text_field(entry, _KIND):
            named.setdefault(kind, []).append(_text_field(entry, _ID))
    stale = {kind: ids for kind, ids in named.items() if kind not in kinds}
    return sorted(kinds - named.keys()), stale


def _gap_count(actions: list[Entry], views: list[Entry]) -> int:
    """Count the manifest entries whose ``gap`` is non-empty."""
    return sum(1 for entry in [*actions, *views] if _text_field(entry, _GAP))


# --- tests: the manifest against the code -------------------------------------------


@pytest.mark.criterion("REQ-ING-039")
def test_every_portopt_command_is_in_the_manifest() -> None:
    """Validates ``tests/command_parity.toml`` lists every command of
    ``ingestion/app/cli.py`` and of ``fund/src/fund/cli.py`` (as ``fund <name>``) as
    a ``portopt`` value, and that each ``portopt`` value names a real command."""
    actions, views = _manifest()
    typed = _typed_commands(_read(_PORTOPT_CLI), _read(_FUND_CLI))
    assert typed, "no command found: the extractor no longer reads the CLI files"
    listed = set(_listed_commands(actions, views))
    missing = {name: where for name, where in typed.items() if name not in listed}
    stale = sorted(listed - set(typed))
    assert not missing and not stale, (
        f"{_MANIFEST_NAME} and the commands differ.\n"
        f"  commands with no manifest entry: {missing}\n"
        f"    add an {_ACTION_HEADER} with {_PORTOPT} = '<command>', the {_COCKPIT} "
        f"place of the same action (or a {_GAP} naming the part that adds one) and "
        f"{_RUNS}\n"
        f"  {_PORTOPT} values that are no command: {stale}\n"
        "    the command was renamed or removed: fix or delete the entry"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_cockpit_view_is_accounted_for() -> None:
    """Validates every view key of ``VIEW_SPECS`` in ``fund/src/fund/tui/views.py``
    appears in a ``cockpit`` value of ``tests/command_parity.toml`` or as a
    ``[[view]]``, every ``[[view]]`` key is a real view, and no view is both."""
    actions, views = _manifest()
    keys = _view_keys(_read(_VIEWS_MODULE))
    assert keys, f"{_VIEW_SPECS} is empty or unreadable"
    missing, stale, duplicated = _view_accounting(keys, actions, views)
    assert not (missing or stale or duplicated), (
        f"{_MANIFEST_NAME} and the cockpit views differ.\n"
        f"  views with no entry: {missing}\n"
        f"    point an {_ACTION_HEADER} {_COCKPIT} at "
        f"'<view>{_PLACE_SEPARATOR}<key>', or list the view as a {_VIEW_HEADER} "
        f"with the `{_PORTOPT}` command that reads the same data (or a {_GAP})\n"
        f"  {_VIEW_HEADER} keys that are no view: {stale}\n"
        f"  views both placed by an {_ACTION_HEADER} and listed as a "
        f"{_VIEW_HEADER}: {duplicated}\n"
        f"    a {_VIEW_HEADER} is a view no {_ACTION_HEADER} points at: delete the "
        f"{_VIEW_HEADER}"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_action_kind_is_in_the_manifest() -> None:
    """Validates every member of ``ActionKind`` in ``fund/src/fund/actions.py`` is the
    ``kind`` of an ``[[action]]`` of ``tests/command_parity.toml``, and that every
    ``kind`` names a member."""
    actions, _ = _manifest()
    kinds = _action_kinds(_read(_ACTIONS_MODULE))
    assert kinds, f"{_ACTION_KIND} has no member: the extractor reads nothing"
    missing, stale = _kind_differences(kinds, actions)
    assert not missing and not stale, (
        f"{_MANIFEST_NAME} and {_ACTION_KIND} in {_ACTIONS_MODULE_NAME} differ.\n"
        + "".join(
            f"  {_ACTION_KIND} {kind!r} is named by no entry: set {_KIND} = "
            f"{kind!r} on the {_ACTION_HEADER} that is its {_COCKPIT} place, or add "
            "one\n"
            for kind in missing
        )
        + "".join(
            f"  {_KIND} {kind!r} of {ids} is no {_ACTION_KIND} member: fix the "
            "value, or empty it if the entry applies no action\n"
            for kind, ids in stale.items()
        )
    )


@pytest.mark.criterion("REQ-ING-039")
def test_every_gap_and_exemption_has_a_reason() -> None:
    """Validates every ``[[action]]`` and ``[[view]]`` of
    ``tests/command_parity.toml`` has text fields, never a gap and an exemption on
    one entry, a gap only while a side is missing, and, with neither, a ``portopt``
    command and a cockpit place."""
    actions, views = _manifest()
    assert actions, f"the manifest has no {_ACTION_HEADER} table"
    problems = [problem for entry in actions for problem in _action_problems(entry)]
    problems += [problem for entry in views for problem in _view_problems(entry)]
    assert not problems, "\n".join([f"{_MANIFEST_NAME}:", *problems])


@pytest.mark.criterion("REQ-ING-039")
def test_the_gap_count_cannot_grow() -> None:
    """Validates the number of non-empty ``gap`` fields in
    ``tests/command_parity.toml`` equals ``MAX_GAPS``: it cannot grow, and a change
    that closes a gap must lower the constant."""
    actions, views = _manifest()
    gaps = _gap_count(actions, views)
    assert gaps <= MAX_GAPS, (
        f"{gaps} {_GAP}s in {_MANIFEST_NAME}, above {MAX_GAPS=}: give the new "
        f"action both a {_PORTOPT} command and a {_COCKPIT} place, or close another "
        f"{_GAP} in the same change"
    )
    assert gaps == MAX_GAPS, (
        f"{gaps} {_GAP}s in {_MANIFEST_NAME}, below {MAX_GAPS=}: "
        f"lower it to {gaps} in {_THIS_TEST_NAME} to record the progress"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_the_manifest_ids_are_unique() -> None:
    """Validates the ``id`` of every ``[[action]]`` and the ``key`` of every
    ``[[view]]`` in ``tests/command_parity.toml`` is non-empty and used once."""
    actions, views = _manifest()
    ids = [_text_field(entry, _ID) for entry in actions]
    keys = [_text_field(entry, _VIEW_KEY) for entry in views]
    repeated = [*_repeated(ids), *_repeated(keys)]
    empty = sum(1 for name in [*ids, *keys] if not name)
    assert not repeated and not empty, (
        f"{_MANIFEST_NAME}: ids used twice: {repeated}; entries with no {_ID} or "
        f"{_VIEW_KEY}: {empty}; give each {_ACTION_HEADER} a unique dotted {_ID} and "
        f"each {_VIEW_HEADER} a unique {_VIEW_KEY}"
    )


@pytest.mark.criterion("REQ-ING-039")
def test_no_command_is_listed_twice() -> None:
    """Validates no ``portopt`` value is listed by two entries of
    ``tests/command_parity.toml``, which a copy-pasted entry would do."""
    actions, views = _manifest()
    repeated = _repeated(_listed_commands(actions, views))
    assert not repeated, (
        f"{_MANIFEST_NAME}: {_PORTOPT} values used by more than one entry: "
        f"{repeated}; each command belongs to one action"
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
        if (place := _text_field(entry, _COCKPIT))
        and (problem := _place_problem(_action_label(entry), place, keys))
    ]
    assert not problems, "\n".join([f"{_MANIFEST_NAME}:", *problems])


# --- tests: the extractors and checks on small inputs -------------------------------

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


_ACTION_KIND_SOURCE = '''
class Other:
    """Not the enum."""

    NOT_A_KIND = "other"


class ActionKind(str, Enum):
    """Every action."""

    APPROVE = "approve"
    MANDATE_EDIT = "mandate_edit"
'''


@pytest.mark.criterion("REQ-ING-039")
def test_the_action_kind_extractor_and_check_name_each_difference() -> None:
    """Validates the ``ActionKind`` extractor and check of
    ``tests/test_command_parity.py`` read the enum's values only, report a member no
    entry names (here a fake one) and a ``kind`` that names no member."""
    kinds = _action_kinds(_ACTION_KIND_SOURCE)
    assert kinds == {"approve", "mandate_edit"}
    named = [{"id": "a", "kind": "approve"}, {"id": "b", "kind": "mandate_edit"}]
    assert _kind_differences(kinds, named) == ([], {})
    assert _kind_differences(kinds | {"fake"}, named) == (["fake"], {})
    assert _kind_differences(kinds, [*named, {"id": "c", "kind": "gone"}]) == (
        [],
        {"gone": ["c"]},
    )
    assert _kind_differences(kinds, [{"id": "a", "kind": "approve"}]) == (
        ["mandate_edit"],
        {},
    )


_FULL_ACTION = {
    "id": "a.b",
    "portopt": "x",
    "cockpit": "v:k",
    "runs": "host",
    "kind": "",
    "gap": "",
    "exempt": "",
}


@pytest.mark.criterion("REQ-ING-039")
def test_the_action_checks_name_each_problem() -> None:
    """Validates the action checks of ``tests/test_command_parity.py`` flag a gap with
    an exemption, a half-filled entry, a bad ``runs`` value (naming the allowed ones)
    and missing fields, and accept a complete entry, an exempt one and a gapped one."""
    full = _FULL_ACTION
    assert _action_problems(full) == []
    assert _action_problems({**full, "portopt": "", "exempt": "never"}) == []
    assert _action_problems({**full, "portopt": "", "gap": "later"}) == []
    assert _action_problems({**full, "gap": "g", "exempt": "e"})
    assert _action_problems({**full, "cockpit": ""})
    assert _action_problems({**full, "runs": "cloud"}) == [
        f"action 'a.b': runs must be one of {sorted(_RUNS_VALUES)}"
    ]
    assert _action_problems({"id": "a.b"})


@pytest.mark.criterion("REQ-ING-039")
def test_a_complete_entry_keeps_neither_gap_nor_exemption() -> None:
    """Validates the entry checks of ``tests/test_command_parity.py`` flag an
    ``[[action]]`` or a ``[[view]]`` that has both sides and still a gap, and an
    ``[[action]]`` that has both sides and an exemption, and name the entry."""
    full = _FULL_ACTION
    assert "a.b" in _action_problems({**full, "gap": "still listed"})[0]
    assert "exempt" in _action_problems({**full, "exempt": "never"})[0]
    assert "closed" in _view_problems({"key": "v", "portopt": "x", "gap": "g"})[0]


@pytest.mark.criterion("REQ-ING-039")
def test_the_view_and_place_checks_name_each_problem() -> None:
    """Validates the view and place checks of ``tests/test_command_parity.py`` flag a
    ``[[view]]`` with neither a command nor a gap, one with both, and a cockpit place
    that names no view or no bound key, and accept the valid forms."""
    assert _view_problems({"key": "v", "portopt": "", "gap": ""})
    assert _view_problems({"key": "v", "portopt": "x", "gap": "later"})
    assert _view_problems({"key": "v", "portopt": "", "gap": "later"}) == []
    assert _view_problems({"key": "v", "portopt": "x", "gap": ""}) == []
    assert _place_problem("a", "v:z", {"v": {"k"}})
    assert _place_problem("a", "w", {"v": {"k"}})
    assert _place_problem("a", "v:k", {"v": {"k"}}) is None
    assert _place_problem("a", "v", {"v": {"k"}}) is None


@pytest.mark.criterion("REQ-ING-039")
def test_the_view_accounting_names_missing_stale_and_duplicated_views() -> None:
    """Validates the view accounting of ``tests/test_command_parity.py`` reports a view
    no entry covers, a ``[[view]]`` key that is no view and a view that an
    ``[[action]]`` places and a ``[[view]]`` lists as well."""
    placed = [{"cockpit": "p:a"}, {"cockpit": "q"}, {"cockpit": ""}]
    listed = [{"key": "r"}, {"key": "q"}]
    assert _view_accounting(["p", "q", "r", "s"], placed, listed) == (
        ["s"],
        [],
        ["q"],
    )
    assert _view_accounting(["p"], placed, [{"key": "gone"}]) == ([], ["gone"], [])


@pytest.mark.criterion("REQ-ING-039")
def test_the_repeat_check_ignores_empty_values_and_names_each_repeat() -> None:
    """Validates the repeat check of ``tests/test_command_parity.py`` names a value
    used twice, such as a copy-pasted ``portopt`` command, and ignores empty ones."""
    assert _repeated(["start", "stop", "start", "", ""]) == ["start"]
    assert _repeated(["start", "stop"]) == []
