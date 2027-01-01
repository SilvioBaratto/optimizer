"""Guards for the TABLE function: it stays import-light and it is findable in the help.

The catalog repository is the one module the browser reads the database through, so
it must only load when a worker asks for a table, never when the cockpit or one of the
browser's pure modules is imported.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

from textual.binding import Binding

from fund.tui._views.table_grid import TableGrid
from fund.tui.screens import _HELP_TEXT
from fund.tui.views import EXTRA_VIEW_SPECS, VIEW_SPECS
from fund.tui.workspace.registry import FUNCTIONS, GROUP_RESEARCH, get_function

_VIEWS_DIR = Path(__file__).resolve().parents[2] / "src" / "fund" / "tui" / "_views"
_TABLE_MODULES_OUTSIDE_VIEWS = ("fund.tui.table_format", "fund.tui.table_export")
_HELP_LINE_PREFIX = " TABLE "

# The help line is one line of at most 76 columns, so it names each key with the short
# words it uses; every key named here must also be a real binding of the grid.
_HELP_WORDS_BY_KEY = {
    "n": "n/p page",
    "p": "n/p page",
    "f": "f filter",
    "c": "c cols",
    "h": "h hidden",
    "g": "g chart",
    "e": "e CSV",
    "escape": "esc back",
}


def _table_view_modules() -> list[str]:
    """Return the dotted name of every ``table*.py`` module under ``_views``."""
    return sorted(
        f"fund.tui._views.{path.stem}" for path in _VIEWS_DIR.glob("table*.py")
    )


def test_the_table_modules_do_not_load_the_catalog_repository() -> None:
    modules = [*_table_view_modules(), *_TABLE_MODULES_OUTSIDE_VIEWS]
    code = textwrap.dedent(
        f"""
        import importlib
        import sys

        import fund.tui.app

        for name in {modules!r}:
            importlib.import_module(name)
        forbidden = (
            "portopt_db.repositories.catalog",
            "deepagents",
            "langgraph",
            "optimizer",
            "skfolio",
        )
        leaked = sorted(
            name
            for name in forbidden
            if any(
                loaded == name or loaded.startswith(name + ".")
                for loaded in sys.modules
            )
        )
        assert not leaked, leaked
        print("ok")
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_the_guard_covers_every_module_of_the_browser() -> None:
    names = _table_view_modules()

    assert "fund.tui._views.table" in names
    assert "fund.tui._views.table_model" in names
    assert len(names) >= 10


def test_the_registry_lists_thirty_eight_functions_and_help_names_table() -> None:
    extra_keys = [
        "gp",
        "sec",
        "des",
        "fa",
        "anr",
        "hds",
        "ins",
        "omon",
        "fil",
        "n",
        "evt",
        "hold",
        "mix",
        "tickets",
        "eco",
        "fx",
        "mkts",
        "top",
        "cal",
        "risk",
        "port",
        "list",
        "corr",
        "est",
        "views",
        "opt",
        "front",
        "table",
    ]
    assert len(FUNCTIONS) == 38
    assert len(VIEW_SPECS) == 10
    assert [key for key, _title in EXTRA_VIEW_SPECS] == extra_keys
    assert [spec.key for spec in FUNCTIONS[len(VIEW_SPECS) :]] == extra_keys
    table = get_function("table")
    assert (table.code, table.group, table.singleton) == (
        "TABLE",
        GROUP_RESEARCH,
        True,
    )

    lines = [
        line for line in _HELP_TEXT.splitlines() if line.startswith(_HELP_LINE_PREFIX)
    ]
    assert len(lines) == 1
    for words in set(_HELP_WORDS_BY_KEY.values()):
        assert words in lines[0]


def test_every_key_the_help_names_for_table_is_a_binding_of_the_grid() -> None:
    bound = {
        binding.key for binding in TableGrid.BINDINGS if isinstance(binding, Binding)
    }

    assert set(_HELP_WORDS_BY_KEY) <= bound
