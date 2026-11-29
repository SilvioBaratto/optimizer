"""Guard: the user has two commands, and ``optimizer`` is a console script.

``optimizer`` used to be a bash launcher (``scripts/optimizer``, with a ``.cmd`` twin on
Windows) that setup linked into ``~/.local/bin``. It is now a console script of the
``portopt`` tool, so the launcher files must not come back, and the four workspace
members together declare exactly the commands below. The check is static (``tomllib``
and ``Path.exists``) and derives the root from this file, so the working directory
does not matter.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[1]

_PYPROJECTS = (
    "pyproject.toml",
    "ingestion/pyproject.toml",
    "fund/pyproject.toml",
    "packages/portopt-db/pyproject.toml",
)

_COMMANDS = {"portopt", "optimizer", "fund", "fund-tui", "fund-worker"}


def _declared_commands() -> dict[str, str]:
    """Map each console-script name to the pyproject that declares it."""
    declared: dict[str, str] = {}
    for name in _PYPROJECTS:
        data = tomllib.loads((_REPO_ROOT / name).read_text(encoding="utf-8"))
        for command in data.get("project", {}).get("scripts", {}):
            assert command not in declared, (
                f"{command!r} is declared in both {declared[command]} and {name}"
            )
            declared[command] = name
    return declared


@pytest.mark.criterion("REQ-ING-038")
def test_the_launcher_scripts_are_gone() -> None:
    """Validates ``scripts/optimizer`` and ``scripts/optimizer.cmd`` stay deleted and
    the ``[project.scripts]`` tables of the four pyproject.toml files define exactly
    ``portopt``, ``optimizer``, ``fund``, ``fund-tui`` and ``fund-worker``."""
    assert not (_REPO_ROOT / "scripts" / "optimizer").exists()
    assert not (_REPO_ROOT / "scripts" / "optimizer.cmd").exists()
    assert set(_declared_commands()) == _COMMANDS
