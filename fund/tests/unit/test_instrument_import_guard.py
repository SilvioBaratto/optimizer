"""Guards for the instrument screens: their pure modules stay free of the cockpit.

The formatting, catalogue, freshness and wording modules are shared by every screen and
unit-tested without a terminal, a database or a read, so none of them may load Textual,
a repository, ``fund.observe`` or ``fund.readers``.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

_PURE_MODULES = (
    "fund.tui._views.instrument_format",
    "fund.tui._views.statement_catalogue",
    "fund.tui._views.instrument_fresh",
    "fund.tui._views.instrument_text",
)
_FORBIDDEN = (
    "textual",
    "sqlalchemy",
    "portopt_db.repositories",
    "fund.observe",
    "fund.readers",
    "deepagents",
    "langgraph",
    "optimizer",
    "skfolio",
)


def test_the_pure_instrument_modules_load_none_of_the_cockpit_or_the_database() -> None:
    code = textwrap.dedent(
        f"""
        import importlib
        import sys

        for name in {_PURE_MODULES!r}:
            importlib.import_module(name)
        leaked = sorted(
            name
            for name in {_FORBIDDEN!r}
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
