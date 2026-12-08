"""Guard: the chart package imports no agent stack, model or optimizer."""

from __future__ import annotations

import subprocess
import sys
import textwrap


def test_import_fund_tui_charts_is_light() -> None:
    code = textwrap.dedent(
        """
        import importlib
        import pkgutil
        import sys
        from fund.tui import charts
        for name in charts.__all__:
            getattr(charts, name)
        for module in pkgutil.iter_modules(charts.__path__):
            importlib.import_module(f"{charts.__name__}.{module.name}")
        forbidden = {
            "deepagents",
            "langgraph",
            "optimizer",
            "skfolio",
            "sqlalchemy",
        }
        leaked = sorted({m.split(".")[0] for m in sys.modules} & forbidden)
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
