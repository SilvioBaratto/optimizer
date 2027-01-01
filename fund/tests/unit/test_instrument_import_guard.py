"""Guards for the instrument screens: what their modules may and may not load.

The formatting, catalogue, freshness and wording modules are shared by every screen and
unit-tested without a terminal, a database or a read, so none of them may load Textual,
a repository, ``fund.observe`` or ``fund.readers``. The shared view and the cockpit that
hosts it stay clear of the agent stack and of every repository: a screen reaches the
database only through ``fund.observe``, which imports ``fund.readers`` inside the
function that reads.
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
    "fund.tui._views.des_model",
    "fund.tui._views.anr_model",
    "fund.tui._views.anr_actions",
    "fund.tui._views.sec_model",
    "fund.tui._views.fa_model",
    "fund.tui._views.fa_layout",
    "fund.tui._views.fa_text",
    "fund.tui._views.fa_table_text",
    "fund.tui._views.fa_forward_model",
    "fund.tui._views.fa_chart_model",
    "fund.tui._views.list_paging",
    "fund.tui._views.instrument_detail",
    "fund.tui._views.stored_text",
    "fund.tui._views.hds_model",
    "fund.tui._views.ins_model",
    "fund.tui._views.fil_model",
    "fund.tui._views.news_model",
    "fund.tui._views.omon_model",
    "fund.tui._views.evt_model",
    "fund.tui._views.cal_model",
    "fund.tui._views.cal_reads",
    "fund.tui._views.hold_model",
    "fund.tui._views.mix_model",
    "fund.tui._views.tickets_model",
    "fund.tui._views.board_model",
    "fund.tui._views.eco_catalogue",
    "fund.tui._views.eco_model",
    "fund.tui._views.fx_model",
    "fund.tui._views.mkts_model",
    "fund.tui._views.top_model",
    "fund.tui._views.analysis_model",
    "fund.tui._views.risk_model",
    "fund.tui._views.port_model",
    "fund.tui._views.lab_model",
    "fund.tui._views.list_model",
    "fund.tui._views.corr_model",
    "fund.tui._views.est_model",
    "fund.tui._views.front_model",
    "fund.tui._views.opt_form_model",
    "fund.tui._views.opt_model",
    "fund.tui._views.views_form_model",
    "fund.tui._views.views_model",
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
_COCKPIT_FORBIDDEN = (
    "portopt_db.repositories",
    "fund.readers",
    "deepagents",
    "langgraph",
    "optimizer",
    "skfolio",
)
# ``fund.tui.app`` itself loads SQLAlchemy for its session types, so only the views and
# the workspace, which hold no session of their own, can be held to this.
_VIEWS_FORBIDDEN = (*_COCKPIT_FORBIDDEN, "sqlalchemy")


def _run_probe(imports: tuple[str, ...], forbidden: tuple[str, ...]) -> None:
    """Import ``imports`` in a fresh interpreter; fail if that loads a banned module."""
    code = textwrap.dedent(
        f"""
        import importlib
        import sys

        for name in {imports!r}:
            importlib.import_module(name)
        leaked = sorted(
            name
            for name in {forbidden!r}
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


def test_the_pure_instrument_modules_load_none_of_the_cockpit_or_the_database() -> None:
    _run_probe(_PURE_MODULES, _FORBIDDEN)


def test_the_cockpit_loads_no_agent_stack_repository_or_reader_module() -> None:
    _run_probe(("fund.tui.app", "fund.tui._views.instrument_view"), _COCKPIT_FORBIDDEN)


def test_the_views_and_the_instrument_view_load_no_sql_stack() -> None:
    _run_probe(("fund.tui.views", "fund.tui._views.instrument_view"), _VIEWS_FORBIDDEN)
