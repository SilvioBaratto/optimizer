"""``v`` on OPT and FRONT: the weights under the cursor, shown on RISK and PORT.

The shell runs under Textual's headless pilot over the database and store of the FRONT
tests, so each copy is made by the real optimisers and read by the real loaders.
"""

from __future__ import annotations

from typing import Any

import pytest
from _list_helpers import (
    COMPACT,
    FULL,
    OTHER,
    PID,
    TODAY,
    header,
    hold,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _closes
from test_tui_front import _drawn as _front_drawn
from test_tui_front import (
    front_env,  # noqa: F401
    shell_env,  # noqa: F401  (``front_env`` builds on it)
)
from textual.pilot import Pilot

from fund.analysis_types import AnalysisSource, OptCopy, Window
from fund.tui._views.analysis_view import AnalysisView
from fund.tui._views.opt import OptimiseView
from fund.tui.app import ShellApp

_HELD_NAME = "GRW1"
_FITTED = "Fitted on the history shown."
_CHOSEN = "● From OPT"
_CHIP = "From OPT"


@pytest.fixture
def copy_env(request):
    """The seeded database and store of the FRONT tests."""
    return request.getfixturevalue("front_env")


def _made(label: str = "Typed by hand") -> OptCopy:
    return OptCopy(
        {"GRW1": 0.5, "GRW2": 0.5},
        ("GRW1", "GRW2"),
        min(_closes(30, end=TODAY)),
        TODAY,
        label,
    )


def _chips(view: Any) -> str:
    return str(view.query_one("#analysis-chips").render())


def _figures(view: Any) -> str:
    return str(view.query_one("#analysis-figures").render())


async def _on_risk(app: ShellApp, pilot: Pilot, label: str) -> AnalysisView:
    """Wait until RISK says it shows the copy called ``label``."""
    await waited_until(
        pilot, lambda: app.workspace.active_key == "risk", "RISK in front"
    )
    view = app.workspace.view("risk")
    assert isinstance(view, AnalysisView)
    await shows(pilot, lambda: header(view), f"From OPT: {label}. {_FITTED}")
    return view


async def _rows_drawn(app: ShellApp, pilot: Pilot) -> OptimiseView:
    view = await open_view(app, "opt", pilot)
    assert isinstance(view, OptimiseView)

    def computed() -> bool:
        return view.body_shown and view.check_action("open_on_risk", ())

    await waited_until(pilot, computed, "the first line computed")
    return view


@pytest.mark.asyncio
async def test_v_on_a_row_of_opt_shows_its_weights_on_risk(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=FULL) as pilot:
        await _rows_drawn(app, pilot)

        await pilot.press("v")
        view = await _on_risk(app, pilot, "HRP")

        assert _CHOSEN in _chips(view)
        assert app.opt_copy.tickers == ("GRW1", "GRW2", "GRW3", "GRW4")
        assert sum(app.opt_copy.weights.values()) == pytest.approx(1.0)
        assert app.analysis_selection.source is AnalysisSource.OPT


@pytest.mark.asyncio
async def test_port_says_the_same_of_the_copy(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=FULL) as pilot:
        app.open_copy(_made())
        await _on_risk(app, pilot, "Typed by hand")

        view = await open_view(app, "port", pilot)
        await shows(pilot, lambda: header(view), f"From OPT: Typed by hand. {_FITTED}")

        assert _CHOSEN in _chips(view)


@pytest.mark.asyncio
async def test_v_on_front_shows_the_point_under_the_cursor(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _front_drawn(app, pilot)
        await pilot.press("right")

        await waited_until(
            pilot, lambda: view.check_action("open_on_risk", ()), "a point"
        )
        await pilot.press("v")

        await _on_risk(app, pilot, "frontier point 2, variance")


@pytest.mark.asyncio
async def test_a_copy_is_shown_over_the_whole_fitted_period(copy_env) -> None:
    app = shell(copy_env, PID)
    async with app.run_test(size=FULL) as pilot:
        app.choose_analysis(app.analysis_selection.with_window(Window.ONE_YEAR))

        app.open_copy(_made())
        view = await _on_risk(app, pilot, "Typed by hand")

        assert app.analysis_selection.window is Window.MAX
        assert f"Since {_made().start}" in header(view)
        assert view.check_action("leave_out", ()) is False


@pytest.mark.asyncio
async def test_a_second_copy_replaces_the_first(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=FULL) as pilot:
        app.open_copy(_made("first"))
        await _on_risk(app, pilot, "first")

        app.open_copy(_made("second"))

        await _on_risk(app, pilot, "second")


@pytest.mark.asyncio
async def test_a_new_portfolio_drops_the_copy(copy_env) -> None:
    hold(copy_env, _HELD_NAME, portfolio_id=OTHER)
    app = shell(copy_env, PID)
    async with app.run_test(size=FULL) as pilot:
        app.open_copy(_made())
        view = await _on_risk(app, pilot, "Typed by hand")

        app.focus_portfolio(OTHER)

        await shows(pilot, lambda: header(view), "Simulated")
        assert app.opt_copy is None
        assert app.analysis_selection.source is None
        assert _FITTED not in header(view)
        assert _CHIP not in _chips(view)


@pytest.mark.asyncio
async def test_the_lab_screens_do_not_offer_from_opt(copy_env) -> None:
    hold(copy_env, _HELD_NAME)
    app = shell(copy_env, PID)
    async with app.run_test(size=FULL) as pilot:
        app.open_copy(_made())
        await _on_risk(app, pilot, "Typed by hand")

        for key in ("list", "corr", "est", "views", "opt", "front"):
            view = await open_view(app, key, pilot)
            await shows(pilot, lambda view=view: _chips(view), "Holdings")
            assert _CHIP not in _chips(view), key


@pytest.mark.asyncio
async def test_the_own_weights_of_a_source_are_not_opened(copy_env) -> None:
    hold(copy_env, _HELD_NAME)
    app = shell(copy_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "opt", pilot)

        def table() -> str:
            if not view.body_shown:
                return ""
            return str(view.query_one("#pick-rows").render())

        await shows(pilot, table, "As held")

        assert view.check_action("open_on_risk", ()) is False
        await pilot.press("v")
        await pilot.pause()

        assert (app.opt_copy, app.workspace.active_key) == (None, "opt")


@pytest.mark.asyncio
async def test_without_a_portfolio_risk_shows_the_copy_at_80x24(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=COMPACT) as pilot:
        app.open_copy(_made())

        view = await _on_risk(app, pilot, "Typed by hand")

        await shows(pilot, lambda: _figures(view), "daily returns")
        assert "EUR" not in _figures(view)


@pytest.mark.asyncio
async def test_without_a_portfolio_port_does_not_speak_of_a_mandate(copy_env) -> None:
    app = shell(copy_env)
    async with app.run_test(size=FULL) as pilot:
        app.open_copy(_made())
        await _on_risk(app, pilot, "Typed by hand")

        view = await open_view(app, "port", pilot)

        await shows(pilot, lambda: _figures(view), "no portfolio, so no benchmark")
        assert "mandate" not in _figures(view)
