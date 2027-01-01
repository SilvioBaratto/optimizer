"""EST: each name's return and volatility under each estimation method.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store holding the lists, so the screen is
driven through the real reads and the real computation. Both run on worker threads, so
the tests wait for what they check.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest
from _corr_helpers import TWELVE, seeded
from _list_helpers import (
    COMPACT,
    FULL,
    PID,
    TODAY,
    chips,
    header,
    hold,
    message,
    save,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _closes, _listing, _run
from test_observe_lab import _record_constraints
from test_tui_workspace import shell_env  # noqa: F401  (``est_env``)
from textual.binding import Binding
from textual.pilot import Pilot
from textual.screen import Screen
from textual.widgets import Button, Checkbox, Static

from fund import lab_estimates
from fund.tui._views import est_model
from fund.tui._views.est import EstimatesView
from fund.tui._views.est_dialogs import ChooseMethodsScreen
from fund.tui.app import ShellApp
from fund.tui.workspace import Accepts, functions_by_group, get_function

_THREE = ("BNK1", "BNK2", "TEC1")
_EQUAL = "Equilibrium returns use equal weights: a list has none."


@pytest.fixture
def est_env(request) -> Any:
    """Listings in three sectors, and two portfolios with a mandate."""
    return seeded(request.getfixturevalue("shell_env"))


def _methods(view: EstimatesView) -> str:
    """The method chips, with the legend and why a method is greyed."""
    return str(view.query_one("#est-methods", Static).render())


def _figures(view: EstimatesView) -> str:
    """The notes and tables on screen, or nothing while the body is hidden."""
    if not view.body_shown:
        return ""
    return str(view.query_one("#analysis-figures", Static).render())


def _line(view: EstimatesView, head: str) -> list[str]:
    """The words of the first line of the tables that starts with ``head``."""
    found = (row for row in _figures(view).splitlines() if row.startswith(head))
    return next(found, "").split()


def _columns(view: EstimatesView, head: str) -> list[str]:
    """The headings of the table headed ``head``."""
    return _line(view, head)[3:]


async def _drawn(app: ShellApp, pilot: Pilot, ticker: str) -> EstimatesView:
    """Open EST and wait until the tables name ``ticker``."""
    view = await open_view(app, "est", pilot)
    assert isinstance(view, EstimatesView)
    await shows(pilot, lambda: _figures(view), ticker)
    return view


async def _click_method(pilot: Pilot, view: EstimatesView, label: str) -> None:
    """Click the chip of a risk method."""
    rows = _methods(view).splitlines()
    first = next(at for at, row in enumerate(rows) if row.startswith("Risk:"))
    at = next(at for at in range(first, len(rows)) if label in rows[at])
    widget = view.query_one("#est-methods", Static)
    await pilot.click(widget, offset=(rows[at].index(label), at))


async def _chooser(app: ShellApp, pilot: Pilot) -> Screen[Any]:
    """Press ``m`` and wait until the chooser is laid out."""

    def laid_out() -> bool:
        screen = app.screen
        if not isinstance(screen, ChooseMethodsScreen):
            return False
        found = screen.query("#methods-apply")
        return bool(found) and found.first().region.height > 0

    await pilot.press("m")
    await waited_until(pilot, laid_out, "the chooser")
    return app.screen


async def _click_equilibrium(pilot: Pilot, view: EstimatesView) -> None:
    """Click the chip of the equilibrium returns."""
    row = _methods(view).splitlines()[0]
    widget = view.query_one("#est-methods", Static)
    await pilot.click(widget, offset=(row.index("equilibrium"), 0))


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_est_is_in_the_analytics_menu(est_env) -> None:
    analytics = functions_by_group()["Analytics"]
    assert [spec.code for spec in analytics] == [
        "RISK",
        "PORT",
        "LIST",
        "CORR",
        "EST",
        "VIEWS",
        "OPT",
        "FRONT",
    ]
    spec = get_function("est")
    assert (spec.title, spec.accepts, spec.singleton) == (
        "Estimates",
        Accepts.NONE,
        True,
    )
    hints = [chip.key_hint for chip in spec.actions]
    assert hints == ["s", "w", "l", "x", "X", "r", "m"]

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "est", pilot), EstimatesView)


def test_no_est_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }
    keys = {
        key
        for klass in EstimatesView.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }

    assert {"m", "x", "X", "l", "s", "w"} <= keys
    assert keys & app_keys == {"r"}


# --- what it shows --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_list_opens_with_the_default_methods(est_env) -> None:
    save(est_env, "mix", *_THREE)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*", "EW"]
        assert _columns(view, "Return") == ["sample*"]
        assert len(_line(view, "BNK1")) == 4
        assert _line(view, "Average")[:2] == ["Average", "correlation"]
        # A list has no weights, so no portfolio line.
        assert _line(view, "Portfolio") == []
        methods = _methods(view)
        assert "● sample*" in methods
        assert "● Ledoit-Wolf*" in methods
        assert "● EW" in methods
        assert "  OAS" in methods
        assert "● OAS" not in methods
        assert "* the default" in methods
        assert "● List: mix" in chips(view)
        assert header(view).startswith("Since ")


@pytest.mark.asyncio
async def test_the_candidates_methods_are_marked(est_env) -> None:
    with est_env.get_session() as session:
        _run(session, PID, TODAY, {"BNK1": 0.6, "TEC1": 0.4})
        _record_constraints(session, PID, {"moments_estimator": "empirical"})
        session.commit()

    app = shell(est_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        assert "Candidate of the run decided" in header(view)
        assert _columns(view, "Volatility") == ["sample*", "Ledoit-Wolf", "EW"]
        assert _columns(view, "Return") == ["sample*"]
        assert "* used by this run's candidates" in _methods(view)
        assert "● sample*" in _methods(view).split("Risk:")[1]
        # A candidate has weights, so the portfolio has its own line in each table.
        assert _figures(view).count("\nPortfolio") == 2


@pytest.mark.asyncio
async def test_holdings_have_portfolio_rows_and_keep_the_default_mark(est_env) -> None:
    hold(est_env, "BNK1")

    app = shell(est_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "BNK1")

        assert _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*", "EW"]
        assert _figures(view).count("\nPortfolio") == 2
        assert "* the default" in _methods(view)

        # The holdings have weights of their own for the equilibrium returns.
        await _click_equilibrium(pilot, view)
        await waited_until(
            pilot,
            lambda: _columns(view, "Return") == ["sample*", "equilibrium"],
            "an equilibrium column",
        )
        assert _EQUAL not in _figures(view)


@pytest.mark.asyncio
async def test_a_failed_method_shows_why_in_its_column(est_env) -> None:
    with est_env.get_session() as session:
        _listing(session, "SHRT", _closes(31, end=TODAY))
        session.commit()
    save(est_env, "short", "BNK1", "SHRT")

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "SHRT")

        assert _line(view, "BNK1")[-2:] == ["needs", "40"]
        assert "EW: Needs 40 shared days." in _figures(view)
        assert "Could not be computed" not in _figures(view)


@pytest.mark.asyncio
async def test_switching_a_method_off_drops_its_column(est_env) -> None:
    save(est_env, "mix", *_THREE)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        await _click_method(pilot, view, "EW")
        await waited_until(
            pilot,
            lambda: _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*"],
            "the EW column gone",
        )
        assert "● EW" not in _methods(view)

        await _click_method(pilot, view, "OAS")
        await waited_until(
            pilot,
            lambda: _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*", "OAS"],
            "an OAS column",
        )
        assert "● OAS" in _methods(view)


@pytest.mark.asyncio
async def test_the_chooser_switches_methods(est_env) -> None:
    save(est_env, "mix", *_THREE)

    app = shell(est_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        screen = await _chooser(app, pilot)
        assert screen.query_one("#risk-ew", Checkbox).value
        assert not screen.query_one("#risk-oas", Checkbox).value
        # Everything is on screen at 80 by 24, the buttons included.
        apply = screen.query_one("#methods-apply", Button)
        assert apply.region.bottom <= COMPACT[1]
        assert screen.query_one("#risk-detone", Checkbox).region.height == 1
        await pilot.click("#risk-ew")
        await pilot.click("#return-shrunk")
        await pilot.click("#methods-apply")

        await waited_until(
            pilot,
            lambda: _columns(view, "Return") == ["sample*", "shrunk"],
            "the shrunk column",
        )
        assert _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*"]

        await _chooser(app, pilot)
        await pilot.click("#risk-oas")
        await pilot.press("escape")
        await waited_until(
            pilot, lambda: not isinstance(app.screen, ChooseMethodsScreen), "closed"
        )
        assert _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*"]


@pytest.mark.asyncio
async def test_equilibrium_on_a_list_is_labelled_equal_weights(est_env) -> None:
    save(est_env, "mix", *_THREE)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        assert _EQUAL not in _figures(view)

        await _click_equilibrium(pilot, view)

        await shows(pilot, lambda: _figures(view), _EQUAL)
        assert _columns(view, "Return") == ["sample*", "equilibrium"]


@pytest.mark.asyncio
async def test_a_slow_method_is_greyed_above_its_size(est_env, monkeypatch) -> None:
    monkeypatch.setattr(est_model, "SLOW_LIMITS", {"graphical_lasso_cv": 3})
    save(est_env, "few", *_THREE)
    save(est_env, "many", *TWELVE)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        await _click_method(pilot, view, "graphical lasso")
        await waited_until(
            pilot,
            lambda: "graphical lasso" in " ".join(_columns(view, "Volatility")),
            "its column",
        )

        app.choose_lab(app.lab_selection.with_list("many"))
        await shows(pilot, lambda: _figures(view), "UTL4")

        assert "⊘ graphical lasso: too slow above 3 names" in _methods(view)
        assert "graphical" not in _columns(view, "Volatility")
        screen = await _chooser(app, pilot)
        assert screen.query_one("#risk-graphical_lasso_cv", Checkbox).disabled
        await pilot.click("#methods-apply")

        # Greyed, not forgotten: it is back with the smaller list.
        app.choose_lab(app.lab_selection.with_list("few"))
        await waited_until(
            pilot,
            lambda: "graphical lasso" in " ".join(_columns(view, "Volatility")),
            "its column again",
        )


@pytest.mark.asyncio
async def test_no_method_switched_on_says_so(est_env) -> None:
    save(est_env, "mix", *_THREE)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        await _chooser(app, pilot)
        for box in ("#return-empirical", "#risk-empirical", "#risk-ledoit_wolf"):
            await pilot.click(box)
        await pilot.click("#risk-ew")
        await pilot.click("#methods-apply")

        await shows(pilot, lambda: message(view), "press m to choose")
        assert not view.body_shown


# --- when it computes -------------------------------------------------------------


class _Computations:
    """Counts the computations and holds each one until it is let go."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.threads: list[int] = []
        self.gate = threading.Event()
        self.gate.set()
        real = lab_estimates.book_estimates

        def counting(*args: Any, **kwargs: Any) -> Any:
            self.threads.append(threading.get_ident())
            assert self.gate.wait(30)
            return real(*args, **kwargs)

        monkeypatch.setattr(lab_estimates, "book_estimates", counting)


@pytest.mark.asyncio
async def test_it_computes_off_the_loop_and_only_when_an_input_changes(
    est_env, monkeypatch
) -> None:
    save(est_env, "mix", *_THREE)
    computations = _Computations(monkeypatch)

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")
        assert len(computations.threads) == 1
        assert computations.threads[0] != threading.get_ident()
        for _ in range(3):
            app._poll()
            await pilot.pause()
        await app.workers.wait_for_complete()
        assert len(computations.threads) == 1

        await _click_method(pilot, view, "EW")
        await waited_until(
            pilot,
            lambda: _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*"],
            "without EW",
        )
        assert len(computations.threads) == 2

        # What was worked out already is not worked out again.
        await _click_method(pilot, view, "EW")
        await waited_until(
            pilot,
            lambda: _columns(view, "Volatility") == ["sample", "Ledoit-Wolf*", "EW"],
            "with EW again",
        )
        assert len(computations.threads) == 2


@pytest.mark.asyncio
async def test_it_says_what_it_is_doing(est_env, monkeypatch) -> None:
    save(est_env, "mix", *_THREE)
    computations = _Computations(monkeypatch)
    computations.gate.clear()

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "est", pilot)
        assert isinstance(view, EstimatesView)

        working = "calculating the estimates of 3 names under 4 methods…"
        await shows(pilot, lambda: message(view), working)
        assert not view.body_shown
        # The methods stay to be read and switched while it computes.
        assert "● Ledoit-Wolf*" in _methods(view)

        computations.gate.set()
        await shows(pilot, lambda: _figures(view), "TEC1")


# --- what it shares ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_leaving_out_the_name_that_limits_the_history(est_env) -> None:
    save(est_env, "young", *_THREE, "YNG")

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "est", pilot)
        assert isinstance(view, EstimatesView)
        await shows(pilot, lambda: message(view), "fewer than 20 shared days")
        assert "limited by YNG" in header(view)

        await pilot.click(view.query_one("#analysis-leave", Button))

        await shows(pilot, lambda: _figures(view), "TEC1")
        assert "Without YNG: not your full list" in header(view)
        assert app.lab_selection.dropped == {"YNG"}
        assert _line(view, "YNG") == []


@pytest.mark.asyncio
async def test_the_source_and_window_are_those_of_the_list_screens(est_env) -> None:
    save(est_env, "mix", *_THREE)
    save(est_env, "other", "UTL1", "UTL2")

    app = shell(est_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot, "TEC1")

        await pilot.press("w")
        app.choose_lab(app.lab_selection.with_list("other"))

        await shows(pilot, lambda: _figures(view), "UTL2")
        assert app.lab_selection.window.value == "1y"
        assert _line(view, "TEC1") == []
