"""FRONT: the efficient frontier of a source's names, one curve at a time.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store, so the screen is driven through the
real reads, the real rows record and the real solvers. All of them run off the event
loop, so the tests wait for what they check; where an order matters a curve is held on a
gate until the test lets it go.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from _corr_helpers import DAYS, _closes, seeded
from _list_helpers import COMPACT, FULL, PID, TODAY, header, message, save, shell, shows
from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _listing, _run
from test_tui_workspace import shell_env  # noqa: F401  (``front_env``)
from textual.binding import Binding
from textual.pilot import Pilot
from textual.widgets import Input, OptionList, Static

from fund import lab_frontier, lab_opt_figures
from fund.opt_types import Curve, CurveKind, FrontierChoice, OptRow
from fund.tui._views import front_model
from fund.tui._views.front import FrontierView
from fund.tui._views.front_model import MEASURES
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView
from fund.tui.workspace import FUNCTIONS, Accepts, functions_by_group, get_function

_NAMES = ("GRW1", "GRW2", "GRW3", "GRW4")
_RECORD = (("workspace", "optimiser"), "rows")
_GATE_SECONDS = 8.0
_USUAL = [CurveKind.LIMITS, CurveKind.WITHOUT_LIMITS, CurveKind.HELD_OUT]
_BY_ESTIMATE = [CurveKind.SAMPLE, CurveKind.LEDOIT_WOLF, CurveKind.EW]
_ROWS = 4
_CHART_ROWS = 8


def _grow(env: Any) -> None:
    """Add four listings that rise, each faster and wilder than the one before.

    The shared listings fall, so no frontier can be drawn over them.
    """
    draws = np.random.default_rng(11)
    with env.get_session() as session:
        for at, name in enumerate(_NAMES):
            noise = draws.normal(0.0, 0.006 + 0.003 * at, DAYS)
            _listing(session, name, _closes(noise - noise.mean() + 0.001 * (at + 1)))
        session.commit()


@pytest.fixture
def front_env(request) -> Any:
    """Rising listings in one saved list, beside the shared listings and portfolios."""
    env = seeded(request.getfixturevalue("shell_env"))
    _grow(env)
    save(env, "mix", *_NAMES)
    return env


class _Curves:
    """Record every curve computed, and hold or break one when a test says so."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        gated: bool = False,
        broken: CurveKind | None = None,
    ) -> None:
        self.asked: list[tuple[CurveKind, str]] = []
        self._gate = threading.Semaphore(0) if gated else None
        self._broken = broken
        self._real = lab_frontier.curve
        monkeypatch.setattr(lab_frontier, "curve", self._curve)

    @property
    def kinds(self) -> list[CurveKind]:
        return [kind for kind, _ in self.asked]

    def release(self, curves: int = 1) -> None:
        assert self._gate is not None
        self._gate.release(curves)

    def _curve(self, kind: CurveKind, inputs: Any, choice: FrontierChoice) -> Curve:
        self.asked.append((kind, choice.risk_measure))
        if self._gate is not None:
            self._gate.acquire(timeout=_GATE_SECONDS)
        if kind is self._broken:
            raise RuntimeError("driver words that must not reach the screen")
        return self._real(kind, inputs, choice)


def _count_rows(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    computed: list[str] = []
    real = lab_opt_figures.row_result

    def row_result(row: OptRow, inputs: Any, *, barred: frozenset[str]) -> Any:
        computed.append(row.label)
        return real(row, inputs, barred=barred)

    monkeypatch.setattr(lab_opt_figures, "row_result", row_result)
    return computed


def _shown(view: FrontierView, selector: str) -> str:
    widget = view.query_one(selector, Static)
    return str(widget.render()) if widget.display and view.body_shown else ""


def _figures(view: FrontierView) -> str:
    return _shown(view, "#analysis-figures")


def _legend(view: FrontierView) -> str:
    return _shown(view, "#front-legend")


def _settings(view: FrontierView) -> str:
    return _shown(view, "#front-settings")


def _point(view: FrontierView) -> str:
    found = (line for line in _figures(view).splitlines() if line.startswith("Point "))
    return next(found, "")


def _settled(view: FrontierView) -> bool:
    return view.body_shown and "computing" not in _legend(view) + _figures(view)


async def _open(app: ShellApp, pilot: Pilot) -> FrontierView:
    view = await open_view(app, "front", pilot)
    assert isinstance(view, FrontierView)
    return view


async def _drawn(app: ShellApp, pilot: Pilot) -> FrontierView:
    """Open FRONT and wait until every curve and row shown is computed."""
    view = await _open(app, pilot)
    await waited_until(pilot, lambda: _settled(view), "every curve and row")
    return view


def _frontier_record(env: Any) -> dict[str, Any]:
    item = env.persistence.store.get(*_RECORD)
    return {} if item is None else item.value["frontier"]


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_front_is_in_the_analytics_menu(front_env) -> None:
    assert len(FUNCTIONS) == 38
    codes = [spec.code for spec in functions_by_group()["Analytics"]]
    assert codes == ["RISK", "PORT", "LIST", "CORR", "EST", "VIEWS", "OPT", "FRONT"]
    spec = get_function("front")
    assert (spec.title, spec.accepts, spec.singleton) == (
        "Frontier",
        Accepts.NONE,
        True,
    )
    hints = [chip.key_hint for chip in spec.actions]
    shared = ["s", "w", "l", "x", "X", "r"]
    assert hints == [*shared, "←", "→", "z", "c", "j", "h", "m", "v"]

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "front", pilot), FrontierView)


def test_no_front_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }
    keys = {
        key
        for klass in FrontierView.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }

    assert {"left", "right", "z", "c", "j", "h", "m", "x", "X", "l", "s", "w"} <= keys
    assert keys & app_keys == {"r"}


# --- what is computed, and in which order ---------------------------------------


@pytest.mark.asyncio
async def test_the_main_curve_comes_first_and_each_curve_is_named(
    front_env, monkeypatch
) -> None:
    curves = _Curves(monkeypatch, gated=True)
    rows = _count_rows(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await waited_until(
            pilot, lambda: curves.kinds == [CurveKind.LIMITS], "the main curve"
        )
        assert "M ● your limits, computing…" in _legend(view)
        assert rows == []

        curves.release(8)
        await waited_until(pilot, lambda: _settled(view), "every curve and row")

        assert curves.kinds == _USUAL
        assert len(rows) == _ROWS
        legend = _legend(view)
        assert "M ● your limits" in legend and "W ● without limits" in legend
        assert "H ● held out (last 2 months)" in legend
        assert _point(view).startswith("Point 1 of ")
        assert "Risk measure: variance" in _settings(view)
        assert "1-4 rows" in _figures(view) and "• a name" in _figures(view)
        assert header(view).startswith("Since ")


@pytest.mark.asyncio
async def test_m_and_j_add_and_take_off_curves_without_computing_twice(
    front_env, monkeypatch
) -> None:
    curves = _Curves(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        await pilot.press("m")
        await waited_until(
            pilot,
            lambda: len(curves.asked) == 6 and _settled(view),
            "the curves by estimate",
        )
        assert curves.kinds == [*_USUAL, *_BY_ESTIMATE]
        assert "E ● exponentially weighted" in _legend(view)

        await pilot.press("j")
        await waited_until(
            pilot, lambda: "without limits" not in _legend(view), "one curve fewer"
        )
        await pilot.press("j")
        await shows(pilot, lambda: _legend(view), "without limits")
        await waited_until(pilot, lambda: _settled(view), "the screen at rest")

        assert len(curves.asked) == 6


@pytest.mark.asyncio
async def test_a_curve_switched_off_while_it_computes_can_come_back(
    front_env, monkeypatch
) -> None:
    curves = _Curves(monkeypatch, gated=True)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        curves.release(2)
        await waited_until(pilot, lambda: curves.kinds == _USUAL, "the held-out curve")

        await pilot.press("h")
        await waited_until(
            pilot, lambda: "held out" not in _legend(view), "the curve taken off"
        )
        curves.release(8)
        await waited_until(pilot, lambda: _settled(view), "the rows")
        await pilot.press("h")
        await waited_until(
            pilot,
            lambda: "H ● held out" in _legend(view) and _settled(view),
            "the curve again",
        )


@pytest.mark.asyncio
async def test_rows_computed_on_opt_are_not_computed_again(
    front_env, monkeypatch
) -> None:
    rows = _count_rows(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        await open_view(app, "opt", pilot)
        await waited_until(
            pilot, lambda: len(app.row_results) == _ROWS, "the rows of OPT"
        )

        view = await _drawn(app, pilot)

        assert len(rows) == _ROWS
        assert "1-4 rows" in _figures(view)


@pytest.mark.asyncio
async def test_a_poll_tick_computes_nothing_new(front_env, monkeypatch) -> None:
    curves = _Curves(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        for _ in range(3):
            view.refresh_view()
            await pilot.pause()

        assert curves.kinds == _USUAL


@pytest.mark.asyncio
async def test_reload_computes_curves_and_rows_again(front_env, monkeypatch) -> None:
    curves = _Curves(monkeypatch)
    rows = _count_rows(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        await pilot.press("r")
        await waited_until(
            pilot,
            lambda: len(curves.asked) == 6 and len(rows) == 8 and _settled(view),
            "everything again",
        )


@pytest.mark.asyncio
async def test_a_failed_curve_does_not_stop_the_next(front_env, monkeypatch) -> None:
    curves = _Curves(monkeypatch, broken=CurveKind.WITHOUT_LIMITS)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert curves.kinds == _USUAL
        assert "W without limits: This curve could not be computed." in _figures(view)
        assert "without limits, not drawn" in _legend(view)
        assert "driver words" not in _figures(view) + message(view)
        assert message(view) == ""


@pytest.mark.asyncio
async def test_a_greyed_curve_is_not_computed(front_env, monkeypatch) -> None:
    monkeypatch.setattr(front_model, "_MOST_ON_A_COVARIANCE_MEASURE", 3)
    curves = _Curves(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert curves.asked == []
        assert "above 3 names; there are 4." in _figures(view)
        assert "your limits, not drawn" in _legend(view)
        assert "1-4 rows" in _figures(view)
        assert _point(view) == ""


@pytest.mark.asyncio
async def test_points_are_drawn_without_a_frontier(front_env, monkeypatch) -> None:
    reason = "No name is expected to gain, so there is no frontier."
    monkeypatch.setattr(
        lab_frontier, "curve", lambda kind, inputs, choice: Curve(kind, (), reason)
    )

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert reason in _figures(view)
        assert "1-4 rows" in _figures(view) and "• a name" in _figures(view)
        chart = view.query_one("#front-chart", ChartView)
        glyphs = [series.glyph for series in chart.controller.spec.panes[0].series]
        assert {"•", "1", "4"} <= set(glyphs)


# --- the cursor -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_arrows_walk_the_curve_and_the_chart_takes_no_focus(
    front_env,
) -> None:
    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        assert view.query_one("#front-chart", ChartView).can_focus is False

        await pilot.press("right")
        await shows(pilot, lambda: _point(view), "Point 2 of ")
        await pilot.press("left", "left")
        await shows(pilot, lambda: _point(view), "Point 1 of ")


@pytest.mark.asyncio
async def test_a_click_on_the_chart_picks_the_nearest_point(front_env) -> None:
    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        count = _point(view).split(" · ")[0].split()[-1]
        chart = view.query_one("#front-chart", ChartView)

        # The far right is riskier than any portfolio of the curve.
        await pilot.click("#front-chart", offset=(chart.size.width - 2, 4))
        await shows(pilot, lambda: _point(view), f"Point {count} of {count}")


# --- the choices that are saved -------------------------------------------------


async def _choose_cvar(app, pilot, view) -> None:
    """Pick CVaR from the measures and wait for the curves drawn with it."""
    await pilot.press("z")
    await waited_until(
        pilot, lambda: bool(app.screen.query("#opt-choices")), "the measures"
    )
    choices = app.screen.query_one("#opt-choices", OptionList)
    assert choices.option_count == len(MEASURES)
    choices.highlighted = MEASURES.index("cvar")
    await pilot.press("enter")
    await waited_until(
        pilot, lambda: "CVaR" in _settings(view) and _settled(view), "the new measure"
    )


async def _type_cap_of_40(app, pilot, view) -> None:
    """Type a cap in the limits form and wait for the curves drawn with it."""
    await pilot.press("c")
    await waited_until(
        pilot, lambda: bool(app.screen.query("#opt-field-cap")), "the limits"
    )
    assert not app.screen.query("#opt-label")
    assert not app.screen.query("#opt-field-objective")
    app.screen.query_one("#opt-field-cap", Input).value = "40"
    await pilot.press("enter")
    await waited_until(
        pilot, lambda: "cap 40%" in _settings(view) and _settled(view), "the new limit"
    )


@pytest.mark.asyncio
async def test_measure_and_limits_are_saved(front_env, monkeypatch) -> None:
    curves = _Curves(monkeypatch)
    rows = _count_rows(monkeypatch)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        await _choose_cvar(app, pilot, view)
        assert _frontier_record(front_env) == {"risk_measure": "cvar", "limits": []}
        assert curves.kinds == [*_USUAL, *_USUAL]
        assert "CVaR 95%" in _point(view)

        await _type_cap_of_40(app, pilot, view)
        saved = _frontier_record(front_env)
        assert saved == {"risk_measure": "cvar", "limits": [["cap", 0.4]]}
        # Neither the curve without limits nor any row takes the frontier's limits.
        assert curves.kinds[6:] == [CurveKind.LIMITS, CurveKind.HELD_OUT]
        assert len(rows) == _ROWS


@pytest.mark.asyncio
async def test_a_late_answer_for_an_old_measure_is_dropped(
    front_env, monkeypatch
) -> None:
    curves = _Curves(monkeypatch, gated=True)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await waited_until(pilot, lambda: len(curves.asked) == 1, "the main curve")

        app.change_rows(
            lambda saved: replace(saved, frontier=FrontierChoice("semi_variance"))
        )
        await waited_until(pilot, lambda: len(curves.asked) == 2, "the new curve")
        curves.release(8)
        await waited_until(pilot, lambda: _settled(view), "every curve and row")

        assert "semi-deviation" in _point(view)
        measures = [measure for _, measure in curves.asked]
        assert measures == ["variance", *["semi_variance"] * 3]


@pytest.mark.asyncio
async def test_an_unreadable_record_is_said(front_env) -> None:
    front_env.persistence.store.put(*_RECORD, {"version": 99}, index=False)

    app = shell(front_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert "cannot be read" in message(view)
        assert "rows" not in _figures(view)
        assert view.check_action("choose_measure", ()) is False
        assert view.check_action("change_limits", ()) is False
        assert front_env.persistence.store.get(*_RECORD).value == {"version": 99}


# --- what it shows --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_candidate_says_how_many_names_its_run_had(front_env) -> None:
    with front_env.get_session() as session:
        _run(session, PID, TODAY, {"BNK1": 0.6, "TEC1": 0.4, "UTL1": 0.0})
        session.commit()

    app = shell(front_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert "from 3 names of the run" in header(view)
        assert "N as held" in _figures(view)


@pytest.mark.asyncio
async def test_80x24_fits(front_env) -> None:
    app = shell(front_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _drawn(app, pilot)
        chart = view.query_one("#front-chart", ChartView)
        await waited_until(
            pilot, lambda: chart.size.height >= _CHART_ROWS, "the chart's rows"
        )

        for selector in ("#front-settings", "#front-legend", "#analysis-figures"):
            widget = view.query_one(selector, Static)
            lines = str(widget.render()).splitlines()
            assert lines
            assert max(len(line.rstrip()) for line in lines) <= widget.size.width
        scroll = view.query_one("#front-scroll")
        assert scroll.region.bottom <= COMPACT[1]
        assert chart.size.width == scroll.scrollable_content_region.width

        await pilot.press("end")
        await waited_until(
            pilot, lambda: scroll.scroll_y == scroll.max_scroll_y, "the end"
        )
