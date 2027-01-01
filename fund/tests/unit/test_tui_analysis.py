"""RISK and PORT: the frame both screens share.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories, so each screen is driven through the real reads and the real
computation. The figures themselves are pinned by ``test_observe_analysis.py`` and the
measure tests; here the question is what reaches the screen, when it is read and
computed, and what the two screens share. Reads run on worker threads, so the tests
wait for what they check.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import threading
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import pandas as pd
import pytest
from _workspace_helpers import open_view, scrolled_until, waited_until
from sqlalchemy.exc import OperationalError
from test_observe_analysis import (
    _book_of,
    _candidate,
    _closes,
    _listing,
    _mandate,
    _navs,
    _run,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``analysis_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button, Select, Static

from fund import observe_analysis
from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import (
    Analysis,
    AnalysisSource,
    BenchmarkNote,
    Book,
    Period,
    SourceNote,
    SourceOption,
    Window,
)
from fund.performance import FxCoverageError
from fund.tui._views.analysis_model import (
    AnalysisSelection,
    benchmark_sentence,
    header_lines,
    next_source,
    next_window,
    resolve_source,
    source_note_line,
)
from fund.tui._views.analysis_view import AnalysisView
from fund.tui._views.port import PortView
from fund.tui._views.risk import RiskView
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView
from fund.tui.workspace import (
    FUNCTIONS,
    Accepts,
    Arrangement,
    functions_by_group,
    get_function,
)
from fund.tui.workspace.chips import ChipButton

_PID = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
_OTHER = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000002")
_TODAY = dt.date.today()
_FULL = (188, 48)
_COMPACT = (80, 24)
_LONG_DAYS = 400
_YOUNG_DAYS = 40
_HELD = {"AAA": 600.0, "NEWF": 200.0}
_PROPOSED = {"AAA": 0.6, "NEWF": 0.4}
_CALCULATING = "calculating"
_FIGURES = "daily returns"


@pytest.fixture
def analysis_env(request):
    """Two portfolios with a mandate over one long and two young price histories."""
    env = request.getfixturevalue("shell_env")
    _add_histories(env)
    return env


def _add_histories(env: Any, *, end: dt.date = _TODAY, young: int = 40) -> None:
    with env.get_session() as session:
        _listing(session, "AAA", _closes(_LONG_DAYS, end=end))
        _listing(session, "NEWF", _closes(young, end=end))
        _listing(session, "NEWG", _closes(young, end=end))
        _mandate(session, _PID)
        _mandate(session, _OTHER)
        session.commit()


def _hold(
    env: Any,
    lines: Mapping[str, float] = _HELD,
    *,
    portfolio_id: uuid.UUID = _PID,
    end: dt.date = _TODAY,
) -> None:
    filled = min(_closes(5, end=end))
    with env.get_session() as session:
        _book_of(session, portfolio_id, lines, filled=filled)
        session.commit()


def _propose(
    env: Any, weights: Mapping[str, float] = _PROPOSED, **overrides: Any
) -> None:
    with env.get_session() as session:
        _run(session, _PID, _TODAY, weights, **overrides)
        session.commit()


def _shell(env: Any, portfolio_id: uuid.UUID | None = _PID) -> ShellApp:
    return _make_shell(env, portfolio_id=portfolio_id)


def _text(view: AnalysisView, selector: str) -> str:
    widget = view.query_one(selector, Static)
    return str(widget.render()) if widget.display else ""


def _chips(view: AnalysisView) -> str:
    return _text(view, "#analysis-chips")


def _header(view: AnalysisView) -> str:
    return _text(view, "#analysis-header")


def _message(view: AnalysisView) -> str:
    return _text(view, "#analysis-message")


def _body(view: AnalysisView) -> str:
    body = view.query_one("#analysis-body")
    return str(body.query_one(Static).render()) if body.display else ""


def _on_screen(app: ShellApp) -> str:
    return "\n".join(_screen_lines(app))


async def _shows(pilot: Pilot, read: Callable[[], str], words: str) -> None:
    await waited_until(pilot, lambda: words in read(), repr(words))


async def _open(app: ShellApp, pilot: Pilot, key: str = "risk") -> AnalysisView:
    view = await open_view(app, key, pilot)
    assert isinstance(view, AnalysisView)
    return view


async def _ready(app: ShellApp, pilot: Pilot, key: str = "risk") -> AnalysisView:
    """Open a screen and wait until its figures are drawn."""
    view = await _open(app, pilot, key)
    await _shows(pilot, lambda: _body(view), _FIGURES)
    return view


class _Calls:
    """Counts the reads and computations, and notes which thread and session ran."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.counts = {"analysis_sources": 0, "analysis_book": 0, "analysis_figures": 0}
        self.threads: set[int] = set()
        self.sessions: list[Any] = []
        for name in self.counts:
            monkeypatch.setattr(observe_analysis, name, self._counting(name))

    def _counting(self, name: str) -> Callable[..., Any]:
        real = getattr(observe_analysis, name)

        def run(*args: Any, **kwargs: Any) -> Any:
            self.counts[name] += 1
            self.threads.add(threading.get_ident())
            if name != "analysis_figures":
                self.sessions.append(args[0])
            return real(*args, **kwargs)

        return run

    @property
    def reads(self) -> tuple[int, int]:
        return self.counts["analysis_sources"], self.counts["analysis_book"]


def _raising(error: Exception) -> Callable[..., Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fail


# --- the menu -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_both_screens_are_in_the_analytics_menu(analysis_env) -> None:
    assert len(FUNCTIONS) == 38
    # The group also holds LIST, CORR, EST, VIEWS, OPT and FRONT, which are not these
    # two.
    analytics = functions_by_group()["Analytics"][:2]
    assert [(spec.code, spec.title) for spec in analytics] == [
        ("RISK", "Risk"),
        ("PORT", "Portfolio analytics"),
    ]
    shared = ["s", "w", "x", "X", "r"]
    for spec, own in zip(analytics, (["m"], ["m", "c", "h"]), strict=True):
        assert (spec.accepts, spec.singleton) == (Accepts.NONE, True)
        assert [chip.key_hint for chip in spec.actions] == [*shared, *own]
    assert FUNCTIONS[-1] is get_function("table")

    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        assert isinstance(await open_view(app, "risk", pilot), RiskView)
        assert isinstance(await open_view(app, "port", pilot), PortView)


# --- states -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["risk", "port"])
async def test_no_portfolio_says_so(analysis_env, key: str) -> None:
    app = _shell(analysis_env, None)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot, key)

        await _shows(pilot, lambda: _message(view), "no portfolio focused")
        assert (_chips(view), _header(view), _body(view)) == ("", "", "")


@pytest.mark.asyncio
async def test_no_holdings_and_no_run_says_so(analysis_env) -> None:
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await _shows(pilot, lambda: _message(view), "nothing to analyse")
        assert "Holdings: nothing held" in _message(view)
        assert "no recent run stores candidates" in _message(view)
        assert "⊘ Holdings" in _chips(view)
        assert "● Holdings" not in _chips(view)
        assert _body(view) == ""


@pytest.mark.asyncio
async def test_a_failed_read_is_one_sentence_without_its_cause(
    analysis_env, monkeypatch
) -> None:
    error = OperationalError(
        "SELECT * FROM paper_orders WHERE token = :p",
        {"p": "hunter2"},
        Exception("could not connect to db.internal"),
    )
    monkeypatch.setattr(observe_analysis, "analysis_sources", _raising(error))
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await _shows(pilot, lambda: _message(view), "could not read")
        painted = _on_screen(app)
        for secret in ("hunter2", "db.internal", "OperationalError", "SELECT"):
            assert secret not in painted


@pytest.mark.asyncio
async def test_an_unconvertible_currency_is_one_sentence(
    analysis_env, monkeypatch, caplog
) -> None:
    _hold(analysis_env)
    error = FxCoverageError("no rate for hunter2")
    monkeypatch.setattr(observe_analysis, "analysis_book", _raising(error))
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await _shows(pilot, lambda: _message(view), "cannot be converted")
        assert "● Holdings" in _chips(view)
        assert "hunter2" not in _on_screen(app)
    # The screen hides the cause, so the log has to keep it.
    assert any(
        record.levelno == logging.WARNING
        and record.exc_info is not None
        and record.exc_info[1] is error
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_a_failed_computation_is_one_sentence_until_reload(
    analysis_env, monkeypatch
) -> None:
    _hold(analysis_env)
    real = observe_analysis.analysis_figures
    error = ValueError("hunter2")
    monkeypatch.setattr(observe_analysis, "analysis_figures", _raising(error))
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, lambda: _message(view), "could not work out the figures")
        assert "hunter2" not in _on_screen(app)

        monkeypatch.setattr(observe_analysis, "analysis_figures", real)
        await pilot.press("r")
        await _shows(pilot, lambda: _body(view), _FIGURES)
        assert _message(view) == ""


@pytest.mark.asyncio
async def test_holdings_first_else_the_first_available_candidate(
    analysis_env,
) -> None:
    _propose(analysis_env, hrp=_candidate("hrp", {}, breach="solver_failed"))
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, lambda: _chips(view), "● Mean-risk")
        assert "⊘ Holdings" in _chips(view)
        assert "⊘ HRP" in _chips(view)
        assert "HRP: no weights (solver_failed)" in _text(view, "#analysis-notes")

        _hold(analysis_env)
        await pilot.press("r")
        await _shows(pilot, lambda: _chips(view), "● Holdings")


@pytest.mark.asyncio
async def test_the_header_says_simulated_and_names_the_limiter(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        header = _header(view)
        assert "Simulated" in header
        assert "not what the portfolio did" in header
        assert "limited by NEWF" in header
        assert f"Since {min(_closes(_YOUNG_DAYS, end=_TODAY))}" in header
        assert f"prices to {max(_closes(1, end=_TODAY))}" in header
        assert "stale" not in header
        assert "weights as bought" not in header
        assert "decided" not in header


@pytest.mark.asyncio
async def test_old_prices_are_flagged_stale(request) -> None:
    env = request.getfixturevalue("shell_env")
    old = _TODAY - dt.timedelta(days=30)
    _add_histories(env, end=old)
    _hold(env, end=old)
    app = _shell(env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        assert f"prices to {max(_closes(1, end=old))} · stale" in _header(view)


@pytest.mark.asyncio
async def test_a_candidate_header_names_its_run_and_a_broken_limit(
    analysis_env,
) -> None:
    _propose(analysis_env, hrp=_candidate("hrp", _PROPOSED, breach="max_weight"))
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        assert f"run decided {_TODAY}" in _header(view)
        assert "breaks a limit (max_weight)" in _header(view)


@pytest.mark.asyncio
async def test_weights_as_bought_and_a_holding_without_prices_are_named(
    analysis_env,
) -> None:
    _hold(analysis_env, {"AAA": 600.0, "NOPE": 200.0})
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        header = _header(view)
        assert "weights as bought" in header
        assert "Without NOPE (no prices): not your full portfolio" in header


@pytest.mark.asyncio
async def test_no_holding_with_prices_is_one_sentence(analysis_env) -> None:
    _propose(analysis_env, {"NOPE": 1.0})
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await _shows(pilot, lambda: _message(view), "no holding has usable prices")
        assert "Without NOPE (no prices)" in _header(view)
        assert _body(view) == ""


@pytest.mark.asyncio
async def test_a_young_holding_can_be_left_out_to_get_figures(request) -> None:
    env = request.getfixturevalue("shell_env")
    _add_histories(env, young=10)
    _hold(env)
    app = _shell(env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, lambda: _message(view), "fewer than 20 shared days")
        assert "limited by NEWF" in _header(view)
        assert _body(view) == ""

        await pilot.click("#analysis-leave")
        await _shows(pilot, lambda: _body(view), _FIGURES)


# --- leaving out ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_x_leaves_out_and_X_puts_back(analysis_env) -> None:  # noqa: N802
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        leave = view.query_one("#analysis-leave", Button)
        back = view.query_one("#analysis-back", Button)
        assert (leave.display, back.display) == (True, False)
        assert f"{_YOUNG_DAYS - 1} {_FIGURES}" in _body(view)

        await pilot.press("x")
        await _shows(pilot, lambda: _body(view), f"{_LONG_DAYS - 1} {_FIGURES}")
        assert "Without NEWF: not your full portfolio" in _header(view)
        assert "limited by" not in _header(view)
        assert (leave.display, back.display) == (False, True)

        await pilot.press("X")
        await _shows(pilot, lambda: _header(view), "limited by NEWF")
        assert "Without" not in _header(view)


@pytest.mark.asyncio
async def test_x_does_nothing_without_a_limiter_and_its_chip_shows_that(
    analysis_env,
) -> None:
    _hold(analysis_env, {"AAA": 600.0})
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        chips = {
            button.chip.action: button
            for button in app.query_one("#panel-risk").query(ChipButton)
        }

        await waited_until(
            pilot, lambda: chips["leave_out"].disabled, "the chip to grey out"
        )
        assert chips["put_back"].disabled
        assert not chips["reload"].disabled
        await pilot.press("x")
        await pilot.pause()
        assert app.analysis_selection.dropped == frozenset()
        assert _header(view)


@pytest.mark.asyncio
async def test_leaving_everything_out_is_one_sentence(analysis_env) -> None:
    _hold(analysis_env, {"NEWF": 400.0, "NEWG": 400.0})
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        # Over one year both young holdings start late, so both are limiters.
        await pilot.press("w")
        await _shows(pilot, lambda: _header(view), "limited by NEWF, NEWG")

        await pilot.press("x")
        await _shows(pilot, lambda: _message(view), "every holding is left out")
        assert "Without NEWF, NEWG" in _header(view)
        assert _body(view) == ""

        await pilot.click("#analysis-back")
        await _shows(pilot, lambda: _body(view), _FIGURES)
        assert _message(view) == ""


# --- what the two screens share -----------------------------------------------


@pytest.mark.asyncio
async def test_the_screens_share_source_window_and_left_out(analysis_env) -> None:
    _hold(analysis_env)
    _propose(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        risk = await _ready(app, pilot)
        app.query_one("#hdr-layout", Select).value = Arrangement.SIDE_BY_SIDE
        await pilot.pause()
        app.workspace.show("port", slot=1)
        app._refresh()
        port = app.workspace.view("port")
        assert isinstance(port, AnalysisView)
        views = (risk, port)
        await _shows(pilot, lambda: _body(port), _FIGURES)
        risk.focus_primary()

        await pilot.press("w")
        for view in views:
            await _shows(pilot, lambda view=view: _chips(view), "● 1Y")

        await pilot.press("x")
        for view in views:
            await _shows(pilot, lambda view=view: _header(view), "Without NEWF")

        await pilot.press("s")
        for view in views:
            await _shows(pilot, lambda view=view: _chips(view), "● HRP")
            await _shows(pilot, lambda view=view: _header(view), "run decided")


@pytest.mark.asyncio
async def test_a_new_portfolio_or_source_clears_left_out(analysis_env) -> None:
    _hold(analysis_env)
    _hold(analysis_env, portfolio_id=_OTHER)
    _propose(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        await pilot.press("w")
        await _shows(pilot, lambda: _header(view), "limited by NEWF")
        await pilot.press("x")
        await _shows(pilot, lambda: _header(view), "Without NEWF")

        await pilot.press("s")
        await _shows(pilot, lambda: _header(view), "run decided")
        assert "Without" not in _header(view)
        assert app.analysis_selection == AnalysisSelection(
            AnalysisSource.HRP, Window.ONE_YEAR
        )

        await _shows(pilot, lambda: _body(view), _FIGURES)
        await pilot.press("x")
        await _shows(pilot, lambda: _header(view), "Without NEWF")
        app.focus_portfolio(_OTHER)
        await _shows(pilot, lambda: _chips(view), "● Holdings")
        assert app.analysis_selection == AnalysisSelection(window=Window.ONE_YEAR)


# --- when it reads and computes -----------------------------------------------


@pytest.mark.asyncio
async def test_a_poll_tick_reads_nothing(analysis_env, monkeypatch) -> None:
    _hold(analysis_env)
    calls = _Calls(monkeypatch)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        await _ready(app, pilot)

        for _ in range(3):
            app._poll()
            await pilot.pause()
        await app.workers.wait_for_complete()

        assert calls.counts == dict.fromkeys(calls.counts, 1)


@pytest.mark.asyncio
async def test_a_window_change_recomputes_without_reading_and_reload_reads(
    analysis_env, monkeypatch
) -> None:
    _hold(analysis_env)
    calls = _Calls(monkeypatch)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        await pilot.press("w")
        await _shows(pilot, lambda: _chips(view), "● 1Y")
        await waited_until(
            pilot, lambda: calls.counts["analysis_figures"] == 2, "a second computation"
        )
        assert calls.reads == (1, 1)
        # Each read call has a session of its own.
        assert calls.sessions[0] is not calls.sessions[1]
        assert threading.get_ident() not in calls.threads

        await pilot.press("r")
        await waited_until(pilot, lambda: calls.reads == (2, 2), "a second read")


@pytest.mark.asyncio
async def test_an_answer_for_a_left_choice_is_dropped(
    analysis_env, monkeypatch
) -> None:
    _hold(analysis_env)
    _hold(analysis_env, {"AAA": 600.0}, portfolio_id=_OTHER)
    release = threading.Event()
    real = observe_analysis.analysis_book

    def slow_for_the_first(session: Any, portfolio_id: uuid.UUID, *args, **kwargs):
        if portfolio_id == _PID:
            release.wait(10)
        return real(session, portfolio_id, *args, **kwargs)

    monkeypatch.setattr(observe_analysis, "analysis_book", slow_for_the_first)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, lambda: _message(view), _CALCULATING)

        app.focus_portfolio(_OTHER)
        await _shows(pilot, lambda: _body(view), f"{_LONG_DAYS - 1} {_FIGURES}")
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert f"{_LONG_DAYS - 1} {_FIGURES}" in _body(view)
        assert "NEWF" not in _header(view)


@pytest.mark.asyncio
async def test_figures_for_a_left_window_are_dropped(analysis_env, monkeypatch) -> None:
    _hold(analysis_env)
    release = threading.Event()
    real = observe_analysis.analysis_figures

    def slow_over_max(book: Book, **kwargs: Any) -> Analysis:
        if kwargs["window"] is Window.MAX:
            release.wait(10)
        return real(book, **kwargs)

    monkeypatch.setattr(observe_analysis, "analysis_figures", slow_over_max)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, lambda: _chips(view), "● Holdings")
        assert _CALCULATING in _message(view)

        await pilot.press("w")
        await _shows(pilot, lambda: _body(view), _FIGURES)
        drawn = (_header(view), _body(view))
        release.set()
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert (_header(view), _body(view)) == drawn
        assert _message(view) == ""


# --- the chips ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chip_picks_and_a_greyed_one_cannot(analysis_env) -> None:
    _hold(analysis_env)
    _propose(
        analysis_env,
        mean_risk=_candidate("mean_risk", {}, breach="solver_failed"),
    )
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)

        async def click(label: str) -> None:
            column = _chips(view).index(label)
            await pilot.click("#analysis-chips", offset=(column, 0))
            await pilot.pause()

        await click("Mean-risk")
        assert app.analysis_selection == AnalysisSelection()

        await click("HRP")
        await _shows(pilot, lambda: _chips(view), "● HRP")

        await click("3Y")
        await _shows(pilot, lambda: _chips(view), "● 3Y")
        assert app.analysis_selection == AnalysisSelection(
            AnalysisSource.HRP, Window.THREE_YEARS
        )


@pytest.mark.asyncio
async def test_the_chips_wrap_on_a_narrow_terminal(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _ready(app, pilot)

        lines = _chips(view).splitlines()
        assert len(lines) > 1
        assert max(len(line) for line in lines) <= view.size.width
        # The windows move to a new line together.
        assert lines[-1].split() == ["1Y", "3Y", "5Y", "●", "MAX"]
        for label in ("Holdings", "Risk parity", "MAX"):
            assert label in _on_screen(app)


# --- RISK: its body -------------------------------------------------------------

_NAV = 100_000.0
_HEADING = "#risk-shares-heading"
_DRAWDOWN_LINE = "#risk-drawdown-line"


def _value(env: Any, nav: float) -> None:
    with env.get_session() as session:
        _navs(session, _PID, {_TODAY - dt.timedelta(days=1): nav})
        session.commit()


def _assert_amounts_are_of(body: str, value: float) -> None:
    """Each loss printed with an amount is that percentage of ``value``."""
    pairs = re.findall(r"(\d+\.\d)%\s+([\d,]+\.\d\d) EUR", body)
    assert len(pairs) >= 2, body
    for shown_percent, amount in pairs:
        expected = float(shown_percent) / 100 * value
        # The percentage is rounded to one decimal, so the amount is within half of it.
        assert float(amount.replace(",", "")) == pytest.approx(
            expected, abs=value * 0.0005
        )


@pytest.mark.asyncio
async def test_amounts_show_for_holdings_and_not_for_a_candidate(
    analysis_env,
) -> None:
    _hold(analysis_env)
    _propose(analysis_env)
    _value(analysis_env, _NAV)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        _assert_amounts_are_of(_body(view), _NAV)

        # Leaving a holding out changes the losses, never the value they are taken on.
        await pilot.press("x")
        await _shows(pilot, lambda: _body(view), f"{_LONG_DAYS - 1} {_FIGURES}")
        _assert_amounts_are_of(_body(view), _NAV)

        await pilot.press("s")
        await _shows(pilot, lambda: _header(view), "run decided")
        await _shows(pilot, lambda: _body(view), _FIGURES)
        assert "EUR" not in _body(view)


@pytest.mark.asyncio
async def test_m_switches_the_share_measure(analysis_env, monkeypatch) -> None:
    _hold(analysis_env)
    calls = _Calls(monkeypatch)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot)
        assert "[volatility] expected shortfall" in _text(view, _HEADING)

        await pilot.press("m")
        await _shows(
            pilot, lambda: _text(view, _HEADING), "volatility [expected shortfall]"
        )
        await pilot.press("m")
        await _shows(pilot, lambda: _text(view, _HEADING), "[volatility]")

        assert calls.reads == (1, 1)
        assert calls.counts["analysis_figures"] == 3


@pytest.mark.asyncio
async def test_at_80x24_the_chart_gives_way_to_a_line(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _ready(app, pilot)
        chart = view.query_one(ChartView)

        assert not chart.display
        assert "Drawdown now" in _text(view, _DRAWDOWN_LINE)
        for words in ("Value at risk", "Share of risk", "AAA", "Drawdown now"):
            assert words in _on_screen(app)

        await pilot.resize_terminal(*_FULL)
        await waited_until(pilot, lambda: chart.display, "the chart")

        assert _text(view, _DRAWDOWN_LINE) == "Drawdown from the highest value so far"
        (pane,) = chart.controller.spec.panes
        assert (pane.title, pane.unit, pane.draw_flat) == ("Drawdown", "%", True)


# --- PORT: its body -------------------------------------------------------------

_GROWTH = "#port-growth"
_GROWTH_LINE = "#port-growth-line"
_ROLLING = "#port-rolling"
_ROLLING_HEADING = "#port-rolling-heading"
_ROLLING_LINE = "#port-rolling-line"
_MADE_OF = "#port-made-of"
_EARNED_BY = "#port-earned-by"
_ONE_HOLDING = {"AAA": 600.0}


def _benchmarked(env: Any, *, days: int) -> None:
    with env.get_session() as session:
        _listing(session, "BENCH", _closes(days, end=_TODAY))
        _mandate(session, _PID, benchmark="BENCH")
        session.commit()


def _first_return(days: int) -> dt.date:
    """The first day with a return of a listing seeded over ``days`` closes."""
    return sorted(_closes(days, end=_TODAY))[1]


def _series_labels(view: AnalysisView, selector: str) -> list[str]:
    (pane,) = view.query_one(selector, ChartView).controller.spec.panes
    return [series.label for series in pane.series]


@pytest.mark.asyncio
async def test_no_benchmark_is_said_and_the_portfolio_is_drawn_alone(
    analysis_env,
) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot, "port")

        assert "the mandate names no benchmark" in _body(view)
        assert "Return a year" in _body(view)
        assert _series_labels(view, _GROWTH) == ["Portfolio (simulated)"]


@pytest.mark.asyncio
async def test_a_shorter_benchmark_is_compared_and_said_from_when(
    analysis_env,
) -> None:
    _benchmarked(analysis_env, days=200)
    _hold(analysis_env, _ONE_HOLDING)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot, "port")

        assert "Against BENCH: beta" in _body(view)
        assert "compared from" in _body(view)
        assert _series_labels(view, _GROWTH) == ["Portfolio (simulated)", "BENCH"]
        first = _first_return(200)
        (pane,) = view.query_one(_GROWTH, ChartView).controller.spec.panes
        # Both lines start on one day at one level, so their heights compare.
        for series in pane.series:
            assert (series.x[0], series.y[0]) == (first.toordinal(), 100.0)
        # The lines are named beside their colours, not told apart by colour alone.
        legend = f"Growth of 100 from {first}  ● Portfolio (simulated)  ● BENCH"
        assert legend in _on_screen(app)


@pytest.mark.asyncio
async def test_the_growth_line_of_a_late_benchmark_names_the_common_day(
    analysis_env,
) -> None:
    _benchmarked(analysis_env, days=200)
    _hold(analysis_env, _ONE_HOLDING)
    app = _shell(analysis_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _ready(app, pilot, "port")

        line = _text(view, _GROWTH_LINE)
        assert line.startswith(f"Growth of 100 from {_first_return(200)}: portfolio")


@pytest.mark.asyncio
async def test_m_c_and_h_cycle_their_views(analysis_env, monkeypatch) -> None:
    _hold(analysis_env, _ONE_HOLDING)
    calls = _Calls(monkeypatch)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot, "port")
        chart = view.query_one(_ROLLING, ChartView)

        for marked in ("[sector]", "[currency]", "[asset class]"):
            await pilot.press("c")
            await _shows(pilot, lambda: _text(view, _MADE_OF), marked)
        for marked in ("holding [sector]", "[holding] sector"):
            await pilot.press("h")
            await _shows(pilot, lambda: _text(view, _EARNED_BY), marked)
        # Both only repaint what is already computed.
        assert calls.counts["analysis_figures"] == 1

        assert chart.controller.spec.title == "Rolling 6 months volatility"
        for marked in ("[Sharpe]", "[beta]", "[volatility]"):
            await pilot.press("m")
            await _shows(pilot, lambda: _text(view, _ROLLING_HEADING), marked)
        assert calls.counts["analysis_figures"] == 4
        assert calls.reads == (1, 1)


@pytest.mark.asyncio
async def test_the_return_parts_are_labelled_average(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot, "port")

        earned = _text(view, _EARNED_BY)
        assert "average (arithmetic) yearly return" in earned
        assert "not compounded" in earned
        assert "AAA" in earned and "cash" in earned


@pytest.mark.asyncio
async def test_a_short_history_has_one_line_instead_of_a_rolling_chart(
    analysis_env,
) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _ready(app, pilot, "port")

        assert "more than 126 daily returns" in _text(view, _ROLLING_LINE)
        assert not view.query_one(_ROLLING, ChartView).display


@pytest.mark.asyncio
async def test_at_80x24_the_charts_of_port_give_way_to_lines(analysis_env) -> None:
    _hold(analysis_env, _ONE_HOLDING)
    app = _shell(analysis_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _ready(app, pilot, "port")

        assert not view.query_one(_GROWTH, ChartView).display
        assert not view.query_one(_ROLLING, ChartView).display
        assert "Growth of 100: portfolio" in _text(view, _GROWTH_LINE)
        assert "latest" in _text(view, _ROLLING_LINE)
        for words in ("Return a year", "Growth of 100", "[volatility]", "latest"):
            assert words in _on_screen(app)


@pytest.mark.asyncio
async def test_the_drawdown_chart_is_named(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_FULL) as pilot:
        await _ready(app, pilot)

        assert "Drawdown from the highest value so far" in _on_screen(app)


# Short enough for the tables of both screens to run below the fold.
_SHORT = (80, 20)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "selector"),
    [("risk", "#risk-shares-scroll"), ("port", "#port-scroll")],
)
async def test_the_scroll_keys_reach_what_is_below_the_fold(
    analysis_env, key, selector
) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=_SHORT) as pilot:
        view = await _ready(app, pilot, key)
        body = view.query_one(selector, VerticalScroll)
        assert app.focused is view and body.max_scroll_y > 0

        await pilot.press("end")
        await scrolled_until(pilot, body, lambda: body.scroll_y == body.max_scroll_y)

        await pilot.press("home")
        await scrolled_until(pilot, body, lambda: body.scroll_y == 0)


@pytest.mark.asyncio
async def test_two_panels_at_160_columns_both_fit(analysis_env) -> None:
    _hold(analysis_env)
    app = _shell(analysis_env)
    async with app.run_test(size=(160, 45)) as pilot:
        risk = await _ready(app, pilot)
        app.query_one("#hdr-layout", Select).value = Arrangement.SIDE_BY_SIDE
        await pilot.pause()
        app.workspace.show("port", slot=1)
        app._refresh()
        port = app.workspace.view("port")
        assert isinstance(port, AnalysisView)
        await _shows(pilot, lambda: _body(port), _FIGURES)
        await _shows(pilot, lambda: _body(risk), _FIGURES)

        # A line that did not fit would be wrapped or cut, and so not be found whole.
        painted = _on_screen(app)
        for text in (
            _body(risk),
            _text(risk, "#risk-shares"),
            _body(port),
            _text(port, _MADE_OF),
        ):
            for line in text.splitlines():
                assert line.rstrip() in painted


# --- the pure model -------------------------------------------------------------


def _made_book(**changes: Any) -> Book:
    values: dict[str, Any] = {
        "source": AnalysisSource.HOLDINGS,
        "weights": {"AAA": 1.0},
        "weights_as_bought": False,
        "value": None,
        "base_currency": "EUR",
        "run_asof": None,
        "prices": pd.DataFrame(),
        "left_out": (),
        "asof": dt.date(2026, 3, 2),
        "benchmark": None,
        "benchmark_prices": None,
        "benchmark_note": BenchmarkNote.NOT_SET,
        "facts": {},
    }
    return Book(**(values | changes))


def _words_of(book: Book, *, days_old: int = 0) -> str:
    period = Period(dt.date(2026, 1, 5), book.asof, 40, (), ())
    analysis = Analysis(period, {"AAA": 1.0}, None, None, {}, {})
    today = dt.date(2026, 3, 2) + dt.timedelta(days=days_old)
    return "\n".join(header_lines(book, analysis, today=today))


def test_prices_are_stale_only_past_four_days() -> None:
    assert "stale" not in _words_of(_made_book(), days_old=4)
    assert "prices to 2026-03-02 · stale" in _words_of(_made_book(), days_old=5)


def test_every_reason_and_note_is_words_not_an_enum_name() -> None:
    left_out = tuple((f"T{at}", reason) for at, reason in enumerate(LeftOutReason))
    header = _words_of(_made_book(left_out=left_out))
    notes = source_note_line(
        tuple(
            SourceOption(source, source.value, False, note)
            for source, note in zip(AnalysisSource, SourceNote, strict=False)
        )
    )
    benchmarks = [benchmark_sentence(note, "BENCH") for note in BenchmarkNote]

    said = "\n".join((header, notes, *benchmarks))

    for enum in (LeftOutReason, SourceNote, BenchmarkNote):
        assert enum.__name__ not in said
    for words in ("no prices", "delisted", "prices too old", "no exchange rate"):
        assert words in header
    assert len(set(benchmarks)) == len(BenchmarkNote)


def test_control_characters_never_reach_the_header() -> None:
    book = _made_book(left_out=(("BAD\x1b[2J", LeftOutReason.NO_PRICES),))

    assert "\x1b" not in _words_of(book)


def _options(*available: AnalysisSource) -> tuple[SourceOption, ...]:
    return tuple(
        SourceOption(source, source.value, source in available, None)
        for source in AnalysisSource
    )


def test_the_source_cycle_skips_what_cannot_be_analysed() -> None:
    options = _options(AnalysisSource.HRP, AnalysisSource.RISK_PARITY)

    assert resolve_source(options, None) is AnalysisSource.HRP
    assert resolve_source(options, AnalysisSource.HOLDINGS) is AnalysisSource.HRP
    assert resolve_source(options, AnalysisSource.RISK_PARITY) == "risk_parity"
    assert resolve_source(_options(), None) is None
    assert next_source(options, AnalysisSource.HRP) == "risk_parity"
    assert next_source(options, AnalysisSource.RISK_PARITY) == "hrp"
    assert next_source(_options(AnalysisSource.HRP), AnalysisSource.HRP) is None


def test_the_window_cycles_through_all_four() -> None:
    seen = [Window.MAX]
    for _ in Window:
        seen.append(next_window(seen[-1]))

    assert seen == ["max", "1y", "3y", "5y", "max"]


def test_the_selection_clears_what_is_left_out_with_the_source() -> None:
    chosen = AnalysisSelection(AnalysisSource.HRP, Window.ONE_YEAR)
    chosen = chosen.leaving_out(("AAA",)).leaving_out(("BBB",))

    assert chosen.dropped == {"AAA", "BBB"}
    assert chosen.putting_all_back().dropped == frozenset()
    assert chosen.with_window(Window.MAX).dropped == {"AAA", "BBB"}
    assert chosen.with_source(AnalysisSource.MIN_RISK).dropped == frozenset()
    assert chosen.for_new_portfolio() == AnalysisSelection(window=Window.ONE_YEAR)
