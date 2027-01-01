"""OPT: a table of optimiser rows fitted on a source's prices, one row at a time.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store, so the screen is driven through the
real reads, the real rows record and the real optimisers. All three run off the event
loop, so the tests wait for what they check; where an order matters a row is held on a
gate until the test lets it go.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from typing import Any

import pytest
from _corr_helpers import seeded
from _list_helpers import (
    COMPACT,
    FULL,
    PID,
    TODAY,
    header,
    message,
    save,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _book_of, _closes, _run
from test_tui_workspace import shell_env  # noqa: F401  (``opt_env``)
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Footer, Static
from textual.widgets._footer import FooterKey

from fund import lab_opt_figures, lab_optimise
from fund.lab_types import LabSource, Relation, Subject, View, ViewKind, ViewMethod
from fund.opt_rules import NO_VIEWS_REASON
from fund.opt_types import Optimiser, OptRow
from fund.tui import row_store
from fund.tui._views.opt import OptimiseView
from fund.tui.app import ShellApp
from fund.tui.row_store import SavedRows
from fund.tui.workspace import FUNCTIONS, Accepts, functions_by_group, get_function

_NAMES = ("BNK1", "BNK2", "TEC1", "UTL1")
_STARTING = ["HRP", "Mean-risk", "Min variance", "Risk parity"]
_RECORD = (("workspace", "optimiser"), "rows")
_GATE_SECONDS = 8.0
_MIX = LabSource(list_name="mix")


@pytest.fixture
def opt_env(request) -> Any:
    """Listings that move in three sectors, two portfolios and one saved list."""
    env = seeded(request.getfixturevalue("shell_env"))
    save(env, "mix", *_NAMES)
    return env


def _hold_two(env: Any) -> None:
    with env.get_session() as session:
        _book_of(
            session,
            PID,
            {"BNK1": 600.0, "TEC1": 400.0},
            filled=min(_closes(5, end=TODAY)),
        )
        session.commit()


class _Computations:
    """Record every row computed, and hold or break one when a test says so."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        gated: bool = False,
        broken: str | None = None,
    ) -> None:
        self.labels: list[str] = []
        self._gate = threading.Semaphore(0) if gated else None
        self._broken = broken
        self._real = lab_opt_figures.row_result
        monkeypatch.setattr(lab_opt_figures, "row_result", self._row_result)

    def release(self, rows: int = 1) -> None:
        assert self._gate is not None
        self._gate.release(rows)

    def _row_result(self, row: OptRow, inputs: Any, *, barred: frozenset[str]) -> Any:
        self.labels.append(row.label)
        if self._gate is not None:
            self._gate.acquire(timeout=_GATE_SECONDS)
        if row.label == self._broken:
            raise RuntimeError("driver words that must not reach the screen")
        return self._real(row, inputs, barred=barred)


def _shown(view: OptimiseView, selector: str) -> str:
    widget = view.query_one(selector, Static)
    return str(widget.render()) if widget.display else ""


def _table(view: OptimiseView) -> list[str]:
    """The rows of the table without the cursor's column; none while it is hidden."""
    if not view.body_shown:
        return []
    return [row[2:] for row in _shown(view, "#pick-rows").splitlines()]


def _row(view: OptimiseView, number: str) -> str:
    found = (row for row in _table(view) if row.split()[:1] == [number])
    return next(found, "")


def _numbers(view: OptimiseView) -> list[str]:
    return [row.split()[0] for row in _table(view)]


def _detail(view: OptimiseView) -> str:
    return _shown(view, "#analysis-figures") if view.body_shown else ""


def _groups(view: OptimiseView) -> str:
    return _shown(view, "#opt-groups") if view.body_shown else ""


def _computed(view: OptimiseView) -> bool:
    rows = _table(view)
    return bool(rows) and not any("computing" in row for row in rows)


async def _open(app: ShellApp, pilot: Pilot) -> OptimiseView:
    view = await open_view(app, "opt", pilot)
    assert isinstance(view, OptimiseView)
    return view


async def _drawn(app: ShellApp, pilot: Pilot) -> OptimiseView:
    """Open OPT and wait until every row shown is computed."""
    view = await _open(app, pilot)
    await waited_until(pilot, lambda: _computed(view), "every row computed")
    return view


def _change_row(app: ShellApp, label: str, row: OptRow) -> None:
    def change(saved: SavedRows) -> SavedRows:
        rows = tuple(row if each.label == label else each for each in saved.rows)
        return replace(saved, rows=rows)

    app.change_rows(change)


def _add_row(app: ShellApp, row: OptRow) -> None:
    app.change_rows(lambda saved: replace(saved, rows=(*saved.rows, row)))


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_opt_is_in_the_analytics_menu(opt_env) -> None:
    assert len(FUNCTIONS) == 38
    analytics = functions_by_group()["Analytics"]
    codes = [spec.code for spec in analytics]
    assert codes == ["RISK", "PORT", "LIST", "CORR", "EST", "VIEWS", "OPT", "FRONT"]
    spec = get_function("opt")
    assert (spec.title, spec.accepts, spec.singleton) == (
        "Optimisers",
        Accepts.NONE,
        True,
    )
    hints = [chip.key_hint for chip in spec.actions]
    assert hints == ["s", "w", "l", "x", "X", "r", "c", "m", "d", "h", "v"]

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "opt", pilot), OptimiseView)


def test_no_opt_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }
    keys = {
        key
        for klass in OptimiseView.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }

    assert {"x", "X", "l", "s", "w", "up", "down", "c", "m", "d", "h", "enter"} <= keys
    assert keys & app_keys == {"r"}


# --- filling in -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_rows_fill_in_one_at_a_time(opt_env, monkeypatch) -> None:
    computations = _Computations(monkeypatch, gated=True)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await waited_until(
            pilot, lambda: _numbers(view) == ["1", "2", "3", "4"], "four rows"
        )
        assert all("computing…" in row for row in _table(view))

        computations.release()
        await waited_until(
            pilot, lambda: "computing" not in _row(view, "1"), "the first row"
        )
        assert "%" in _row(view, "1")
        assert "computing…" in _row(view, "2")

        computations.release(3)
        await waited_until(pilot, lambda: _computed(view), "every row")
        assert computations.labels == _STARTING


@pytest.mark.asyncio
async def test_a_failed_row_does_not_stop_the_next(opt_env, monkeypatch) -> None:
    computations = _Computations(monkeypatch, broken="Mean-risk")

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert "could not be computed" in _row(view, "2")
        assert "%" in _row(view, "3") and "%" in _row(view, "4")
        assert computations.labels == _STARTING
        assert message(view) == ""
        await pilot.press("down")
        await shows(pilot, lambda: _detail(view), "Row 2 · Mean-risk")
        assert "driver words" not in _detail(view)


@pytest.mark.asyncio
async def test_a_source_that_cannot_be_prepared_shows_one_line(
    opt_env, monkeypatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("host 10.0.0.1 refused")

    monkeypatch.setattr(lab_optimise, "opt_inputs", broken)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await shows(pilot, lambda: message(view), "press r to try again")

        assert "10.0.0.1" not in message(view)
        assert not view.body_shown


@pytest.mark.asyncio
async def test_an_unreadable_record_is_said(opt_env) -> None:
    opt_env.persistence.store.put(*_RECORD, {"version": 99}, index=False)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await shows(pilot, lambda: message(view), "cannot be read")

        assert "left as they are" in message(view)
        assert _numbers(view) == []
        await pilot.press("r")
        await shows(pilot, lambda: message(view), "cannot be read")
        assert opt_env.persistence.store.get(*_RECORD).value == {"version": 99}


# --- what is computed again -----------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_source_drops_late_rows(opt_env, monkeypatch) -> None:
    _hold_two(opt_env)
    computations = _Computations(monkeypatch, gated=True)

    app = shell(opt_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await waited_until(
            pilot, lambda: computations.labels == ["HRP"], "a row of the holdings"
        )

        app.choose_lab(app.lab_selection.with_list("mix"))
        await waited_until(
            pilot, lambda: len(computations.labels) == 2, "a row of the list"
        )
        computations.release(8)
        await waited_until(pilot, lambda: _computed(view), "the list's rows")

        assert _numbers(view) == ["1", "2", "3", "4"]
        rows_kept = [key for key in app.row_results if key.row is not None]
        assert {key.source for key in rows_kept} == {_MIX}
        assert len(rows_kept) == 4


@pytest.mark.asyncio
async def test_only_the_changed_row_is_computed_again(opt_env, monkeypatch) -> None:
    computations = _Computations(monkeypatch)
    capped = OptRow(Optimiser.MEAN_RISK, "Mean-risk", (("cap", 0.4),), "mean_risk")

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        _change_row(app, "Mean-risk", capped)
        await waited_until(
            pilot,
            lambda: len(computations.labels) == 5 and _computed(view),
            "the changed row",
        )

        assert computations.labels == [*_STARTING, "Mean-risk"]


@pytest.mark.asyncio
async def test_a_new_view_recomputes_only_the_rows_that_use_views(
    opt_env, monkeypatch
) -> None:
    computations = _Computations(monkeypatch)
    method = ViewMethod.ENTROPY_POOLING.value
    viewed = OptRow(Optimiser.HRP, "Viewed", (("views_method", method),))
    view_typed = View(ViewKind.RETURN, Subject("BNK1"), Relation.IS, 0.05)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        _add_row(app, viewed)
        await waited_until(
            pilot,
            lambda: len(_table(view)) == 5 and _computed(view),
            "the row that uses views",
        )
        for _ in range(4):
            await pilot.press("down")
        await shows(pilot, lambda: " ".join(_detail(view).split()), NO_VIEWS_REASON)

        app.add_view(_MIX, view_typed)
        await waited_until(
            pilot,
            lambda: len(computations.labels) == 6 and _computed(view),
            "the row computed under the view",
        )

        assert computations.labels == [*_STARTING, "Viewed", "Viewed"]
        assert "%" in _row(view, "5")
        assert "typed knowing the held-out period" in " ".join(_detail(view).split())


@pytest.mark.asyncio
async def test_a_poll_tick_computes_nothing_new(opt_env, monkeypatch) -> None:
    computations = _Computations(monkeypatch)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        for _ in range(3):
            view.refresh_view()
            await pilot.pause()

        assert computations.labels == _STARTING


@pytest.mark.asyncio
async def test_reload_computes_every_row_again(opt_env, monkeypatch) -> None:
    computations = _Computations(monkeypatch)

    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        await pilot.press("r")
        await waited_until(
            pilot,
            lambda: len(computations.labels) == 8 and _computed(view),
            "the rows again",
        )

        assert computations.labels == [*_STARTING, *_STARTING]


# --- what it shows --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_now_line_appears_only_with_weights(opt_env) -> None:
    _hold_two(opt_env)

    app = shell(opt_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        assert _numbers(view) == ["now", "1", "2", "3", "4"]
        assert "As held" in _row(view, "now")
        assert _detail(view).startswith("now · As held")

        app.choose_lab(app.lab_selection.with_list("mix"))
        await waited_until(
            pilot,
            lambda: _numbers(view) == ["1", "2", "3", "4"] and _computed(view),
            "the list without a now line",
        )


@pytest.mark.asyncio
async def test_the_held_out_header_says_its_length(opt_env) -> None:
    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert "fitted on all days" in _groups(view)
        assert "held out (last 2 months)" in _groups(view)
        assert header(view).startswith("Since ")


@pytest.mark.asyncio
async def test_a_candidate_says_how_many_names_its_run_had(opt_env) -> None:
    with opt_env.get_session() as session:
        _run(session, PID, TODAY, {"BNK1": 0.6, "TEC1": 0.4, "UTL1": 0.0})
        session.commit()

    app = shell(opt_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        assert "from 3 names of the run" in header(view)
        assert _numbers(view)[0] == "now"


@pytest.mark.asyncio
async def test_the_cursor_and_a_click_choose_the_row_in_the_detail(opt_env) -> None:
    app = shell(opt_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        assert _detail(view).startswith("Row 1 · HRP")

        await pilot.press("down")
        await shows(pilot, lambda: _detail(view), "Row 2 · Mean-risk")
        await pilot.press("up", "up")
        await shows(pilot, lambda: _detail(view), "Row 1 · HRP")
        await pilot.click("#pick-rows", offset=(4, 2))
        await shows(pilot, lambda: _detail(view), "Row 3 · Min variance")


def _footer_keys(app: ShellApp) -> set[str]:
    return {each.key for each in app.screen.query_one(Footer).query(FooterKey)}


@pytest.mark.asyncio
async def test_the_footer_follows_the_row_keys(opt_env, monkeypatch) -> None:
    _hold_two(opt_env)
    arrived = threading.Event()
    real = row_store.read_saved_rows

    def held_back(store: Any) -> Any:
        arrived.wait(_GATE_SECONDS)
        return real(store)

    monkeypatch.setattr(row_store, "read_saved_rows", held_back)

    app = shell(opt_env, PID)
    async with app.run_test(size=FULL) as pilot:
        await _open(app, pilot)
        # The footer has to be composed before the rows arrive, or nothing is shown.
        await waited_until(pilot, lambda: "w" in _footer_keys(app), "the screen's keys")
        assert not {"c", "m", "d", "h"} & _footer_keys(app)

        arrived.set()
        await waited_until(
            pilot, lambda: {"c", "h"} <= _footer_keys(app), "the keys of the rows"
        )
        # The source's own line is under the cursor, and it is not a row.
        assert not {"m", "d"} & _footer_keys(app)

        await pilot.press("down")
        await waited_until(
            pilot, lambda: {"m", "d"} <= _footer_keys(app), "the keys of one row"
        )


@pytest.mark.asyncio
async def test_80x24_fits(opt_env) -> None:
    _hold_two(opt_env)

    app = shell(opt_env, PID)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _drawn(app, pilot)
        rows = view.query_one("#pick-rows", Static)
        detail = view.query_one("#analysis-figures", Static)
        groups = view.query_one("#opt-groups", Static)
        scroll = view.query_one("#opt-detail", VerticalScroll)
        await waited_until(
            pilot, lambda: scroll.region.height >= 2, "room for the detail"
        )

        for widget in (rows, detail, groups):
            lines = str(widget.render()).splitlines()
            assert max(len(line.rstrip()) for line in lines) <= widget.size.width
        assert "Min variance" in _row(view, "3")
        assert scroll.region.bottom <= COMPACT[1]
        assert view.query_one("#opt-rows", VerticalScroll).region.height >= 3
