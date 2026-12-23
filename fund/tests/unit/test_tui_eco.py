"""The ECO screen: the economic series as a list, and the chart of a chosen one.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeMacroWorld``. A read starts as soon as the screen is shown, so the tests wait for
what they check instead of driving poll ticks. What each figure is spelled as is
decided by the pure model (``test_eco_model.py``); here the question is that the lines
reach the screen, that a series can be chosen by key and by click, and that the chart is
the one of the series chosen last.
"""

from __future__ import annotations

import datetime as dt
import threading
from typing import Any

import pytest
from _macro_fakes import FakeMacroWorld, make_level, make_points
from _workspace_helpers import open_view, waited_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``eco_env``)
from textual.pilot import Pilot
from textual.widgets import Button

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.eco import EcoView
from fund.tui._views.series_chart import SeriesChartPane
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_ROWS = "#view-eco #pick-rows"
# A column of the rows widget that every row covers, so a click lands on a row's text.
_CLICK_COLUMN = 3
# The rows under the heading: the name of the first group, then its series.
_GROUP_ROW = 0
_TWO_YEAR_ROW = 2
_FIVE_YEARS_OF_DAYS = 1826
_LONG_HISTORY = 3000
_WAIT_SECONDS = 10.0


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the figures is measured against."""
    monkeypatch.setattr(EcoView, "_now", lambda self: _NOW)


@pytest.fixture
def eco_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeMacroWorld:
    """Three rates and a recession flag that has been zero for two months."""
    fake = FakeMacroWorld()
    for series_id in ("DGS3MO", "DGS2", "DGS10", "USREC"):
        fake.levels[series_id] = make_level(series_id=series_id)
    fake.series_points["DGS3MO"] = make_points(*map(float, range(_LONG_HISTORY)))
    fake.series_points["DGS2"] = make_points(3.0, 3.1, 3.2)
    fake.series_points["USREC"] = make_points(*([0.0] * 60))
    fake.install(monkeypatch)
    return fake


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _shows(pilot: Pilot, app: ShellApp, text: str) -> None:
    await waited_until(pilot, lambda: _has(app, text), f"{text!r} on screen")


async def _open(app: ShellApp, pilot: Pilot) -> EcoView:
    view = await open_view(app, "eco", pilot)
    assert isinstance(view, EcoView)
    await _shows(pilot, app, "Rates")
    return view


def _charted(view: EcoView) -> str:
    """The name of the series the chart draws, empty while it draws none."""
    panes = view.query_one(ChartView).controller.spec.panes
    return panes[0].series[0].label if panes else ""


async def _charts(pilot: Pilot, view: EcoView, series_id: str) -> None:
    await waited_until(
        pilot, lambda: _charted(view) == series_id, f"the chart of {series_id}"
    )


def _pane(view: EcoView) -> SeriesChartPane:
    return view.query_one(SeriesChartPane)


async def _plots(pilot: Pilot, view: EcoView) -> None:
    """Wait for a drawn plot; a frame too short for one shows a line of text."""
    await waited_until(
        pilot,
        lambda: view.query_one(ChartView).plot_geometry is not None,
        "a drawn plot",
    )


def test_the_eco_key_builds_an_eco_view() -> None:
    assert tui_views._VIEW_CLASSES["eco"] is EcoView


def test_the_screen_binds_reload_selection_and_closing_only() -> None:
    bound = {binding.key for binding in EcoView.BINDINGS}

    assert bound == {"r", "up", "down", "enter", "escape"}


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_FULL, _COMPACT])
async def test_the_series_are_listed_by_group_with_value_unit_and_date(
    eco_env, world, size
) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)

        assert _has(app, "ECO  economic series  fetched 2026-12-12  age 5 h")
        assert _has(app, "3-month Treasury yield")
        row = next(r for r in _screen_lines(app) if "3-month Treasury yield" in r)
        assert {"4.25", "percent", "2026-12-11", "+0.05", "+0.35"} <= set(row.split())


@pytest.mark.asyncio
async def test_no_data_says_so(eco_env, world) -> None:
    world.levels.clear()
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "eco", pilot)

        await _shows(pilot, app, "no economic series stored yet")
        assert not _has(app, "Rates")


@pytest.mark.asyncio
async def test_a_failed_read_says_so_and_reload_reads_again(eco_env, world) -> None:
    world.errors["economic_levels"] = RuntimeError("db.internal refused")
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "eco", pilot)
        await _shows(pilot, app, "could not read the economic series")
        assert not _has(app, "db.internal")

        del world.errors["economic_levels"]
        await pilot.press("r")

        await _shows(pilot, app, "Rates")


@pytest.mark.asyncio
async def test_choosing_a_series_opens_its_chart_on_five_years(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await pilot.press("enter")

        await _charts(pilot, view, "DGS3MO")
        window = view.query_one(ChartView).controller.window
        assert window.x1 - window.x0 == _FIVE_YEARS_OF_DAYS
        await _shows(pilot, app, "3-month Treasury yield (DGS3MO), percent")


@pytest.mark.asyncio
async def test_a_click_on_a_series_opens_its_chart(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)

        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, _TWO_YEAR_ROW))

        await _charts(pilot, view, "DGS2")
        await _shows(pilot, app, "▸ 2-year Treasury yield")


@pytest.mark.asyncio
async def test_a_click_on_a_group_name_opens_nothing(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, _GROUP_ROW))
        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, _TWO_YEAR_ROW))

        # The second click's chart proves the first one was handled and read nothing.
        await _charts(pilot, view, "DGS2")
        assert world.calls.count("economic_history") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("closer", ["escape", "button"])
async def test_the_chart_closes_on_escape_and_on_its_button(
    eco_env, world, closer
) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        assert not view.query_one("#board-close", Button).display
        await pilot.press("enter")
        await _charts(pilot, view, "DGS3MO")

        if closer == "escape":
            await pilot.press("escape")
        else:
            await pilot.click("#view-eco #board-close")

        await waited_until(
            pilot, lambda: not _pane(view).display, "the chart to be closed"
        )
        assert _pane(view).key is None
        assert not view.query_one("#board-close", Button).display


@pytest.mark.asyncio
async def test_escape_closes_the_chart_that_has_the_keyboard(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await pilot.press("enter")
        await _charts(pilot, view, "DGS3MO")
        view.query_one(ChartView).focus()

        await pilot.press("escape")

        await waited_until(
            pilot, lambda: not _pane(view).display, "the chart to be closed"
        )
        assert app.focused is view


@pytest.mark.asyncio
async def test_a_late_history_is_dropped(eco_env, world, monkeypatch) -> None:
    release, delivered = threading.Event(), []
    read_history, apply_history = observe.economic_history, SeriesChartPane._apply

    def _held_back(session: Any, series_id: str) -> Any:
        if series_id == "DGS3MO":
            release.wait(_WAIT_SECONDS)
        return read_history(session, series_id)

    def _noted(pane: SeriesChartPane, answer: Any) -> None:
        apply_history(pane, answer)
        delivered.append(answer.key)

    monkeypatch.setattr(observe, "economic_history", _held_back)
    monkeypatch.setattr(SeriesChartPane, "_apply", _noted)
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await pilot.press("enter", "down", "enter")
        await _charts(pilot, view, "DGS2")

        release.set()
        await waited_until(pilot, lambda: "DGS3MO" in delivered, "the late answer")

        assert _charted(view) == "DGS2"


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_on", [("down", "enter"), ("escape",)])
async def test_a_history_that_fails_after_the_user_moved_on_is_still_logged(
    eco_env, world, monkeypatch, caplog, moved_on
) -> None:
    release, delivered = threading.Event(), []
    read_history, apply_history = observe.economic_history, SeriesChartPane._apply

    def _fails_late(session: Any, series_id: str) -> Any:
        if series_id != "DGS3MO":
            return read_history(session, series_id)
        release.wait(_WAIT_SECONDS)
        raise RuntimeError("db.internal refused")

    def _noted(pane: SeriesChartPane, answer: Any) -> None:
        apply_history(pane, answer)
        delivered.append(answer.key)

    monkeypatch.setattr(observe, "economic_history", _fails_late)
    monkeypatch.setattr(SeriesChartPane, "_apply", _noted)
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await pilot.press("enter", *moved_on)

        release.set()
        await waited_until(pilot, lambda: "DGS3MO" in delivered, "the late failure")

        assert "series DGS3MO history read failed" in caplog.text
        assert not _has(app, "could not read")


@pytest.mark.asyncio
async def test_the_chart_of_the_series_before_is_dropped_at_once(
    eco_env, world, monkeypatch
) -> None:
    release = threading.Event()
    read_history = observe.economic_history

    def _held_back(session: Any, series_id: str) -> Any:
        if series_id == "DGS2":
            release.wait(_WAIT_SECONDS)
        return read_history(session, series_id)

    monkeypatch.setattr(observe, "economic_history", _held_back)
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await pilot.press("enter")
        await _charts(pilot, view, "DGS3MO")

        await pilot.press("down", "enter")

        await _shows(pilot, app, "reading 2-year Treasury yield")
        assert _charted(view) == ""
        release.set()
        await _charts(pilot, view, "DGS2")


@pytest.mark.asyncio
async def test_a_series_with_no_observations_says_so(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)

        await pilot.press("down", "down", "enter")

        await _shows(pilot, app, "no observations stored for 10-year Treasury yield")


@pytest.mark.asyncio
async def test_a_series_that_never_moved_is_still_drawn(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        for _series in range(14):
            await pilot.press("down")

        await pilot.press("enter")

        await _charts(pilot, view, "USREC")
        await _plots(pilot, view)
        assert not _has(app, "not enough data")


@pytest.mark.asyncio
async def test_a_long_stale_heading_still_leaves_room_for_the_plot(
    eco_env, world
) -> None:
    # The longest heading, on the smallest terminal the cockpit supports.
    stale = dt.datetime(2026, 10, 28, 12, 0)
    world.levels["DTWEXBGS"] = make_level(series_id="DTWEXBGS", updated_at=stale)
    world.series_points["DTWEXBGS"] = make_points(120.0, 121.0, 122.0)
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        for _series in range(17):
            await pilot.press("down")

        await pilot.press("enter")

        await _charts(pilot, view, "DTWEXBGS")
        await _plots(pilot, view)
        assert _has(app, "stale, age 45.0 d")


@pytest.mark.asyncio
async def test_a_failed_reload_of_the_chart_keeps_it_and_says_so(
    eco_env, world
) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        await pilot.press("down", "enter")
        await _charts(pilot, view, "DGS2")
        world.errors["economic_history"] = RuntimeError("db.internal refused")

        await pilot.press("r")

        await _shows(pilot, app, "could not refresh")
        assert _charted(view) == "DGS2"
        await _plots(pilot, view)
        assert not _has(app, "db.internal")

        del world.errors["economic_history"]
        await pilot.press("r")

        await waited_until(
            pilot, lambda: not _has(app, "could not refresh"), "the note to be gone"
        )


@pytest.mark.asyncio
async def test_a_failed_history_read_says_so(eco_env, world) -> None:
    world.errors["economic_history"] = RuntimeError("db.internal refused")
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)

        await pilot.press("enter")

        await _shows(pilot, app, "could not read 3-month Treasury yield")
        assert not _has(app, "db.internal")


@pytest.mark.asyncio
async def test_reload_reads_the_list_and_the_open_chart_again(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await pilot.press("down", "enter")
        await _charts(pilot, view, "DGS2")
        world.series_points["DGS2"] = make_points(3.0, 3.1, 3.2, 3.3)
        world.levels["DGS2"] = make_level(series_id="DGS2", latest=3.3)

        await pilot.press("r")

        chart = view.query_one(ChartView)
        await waited_until(
            pilot,
            lambda: len(chart.controller.spec.panes[0].series[0].x) == 4,
            "the chart of the new observations",
        )
        await _shows(pilot, app, "3.30")
        await _shows(pilot, app, "▸ 2-year Treasury yield")


@pytest.mark.asyncio
async def test_a_failed_reload_keeps_the_last_list(eco_env, world) -> None:
    app = _make_shell(eco_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        world.errors["economic_levels"] = RuntimeError("db.internal refused")

        await pilot.press("r")

        await _shows(pilot, app, "could not refresh the economic series")
        assert _has(app, "3-month Treasury yield")
