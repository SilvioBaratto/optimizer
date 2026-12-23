"""The FX screen: the stored currency pairs, and the chart of a chosen one.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeMacroWorld``. The list, the row cursor and the chart are those of the ECO screen
(``test_tui_eco.py``); here the question is what is particular to the pairs: their
lines, the pair a chart is read for and a pair that is no longer stored.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _macro_fakes import FakeMacroWorld, make_pair, make_points
from _workspace_helpers import open_view, waited_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``fx_env``)
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.fx import FxView
from fund.tui._views.series_chart import SeriesChartPane
from fund.tui.app import ShellApp
from fund.tui.charts import ChartView

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the rates is measured against."""
    monkeypatch.setattr(FxView, "_now", lambda self: _NOW)


@pytest.fixture
def fx_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeMacroWorld:
    """Pounds and yen priced in euros."""
    fake = FakeMacroWorld()
    fake.pairs = (
        make_pair(),
        make_pair(quote="JPY", rate=0.006123, day_ago=0.0061, month_ago=0.006),
    )
    fake.pair_points[("EUR", "GBP")] = make_points(1.15, 1.152, 1.1545)
    fake.pair_points[("EUR", "JPY")] = make_points(0.006, 0.0061, 0.006123)
    fake.install(monkeypatch)
    return fake


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _shows(pilot: Pilot, app: ShellApp, text: str) -> None:
    await waited_until(pilot, lambda: _has(app, text), f"{text!r} on screen")


async def _open(app: ShellApp, pilot: Pilot) -> FxView:
    view = await open_view(app, "fx", pilot)
    assert isinstance(view, FxView)
    await _shows(pilot, app, "1 GBP = 1.1545 EUR")
    return view


def _charted(view: FxView) -> str:
    panes = view.query_one(ChartView).controller.spec.panes
    return panes[0].series[0].label if panes else ""


def test_the_fx_key_builds_an_fx_view() -> None:
    assert tui_views._VIEW_CLASSES["fx"] is FxView


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_FULL, _COMPACT])
async def test_the_pairs_are_listed_with_their_changes(fx_env, world, size) -> None:
    app = _make_shell(fx_env)
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)

        assert _has(app, "FX  currency pairs  fetched 2026-12-12  age 5 h")
        row = next(r for r in _screen_lines(app) if "1 GBP = " in r)
        assert {"+0.39%", "+1.27%", "-3.79%", "2026-12-11"} <= set(row.split())
        assert _has(app, "1 JPY = 0.006123 EUR")


@pytest.mark.asyncio
async def test_choosing_a_pair_opens_the_chart_of_its_rates(fx_env, world) -> None:
    app = _make_shell(fx_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)

        await pilot.press("down", "enter")

        await waited_until(
            pilot, lambda: _charted(view) == "1 JPY in EUR", "the chart of the yen"
        )
        series = view.query_one(ChartView).controller.spec.panes[0].series[0]
        assert series.y == (0.006, 0.0061, 0.006123)


@pytest.mark.asyncio
async def test_no_data_says_so(fx_env, world) -> None:
    world.pairs = ()
    app = _make_shell(fx_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "fx", pilot)

        await _shows(pilot, app, "no currency pairs stored yet")


@pytest.mark.asyncio
async def test_a_reload_that_no_longer_has_the_charted_pair_closes_its_chart(
    fx_env, world
) -> None:
    app = _make_shell(fx_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _open(app, pilot)
        await pilot.press("down", "enter")
        pane = view.query_one(SeriesChartPane)
        await waited_until(pilot, lambda: _charted(view) != "", "a chart")
        world.pairs = (make_pair(),)

        await pilot.press("r")

        await waited_until(pilot, lambda: not pane.display, "the chart to close")
        assert pane.key is None
        await _shows(pilot, app, "▸ 1 GBP = 1.1545 EUR")
