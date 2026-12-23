"""The MKTS screen: index quotes, sectors by region and one sector's lists.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeMacroWorld``. A read starts as soon as the screen is shown, so the tests wait for
what they check instead of driving poll ticks. What each figure is spelled as is
decided by the pure model (``test_mkts_model.py``); here the question is that the lines
reach the screen, that the chips and the keys ask for the right read and that a late
answer is dropped.
"""

from __future__ import annotations

import datetime as dt
import threading
from typing import Any

import pytest
from _macro_fakes import (
    FakeMacroWorld,
    make_company,
    make_detail,
    make_quote,
    make_quote_board,
    make_sector,
    make_sector_board,
)
from _workspace_helpers import open_view, waited_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``mkts_env``)
from textual.pilot import Pilot
from textual.widgets import Button, Static

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.mkts import MktsView
from fund.tui._views.mkts_detail import SectorDetailPane
from fund.tui.app import ShellApp
from fund.tui.workspace import Arrangement

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_ROWS = "#view-mkts #mkts-list #pick-rows"
_COMPANY_ROWS = "#view-mkts #mkts-companies #pick-rows"
_CLICK_COLUMN = 3
_WAIT_SECONDS = 10.0
# An escape sequence, a C1 control, a line feed and Rich markup, as Yahoo text could be.
_HOSTILE_NAME = "Evil\x1b[31m\x9b[2J\nCo [red]x[/]"
_CLEANED_TITLE = "Evil[31m[2J Co [red]x[/], US"


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the figures is measured against."""
    monkeypatch.setattr(MktsView, "_now", lambda self: _NOW)


@pytest.fixture
def mkts_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeMacroWorld:
    """Two markets and two US sectors; the first sector has two companies."""
    fake = FakeMacroWorld()
    fake.quote_board = make_quote_board(
        make_quote(), make_quote(market="GB", symbol="^FTSE", name="FTSE 100")
    )
    fake.sector_boards["US"] = make_sector_board(
        "US",
        make_sector(),
        make_sector(sector_key="energy", name="Energy", market_weight=0.04),
    )
    unlisted = make_company(symbol="ZZZ", name="Unlisted Co", known=False)
    companies = (make_company(), unlisted)
    fake.sector_details[("technology", "US")] = make_detail(companies=companies)
    fake.sector_details[("energy", "US")] = make_detail(
        sector_key="energy", industries=("Oil and gas",), companies=()
    )
    fake.add_instrument("NVDA", name="NVIDIA Corporation")
    fake.install(monkeypatch)
    return fake


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _shows(pilot: Pilot, app: ShellApp, text: str) -> None:
    await waited_until(pilot, lambda: _has(app, text), f"{text!r} on screen")


async def _open(app: ShellApp, pilot: Pilot) -> MktsView:
    view = await open_view(app, "mkts", pilot)
    assert isinstance(view, MktsView)
    await _shows(pilot, app, "S&P 500")
    return view


async def _sectors(app: ShellApp, pilot: Pilot) -> MktsView:
    view = await _open(app, pilot)
    await pilot.click("#view-mkts #mkts-sectors")
    await _shows(pilot, app, "Technology")
    return view


async def _detail(app: ShellApp, pilot: Pilot) -> MktsView:
    view = await _sectors(app, pilot)
    await pilot.press("enter")
    await _shows(pilot, app, "Industries (2)")
    return view


def _pane(view: MktsView) -> SectorDetailPane:
    return view.query_one(SectorDetailPane)


def _detail_title(view: MktsView) -> str:
    """What the title widget was handed, which the painted screen may not show."""
    return str(view.query_one("#mkts-detail-title", Static).render())


def test_the_mkts_key_builds_a_mkts_view() -> None:
    assert tui_views._VIEW_CLASSES["mkts"] is MktsView


def test_the_screen_binds_reload_selection_and_closing_only() -> None:
    bound = {binding.key for binding in MktsView.BINDINGS}

    assert bound == {"r", "up", "down", "enter", "escape"}


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_FULL, _COMPACT])
async def test_the_quotes_are_listed_by_market(mkts_env, world, size) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=size) as pilot:
        await _open(app, pilot)

        assert _has(app, "MKTS  quotes  fetched 2026-12-12  age 5 h")
        assert _has(app, "currency not stored")
        assert _has(app, "US  as of 2026-12-11")
        assert _has(app, "GB  as of 2026-12-11")
        row = next(r for r in _screen_lines(app) if "S&P 500" in r)
        assert {"6,912.45", "+85.30", "+1.25%", "CLOSED"} <= set(row.split())
        assert world.calls == ["market_quotes"]


@pytest.mark.asyncio
async def test_no_quote_says_so(mkts_env, world) -> None:
    world.quote_board = make_quote_board()
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "mkts", pilot)

        await _shows(pilot, app, "no market quotes stored yet")


@pytest.mark.asyncio
async def test_a_failed_read_says_so_and_reload_reads_again(mkts_env, world) -> None:
    world.errors["market_quotes"] = RuntimeError("db.internal refused")
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "mkts", pilot)
        await _shows(pilot, app, "could not read the quotes")
        assert not _has(app, "db.internal")

        del world.errors["market_quotes"]
        await pilot.press("r")

        await _shows(pilot, app, "S&P 500")


@pytest.mark.asyncio
async def test_the_chips_switch_between_quotes_and_sectors(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        assert not view.query_one("#mkts-regions").display

        await pilot.click("#view-mkts #mkts-sectors")

        await _shows(pilot, app, "MKTS  sectors US")
        assert _has(app, "31.7%")
        assert view.query_one("#mkts-region-CA", Button).region.right <= _COMPACT[0]
        assert not _has(app, "S&P 500")
        await pilot.click("#view-mkts #mkts-quotes")
        await _shows(pilot, app, "S&P 500")


@pytest.mark.asyncio
async def test_a_region_without_data_says_so(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _sectors(app, pilot)

        await pilot.click("#view-mkts #mkts-region-IT")

        await _shows(pilot, app, "no sector data for this region")
        assert not _has(app, "Technology")


@pytest.mark.asyncio
async def test_a_sector_opens_its_companies(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _detail(app, pilot)

        assert _has(app, "Technology, US  as of 2026-12-11")
        assert _has(app, "Semiconductors, Software")
        assert _has(app, "NVIDIA Corporation")
        assert view.query_one("#mkts-close", Button).display


@pytest.mark.asyncio
async def test_a_click_opens_the_sector_that_was_clicked(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _sectors(app, pilot)

        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, 1))

        await _shows(pilot, app, "Oil and gas")
        assert _pane(view).key == "energy"
        assert _has(app, "no companies stored")


@pytest.mark.asyncio
@pytest.mark.parametrize("closer", ["escape", "button"])
async def test_the_sector_closes_on_escape_and_on_its_button(
    mkts_env, world, closer
) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _detail(app, pilot)

        if closer == "escape":
            await pilot.press("escape")
        else:
            await pilot.click("#view-mkts #mkts-close")

        await waited_until(
            pilot, lambda: not _pane(view).display, "the sector to be closed"
        )
        assert _pane(view).key is None
        assert not view.query_one("#mkts-close", Button).display


@pytest.mark.asyncio
async def test_a_company_click_opens_des(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_FULL) as pilot:
        await _detail(app, pilot)
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=_FULL[0], height=_FULL[1]
        )
        await pilot.pause()

        await pilot.click(_COMPANY_ROWS, offset=(_CLICK_COLUMN, 0))

        await waited_until(
            pilot, lambda: "des" in app.workspace.visible_keys(), "DES to open"
        )
        assert set(app.workspace.visible_keys()) == {"mkts", "des"}
        assert app.workspace.ticker == "NVDA"


@pytest.mark.asyncio
async def test_the_keys_move_over_the_companies_and_open_one(mkts_env, world) -> None:
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _detail(app, pilot)

        await pilot.press("down", "enter")

        await _shows(pilot, app, "ZZZ is not in the universe")
        assert app.workspace.ticker is None
        await pilot.press("up", "enter")
        await waited_until(
            pilot, lambda: app.workspace.ticker == "NVDA", "NVDA to be linked"
        )


@pytest.mark.asyncio
async def test_a_late_detail_is_dropped(mkts_env, world, monkeypatch) -> None:
    release, delivered = threading.Event(), []
    read_detail = observe.market_sector_detail
    apply_detail = SectorDetailPane._apply

    def _held_back(session: Any, sector_key: str, region: str) -> Any:
        if sector_key == "technology":
            release.wait(_WAIT_SECONDS)
        return read_detail(session, sector_key, region)

    def _noted(pane: SectorDetailPane, answer: Any) -> None:
        apply_detail(pane, answer)
        delivered.append(answer.identity.symbol)

    monkeypatch.setattr(observe, "market_sector_detail", _held_back)
    monkeypatch.setattr(SectorDetailPane, "_apply", _noted)
    app = _make_shell(mkts_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _sectors(app, pilot)
        await pilot.press("enter")
        await pilot.click(_ROWS, offset=(_CLICK_COLUMN, 1))
        await _shows(pilot, app, "Oil and gas")

        release.set()
        await waited_until(pilot, lambda: "technology" in delivered, "the late answer")

        assert _pane(view).key == "energy"
        assert _has(app, "Oil and gas")
        assert not _has(app, "Semiconductors")


@pytest.mark.asyncio
async def test_a_failed_detail_says_so_and_reload_reads_it_again(
    mkts_env, world
) -> None:
    world.errors["market_sector_detail"] = RuntimeError("db.internal refused")
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _sectors(app, pilot)
        await pilot.press("enter")
        await _shows(pilot, app, "could not read the sector")
        assert not _has(app, "db.internal")

        del world.errors["market_sector_detail"]
        await pilot.press("r")

        await _shows(pilot, app, "Industries (2)")


@pytest.mark.asyncio
async def test_a_hostile_sector_name_is_cleaned_before_and_after_a_failed_read(
    mkts_env, world, monkeypatch
) -> None:
    release = threading.Event()
    read_detail = observe.market_sector_detail

    def _held_back(session: Any, sector_key: str, region: str) -> Any:
        release.wait(_WAIT_SECONDS)
        return read_detail(session, sector_key, region)

    monkeypatch.setattr(observe, "market_sector_detail", _held_back)
    hostile = make_sector(name=_HOSTILE_NAME)
    world.sector_boards["US"] = make_sector_board("US", hostile)
    world.errors["market_sector_detail"] = RuntimeError("db.internal refused")
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        await pilot.click("#view-mkts #mkts-sectors")
        await _shows(pilot, app, "Evil")

        await pilot.press("enter")
        await _shows(pilot, app, "reading the sector…")
        pending = _detail_title(view)
        release.set()
        await _shows(pilot, app, "could not read the sector;")

        assert (pending, _detail_title(view)) == (_CLEANED_TITLE, _CLEANED_TITLE)
        rows = _screen_lines(app)
        assert not any(mark in row for row in rows for mark in "\x1b\x9b")


@pytest.mark.asyncio
async def test_quotes_that_arrive_after_the_mode_changed_are_dropped(
    mkts_env, world, monkeypatch
) -> None:
    release = threading.Event()
    read_quotes = observe.market_quotes

    def _held_back(session: Any) -> Any:
        release.wait(_WAIT_SECONDS)
        return read_quotes(session)

    monkeypatch.setattr(observe, "market_quotes", _held_back)
    app = _make_shell(mkts_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await open_view(app, "mkts", pilot)
        await _shows(pilot, app, "reading the quotes")
        await pilot.click("#view-mkts #mkts-sectors")
        await _shows(pilot, app, "reading the sector data")

        release.set()

        await _shows(pilot, app, "Technology")
        assert not _has(app, "S&P 500")
