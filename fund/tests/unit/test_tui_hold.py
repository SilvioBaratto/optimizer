"""The HOLD screen: what an ETF holds, and the way from a holding to its instrument.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeEtfWorld``. A read starts as soon as a listing is linked, so the tests wait for
what they check instead of driving poll ticks. What each figure is spelled as is decided
by the pure model (``test_hold_model.py``); here the question is that the lines reach
the screen, that a holding can be chosen by key and by click, and that the fund stays
on screen while another listing is linked.
"""

from __future__ import annotations

import datetime as dt
import re
import threading

import pytest
from _etf_fakes import FakeEtfWorld, make_holdings
from _workspace_helpers import open_view, waited_until
from portopt_db.etf_views import HoldingRow
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``hold_env``)
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.etf_screen import EtfScreen
from fund.tui._views.hold import HoldView
from fund.tui.app import ShellApp
from fund.tui.workspace import Arrangement
from fund.tui.workspace.panel import Panel

_FULL = (188, 48)
_COMPACT = (80, 24)
_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_ROWS = "#view-hold #pick-rows"
# The rank tells the row cursor's mark from the one in the active panel's title.
_CURSOR = re.compile(r"▸ \d")
# A column of the rows widget that every row covers, so a click lands on a row's text.
_CLICK_COLUMN = 3
_WAIT_SECONDS = 10.0
_LONG_NAME = "Very Long Holding Name " * 4
_NOT_AN_ETF = "is not an ETF; HOLD shows holdings."


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the holdings is measured against."""
    monkeypatch.setattr(HoldView, "_now", lambda self: _NOW)


@pytest.fixture
def hold_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _fund(
    world: FakeEtfWorld,
    symbol: str,
    *rows: HoldingRow,
    delisted_at: dt.date | None = None,
) -> None:
    """Add an ETF under ``symbol``; with no rows it has no holdings stored."""
    listing = world.add_instrument(
        symbol, name=f"{symbol} Fund", delisted_at=delisted_at
    )
    world.kinds[listing.id] = "ETF"
    if rows:
        world.holdings[listing.id] = make_holdings(rows=rows)


def _rows_of_aaa(first_name: str = "Bravo Inc") -> tuple[HoldingRow, ...]:
    return (
        HoldingRow("BBB", first_name, 0.07, known=True),
        HoldingRow("NESN.SW", "Nestle SA", 0.05, known=False),
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeEtfWorld:
    """Two funds with holdings, one without, and the share the first one holds."""
    world = FakeEtfWorld()
    world.install(monkeypatch)
    _fund(world, "AAA", *_rows_of_aaa())
    _fund(world, "CCC", HoldingRow("DDD", "Delta Corp", 0.09, known=True))
    _fund(world, "EMPTY")
    world.add_instrument("BBB", name="Bravo Inc")
    return world


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _cursor_rows(app: ShellApp) -> list[str]:
    return [row for row in _screen_lines(app) if _CURSOR.search(row)]


async def _drawn(pilot: Pilot, view: EtfScreen, symbol: str) -> None:
    await waited_until(
        pilot, lambda: view.shown_symbol == symbol, f"HOLD to draw {symbol}"
    )


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> HoldView:
    """Open HOLD, link ``symbol`` as the command bar does and wait for its read."""
    view = await open_view(app, "hold", pilot)
    assert isinstance(view, HoldView)
    app.workspace.set_ticker(symbol)
    await _drawn(pilot, view, symbol)
    return view


async def _side_by_side(app: ShellApp, pilot: Pilot) -> None:
    app.workspace.set_arrangement(
        Arrangement.SIDE_BY_SIDE, width=_FULL[0], height=_FULL[1]
    )
    await pilot.pause()


async def _click_row(pilot: Pilot, row: int) -> None:
    await pilot.click(_ROWS, offset=(_CLICK_COLUMN, row))
    await pilot.pause()


# --- the registry ----------------------------------------------------------------


def test_the_hold_key_builds_a_hold_view() -> None:
    assert tui_views._VIEW_CLASSES["hold"] is HoldView


def test_the_hooks_of_an_etf_screen_are_for_a_subclass_to_fill() -> None:
    screen = EtfScreen("hold", "Holdings")

    with pytest.raises(NotImplementedError):
        screen.fetch(None, "AAA")  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        screen.draw(None)  # type: ignore[arg-type]
    assert not screen.is_blank(object())


# --- what a fund and another listing show ----------------------------------------


@pytest.mark.asyncio
async def test_an_etf_lists_its_holdings(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "HOLD AAA  AAA Fund  as of 2026-12-11  age 1.5 d")
        assert _has(app, "top 2 holdings, together 12.0%")
        assert _has(app, "Bravo Inc")
        assert _has(app, "NESN.SW")
        assert [("BBB" in row) for row in _cursor_rows(app)] == [True]
        assert not _has(app, "linked:")


@pytest.mark.asyncio
async def test_a_share_first_says_it_is_not_an_etf(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "BBB")

        assert _has(app, f"BBB {_NOT_AN_ETF}")
        assert not _has(app, "HOLD BBB")
        assert "holdings" not in world.calls


@pytest.mark.asyncio
async def test_a_delisted_share_is_not_said_to_show_stored_data(
    hold_env, world
) -> None:
    world.add_instrument("GONE", name="Gone Inc", delisted_at=dt.date(2026, 6, 30))
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "GONE")

        assert _has(app, f"GONE {_NOT_AN_ETF}")
        assert not _has(app, "delisted")


@pytest.mark.asyncio
async def test_a_fund_without_holdings_says_so(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "EMPTY")

        assert _has(app, "no holdings stored for EMPTY")
        assert not _has(app, "top ")


@pytest.mark.asyncio
async def test_another_etf_replaces_the_list(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        app.workspace.set_ticker("CCC")
        await _drawn(pilot, view, "CCC")

        assert _has(app, "HOLD CCC  CCC Fund")
        assert _has(app, "Delta Corp")
        assert not _has(app, "Bravo Inc")
        assert not _has(app, "linked:")


@pytest.mark.asyncio
async def test_a_share_after_an_etf_keeps_the_etf_on_screen(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")

        assert _has(app, "linked: BBB is not an ETF")
        assert _has(app, "HOLD AAA  AAA Fund")
        assert _has(app, "Nestle SA")
        assert not _has(app, "delisted")


@pytest.mark.asyncio
async def test_a_kept_delisted_etf_still_says_it_is_delisted(hold_env, world) -> None:
    _fund(world, "OLD", *_rows_of_aaa(), delisted_at=dt.date(2026, 6, 30))
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "OLD")
        assert _has(app, "OLD: delisted on 2026-06-30")

        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")

        assert _has(app, "linked: BBB is not an ETF")
        assert _has(app, "OLD: delisted on 2026-06-30; showing what was last stored")
        assert not _has(app, "BBB: delisted")


@pytest.mark.asyncio
async def test_reload_reads_the_kept_etf_again(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")
        fund_id = world.instruments["AAA"].id
        world.holdings[fund_id] = make_holdings(rows=_rows_of_aaa("Renamed Plc"))

        await pilot.press("r")

        await waited_until(pilot, lambda: _has(app, "Renamed Plc"), "the reload")
        assert _has(app, "linked: BBB is not an ETF")


@pytest.mark.asyncio
async def test_a_kept_etf_keeps_the_cursor_and_a_new_one_starts_at_the_top(
    hold_env, world
) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("down")

        app.workspace.set_ticker("BBB")
        await _drawn(pilot, view, "BBB")
        assert [("NESN.SW" in row) for row in _cursor_rows(app)] == [True]

        app.workspace.set_ticker("CCC")
        await _drawn(pilot, view, "CCC")
        assert [("DDD" in row) for row in _cursor_rows(app)] == [True]


# --- choosing a holding ----------------------------------------------------------


@pytest.mark.asyncio
async def test_choosing_a_known_holding_opens_des_and_keeps_the_etf(
    hold_env, world
) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _side_by_side(app, pilot)

        await _click_row(pilot, 0)

        await _drawn(pilot, view, "BBB")
        assert set(app.workspace.visible_keys()) == {"hold", "des"}
        assert app.workspace.active_key == "des"
        assert app.workspace.ticker == "BBB"
        assert app.workspace.view("des").symbol == "BBB"
        assert _has(app, "HOLD AAA  AAA Fund")
        assert _has(app, "linked: BBB is not an ETF")


@pytest.mark.asyncio
async def test_an_unknown_holding_says_not_in_the_universe(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        await _click_row(pilot, 1)

        await waited_until(
            pilot, lambda: _has(app, "NESN.SW is not in the universe"), "the sentence"
        )
        assert app.workspace.ticker == "AAA"
        assert app.workspace.visible_keys() == ("hold",)
        assert [("NESN.SW" in row) for row in _cursor_rows(app)] == [True]


@pytest.mark.asyncio
async def test_the_arrows_move_the_cursor_and_enter_chooses(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.press("down", "down", "enter")
        await waited_until(
            pilot, lambda: _has(app, "is not in the universe"), "the sentence"
        )

        await pilot.press("up")
        await waited_until(
            pilot, lambda: not _has(app, "is not in the universe"), "it to go"
        )
        await pilot.press("enter")
        await waited_until(
            pilot, lambda: app.workspace.visible_keys() == ("des",), "DES"
        )
        assert app.workspace.ticker == "BBB"


@pytest.mark.asyncio
async def test_enter_does_nothing_while_the_next_listing_is_read(
    hold_env, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = threading.Event()
    fetch = HoldView.fetch

    def held_fetch(self, session, symbol):
        if symbol == "CCC":
            assert gate.wait(_WAIT_SECONDS)
        return fetch(self, session, symbol)

    monkeypatch.setattr(HoldView, "fetch", held_fetch)
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        app.workspace.set_ticker("CCC")
        await waited_until(pilot, lambda: _has(app, "reading CCC"), "the read")

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("hold",)
        assert app.workspace.ticker == "CCC"
        gate.set()
        await _drawn(pilot, view, "CCC")


@pytest.mark.asyncio
async def test_an_unlinked_des_shows_the_chosen_holding(hold_env, world) -> None:
    app = _make_shell(hold_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await _side_by_side(app, pilot)
        app.workspace.show("des", slot=1 - app.workspace.visible_keys().index("hold"))
        des = app.workspace.view("des")
        des.refresh_view()
        panel = app.query_one("#panel-des", Panel)
        await waited_until(pilot, lambda: des.shown_symbol == "AAA", "DES on AAA")
        panel.linked = False

        await _click_row(pilot, 0)

        await waited_until(pilot, lambda: des.shown_symbol == "BBB", "DES on BBB")
        assert not panel.linked
        app.workspace.set_ticker("CCC")
        assert des.symbol == "BBB"


# --- how the table is drawn ------------------------------------------------------


@pytest.mark.asyncio
async def test_stored_text_is_drawn_literally(hold_env, world) -> None:
    fund_id = world.instruments["AAA"].id
    world.holdings[fund_id] = make_holdings(rows=_rows_of_aaa("[red]x[/]\x1b[31m"))
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "[red]x[/]")
        assert not _has(app, "\x1b")


@pytest.mark.asyncio
async def test_a_wider_panel_lays_the_table_out_again(hold_env, world) -> None:
    fund_id = world.instruments["AAA"].id
    world.holdings[fund_id] = make_holdings(rows=_rows_of_aaa(_LONG_NAME))
    app = _make_shell(hold_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        assert not _has(app, _LONG_NAME.strip())

        await pilot.resize_terminal(*_FULL)

        await waited_until(
            pilot, lambda: _has(app, _LONG_NAME.strip()), "the whole name"
        )
