"""The SEC hub: one row for each screen, with what is stored and how fresh it is.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeEtfWorld``, and a poll tick is driven by hand so a test decides when the
read starts and when its answer is painted. What each row says is decided by the pure
model (``test_sec_model.py``); here the question is that the rows reach the screen at
80x24 as well as at the full size, drawn as literal text, that the arrow keys move a
visible cursor, and that a click or ``enter`` on a row opens that function through the
workspace with the linked symbol already set.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
import threading
import time
from collections.abc import Callable

import pytest
from _etf_fakes import FakeEtfWorld
from _instrument_fakes import (
    make_empty_summary,
    make_profile,
    make_statement_summary,
    make_stored_summary,
)
from _workspace_helpers import open_view, scrolled_until, waited_until
from portopt_db.instrument_views import PeriodKind, StatementKind
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``sec_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.instrument_text import delisted_banner
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.open_instrument import OpenInstrument
from fund.tui._views.sec import SecView
from fund.tui._views.sec_model import (
    ROW_KEYS,
    build_sec_header,
    build_sec_rows,
    row_label,
)
from fund.tui.app import ShellApp
from fund.tui.workspace import Arrangement

_FULL = (188, 48)
_COMPACT = (80, 24)
# Too short for the rows of a full stock, so the hub has to scroll.
_SHORT = (80, 14)
_COLUMNS = 80
_WAIT_SECONDS = 10.0
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
_STORED_CODES = ["HDS", "INS", "OMON", "FIL", "N", "EVT"]
# The rows of a share; a fund has two more.
_ALL_CODES = ["GP", "DES", "FA", "ANR", *_STORED_CODES]
_FUND_CODES = [*_ALL_CODES, "HOLD", "MIX"]
_FUND_KEYS = ("hold", "mix")
_CODE_ALTERNATIVES = "|".join(_FUND_CODES)
_ROW_START = re.compile(rf"(?:▸| ) ({_CODE_ALTERNATIVES}) {{2,}}\S")
_CURSOR = re.compile(rf"▸ ({_CODE_ALTERNATIVES}) {{2,}}")
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_FULL_FA_ROW = (
    "4 statements  annual to 2026-09-27  quarterly to 2026-09-30  valuation 2026-12-12"
)
_NO_ANALYSTS = {
    "analyst_count": None,
    "recommendations_updated_at": None,
    "actions_total": 0,
    "last_action": None,
    "target_updated_at": None,
}


def _every_group():
    """Three statements, each annual and quarterly, and the valuation panel."""
    groups = []
    for kind in (StatementKind.INCOME, StatementKind.BALANCE, StatementKind.CASH_FLOW):
        groups.append(make_statement_summary(kind=kind))
        groups.append(
            make_statement_summary(
                kind=kind,
                period_kind=PeriodKind.QUARTERLY,
                newest=dt.date(2026, 9, 30),
            )
        )
    groups.append(
        make_statement_summary(
            kind=StatementKind.VALUATION,
            period_kind=PeriodKind.POINT_IN_TIME,
            newest=dt.date(2026, 12, 12),
        )
    )
    return tuple(groups)


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of every stored stamp is measured against."""
    monkeypatch.setattr(SecView, "_now", lambda self: _NOW)


@pytest.fixture
def sec_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeEtfWorld:
    """Two stocks, a fund, a markup name, a listing with nothing and a delisted one."""
    world = FakeEtfWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.profiles[listing.id] = make_profile(symbol=symbol)
        world.summaries[listing.id] = make_stored_summary(statements=_every_group())
    fund = world.add_instrument("ETFX", name="Fund Inc")
    world.kinds[fund.id] = "ETF"
    world.profiles[fund.id] = make_profile(symbol="ETFX", instrument_type="ETF")
    world.summaries[fund.id] = make_stored_summary(
        statements=(),
        estimates_updated_at=None,
        instrument_type="ETF",
        holdings_count=10,
        holdings_updated_at=_STAMP,
        mix_updated_at=_STAMP,
        **_NO_ANALYSTS,
    )
    markup = world.add_instrument("MARK", name="[red]Mark[/]\x1b[31m Corp")
    world.summaries[markup.id] = make_stored_summary(statements=_every_group())
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.summaries[old.id] = make_stored_summary(statements=_every_group())
    only_news = world.add_instrument("NEWS", name="News Inc")
    world.summaries[only_news.id] = dataclasses.replace(
        make_empty_summary(),
        news_total=3,
        news_fetched_at=_STAMP,
        news_newest=_NOW,
    )
    return world


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    """Pause until ``condition`` holds, failing after :data:`_WAIT_SECONDS`."""
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> SecView:
    """Open SEC, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "sec", pilot)
    assert isinstance(view, SecView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


def _row_starts(app: ShellApp) -> dict[str, int]:
    """The screen row each hub row starts on, by its code."""
    starts: dict[str, int] = {}
    for at, row in enumerate(_screen_lines(app)):
        found = _ROW_START.search(row)
        if found and found.group(1) not in starts:
            starts[found.group(1)] = at
    return starts


def _row_block(app: ShellApp, code: str) -> list[str]:
    """The screen rows of one hub row: its first line and every continuation line."""
    rows = _screen_lines(app)
    starts = _row_starts(app)
    first = starts[code]
    later = [at for at in starts.values() if at > first]
    # A row ends where the next begins; the last one ends at the first blank line.
    blank = next((at for at in range(first, len(rows)) if not rows[at].strip()), None)
    end = min([*later, *([blank] if blank is not None else [])], default=len(rows))
    return [row.rstrip() for row in rows[first:end]]


def _words(text: str | list[str]) -> str:
    """Some text or screen rows with every run of spaces made a single space."""
    return " ".join(" ".join([text] if isinstance(text, str) else text).split())


def _trimmed(app: ShellApp, code: str) -> list[str]:
    """The rows of one hub row without the margin the panel puts in front of them."""
    return [row.strip() for row in _row_block(app, code)]


def _cursor(app: ShellApp) -> list[str]:
    """The codes of the rows that carry the cursor marker."""
    return [
        found.group(1) for row in _screen_lines(app) if (found := _CURSOR.search(row))
    ]


def _symbol_with_the_row(key: str) -> str:
    """A listing whose hub has the row of ``key``."""
    return "ETFX" if key in _FUND_KEYS else "AAA"


# --- the registry ----------------------------------------------------------------


def test_the_sec_key_builds_a_sec_view() -> None:
    assert tui_views._VIEW_CLASSES["sec"] is SecView
    assert issubclass(SecView, InstrumentView)


def test_a_chosen_row_posts_the_message_the_workspace_handles() -> None:
    message = SecView.Selected("fa")

    assert SecView.Selected.handler_name == "on_sec_view_selected"
    assert message.key == "fa"


# --- what the hub shows ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_shows_its_header_and_one_row_for_each_screen(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert any(row.strip() == build_sec_header("AAA", "AAA Inc") for row in rows)
        starts = _row_starts(app)
        assert list(starts) == _ALL_CODES
        assert list(starts.values()) == sorted(starts.values())
        text = {code: _row_block(app, code) for code in starts}
        assert [len(block) for block in text.values()] == [1] * len(_ALL_CODES)
        assert text["GP"][0].strip() == "▸ GP    price chart"
        assert text["DES"][0].strip() == "DES   profile updated 2026-12-12  age 4 h"
        assert text["FA"][0].strip() == f"FA    {_FULL_FA_ROW}  age 4 h"
        assert text["ANR"][0].strip() == (
            "ANR   30 analysts  last action 2026-12-11  targets updated 2026-12-12"
            "  age 4 h"
        )


@pytest.mark.asyncio
async def test_a_stock_shows_one_row_for_each_stored_data_screen(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert [_trimmed(app, code) for code in _STORED_CODES] == [
            ["HDS   updated 2026-12-12  age 4 h"],
            ["INS   187 transactions  updated 2026-12-12  age 4 h"],
            ["OMON  24 expiries  snapshot 2026-12-12  age 11 h"],
            ["FIL   310 filings  newest 2026-12-09"],
            ["N     262 articles  fetched 2026-12-12  age 4 h  newest 2026-12-11"],
            ["EVT   93 dividends  next earnings 2027-01-28  age 4 h"],
        ]


@pytest.mark.asyncio
async def test_the_rows_agree_with_the_pure_model(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        summary = world.summaries[world.instruments["AAA"].id]
        for row in build_sec_rows(summary, _NOW):
            label = row_label(row, selected=row.key == "gp")
            assert _row_block(app, row.code)[0].strip() == f"{label}{row.text}".strip()


@pytest.mark.asyncio
async def test_at_80_by_24_every_row_fits_and_the_statement_row_wraps_under_its_text(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        assert all(len(row.rstrip()) <= _COLUMNS for row in _screen_lines(app))
        fa = _row_block(app, "FA")
        assert len(fa) > 1
        assert _words(fa) == _words(f"FA {_FULL_FA_ROW} age 4 h")
        first_text_at = fa[0].index("4 statements")
        for continuation in fa[1:]:
            assert continuation.startswith(" " * first_text_at)
            assert continuation[first_text_at] != " "
        assert view.max_scroll_x == 0
        anr = _row_block(app, "ANR")
        assert _words(anr) == _words(
            "ANR 30 analysts last action 2026-12-11 targets updated 2026-12-12 age 4 h"
        )


@pytest.mark.asyncio
async def test_a_wrapped_row_breaks_between_its_parts_never_inside_one(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        fa = _row_block(app, "FA")
        anr = _row_block(app, "ANR")
        assert len(fa) > 1
        assert len(anr) > 1
        for part in (
            "4 statements",
            "annual to 2026-09-27",
            "quarterly to 2026-09-30",
            "valuation 2026-12-12",
            "age 4 h",
        ):
            assert sum(part in line for line in fa) == 1, part
        for part in (
            "30 analysts",
            "last action 2026-12-11",
            "targets updated 2026-12-12",
            "age 4 h",
        ):
            assert sum(part in line for line in anr) == 1, part


@pytest.mark.asyncio
async def test_the_rows_are_wrapped_again_when_the_terminal_is_resized(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        assert len(_row_block(app, "FA")) == 2

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        assert len(_row_block(app, "FA")) == 1

        await pilot.resize_terminal(*_COMPACT)
        await pilot.pause()
        assert len(_row_block(app, "FA")) == 2


def _body(view: SecView) -> VerticalScroll:
    """The scrolling body the hub rows sit in."""
    assert view.BODY_SCROLL_ID is not None
    return view.query_one(f"#{view.BODY_SCROLL_ID}", VerticalScroll)


@pytest.mark.asyncio
async def test_at_188_by_48_the_hub_shows_every_row_without_scrolling(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert list(_row_starts(app)) == _ALL_CODES
        assert _body(view).max_scroll_y == 0
        assert all(len(_row_block(app, code)) == 1 for code in _ALL_CODES)


@pytest.mark.asyncio
async def test_at_80_by_24_every_row_fits_the_width_and_the_last_row_is_in_view(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")

        assert list(_row_starts(app)) == _ALL_CODES
        assert all(len(row.rstrip()) <= _COLUMNS for row in _screen_lines(app))
        assert view.max_scroll_x == 0
        assert _body(view).max_scroll_x == 0


@pytest.mark.asyncio
async def test_at_80_by_24_a_stale_listing_still_fits_the_width_with_every_row_in_view(
    sec_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(SecView, "_now", lambda self: _ELEVEN_DAYS_LATER)
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        assert all(len(row.rstrip()) <= _COLUMNS for row in _screen_lines(app))
        assert list(_row_starts(app)) == _ALL_CODES
        assert "stale" in "".join(_row_block(app, "N"))


@pytest.mark.asyncio
async def test_at_80_by_24_the_last_row_is_clickable(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        await pilot.click("#sec-row-evt")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("evt",)
        assert app.workspace.view("evt").symbol == "AAA"


@pytest.mark.asyncio
async def test_on_a_short_terminal_the_cursor_scrolls_the_last_row_into_view(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_SHORT) as pilot:
        view = await _show(app, pilot, "AAA")
        assert _body(view).max_scroll_y > 0
        assert "EVT" not in _row_starts(app)

        await pilot.press(*["down"] * (len(ROW_KEYS) - 1))
        await scrolled_until(pilot, _body(view), lambda: _cursor(app) == ["EVT"])

        assert view.selected_key == "evt"
        assert _row_block(app, "EVT")[0].strip().startswith("▸ EVT   93 dividends")


@pytest.mark.asyncio
async def test_on_a_short_terminal_the_last_row_is_clickable_once_scrolled_to(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_SHORT) as pilot:
        body = _body(await _show(app, pilot, "AAA"))

        await pilot.press("end")
        # At rest, so that the click lands on a row that is no longer moving.
        await scrolled_until(pilot, body, lambda: body.scroll_y == body.max_scroll_y)
        assert "EVT" in _row_starts(app)
        await pilot.click("#sec-row-evt")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("evt",)
        assert app.workspace.view("evt").symbol == "AAA"


@pytest.mark.asyncio
async def test_the_page_keys_scroll_the_hub_and_the_arrows_still_move_the_cursor(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_SHORT) as pilot:
        view = await _show(app, pilot, "AAA")
        body = _body(view)

        await pilot.press("pagedown")
        await scrolled_until(pilot, body, lambda: body.scroll_y > 0)
        await pilot.press("home")
        await scrolled_until(pilot, body, lambda: body.scroll_y == 0)

        await pilot.press("down")
        assert view.selected_key == "des"


@pytest.mark.asyncio
async def test_a_fund_shows_its_statement_row_as_no_statements_fund(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "ETFX")

        assert _trimmed(app, "FA") == ["FA    no statements (fund)"]
        assert _trimmed(app, "ANR") == ["ANR   none stored"]
        assert _row_block(app, "DES")[0].strip().startswith("DES   profile updated")
        assert _trimmed(app, "HDS") == ["HDS   updated 2026-12-12  age 4 h"]
        assert _trimmed(app, "FIL") == ["FIL   310 filings  newest 2026-12-09"]


@pytest.mark.asyncio
async def test_a_listing_with_nothing_stored_still_shows_every_row(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "EMPTY")

        assert [_trimmed(app, code) for code in _ALL_CODES] == [
            ["▸ GP    price chart"],
            ["DES   none stored"],
            ["FA    none stored"],
            ["ANR   none stored"],
            ["HDS   none stored"],
            ["INS   none stored"],
            ["OMON  none stored"],
            ["FIL   none stored"],
            ["N     none stored"],
            ["EVT   none stored"],
        ]
        assert any("SEC EMPTY  Empty Inc" in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_a_listing_that_stores_only_news_still_shows_the_hub(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "NEWS")

        assert view.message_text == ""
        assert _trimmed(app, "N") == [
            "N     3 articles  fetched 2026-12-12  age 4 h  newest 2026-12-12"
        ]
        assert _trimmed(app, "DES") == ["DES   none stored"]
        assert _trimmed(app, "HDS") == ["HDS   none stored"]


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_its_banner_and_the_rows_it_has(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert any(view.banner_text in row for row in _screen_lines(app))
        assert _row_block(app, "FA")[0].strip().startswith("FA    4 statements")


@pytest.mark.asyncio
async def test_stale_rows_carry_the_flag_and_the_age_and_the_chart_row_does_not(
    sec_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(SecView, "_now", lambda self: _ELEVEN_DAYS_LATER)
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        for code in ("DES", "FA", "ANR", "HDS", "INS", "EVT"):
            block = _row_block(app, code)[0]
            assert block.endswith("  stale, age 11.0 d"), code
        omon = _row_block(app, "OMON")[0]
        assert omon.endswith("  stale, age 11.3 d")
        news = _row_block(app, "N")[0]
        assert "fetched 2026-12-12  stale, age 11.0 d  newest 2026-12-11" in news
        for code in ("GP", "FIL"):
            plain = _row_block(app, code)[0]
            assert "stale" not in plain, code
            assert "age" not in plain, code


@pytest.mark.asyncio
async def test_a_fresh_row_shows_its_age_and_no_flag(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        for code in ("DES", "FA", "ANR", "HDS", "INS", "EVT"):
            block = _row_block(app, code)[0]
            assert block.endswith("  age 4 h"), code
            assert "stale" not in block
        assert _row_block(app, "OMON")[0].endswith("  age 11 h")
        assert "stale" not in _row_block(app, "N")[0]


@pytest.mark.asyncio
async def test_database_text_in_a_name_is_drawn_literally(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "MARK")

        header = next(row for row in _screen_lines(app) if "SEC MARK" in row)
        assert header.strip() == "SEC MARK  [red]Mark[/][31m Corp"
        assert "\x1b" not in "".join(_screen_lines(app))


# --- what a read costs ----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", ["AAA", "ETFX", "EMPTY"])
async def test_the_hub_reads_the_summary_and_no_profile(
    sec_env, world, symbol: str
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, symbol)

        assert world.calls.count("instrument_for") == 1
        assert "summary" in world.calls
        assert "profile" not in world.calls


@pytest.mark.asyncio
async def test_a_fund_without_a_profile_has_no_statements_and_its_fund_rows(
    sec_env, world
) -> None:
    fund_id = world.instruments["ETFX"].id
    del world.profiles[fund_id]
    world.summaries[fund_id] = dataclasses.replace(
        world.summaries[fund_id], profile_updated_at=None
    )
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "ETFX")

        assert _trimmed(app, "FA") == ["FA    no statements (fund)"]
        assert {"HOLD", "MIX"} <= set(_row_starts(app))


# --- the cursor -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_cursor_starts_on_the_first_row_and_the_arrows_move_it(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        assert _cursor(app) == ["GP"]
        assert view.selected_key == "gp"

        await pilot.press("down")
        assert _cursor(app) == ["DES"]
        assert view.selected_key == "des"

        await pilot.press("down", "down")
        assert _cursor(app) == ["ANR"]

        await pilot.press("up")
        assert _cursor(app) == ["FA"]


@pytest.mark.asyncio
async def test_the_cursor_stops_at_the_first_and_the_last_row(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("up", "up")
        assert view.selected_key == ROW_KEYS[0]
        await pilot.press(*["down"] * (len(ROW_KEYS) + 2))
        # The two rows of a fund are hidden for a share, so the cursor skips them.
        assert view.selected_key == "evt"
        assert _cursor(app) == ["EVT"]


# --- the rows of a fund ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_fund_shows_its_hold_and_mix_rows(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "ETFX")

        assert list(_row_starts(app)) == _FUND_CODES
        assert _trimmed(app, "HOLD") == [
            "HOLD  10 holdings  updated 2026-12-12  age 4 h"
        ]
        assert _trimmed(app, "MIX") == ["MIX   updated 2026-12-12  age 4 h"]


@pytest.mark.asyncio
async def test_at_80_by_24_a_fund_shows_every_row_without_scrolling_sideways(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "ETFX")

        assert list(_row_starts(app)) == _FUND_CODES
        assert all(len(row.rstrip()) <= _COLUMNS for row in _screen_lines(app))
        assert view.max_scroll_x == 0
        assert _body(view).max_scroll_x == 0


@pytest.mark.asyncio
async def test_a_share_shows_neither_a_hold_nor_a_mix_row(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ETFX")
        app.workspace.set_ticker("AAA")
        await waited_until(
            pilot, lambda: list(_row_starts(app)) == _ALL_CODES, "the rows of a share"
        )

        assert [view.query_one(f"#sec-row-{key}").display for key in _FUND_KEYS] == [
            False,
            False,
        ]


@pytest.mark.asyncio
async def test_the_cursor_on_a_fund_row_moves_back_onto_a_shares_rows(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "ETFX")
        await pilot.press(*["down"] * (len(ROW_KEYS) - 1))
        assert view.selected_key == "mix"

        app.workspace.set_ticker("AAA")
        await waited_until(
            pilot, lambda: _cursor(app) == ["EVT"], "the cursor on the last row"
        )

        assert view.selected_key == "evt"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", _FUND_KEYS)
async def test_a_click_on_a_fund_row_opens_it_with_the_linked_symbol(
    sec_env, world, key: str
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "ETFX")

        await pilot.click(f"#sec-row-{key}")
        await waited_until(
            pilot, lambda: app.workspace.visible_keys() == (key,), f"{key} shown"
        )

        assert app.workspace.view(key).symbol == "ETFX"


@pytest.mark.asyncio
async def test_the_cursor_stays_on_its_row_when_the_listing_is_read_again(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("down", "down")

        await pilot.press("r")
        await _load(app, pilot)

        assert view.selected_key == "fa"
        assert _cursor(app) == ["FA"]


# --- opening a function ---------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_opens_the_selected_function_in_place_of_the_hub(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        await pilot.press("down")

        await pilot.press("enter")
        await pilot.pause()

        workspace = app.workspace
        assert workspace.visible_keys() == ("des",)
        assert workspace.active_key == "des"
        assert workspace.view("des").symbol == "AAA"
        assert workspace.ticker == "AAA"
        focused = app.focused
        assert focused is not None
        assert workspace.view("des") in focused.ancestors_with_self


@pytest.mark.asyncio
async def test_a_click_on_the_statement_row_opens_it_with_the_linked_symbol(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BBB")

        await pilot.click("#sec-row-fa")
        await pilot.pause()

        workspace = app.workspace
        assert workspace.visible_keys() == ("fa",)
        view = workspace.view("fa")
        assert view.symbol == "BBB"
        await _load(app, pilot)
        assert view.shown_symbol == "BBB"
        assert workspace.view("sec").symbol == "BBB"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", [code.lower() for code in _STORED_CODES])
async def test_a_click_on_a_stored_data_row_opens_it_with_the_linked_symbol(
    sec_env, world, key: str
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "BBB")

        await pilot.click(f"#sec-row-{key}")
        await pilot.pause()

        workspace = app.workspace
        assert workspace.visible_keys() == (key,)
        view = workspace.view(key)
        assert isinstance(view, InstrumentView)
        assert view.symbol == "BBB"
        await _load(app, pilot)
        assert view.shown_symbol == "BBB"
        assert workspace.view("sec").symbol == "BBB"


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ROW_KEYS[1:])
async def test_a_chosen_row_shows_its_data_without_waiting_for_a_tick(
    sec_env, world, key
) -> None:
    symbol = _symbol_with_the_row(key)
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, symbol)
        before = world.calls.count("instrument_for")

        await pilot.press(*(["down"] * ROW_KEYS.index(key)), "enter")
        view = app.workspace.view(key)
        assert isinstance(view, InstrumentView)
        await _until(pilot, lambda: view.shown_symbol == symbol)

        assert app.workspace.visible_keys() == (key,)
        assert world.calls.count("instrument_for") > before


@pytest.mark.asyncio
async def test_every_row_opens_its_own_function(sec_env, world) -> None:
    for position, key in enumerate(ROW_KEYS):
        app = _make_shell(sec_env)
        async with app.run_test(size=_FULL) as pilot:
            await _show(app, pilot, _symbol_with_the_row(key))
            await pilot.press(*(["down"] * position), "enter")
            await pilot.pause()

            assert app.workspace.visible_keys() == (key,), key


@pytest.mark.asyncio
async def test_with_two_panels_the_function_opens_beside_the_hub(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=_FULL[0], height=_FULL[1]
        )
        await pilot.pause()
        hub_slot = app.workspace.visible_keys().index("sec")

        await pilot.click("#sec-row-anr")
        await pilot.pause()

        visible = app.workspace.visible_keys()
        assert len(visible) == 2
        assert visible[hub_slot] == "sec"
        assert visible[1 - hub_slot] == "anr"
        assert app.workspace.active_key == "anr"
        assert app.workspace.view("anr").symbol == "AAA"


@pytest.mark.asyncio
async def test_a_function_that_is_already_open_is_only_made_active(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=_FULL[0], height=_FULL[1]
        )
        await pilot.pause()
        app.workspace.show("des", slot=1 - app.workspace.visible_keys().index("sec"))
        await pilot.pause()
        before = app.workspace.visible_keys()

        await pilot.click("#sec-row-des")
        await pilot.pause()

        assert app.workspace.visible_keys() == before
        assert app.workspace.active_key == "des"


# --- a screen that asks for an instrument ---------------------------------------


async def _ask_from_holdings(app: ShellApp, pilot: Pilot, symbol: str) -> None:
    """Post from HOLD what a click on one of its holdings posts, and wait for DES."""
    app.workspace.view("hold").post_message(OpenInstrument(symbol, "hold"))
    await _until(pilot, lambda: app.workspace.active_key == "des")


@pytest.mark.asyncio
async def test_an_open_instrument_message_links_and_shows_des(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "hold", pilot)
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=_FULL[0], height=_FULL[1]
        )
        await pilot.pause()
        source_slot = app.workspace.visible_keys().index("hold")

        await _ask_from_holdings(app, pilot, "BBB")

        visible = app.workspace.visible_keys()
        assert len(visible) == 2
        assert visible[source_slot] == "hold"
        assert visible[1 - source_slot] == "des"
        assert app.workspace.ticker == "BBB"
        des = app.workspace.view("des")
        assert app.focused is des
        await _until(pilot, lambda: des.shown_symbol == "BBB")


@pytest.mark.asyncio
async def test_with_one_panel_des_replaces_the_screen_that_asked(
    sec_env, world
) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "hold", pilot)

        await _ask_from_holdings(app, pilot, "BBB")

        assert app.workspace.visible_keys() == ("des",)
        assert app.workspace.ticker == "BBB"
        des = app.workspace.view("des")
        await _until(pilot, lambda: des.shown_symbol == "BBB")


# --- no row to choose -----------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_with_nothing_linked_opens_nothing(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "sec", pilot)
        await _load(app, pilot)

        await pilot.press("down", "enter")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("sec",)


@pytest.mark.asyncio
async def test_enter_on_an_unknown_symbol_opens_nothing(sec_env, world) -> None:
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        app.workspace.set_ticker("NOPE")
        await pilot.pause()
        await _load(app, pilot)

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("sec",)


@pytest.mark.asyncio
async def test_the_rows_of_the_old_listing_are_not_chosen_while_the_new_one_is_read(
    sec_env, world, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, gate = threading.Event(), threading.Event()
    read = SecView.read

    def held_read(self, session, symbol):
        if symbol == "BBB":
            started.set()
            assert gate.wait(_WAIT_SECONDS)
        return read(self, session, symbol)

    monkeypatch.setattr(SecView, "read", held_read)
    app = _make_shell(sec_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        app.workspace.set_ticker("BBB")
        await _until(pilot, started.is_set)

        await pilot.press("enter")
        await pilot.pause()

        assert app.workspace.visible_keys() == ("sec",)

        gate.set()
        await _until(pilot, lambda: view.shown_symbol == "BBB")
