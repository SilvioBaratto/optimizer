"""The DES screen: a listing's stored profile drawn in four blocks under a header.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeEtfWorld``, and a poll tick is driven by hand so a test decides when the
read starts and when its answer is painted. What each figure is spelled as is decided
by the pure model (``test_des_model.py``); here the question is that the right lines
reach the screen, at 80x24 as well as at the full size, drawn as literal text, with the
sentences of the shared base around them.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _etf_fakes import FakeEtfWorld, make_facts
from _instrument_fakes import make_profile
from _workspace_helpers import open_view, scrolled_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``des_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.des import DesView
from fund.tui._views.des_model import build_des_text
from fund.tui._views.instrument_text import (
    delisted_banner,
    fund_has_no_statements,
    no_data,
)
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_SCROLL = "#des-scroll"
_SCROLL_STEP = 4
# One distinct word at the very end, so a screen that shows it has scrolled to the end.
_LONG_SUMMARY = " ".join(f"sentence{number}" for number in range(400))


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of a profile is measured against."""
    monkeypatch.setattr(DesView, "_now", lambda self: _NOW)


@pytest.fixture
def des_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeEtfWorld:
    """Two stocks with a profile, one listing without one and a delisted one."""
    world = FakeEtfWorld()
    world.install(monkeypatch)
    for symbol, sector in (("AAA", "Technology"), ("BBB", "Utilities")):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.profiles[listing.id] = make_profile(
            name=f"{symbol} Corp", symbol=symbol, sector=sector
        )
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.profiles[old.id] = make_profile(name="Old Corp", symbol="OLD")
    return world


def _profile_of(world: FakeEtfWorld, symbol: str, **overrides) -> None:
    """Replace the stored profile of ``symbol`` with one built from ``overrides``."""
    fields = {"name": f"{symbol} Corp", "symbol": symbol, **overrides}
    world.profiles[world.instruments[symbol].id] = make_profile(**fields)


def _make_etf(world: FakeEtfWorld, symbol: str, **facts) -> None:
    """Turn ``symbol`` into a fund with stored facts built from ``facts``."""
    listing_id = world.instruments[symbol].id
    world.kinds[listing_id] = "ETF"
    world.facts[listing_id] = make_facts(**facts)
    _profile_of(world, symbol, instrument_type="ETF", summary=None)


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> DesView:
    """Open DES, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "des", pilot)
    assert isinstance(view, DesView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _scrolled_rows(app: ShellApp, pilot: Pilot, view: DesView) -> list[str]:
    """Every row the screen showed while the body scrolled from top to bottom."""
    scroll = view.query_one(_SCROLL, VerticalScroll)
    rows: list[str] = []
    for offset in (
        *range(0, int(scroll.max_scroll_y), _SCROLL_STEP),
        scroll.max_scroll_y,
    ):
        scroll.scroll_to(y=offset, animate=False)
        await scrolled_until(
            pilot, scroll, lambda offset=offset: scroll.scroll_y == offset
        )
        rows.extend(_screen_lines(app))
    return rows


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


# --- the registry ----------------------------------------------------------------


def test_the_des_key_builds_a_des_view() -> None:
    assert tui_views._VIEW_CLASSES["des"] is DesView


# --- what a profile shows --------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_profile_is_drawn_whole_under_its_header(des_env, world) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        profile = world.profiles[world.instruments["AAA"].id]
        text = build_des_text("AAA", "AAA Corp", profile, _NOW)
        rows = _screen_lines(app)
        for part in (text.header, text.identity, text.quote, text.ownership):
            for line in part.splitlines():
                assert any(line.rstrip() in row for row in rows), line
        assert text.header == (
            "DES AAA  AAA Corp  NMS  USD  updated 2026-12-12  age 4 h"
        )


@pytest.mark.asyncio
async def test_a_pence_listing_shows_pence_on_the_price_and_pounds_on_the_market_cap(
    des_env, world
) -> None:
    _profile_of(world, "AAA", name="AAA plc", currency="GBp")
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "198.50 pence" in _row_with(app, "Price ")
        assert "210.75 pence" in _row_with(app, "52-week high")
        market_row = _row_with(app, "Market cap")
        assert "3.0T GBP" in market_row
        assert "pence" not in market_row.split("Market cap")[1]


@pytest.mark.asyncio
async def test_a_stale_profile_shows_the_flag_and_its_age(
    des_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(DesView, "_now", lambda self: _FIVE_DAYS_LATER)
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "DES AAA")
        assert "stale" in header
        assert "5.0 d" in header


@pytest.mark.asyncio
async def test_a_fresh_profile_shows_its_age_and_no_flag(des_env, world) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "DES AAA")
        assert "age 4 h" in header
        assert "stale" not in header


@pytest.mark.asyncio
async def test_a_missing_isin_and_fiscal_year_print_their_own_words(
    des_env, world
) -> None:
    _profile_of(world, "AAA", isin=None, last_fiscal_year_end=None)
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "ISIN").split("ISIN")[1].strip() == "not stored"
        assert _row_with(app, "Last FY ended").split("Last FY ended")[1].strip() == "-"


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_COMPACT, _FULL])
async def test_a_long_company_name_is_shown_whole_on_a_second_header_line(
    des_env, world, size
) -> None:
    name = "Taiwan Semiconductor Manufacturing Company Limited"
    _profile_of(world, "AAA", name=name)
    app = _make_shell(des_env)
    async with app.run_test(size=size) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        first_at = next(at for at, row in enumerate(rows) if "DES AAA" in row)
        assert "age 4 h" in rows[first_at]
        assert name not in rows[first_at]
        assert rows[first_at + 1].strip() == name


@pytest.mark.asyncio
async def test_a_currency_that_is_not_stored_is_said_on_the_screen(
    des_env, world
) -> None:
    _profile_of(world, "AAA", currency=None)
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "currency not stored" in _row_with(app, "DES AAA")
        assert "Quote and valuation (currency not stored)" in "\n".join(
            _screen_lines(app)
        )
        assert _row_with(app, "Price ").split("Price")[1].split()[0] == "198.50"


# --- a listing that is delisted or has no profile ----------------------------------


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_data_it_has(
    des_env, world
) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "DES OLD" in row)
        assert banner_at < header_at
        assert any("Technology" in row for row in rows)


@pytest.mark.asyncio
async def test_a_listing_without_a_profile_row_says_none_is_stored(
    des_env, world
) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        rows = _screen_lines(app)
        assert any(no_data("profile", "EMPTY") in row for row in rows)
        assert not any("DES EMPTY" in row for row in rows)
        assert not view.query_one(_SCROLL, VerticalScroll).display


@pytest.mark.asyncio
async def test_a_delisted_listing_without_a_profile_shows_banner_and_sentence(
    des_env, world
) -> None:
    del world.profiles[world.instruments["OLD"].id]
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        rows = _screen_lines(app)
        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert any(no_data("profile", "OLD") in row for row in rows)


@pytest.mark.asyncio
async def test_an_etf_profile_renders_with_dashes_and_without_the_statements_sentence(
    des_env, world
) -> None:
    _profile_of(
        world,
        "AAA",
        name="AAA Index ETF",
        instrument_type="ETF",
        sector=None,
        industry=None,
        country=None,
        employees=None,
        price=None,
        trailing_pe=None,
        beta=None,
        last_fiscal_year_end=None,
        overall_risk=None,
        summary="Tracks an index.",
    )
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert _row_with(app, "Sector").split("Sector")[1].strip() == "-"
        assert "-" in _row_with(app, "Price ").split("Price")[1]
        assert any("Tracks an index." in row for row in rows)
        assert not any(fund_has_no_statements("AAA") in row for row in rows)
        assert not any("statement" in row.lower() for row in rows)


# --- what a fund adds ------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_etf_shows_its_facts_in_view_at_80_by_24(des_env, world) -> None:
    _make_etf(world, "AAA", description="Tracks an index.")
    app = _make_shell(des_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert max(len(row) for row in rows) <= _COLUMNS
        assert any("ETF facts" in row for row in rows)
        assert "0.22% a year" in _row_with(app, "Expense ratio")
        assert "15.0B USD" in _row_with(app, "Assets")


@pytest.mark.asyncio
async def test_an_etf_without_a_summary_shows_the_fund_description(
    des_env, world
) -> None:
    _make_etf(world, "AAA", description="Tracks an index.")
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert any("Tracks an index." in row for row in _screen_lines(app))


@pytest.mark.asyncio
async def test_a_share_has_no_etf_block_and_reads_no_fund_data(des_env, world) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert not view.query_one("#des-etf").display
        assert not any("ETF facts" in row for row in _screen_lines(app))
        assert "instrument_type" not in world.calls
        assert "facts" not in world.calls


@pytest.mark.asyncio
async def test_a_share_shown_after_a_fund_drops_the_etf_block(des_env, world) -> None:
    _make_etf(world, "AAA")
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        assert any("ETF facts" in row for row in _screen_lines(app))

        app.workspace.set_ticker("BBB")
        await pilot.pause()
        await _load(app, pilot)

        assert not any("ETF facts" in row for row in _screen_lines(app))


# --- text that came from the database --------------------------------------------


@pytest.mark.asyncio
async def test_markup_in_the_summary_and_the_name_is_drawn_literally(
    des_env, world
) -> None:
    _profile_of(
        world,
        "AAA",
        name="[red]AAA[/] Corp",
        summary="Sells [bold]phones[/bold] and [link=x]links[/link].",
    )
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert any("[red]AAA[/] Corp" in row for row in rows)
        assert any("[bold]phones[/bold]" in row for row in rows)
        assert any("[link=x]links[/link]" in row for row in rows)


@pytest.mark.asyncio
async def test_a_terminal_escape_in_a_stored_field_never_reaches_the_screen(
    des_env, world
) -> None:
    _profile_of(
        world,
        "AAA",
        name="AAA \x1b[2J Corp",
        sector="Tech\x1b[31mnology",
        website="https://a.example/\x9b31m",
        summary="Phones.\x07 Red.",
    )
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert not any("\x1b" in row or "\x9b" in row or "\x07" in row for row in rows)
        assert any("Tech[31mnology" in row for row in rows)
        assert any("Phones. Red." in row for row in rows)


# --- the 80x24 terminal ----------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_summary_scrolls(
    des_env, world
) -> None:
    _profile_of(world, "AAA", summary=_LONG_SUMMARY)
    app = _make_shell(des_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        assert scroll.max_scroll_y > 0
        assert not any("sentence399" in row for row in _screen_lines(app))

        rows = await _scrolled_rows(app, pilot, view)

        assert max(len(row) for row in rows) <= _COLUMNS
        assert any("sentence399" in row for row in rows)
        profile = world.profiles[world.instruments["AAA"].id]
        text = build_des_text("AAA", "AAA Corp", profile, _NOW)
        for part in (text.header, text.identity, text.quote, text.ownership):
            for line in part.splitlines():
                assert any(line.rstrip() in row for row in rows), line


@pytest.mark.asyncio
async def test_the_arrow_and_page_keys_scroll_the_body(des_env, world) -> None:
    _profile_of(world, "AAA", summary=_LONG_SUMMARY)
    app = _make_shell(des_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        assert scroll.scroll_y == 0

        await pilot.press("down")
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)
        await pilot.press("end")
        await scrolled_until(
            pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y
        )
        await pilot.press("pageup")
        await scrolled_until(
            pilot, scroll, lambda: scroll.scroll_y < scroll.max_scroll_y
        )
        await pilot.press("home")
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)


# --- a second symbol ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first_and_starts_at_the_top(
    des_env, world
) -> None:
    _profile_of(world, "AAA", name="AAA Corp", summary=_LONG_SUMMARY)
    _profile_of(world, "BBB", name="BBB Corp", sector="Utilities")
    app = _make_shell(des_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        rows = _screen_lines(app)
        assert any("DES BBB" in row for row in rows)
        assert any("Utilities" in row for row in rows)
        assert not any("AAA Corp" in row or "Technology" in row for row in rows)


@pytest.mark.asyncio
async def test_a_symbol_without_a_profile_replaces_the_one_before_it(
    des_env, world
) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        assert any("DES AAA" in row for row in _screen_lines(app))

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        rows = _screen_lines(app)
        assert any(no_data("profile", "EMPTY") in row for row in rows)
        assert not any("DES AAA" in row or "Technology" in row for row in rows)

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        rows = _screen_lines(app)
        assert any("DES AAA" in row for row in rows)
        assert not any(no_data("profile", "EMPTY") in row for row in rows)


# --- what it reads -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_profile_is_read_once_for_a_symbol_and_again_only_on_reload(
    des_env, world
) -> None:
    app = _make_shell(des_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("profile") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("profile") == 2
