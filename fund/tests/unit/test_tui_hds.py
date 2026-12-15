"""The HDS screen: a listing's stored holders drawn under a header.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when the read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_hds_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, drawn as literal text, with the sentences
of the shared base around them.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _stored_fakes import (
    FakeStoredWorld,
    make_holder_row,
    make_holders,
    make_major_holders,
)
from _workspace_helpers import open_view, scrolled_until
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``hds_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.hds import HdsView
from fund.tui._views.hds_model import build_hds_text
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_SCROLL = "#hds-scroll"
_SCROLL_STEP = 4
_HOLDERS_PER_LIST = 12
_OVER_NOTE = "over 100% as stored"


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the holders is measured against."""
    monkeypatch.setattr(HdsView, "_now", lambda self: _NOW)


@pytest.fixture
def hds_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _holders(label: str, count: int = _HOLDERS_PER_LIST, **overrides):
    """Holders whose names say which listing and which row they belong to."""
    fields = {
        "institutions": tuple(
            make_holder_row(name=f"{label} Institution {number}")
            for number in range(count)
        ),
        "funds": tuple(
            make_holder_row(name=f"{label} Fund {number}") for number in range(count)
        ),
        **overrides,
    }
    return make_holders(**fields)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Two stocks with holders, a pence listing, an empty stock and a delisted one."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.holders[listing.id] = _holders(symbol)
    uk = world.add_instrument("UK", name="UK plc", currency="GBp")
    world.holders[uk.id] = _holders("UK")
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.holders[old.id] = _holders("OLD")
    return world


def _store(world: FakeStoredWorld, symbol: str, view) -> None:
    world.holders[world.instruments[symbol].id] = view


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> HdsView:
    """Open HDS, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "hds", pilot)
    assert isinstance(view, HdsView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _scrolled_rows(app: ShellApp, pilot: Pilot, view: HdsView) -> list[str]:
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


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _model_lines(world: FakeStoredWorld, view: HdsView, symbol: str) -> list[str]:
    """The lines the model makes of ``symbol``'s holders at the width on screen."""
    listing = world.instruments[symbol]
    text = build_hds_text(
        symbol,
        world.holders[listing.id],
        world.quote_currencies[listing.id],
        _NOW,
        name=listing.name,
        width=layout_width(view.size.width),
    )
    parts = (text.header, text.summary, text.institutions, text.funds)
    return [line for part in parts for line in part.splitlines() if line.strip()]


# --- the registry ----------------------------------------------------------------


def test_the_hds_key_builds_an_hds_view() -> None:
    assert tui_views._VIEW_CLASSES["hds"] is HdsView


# --- what a listing with holders shows ------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_is_drawn_whole_under_its_header(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        rows = await _scrolled_rows(app, pilot, view)
        lines = _model_lines(world, view, "AAA")
        for line in lines:
            assert any(line.rstrip() in row for row in rows), line
        assert lines[0] == "HDS AAA  AAA Inc  updated 2026-12-12  age 4 h"
        assert any("AAA Institution 11 " in row for row in rows)
        assert any("AAA Fund 11 " in row for row in rows)


@pytest.mark.asyncio
async def test_the_header_stays_above_the_body_while_it_scrolls(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        assert _has(app, "HDS AAA  AAA Inc  updated")


@pytest.mark.asyncio
async def test_stale_holders_show_the_flag_and_their_age(
    hds_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(HdsView, "_now", lambda self: _FIVE_DAYS_LATER)
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "HDS AAA")
        assert "stale" in header
        assert "5.0 d" in header


@pytest.mark.asyncio
async def test_fresh_holders_show_their_age_and_no_flag(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "HDS AAA")
        assert "age 4 h" in header
        assert "stale" not in header


# --- units -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_ownership_summary_shows_fractions_as_percent(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "Insiders").split()[-1] == "0.1%"
        assert _row_with(app, "Institutions ").split()[-1] == "62.0%"
        assert _row_with(app, "Institutions (of float)").split()[-1] == "63.0%"
        assert _row_with(app, "Institution count").split()[-1] == "6,000"


@pytest.mark.asyncio
async def test_a_percent_above_one_hundred_is_shown_as_stored_with_its_note(
    hds_env, world
) -> None:
    major = make_major_holders(institutions_percent=Decimal("255.87"))
    _store(world, "AAA", _holders("AAA", major=major))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "Institutions ")
        assert f"25587.0%  {_OVER_NOTE}" in row
        assert _OVER_NOTE not in _row_with(app, "Insiders")


@pytest.mark.asyncio
async def test_a_holder_row_above_one_hundred_percent_is_marked_and_footnoted(
    hds_env, world
) -> None:
    over = make_holder_row(name="Odd Holder", pct_held=Decimal("1.2"))
    _store(world, "AAA", _holders("AAA", institutions=(over,)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "Odd Holder").rstrip().endswith("120.0%*")
        assert _row_with(app, f"* {_OVER_NOTE}").strip() == f"* {_OVER_NOTE}"


@pytest.mark.asyncio
async def test_a_holder_table_with_every_row_under_one_hundred_has_no_footnote(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert not _has(app, f"* {_OVER_NOTE}")


@pytest.mark.asyncio
async def test_a_holder_percent_of_99_95_rounds_half_up_to_100(hds_env, world) -> None:
    row = make_holder_row(name="Edge Holder", pct_held=Decimal("0.9995"))
    _store(world, "AAA", _holders("AAA", institutions=(row,)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "Edge Holder").rstrip().endswith("100.0%")


@pytest.mark.asyncio
async def test_a_pence_listing_labels_the_holder_value_pence(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "UK")

        assert "250.0B pence" in _row_with(app, "UK Institution 0")
        assert "250.0B pence" in _row_with(app, "UK Fund 0")
        assert not _has(app, "250.0B USD")


@pytest.mark.asyncio
async def test_a_dollar_listing_labels_the_holder_value_usd(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "250.0B USD" in _row_with(app, "AAA Institution 0")


@pytest.mark.asyncio
async def test_a_listing_with_no_currency_says_so_in_the_titles(hds_env, world) -> None:
    world.add_instrument("NOCUR", name="No Currency Inc", currency=None)
    _store(world, "NOCUR", _holders("NOCUR"))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "NOCUR")

        assert "currency not stored" in _row_with(app, "Institutional holders")
        assert "250.0B" in _row_with(app, "NOCUR Institution 0")
        assert "250.0B USD" not in _row_with(app, "NOCUR Institution 0")


@pytest.mark.asyncio
async def test_a_missing_value_and_a_missing_share_count_print_a_dash(
    hds_env, world
) -> None:
    bare = make_holder_row(
        name="Bare Holder", shares=None, value=None, date_reported=None
    )
    _store(world, "AAA", _holders("AAA", institutions=(bare,)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "Bare Holder")
        assert row.split()[2:6] == ["-", "-", "-", "8.9%"]
        assert "None" not in row
        assert "nan" not in row.lower()


# --- text that came from the database ----------------------------------------------


@pytest.mark.asyncio
async def test_markup_in_a_holder_name_is_drawn_literally(hds_env, world) -> None:
    row = make_holder_row(name="[red]Fund[/] [link=x]y[/] [b]bold")
    _store(world, "AAA", _holders("AAA", institutions=(row,)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "[red]Fund[/] [link=x]y[/] [b]bold" in _row_with(app, "[red]")


@pytest.mark.asyncio
async def test_a_terminal_escape_in_a_holder_name_never_reaches_the_screen(
    hds_env, world
) -> None:
    row = make_holder_row(name="Evil\x1b[2J\nBank\x9b\x07")
    _store(world, "AAA", _holders("AAA", institutions=(row,)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert not any("\x1b" in row or "\x9b" in row or "\x07" in row for row in rows)
        assert any("Evil[2J Bank" in row for row in rows)


@pytest.mark.asyncio
async def test_a_holder_name_is_text_and_a_click_on_it_links_nothing(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        before = app.workspace.ticker

        row = next(
            at
            for at, text in enumerate(_screen_lines(app))
            if "AAA Institution 0" in text
        )
        await pilot.click(offset=(4, row))
        await pilot.pause()

        assert app.workspace.ticker == before == "AAA"


# --- a listing that has little or nothing stored -----------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_holders_says_none_are_stored(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("holders", "EMPTY"))
        assert not _has(app, "HDS EMPTY")
        assert not view.query_one(_SCROLL, VerticalScroll).display


@pytest.mark.asyncio
async def test_an_empty_list_says_so_while_the_other_list_and_the_summary_stay(
    hds_env, world
) -> None:
    _store(world, "AAA", _holders("AAA", institutions=()))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "no institutional holders stored for AAA")
        assert not _has(app, "no fund holders stored")
        assert _has(app, "AAA Fund 0")
        assert _has(app, "Institution count")


@pytest.mark.asyncio
async def test_holders_without_an_ownership_breakdown_keep_the_tables(
    hds_env, world
) -> None:
    _store(world, "AAA", _holders("AAA", major=None))
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "no ownership breakdown stored for AAA")
        assert _has(app, "AAA Institution 0")


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_holders_it_has(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "HDS OLD" in row)
        assert banner_at < header_at
        assert any("OLD Institution 0" in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_holders_shows_banner_and_sentence(
    hds_env, world
) -> None:
    del world.holders[world.instruments["OLD"].id]
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("holders", "OLD"))


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    hds_env, world
) -> None:
    world.errors["holders"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "HDS AAA")

        del world.errors["holders"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "HDS AAA")
        assert not _has(app, "could not read")


# --- the 80x24 terminal ------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_body_scrolls(hds_env, world) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        assert layout_width(view.size.width) == LINE_WIDTH
        assert scroll.max_scroll_y > 0
        assert not _has(app, "AAA Fund 11")

        rows = await _scrolled_rows(app, pilot, view)

        assert max(len(row) for row in rows) <= _COLUMNS
        for line in _model_lines(world, view, "AAA"):
            assert max(len(line), 1) <= LINE_WIDTH
            assert any(line.rstrip() in row for row in rows), line


@pytest.mark.asyncio
async def test_at_80_by_24_a_blank_column_separates_the_table_from_the_scroll_bar(
    hds_env, world
) -> None:
    # A long name and a wide value make the row as wide as it may be, and the default
    # fund list makes the body tall enough to show a scroll bar.
    long_row = make_holder_row(name="N" * 80, value=999_999_999_999_999)
    _store(world, "AAA", _holders("AAA", institutions=(long_row,) * 3))
    app = _make_shell(hds_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        rows = [row for row in _screen_lines(app) if "NNNN" in row]
        last_text_column = scroll.region.right - scroll.scrollbar_size_vertical - 1
        assert scroll.scrollbar_size_vertical > 0
        assert len(rows) == 3
        assert all(row[last_text_column] == " " for row in rows)
        assert all(row[last_text_column - 1] != " " for row in rows)


@pytest.mark.asyncio
async def test_the_arrow_and_page_keys_scroll_the_body(hds_env, world) -> None:
    app = _make_shell(hds_env)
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


@pytest.mark.asyncio
async def test_a_wider_panel_shows_a_long_holder_name_whole(hds_env, world) -> None:
    name = "The Capital Group Companies Incorporated Retirement Plans Trust"
    _store(world, "AAA", _holders("AAA", institutions=(make_holder_row(name=name),)))
    app = _make_shell(hds_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        assert not _has(app, name)
        assert _has(app, "The Capital Group")

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        assert _has(app, name)


# --- a second symbol ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first_and_starts_at_the_top(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert _has(app, "HDS BBB")
        assert not _has(app, "HDS AAA")
        rows = await _scrolled_rows(app, pilot, view)
        assert any("BBB Institution 0" in row for row in rows)
        assert not any("AAA Institution" in row for row in rows)


@pytest.mark.asyncio
async def test_a_symbol_without_holders_replaces_the_one_before_it(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        assert _has(app, no_data("holders", "EMPTY"))
        assert not _has(app, "HDS AAA")
        assert not _has(app, "Institutional holders")

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert _has(app, "HDS AAA")
        assert not _has(app, no_data("holders", "EMPTY"))


# --- what it reads -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_holders_are_read_once_for_a_symbol_and_again_only_on_reload(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("holders") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("holders") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    hds_env, world
) -> None:
    app = _make_shell(hds_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "hds", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "holders" not in world.calls

        app.workspace.show("hds")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("holders") == 1
        assert _has(app, "HDS AAA")
