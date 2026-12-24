"""The INS screen: a listing's stored insiders drawn in a summary, a roster and a table.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when the read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_ins_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, drawn as literal text, that the
transactions page through what was loaded, and that the sentences of the shared base sit
around them.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _stored_fakes import (
    FakeStoredWorld,
    make_empty_insiders,
    make_insiders,
)
from _workspace_helpers import open_view, scrolled_until
from portopt_db.stored_views import (
    INSIDER_TRANSACTION_LIMIT,
    InsiderTransaction,
    RosterRow,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``ins_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui import views as tui_views
from fund.tui._views.ins import InsView
from fund.tui._views.ins_model import build_ins_text, transactions_page
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
_SCROLL = "#ins-scroll"
_PAGER = "#ins-pager"
_TITLE = "#ins-transactions-title"
_NEXT = "#ins-next"
_PREVIOUS = "#ins-previous"
_SCROLL_STEP = 4
_TOTAL = 895
_LAST_PAGE_PRESSES = 7
_BUTTON_LIT_SECONDS = 0.3


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the insiders is measured against."""
    monkeypatch.setattr(InsView, "_now", lambda self: _NOW)


@pytest.fixture
def ins_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _transactions(label: str, count: int) -> tuple[InsiderTransaction, ...]:
    return tuple(
        InsiderTransaction(
            _DAY - dt.timedelta(days=number),
            f"{label} Insider {number}",
            "CEO",
            "Sale at price 187.13 per share.",
            5000,
            990_000,
            "D",
        )
        for number in range(count)
    )


def _insiders(label: str, count: int = INSIDER_TRANSACTION_LIMIT, **overrides):
    """Insiders whose transaction names say which listing and which row they are."""
    fields = {
        "transactions": _transactions(label, count),
        "transactions_total": _TOTAL if count == INSIDER_TRANSACTION_LIMIT else count,
        "roster": (RosterRow(f"{label} Officer", "CFO", "Sale", _DAY, 1_000_000),),
        **overrides,
    }
    return make_insiders(**fields)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Two stocks with insiders, a pence listing, a short list and a delisted one."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.insiders[listing.id] = _insiders(symbol)
    uk = world.add_instrument("UK", name="UK plc", currency="GBp")
    world.insiders[uk.id] = _insiders("UK")
    short = world.add_instrument("SHORT", name="Short Inc")
    world.insiders[short.id] = _insiders("SHORT", 30)
    quiet = world.add_instrument("QUIET", name="Quiet Inc")
    world.insiders[quiet.id] = _insiders("QUIET", 0)
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.insiders[old.id] = _insiders("OLD")
    return world


def _store(world: FakeStoredWorld, symbol: str, view) -> None:
    world.insiders[world.instruments[symbol].id] = view


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> InsView:
    """Open INS, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "ins", pilot)
    assert isinstance(view, InsView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _scrolled_rows(app: ShellApp, pilot: Pilot, view: InsView) -> list[str]:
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


async def _scrolled_to_the_end(pilot: Pilot, view: InsView) -> VerticalScroll:
    scroll = view.query_one(_SCROLL, VerticalScroll)
    scroll.scroll_end(animate=False)
    await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y)
    return scroll


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _heading_rows(app: ShellApp) -> list[str]:
    """The rows on screen that are the transaction table's column names."""
    return [row for row in _screen_lines(app) if row.strip().startswith("date")]


def _transactions_heading(app: ShellApp) -> list[str]:
    """The column names of the transaction table: the heading that starts at date."""
    return _heading_rows(app)[0].split()


async def _scrolled_to_the_table(app: ShellApp, pilot: Pilot, view: InsView) -> None:
    """Scroll the body until the heading of the transaction table is on screen."""
    scroll = view.query_one(_SCROLL, VerticalScroll)
    scroll.scroll_to_widget(view.query_one("#ins-transactions"), animate=False)
    await scrolled_until(pilot, scroll, lambda: bool(_heading_rows(app)))


def _model_lines(
    world: FakeStoredWorld, view: InsView, symbol: str, page: int = 0
) -> list[str]:
    """The lines the model makes of ``symbol``'s insiders at the width on screen."""
    listing = world.instruments[symbol]
    insiders = world.insiders[listing.id]
    width = layout_width(view.size.width)
    text = build_ins_text(symbol, insiders, _NOW, listing.name, width)
    shown = transactions_page(insiders, page, width, symbol)
    parts = (text.header, text.summary, text.roster, shown.title, shown.status)
    parts += (shown.table,)
    return [line for part in parts for line in part.splitlines() if line.strip()]


# --- the registry ----------------------------------------------------------------


def test_the_ins_key_builds_an_ins_view() -> None:
    assert tui_views._VIEW_CLASSES["ins"] is InsView


# --- what a listing with insiders shows ---------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_is_drawn_whole_under_its_header(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        rows = await _scrolled_rows(app, pilot, view)
        lines = _model_lines(world, view, "AAA")
        for line in lines:
            assert any(line.rstrip() in row for row in rows), line
        assert lines[0] == "INS AAA  AAA Inc  updated 2026-12-12  age 4 h"
        assert any("AAA Officer" in row for row in rows)


@pytest.mark.asyncio
async def test_the_header_stays_above_the_body_while_it_scrolls(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _scrolled_to_the_end(pilot, view)

        assert _has(app, "INS AAA  AAA Inc  updated")


@pytest.mark.asyncio
async def test_stale_insiders_show_the_flag_and_their_age(
    ins_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(InsView, "_now", lambda self: _FIVE_DAYS_LATER)
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "INS AAA")
        assert "stale" in header
        assert "5.0 d" in header


@pytest.mark.asyncio
async def test_fresh_insiders_show_their_age_and_no_flag(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "INS AAA")
        assert "age 4 h" in header
        assert "stale" not in header


@pytest.mark.asyncio
async def test_the_summary_roster_and_first_transaction_show_their_figures(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "Bought").split()[-1] == "1.0K"
        assert _row_with(app, "Sold").split()[-1] == "5.0K"
        assert _row_with(app, "Net").split()[-1] == "-4.0K"
        assert _row_with(app, "Held by all insiders").split()[-1] == "3.0M"
        assert _row_with(app, "AAA Officer").split()[-1] == "1.0M"
        first = _row_with(app, "AAA Insider 0 ")
        assert first.split()[0] == "2026-12-11"
        assert "990.0K USD" in first


# --- units --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_pence_listing_labels_the_insider_value_usd_not_pence(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "UK")

        assert "990.0K USD" in _row_with(app, "UK Insider 0 ")
        assert not _has(app, "pence")


@pytest.mark.asyncio
async def test_a_missing_value_and_a_missing_share_count_print_a_dash(
    ins_env, world
) -> None:
    bare = InsiderTransaction(_DAY, "Bare Insider", "CEO", "Gift", None, None, None)
    _store(world, "AAA", _insiders("AAA", transactions=(bare,), transactions_total=1))
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "Bare Insider")
        assert row.split()[-3:] == ["-", "-", "-"]
        assert "None" not in row
        assert "nan" not in row.lower()


# --- text that came from the database ----------------------------------------------


@pytest.mark.asyncio
async def test_markup_in_a_name_and_a_transaction_type_is_drawn_literally(
    ins_env, world
) -> None:
    hostile = InsiderTransaction(
        _DAY, "[red]Cook[/]", "[b]CEO[/b]", "[link=y]Sale[/] [i]x", 1, 2, "D"
    )
    _store(
        world, "AAA", _insiders("AAA", transactions=(hostile,), transactions_total=1)
    )
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "[red]Cook[/]")
        assert "[link=y]Sale[/] [i]x" in row


@pytest.mark.asyncio
async def test_markup_on_the_roster_is_drawn_literally(ins_env, world) -> None:
    roster = (
        RosterRow("[red]Roster[/]", "[/b]CFO", "[link=y]Sale[/]", _DAY, 1),
        RosterRow("[@click=quit]x", None, None, None, None),
    )
    _store(world, "AAA", _insiders("AAA", roster=roster))
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "[red]Roster[/]")
        assert "[/b]CFO" in row
        assert "[link=y]Sale[/]" in row
        assert _has(app, "[@click=quit]x")


@pytest.mark.asyncio
async def test_a_terminal_escape_in_a_stored_field_never_reaches_the_screen(
    ins_env, world
) -> None:
    hostile = InsiderTransaction(
        _DAY, "Evil\x1b[2J\nName", "Ho\x9bld", "Sa\x07le", 1, 2, "D"
    )
    roster = (RosterRow("Roster\x1b[2JMan", "P\x07", "T\x9b", _DAY, 1),)
    _store(
        world,
        "AAA",
        _insiders("AAA", transactions=(hostile,), transactions_total=1, roster=roster),
    )
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert not any("\x1b" in row or "\x9b" in row or "\x07" in row for row in rows)
        assert any("Evil[2J Name" in row and "Sale" in row for row in rows)
        assert any("Roster[2JMan" in row for row in rows)


@pytest.mark.asyncio
async def test_an_insider_name_is_text_and_a_click_on_it_links_nothing(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = next(
            at for at, text in enumerate(_screen_lines(app)) if "AAA Insider 0 " in text
        )
        await pilot.click(offset=(16, row))
        await pilot.pause()

        assert app.workspace.ticker == "AAA"


# --- a listing that has little or nothing stored -----------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_insiders_says_none_are_stored(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("insiders", "EMPTY"))
        assert not _has(app, "INS EMPTY")
        assert not view.query_one(_SCROLL, VerticalScroll).display


@pytest.mark.asyncio
async def test_a_listing_with_a_summary_and_no_transactions_says_so_in_the_table(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "QUIET")

        assert _has(app, "no insider transactions stored for QUIET")
        assert _has(app, "Held by all insiders")
        assert _has(app, "QUIET Officer")
        assert not view.query_one(_PAGER).display


@pytest.mark.asyncio
async def test_insiders_without_a_summary_or_roster_say_so(ins_env, world) -> None:
    _store(world, "AAA", _insiders("AAA", summary=None, roster=()))
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "no six-month summary stored for AAA")
        assert _has(app, "no insider roster stored for AAA")
        assert _has(app, "AAA Insider 0 ")


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_insiders_it_has(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "INS OLD" in row)
        assert banner_at < header_at
        assert any("OLD Officer" in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_insiders_shows_banner_and_sentence(
    ins_env, world
) -> None:
    _store(world, "OLD", make_empty_insiders())
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("insiders", "OLD"))


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    ins_env, world
) -> None:
    world.errors["insiders"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "INS AAA")

        del world.errors["insiders"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "INS AAA")
        assert not _has(app, "could not read")


# --- the transactions --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_page_lists_the_newest_25_transactions_and_the_status(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _scrolled_to_the_end(pilot, view)

        assert _has(app, "AAA Insider 0 ")
        assert _has(app, "AAA Insider 24 ")
        assert not _has(app, "AAA Insider 25 ")
        assert _has(app, "showing 1-25 (first 200 of 895)")


@pytest.mark.asyncio
async def test_n_and_p_turn_the_pages_and_stop_at_both_ends(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        previous = view.query_one(_PREVIOUS, Button)
        following = view.query_one(_NEXT, Button)
        assert previous.disabled
        assert not following.disabled

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 1-25 (first 200 of 895)")

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 26-50 (first 200 of 895)")
        assert _has(app, "AAA Insider 25 ")
        assert not _has(app, "AAA Insider 0 ")
        assert not previous.disabled

        for _ in range(_LAST_PAGE_PRESSES - 1):
            await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 176-200 (first 200 of 895)")
        assert following.disabled

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 176-200 (first 200 of 895)")
        assert not _has(app, "showing 201")
        assert not _has(app, "AAA Insider 200 ")

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 151-175 (first 200 of 895)")
        assert not following.disabled


async def _transactions_at_the_top(pilot: Pilot, view: InsView) -> None:
    """Wait until the transactions heading is the first row of the scrolling body."""
    scroll = view.query_one(_SCROLL, VerticalScroll)
    title = view.query_one(_TITLE)
    await scrolled_until(pilot, scroll, lambda: title.region.y == scroll.region.y)


@pytest.mark.asyncio
async def test_at_80_by_24_n_and_p_bring_the_new_page_to_the_top_of_the_body(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        await pilot.press("p")
        await pilot.pause()
        assert scroll.scroll_y == 0

        await pilot.press("n")
        await _transactions_at_the_top(pilot, view)
        assert _has(app, "showing 26-50 (first 200 of 895)")
        assert _has(app, "AAA Insider 25 ")

        scroll.scroll_home(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)
        await pilot.press("p")
        await _transactions_at_the_top(pilot, view)
        assert _has(app, "showing 1-25 (first 200 of 895)")
        assert _has(app, "AAA Insider 0 ")


@pytest.mark.asyncio
async def test_at_80_by_24_the_buttons_bring_the_new_page_to_the_top_of_the_body(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_to_widget(view.query_one(_PAGER), animate=False)
        await scrolled_until(pilot, scroll, lambda: _has(app, "showing 1-25"))

        await pilot.click(_NEXT)
        await _transactions_at_the_top(pilot, view)
        assert _has(app, "showing 26-50 (first 200 of 895)")
        assert _has(app, "AAA Insider 25 ")

        scroll.scroll_home(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)
        scroll.scroll_to_widget(view.query_one(_PAGER), animate=False)
        await scrolled_until(pilot, scroll, lambda: _has(app, "showing 26-50"))
        await pilot.pause(_BUTTON_LIT_SECONDS)
        await pilot.click(_PREVIOUS)
        await _transactions_at_the_top(pilot, view)
        assert _has(app, "showing 1-25 (first 200 of 895)")


@pytest.mark.asyncio
async def test_the_next_and_previous_buttons_turn_the_pages(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        # A button ignores a second click while it is still lit from the first.
        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 (first 200 of 895)")

        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 51-75 (first 200 of 895)")

        await pilot.click(_PREVIOUS)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 (first 200 of 895)")


@pytest.mark.asyncio
async def test_paging_stays_inside_the_transactions_that_were_loaded(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "SHORT")

        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()

        assert _has(app, "showing 26-30 of 30")
        assert not _has(app, "first")
        assert view.query_one(_NEXT, Button).disabled


@pytest.mark.asyncio
async def test_a_new_symbol_and_a_reload_return_to_the_first_page(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 51-75 (first 200 of 895)")

        view.action_reload()
        await _load(app, pilot)
        assert _has(app, "showing 1-25 (first 200 of 895)")

        await pilot.press("n")
        await pilot.pause()
        app.workspace.set_ticker("BBB")
        await _load(app, pilot)

        assert _has(app, "showing 1-25 (first 200 of 895)")
        assert _has(app, "BBB Insider 0 ")
        assert not _has(app, "AAA Insider")


# --- the 80x24 terminal ------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_body_scrolls(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        assert layout_width(view.size.width) == LINE_WIDTH
        assert scroll.max_scroll_y > 0
        assert not _has(app, "AAA Insider 24")

        rows = await _scrolled_rows(app, pilot, view)

        assert max(len(row) for row in rows) <= _COLUMNS
        for line in _model_lines(world, view, "AAA"):
            assert len(line) <= LINE_WIDTH
            assert any(line.rstrip() in row for row in rows), line


@pytest.mark.asyncio
async def test_at_80_by_24_the_pager_and_its_keys_are_on_screen(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_to_widget(view.query_one(_PAGER), animate=False)
        await scrolled_until(pilot, scroll, lambda: _has(app, "showing 1-25"))

        assert _has(app, "Previous")
        assert _has(app, "Next")


@pytest.mark.asyncio
async def test_at_80_by_24_the_position_column_is_dropped_not_wrapped(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _scrolled_to_the_table(app, pilot, view)

        heading = _transactions_heading(app)
        assert heading == ["date", "insider", "type", "shares", "value"]


@pytest.mark.asyncio
async def test_at_188_by_48_every_column_is_shown(ins_env, world) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _transactions_heading(app) == [
            "date",
            "insider",
            "position",
            "type",
            "shares",
            "value",
            "own",
        ]
        assert "Sale at price 187.13 per share." in _row_with(app, "AAA Insider 0 ")


@pytest.mark.asyncio
async def test_a_wider_panel_adds_the_columns_a_narrow_one_dropped(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        await _scrolled_to_the_table(app, pilot, view)
        assert "position" not in _transactions_heading(app)

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        assert "position" in _transactions_heading(app)


@pytest.mark.asyncio
async def test_the_arrow_and_page_keys_scroll_the_body(ins_env, world) -> None:
    app = _make_shell(ins_env)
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


# --- a second symbol and what it reads ----------------------------------------------


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first_and_starts_at_the_top(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = await _scrolled_to_the_end(pilot, view)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert _has(app, "INS BBB")
        assert not _has(app, "INS AAA")
        rows = await _scrolled_rows(app, pilot, view)
        assert any("BBB Insider 0 " in row for row in rows)
        assert not any("AAA Insider" in row for row in rows)


@pytest.mark.asyncio
async def test_a_symbol_without_insiders_replaces_the_one_before_it(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        assert _has(app, no_data("insiders", "EMPTY"))
        assert not _has(app, "INS AAA")
        assert not _has(app, "Transactions")

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert _has(app, "INS AAA")
        assert not _has(app, no_data("insiders", "EMPTY"))


@pytest.mark.asyncio
async def test_the_insiders_are_read_once_for_a_symbol_and_again_only_on_reload(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        await pilot.press("n")
        await pilot.pause()
        await _load(app, pilot)

        assert world.calls.count("insiders") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("insiders") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    ins_env, world
) -> None:
    app = _make_shell(ins_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "ins", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "insiders" not in world.calls

        app.workspace.show("ins")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("insiders") == 1
        assert _has(app, "INS AAA")
