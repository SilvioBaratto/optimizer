"""The ANR screen: a listing's stored analyst data drawn in three blocks under a header.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeInstrumentWorld``, and a poll tick is driven by hand so a test decides when the
read starts and when its answer is painted. What each figure is spelled as is decided
by the pure model (``test_anr_model.py``); here the question is that the right lines
reach the screen, at 80x24 as well as at the full size, drawn as literal text, that the
rating changes page through what was loaded, and that the sentences of the shared base
sit around them.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

import pytest
from _instrument_fakes import (
    FakeInstrumentWorld,
    make_analysts,
    make_profile,
    make_target,
)
from _workspace_helpers import open_view, scrolled_until
from portopt_db.instrument_views import AnalystAction, RecommendationRow
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``anr_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.widgets import Button

from fund.tui import views as tui_views
from fund.tui._views.anr import AnrView
from fund.tui._views.anr_model import (
    LINE_WIDTH,
    AnrData,
    actions_page,
    build_anr_text,
    layout_width,
)
from fund.tui._views.instrument_text import (
    currency_not_stored,
    delisted_banner,
    no_data,
)
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
_SCROLL = "#anr-scroll"
_SCROLL_STEP = 4
_NEXT = "#anr-next"
_PREVIOUS = "#anr-previous"
_LOADED = 200
_TOTAL = 981
_LAST_PAGE_PRESSES = 7
_BUTTON_LIT_SECONDS = 0.3
_BARS = re.compile("[█▏▎▍▌▋▊▉]+")
_TABLE_ROW = re.compile(r"^\s*\d{4}-\d{2}-\d{2}  ")
_TABLE_LIMIT = 90
_ACTION_GAP = 12
_RATINGS = (
    RecommendationRow("0m", 12, 22, 10, 1, 0),
    RecommendationRow("-1m", 11, 21, 12, 1, 0),
    RecommendationRow("-2m", 10, 22, 12, 2, 1),
    RecommendationRow("-3m", 10, 20, 14, 2, 1),
    RecommendationRow("-10m", 8, 19, 15, 3, 2),
)


def _changes(label: str, count: int = _LOADED) -> tuple[AnalystAction, ...]:
    first = dt.date(2026, 12, 11)
    return tuple(
        AnalystAction(
            first - dt.timedelta(days=number),
            f"{label} Firm {number}",
            "Hold",
            "Buy",
            ("up", "down", "init", "main", "reit")[number % 5],
        )
        for number in range(count)
    )


def _analysts(label: str, **overrides):
    fields = {
        "recommendations": _RATINGS,
        "target": make_target(),
        "actions": _changes(label),
        "actions_total": _TOTAL,
        **overrides,
    }
    return make_analysts(**fields)


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time the age of the analyst data is measured against."""
    monkeypatch.setattr(AnrView, "_now", lambda self: _NOW)


@pytest.fixture
def anr_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeInstrumentWorld:
    """Two covered stocks, one with ratings only, one uncovered and a delisted one."""
    world = FakeInstrumentWorld()
    world.install(monkeypatch)
    for symbol in ("AAA", "BBB"):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.analysts[listing.id] = _analysts(symbol)
        world.profiles[listing.id] = make_profile(name=f"{symbol} Corp", symbol=symbol)
    rated = world.add_instrument("RATED", name="Rated Inc")
    world.analysts[rated.id] = make_analysts(target=None, actions=(), actions_total=0)
    world.profiles[rated.id] = make_profile(name="Rated Corp", symbol="RATED")
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.analysts[old.id] = _analysts("OLD")
    world.profiles[old.id] = make_profile(name="Old Corp", symbol="OLD")
    return world


def _store(world: FakeInstrumentWorld, symbol: str, *, price=None, **analysts) -> None:
    """Replace what is stored for ``symbol``: analyst fields and the profile price."""
    listing = world.instruments[symbol]
    if analysts:
        world.analysts[listing.id] = _analysts(symbol, **analysts)
    if price is not None:
        world.profiles[listing.id] = make_profile(
            name=f"{symbol} Corp", symbol=symbol, price=Decimal(price)
        )


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> AnrView:
    """Open ANR, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "anr", pilot)
    assert isinstance(view, AnrView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _scrolled_rows(app: ShellApp, pilot: Pilot, view: AnrView) -> list[str]:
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


def _expected(world: FakeInstrumentWorld, view: AnrView, symbol: str, page: int = 0):
    """What the model makes of ``symbol``'s stored data at the width on screen."""
    listing = world.instruments[symbol]
    price = world.profiles[listing.id].price
    anr = AnrData(world.analysts[listing.id], price)
    width = layout_width(view.size.width)
    text = build_anr_text(symbol, anr, world.quote_currencies[listing.id], _NOW, width)
    return text, actions_page(anr.analysts, page, width)


def _model_lines(text, page) -> list[str]:
    parts = (
        text.header,
        text.ratings,
        text.target,
        page.title,
        page.status,
        page.table,
    )
    return [line for part in parts for line in part.splitlines() if line.strip()]


def _marker_place(app: ShellApp) -> tuple[int, int]:
    """Where the price marker sits in the range bar and how many cells the bar has."""
    row = _row_with(app, "├")
    left, right = row.index("├"), row.index("┤")
    return row.index("●") - left - 1, right - left - 1


# --- the registry ----------------------------------------------------------------


def test_the_anr_key_builds_an_anr_view() -> None:
    assert tui_views._VIEW_CLASSES["anr"] is AnrView


# --- what a covered stock shows --------------------------------------------------


@pytest.mark.asyncio
async def test_a_covered_stock_is_drawn_whole_under_its_header(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        text, page = _expected(world, view, "AAA")
        rows = await _scrolled_rows(app, pilot, view)
        for line in _model_lines(text, page):
            assert any(line.rstrip() in row for row in rows), line
        assert text.header == "ANR AAA  45 analysts  updated 2026-12-12  age 4 h"
        assert "showing 1-25 of 981 (newest 200 loaded)" in page.status


@pytest.mark.asyncio
async def test_the_header_stays_above_the_body_while_it_scrolls(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        assert _has(app, "ANR AAA  45 analysts")


@pytest.mark.asyncio
async def test_a_stale_snapshot_shows_the_flag_and_its_age(
    anr_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(AnrView, "_now", lambda self: _ELEVEN_DAYS_LATER)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "ANR AAA")
        assert "stale" in header
        assert "11.0 d" in header


@pytest.mark.asyncio
async def test_a_fresh_snapshot_shows_its_age_and_no_flag(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "ANR AAA")
        assert "age 4 h" in header
        assert "stale" not in header


@pytest.mark.asyncio
async def test_each_snapshot_shows_its_change_against_the_oldest(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        at = next(i for i, row in enumerate(rows) if "Change against 10 months" in row)
        assert rows[at + 2].split() == ["now", "+4", "+3", "-5", "-2", "-2"]
        assert rows[at + 3].split()[:3] == ["1", "month", "ago"]


@pytest.mark.asyncio
async def test_a_count_that_is_not_stored_shows_a_dash_and_never_zero(
    anr_env, world
) -> None:
    empty_row = (RecommendationRow("0m", None, None, None, None, None),)
    _store(world, "AAA", recommendations=empty_row)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        now = _row_with(app, "now ")
        assert now.split() == ["now", "-", "-", "-", "-", "-"]
        assert _has(app, "ANR AAA  - analysts")


# --- the price target ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_target_block_shows_the_figures_and_the_upside(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "Price target (USD)")
        assert "150.00" in _row_with(app, "Low target")
        assert "210.00" in _row_with(app, "Mean target")
        assert "250.00" in _row_with(app, "High target")
        assert "198.50" in _row_with(app, "Current price")
        assert "+5.8%" in _row_with(app, "Upside to mean")


@pytest.mark.asyncio
async def test_the_marker_follows_the_price_and_stops_at_the_ends_of_the_range(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        middle, cells = _marker_place(app)
        assert 0 < middle < cells - 1

        # The range of the stored targets is 150 to 250.
        for price, at_right_end in (
            ("10", False),
            ("150", False),
            ("250", True),
            ("9999", True),
        ):
            _store(world, "AAA", price=price)
            view.action_reload()
            await _load(app, pilot)
            place, cells = _marker_place(app)
            assert place == (cells - 1 if at_right_end else 0), price


@pytest.mark.asyncio
async def test_a_mean_below_the_price_shows_a_negative_upside(anr_env, world) -> None:
    _store(world, "AAA", price="250")
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "-16.0%" in _row_with(app, "Upside to mean")


@pytest.mark.asyncio
async def test_a_listing_without_a_price_shows_the_figures_and_no_bar(
    anr_env, world
) -> None:
    world.profiles[world.instruments["AAA"].id] = make_profile(
        name="AAA Corp", symbol="AAA", price=None
    )
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "210.00" in _row_with(app, "Mean target")
        assert _row_with(app, "Current price").split()[-1] == "-"
        assert not _has(app, "├")
        assert not _has(app, "Upside")


@pytest.mark.asyncio
async def test_a_pence_listing_labels_its_targets_pence(anr_env, world) -> None:
    world.add_instrument("UK", name="UK plc", currency="GBp")
    uk = world.instruments["UK"]
    world.analysts[uk.id] = _analysts("UK")
    world.profiles[uk.id] = make_profile(name="UK plc", symbol="UK", currency="GBp")
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "UK")

        assert _has(app, "Price target (pence)")


@pytest.mark.asyncio
async def test_a_currency_that_is_not_stored_says_so(anr_env, world) -> None:
    world.add_instrument("NOCUR", name="No Currency Inc", currency=None)
    listing = world.instruments["NOCUR"]
    world.analysts[listing.id] = _analysts("NOCUR")
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "NOCUR")

        assert _has(app, f"Price target ({currency_not_stored()})")


# --- a listing that has little or nothing stored -----------------------------------


@pytest.mark.asyncio
async def test_a_stock_no_analyst_covers_says_none_is_stored(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("analyst data", "EMPTY"))
        assert not _has(app, "ANR EMPTY")
        assert not view.query_one(_SCROLL, VerticalScroll).display
        assert "profile" not in world.calls


@pytest.mark.asyncio
async def test_ratings_without_a_target_or_actions_show_dashes_for_the_missing_blocks(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "RATED")

        rows = _screen_lines(app)
        assert any("ANR RATED  30 analysts" in row for row in rows)
        assert any("now " in row and "10" in row for row in rows)
        for title in ("Price target (USD)", "Rating changes"):
            at = next(i for i, row in enumerate(rows) if title in row)
            following = [row.strip() for row in rows[at + 1 : at + 3]]
            assert "-" in following, title
        assert not any("showing" in row for row in rows)
        assert not view.query_one("#anr-pager").display


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_data_it_has(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "ANR OLD" in row)
        assert banner_at < header_at
        assert any("now " in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_analyst_data_shows_banner_and_sentence(
    anr_env, world
) -> None:
    del world.analysts[world.instruments["OLD"].id]
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("analyst data", "OLD"))


# --- the rating changes ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_first_page_lists_the_newest_25_changes_with_their_words(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(
            pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y
        )

        first = _row_with(app, "AAA Firm 0 ")
        assert first.split()[:2] == ["2026-12-11", "AAA"]
        assert "Hold -> Buy" in first
        assert first.rstrip().endswith("upgrade")
        assert "downgrade" in _row_with(app, "AAA Firm 1 ")
        assert "initiated" in _row_with(app, "AAA Firm 2 ")
        assert "maintained" in _row_with(app, "AAA Firm 3 ")
        assert "reiterated" in _row_with(app, "AAA Firm 4 ")
        assert _has(app, "AAA Firm 24 ")
        assert not _has(app, "AAA Firm 25 ")
        assert _has(app, "showing 1-25 of 981")


@pytest.mark.asyncio
async def test_n_and_p_turn_the_pages_and_stop_at_both_ends(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        previous = view.query_one(_PREVIOUS, Button)
        following = view.query_one(_NEXT, Button)
        assert previous.disabled
        assert not following.disabled

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 1-25 of 981")

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 26-50 of 981")
        assert _has(app, "AAA Firm 25 ")
        assert not _has(app, "AAA Firm 0 ")
        assert not previous.disabled

        for _ in range(_LAST_PAGE_PRESSES - 1):
            await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 176-200 of 981")
        assert _has(app, "newest 200 loaded")
        assert following.disabled

        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 176-200 of 981")
        assert not _has(app, "showing 201")

        await pilot.press("p")
        await pilot.pause()
        assert _has(app, "showing 151-175 of 981")
        assert not following.disabled


@pytest.mark.asyncio
async def test_the_next_and_previous_buttons_turn_the_pages(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        # A button ignores a second click while it is still lit from the first.
        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 of 981")

        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 51-75 of 981")

        await pilot.click(_PREVIOUS)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 of 981")


@pytest.mark.asyncio
async def test_paging_stays_inside_the_changes_that_were_loaded(anr_env, world) -> None:
    _store(world, "AAA", actions=_changes("AAA", 30), actions_total=30)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()

        assert _has(app, "showing 26-30 of 30")
        assert not _has(app, "newest")
        assert view.query_one(_NEXT, Button).disabled


@pytest.mark.asyncio
async def test_a_new_symbol_and_a_reload_return_to_the_first_page(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await pilot.press("n")
        await pilot.press("n")
        await pilot.pause()
        assert _has(app, "showing 51-75 of 981")

        view.action_reload()
        await _load(app, pilot)
        assert _has(app, "showing 1-25 of 981")

        await pilot.press("n")
        await pilot.pause()
        app.workspace.set_ticker("BBB")
        await _load(app, pilot)

        assert _has(app, "showing 1-25 of 981")
        assert _has(app, "BBB Firm 0 ")
        assert not _has(app, "AAA Firm")


# --- text that came from the database --------------------------------------------


@pytest.mark.asyncio
async def test_markup_in_a_firm_name_and_a_grade_is_drawn_literally(
    anr_env, world
) -> None:
    changes = (
        AnalystAction(
            dt.date(2026, 12, 11), "[red]x[/]", "[b]Hold[/b]", "[link=y]Buy[/]", "up"
        ),
    )
    _store(world, "AAA", actions=changes, actions_total=1)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        row = _row_with(app, "[red]x[/]")
        assert "[b]Hold[/b] -> [link=y]Buy[/]" in row


@pytest.mark.asyncio
async def test_an_action_code_outside_the_five_prints_as_stored(anr_env, world) -> None:
    changes = (
        AnalystAction(dt.date(2026, 12, 11), "Alpha", "Hold", "Buy", "target"),
        AnalystAction(dt.date(2026, 12, 10), "Beta", "Hold", "Buy", None),
        AnalystAction(dt.date(2026, 12, 9), "Gamma", "Hold", "Buy", "[b]up[/b]"),
    )
    _store(world, "AAA", actions=changes, actions_total=3)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "Alpha").rstrip().endswith("target")
        assert _row_with(app, "Beta").rstrip().endswith("-")
        assert _row_with(app, "Gamma").rstrip().endswith("[b]up[/b]")


@pytest.mark.asyncio
async def test_a_terminal_escape_in_a_stored_field_never_reaches_the_screen(
    anr_env, world
) -> None:
    changes = (
        AnalystAction(
            dt.date(2026, 12, 11), "Evil\x1b[2J\nBank", "Ho\x9bld", "Bu\x07y", "up"
        ),
    )
    _store(world, "AAA", actions=changes, actions_total=1)
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = _screen_lines(app)
        assert not any("\x1b" in row or "\x9b" in row or "\x07" in row for row in rows)
        assert any("Evil[2J Bank" in row and "Hold -> Buy" in row for row in rows)


# --- the 80x24 terminal ----------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_body_scrolls(anr_env, world) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        assert layout_width(view.size.width) == LINE_WIDTH
        assert scroll.max_scroll_y > 0
        assert not _has(app, "AAA Firm 24")

        rows = await _scrolled_rows(app, pilot, view)

        assert max(len(row) for row in rows) <= _COLUMNS
        text, page = _expected(world, view, "AAA")
        assert max(len(line) for line in _model_lines(text, page)) <= LINE_WIDTH
        for line in _model_lines(text, page):
            assert any(line.rstrip() in row for row in rows), line


async def _scrolled_to_the_end(pilot: Pilot, view: AnrView) -> VerticalScroll:
    scroll = view.query_one(_SCROLL, VerticalScroll)
    scroll.scroll_end(animate=False)
    await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == scroll.max_scroll_y)
    return scroll


def _table_rows(app: ShellApp) -> list[str]:
    return [row for row in _screen_lines(app) if _TABLE_ROW.match(row)]


@pytest.mark.asyncio
async def test_at_80_by_24_a_blank_column_separates_the_table_from_the_scroll_bar(
    anr_env, world
) -> None:
    # Long grades and firms make every column as wide as it may be, so the row that
    # reaches furthest right is the one the scroll bar would touch.
    changes = tuple(
        AnalystAction(dt.date(2026, 12, 11), "F" * 60, "G" * 60, "H" * 60, "reit")
        for _ in range(3)
    )
    _store(world, "AAA", actions=changes, actions_total=3)
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = await _scrolled_to_the_end(pilot, view)

        rows = _table_rows(app)
        last_text_column = scroll.region.right - scroll.scrollbar_size_vertical - 1
        assert len(rows) == 3
        assert all(row[last_text_column] == " " for row in rows)
        assert all(row[last_text_column - 1] != " " for row in rows)


@pytest.mark.asyncio
async def test_at_188_by_48_the_table_is_compact_and_the_action_stays_near_the_grades(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _scrolled_to_the_end(pilot, view)

        rows = _table_rows(app)
        assert rows
        for row in rows:
            text = row.strip()
            assert len(text) <= _TABLE_LIMIT, text
            before_action = text[: -len(text.split()[-1])]
            assert len(before_action) - len(before_action.rstrip()) <= _ACTION_GAP


@pytest.mark.asyncio
async def test_at_80_by_24_the_five_buckets_fit_side_by_side_on_each_row(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "period")
        assert " ".join(header.split()) == "period strong buy buy hold sell strong sell"
        now = _row_with(app, "now ")
        assert _BARS.sub(" ", now).split()[-5:] == ["12", "22", "10", "1", "0"]
        assert len(now.strip()) <= LINE_WIDTH
        assert "█" in now


@pytest.mark.asyncio
async def test_the_arrow_and_page_keys_scroll_the_body(anr_env, world) -> None:
    app = _make_shell(anr_env)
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
async def test_a_wider_panel_draws_longer_bars_than_an_80_column_one(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")
        narrow = len(_row_with(app, "now ").rstrip())

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        assert len(_row_with(app, "now ").rstrip()) > narrow


# --- a second symbol ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_second_symbol_replaces_the_first_and_starts_at_the_top(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert _has(app, "ANR BBB")
        assert not _has(app, "ANR AAA")
        rows = await _scrolled_rows(app, pilot, view)
        assert any("BBB Firm 0 " in row for row in rows)
        assert not any("AAA Firm" in row for row in rows)


@pytest.mark.asyncio
async def test_a_symbol_without_analyst_data_replaces_the_one_before_it(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")
        assert _has(app, "ANR AAA")

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        assert _has(app, no_data("analyst data", "EMPTY"))
        assert not _has(app, "ANR AAA")
        assert not _has(app, "Price target")

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert _has(app, "ANR AAA")
        assert not _has(app, no_data("analyst data", "EMPTY"))


# --- what it reads -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_analysts_are_read_once_for_a_symbol_and_again_only_on_reload(
    anr_env, world
) -> None:
    app = _make_shell(anr_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)
        await pilot.press("n")
        await pilot.pause()
        await _load(app, pilot)

        assert world.calls.count("analysts") == 1
        assert world.calls.count("profile") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("analysts") == 2
        assert world.calls.count("profile") == 2
