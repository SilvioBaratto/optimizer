"""The EVT screen: a listing's earnings dates, dividends and splits under a header.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when the read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_evt_model.py``); here the question is that the right lines reach the
screen, at 80x24 as well as at the full size, drawn as literal text, with the sentences
of the shared base around them.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal

import pytest
from _stored_fakes import FakeStoredWorld, make_events
from _workspace_helpers import open_view, scrolled_until
from portopt_db.stored_views import (
    DIVIDEND_LIMIT,
    Dividend,
    EarningsEvent,
    EventsView,
    Split,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``evt_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund.tui import views as tui_views
from fund.tui._views.evt import EvtView
from fund.tui._views.evt_model import build_evt_text
from fund.tui._views.instrument_text import delisted_banner, no_data
from fund.tui._views.stored_text import LINE_WIDTH, layout_width
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_DELISTED_ON = dt.date(2026, 6, 30)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_TODAY = dt.date(2026, 12, 12)
_FIVE_DAYS_LATER = dt.datetime(2026, 12, 17, 7, 0, tzinfo=dt.timezone.utc)
_SCROLL = "#evt-scroll"
_SCROLL_STEP = 4
_DIVIDENDS_PER_LIST = 12
_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_HEADINGS = ["date", "estimate", "actual", "surprise", "status"]


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time and the day the events are judged against."""
    monkeypatch.setattr(EvtView, "_now", lambda self: _NOW)
    monkeypatch.setattr(EvtView, "_today", lambda self: _TODAY)


@pytest.fixture
def evt_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _events(amount: str = "0.25", count: int = _DIVIDENDS_PER_LIST, **overrides):
    """Events whose dividend amount says which listing they belong to."""
    dividends = tuple(
        Dividend(dt.date(2026, 12, 1) - dt.timedelta(days=30 * n), Decimal(amount))
        for n in range(count)
    )
    fields = {
        "earnings": (
            EarningsEvent(
                dt.date(2026, 7, 30), Decimal("1.4"), Decimal("1.5"), Decimal("7.14")
            ),
            EarningsEvent(
                dt.date(2026, 10, 30), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
            ),
            EarningsEvent(dt.date(2027, 1, 29), None, None, None),
            EarningsEvent(dt.date(2027, 4, 29), Decimal("1.7"), None, None),
        ),
        "dividends": dividends,
        "dividends_total": len(dividends),
        "splits": (
            Split(dt.date(2014, 6, 9), Decimal("7")),
            Split(dt.date(2020, 8, 31), Decimal("4")),
        ),
        **overrides,
    }
    return make_events(**fields)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """Two stocks with events, a pence listing, an empty stock and a delisted one."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    for symbol, amount in (("AAA", "0.25"), ("BBB", "0.75")):
        listing = world.add_instrument(symbol, name=f"{symbol} Inc")
        world.events[listing.id] = _events(amount)
    uk = world.add_instrument("UK", name="UK plc", currency="GBp")
    world.events[uk.id] = _events("4.5")
    world.add_instrument("EMPTY", name="Empty Inc")
    old = world.add_instrument("OLD", name="Old Inc", delisted_at=_DELISTED_ON)
    world.events[old.id] = _events("0.5")
    return world


def _store(world: FakeStoredWorld, symbol: str, view: EventsView) -> None:
    world.events[world.instruments[symbol].id] = view


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _show(app: ShellApp, pilot: Pilot, symbol: str) -> EvtView:
    """Open EVT, link ``symbol`` as the command bar does and draw its read."""
    view = await open_view(app, "evt", pilot)
    assert isinstance(view, EvtView)
    app.workspace.set_ticker(symbol)
    await pilot.pause()
    await _load(app, pilot)
    return view


async def _scrolled_rows(app: ShellApp, pilot: Pilot, view: EvtView) -> list[str]:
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


def _has_headings(app: ShellApp) -> bool:
    """Whether the earnings table's heading row is on screen, its first column whole."""
    return any(row.split() == _HEADINGS for row in _screen_lines(app))


def _model_lines(world: FakeStoredWorld, view: EvtView, symbol: str) -> list[str]:
    """The lines the model makes of ``symbol``'s events at the width on screen."""
    listing = world.instruments[symbol]
    text = build_evt_text(
        symbol,
        world.events[listing.id],
        world.quote_currencies[listing.id],
        _TODAY,
        _NOW,
        name=listing.name,
        width=layout_width(view.size.width),
    )
    parts = (text.header, text.earnings, text.dividends, text.splits)
    return [line for part in parts for line in part.splitlines() if line.strip()]


# --- the registry ----------------------------------------------------------------


def test_the_evt_key_builds_an_evt_view() -> None:
    assert tui_views._VIEW_CLASSES["evt"] is EvtView


# --- what a listing with events shows -------------------------------------------


@pytest.mark.asyncio
async def test_a_stock_is_drawn_whole_under_its_header(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        rows = await _scrolled_rows(app, pilot, view)
        lines = _model_lines(world, view, "AAA")
        for line in lines:
            assert any(line.rstrip() in row for row in rows), line
        assert lines[0] == "EVT AAA  AAA Inc  updated 2026-12-12  age 4 h"
        assert any("forward split 4:1" in row for row in rows)
        assert any("forward split 7:1" in row for row in rows)
        assert any("2026-12-01" in row for row in rows)


@pytest.mark.asyncio
async def test_the_header_stays_above_the_body_while_it_scrolls(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        assert _has(app, "EVT AAA  AAA Inc  updated")


@pytest.mark.asyncio
async def test_stale_events_show_the_flag_and_their_age(
    evt_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(EvtView, "_now", lambda self: _FIVE_DAYS_LATER)
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "EVT AAA")
        assert "stale" in header
        assert "5.0 d" in header


@pytest.mark.asyncio
async def test_fresh_events_show_their_age_and_no_flag(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        header = _row_with(app, "EVT AAA")
        assert "age 4 h" in header
        assert "stale" not in header


# --- the earnings dates --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_next_earnings_date_is_marked_and_its_missing_figures_are_dashes(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has_headings(app)
        assert _row_with(app, "2027-01-29").split() == [
            "2027-01-29",
            "-",
            "-",
            "-",
            "next",
        ]
        assert _row_with(app, "2027-04-29").split() == [
            "2027-04-29",
            "1.70",
            "-",
            "-",
            "upcoming",
        ]
        assert _row_with(app, "2026-10-30").split() == [
            "2026-10-30",
            "1.50",
            "1.60",
            "6.7%",
            "reported",
        ]


@pytest.mark.asyncio
async def test_an_earnings_date_of_today_is_drawn_as_past(evt_env, world) -> None:
    today = EarningsEvent(_TODAY, Decimal("1.5"), Decimal("1.6"), Decimal("6.67"))
    ahead = EarningsEvent(dt.date(2027, 1, 29), Decimal("1.7"), None, None)
    _store(world, "AAA", _events(earnings=(today, ahead)))
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        rows = [row.split() for row in _screen_lines(app)]
        assert next(row for row in rows if row[:1] == ["2026-12-12"])[-1] == "reported"
        assert next(row for row in rows if row[:1] == ["2027-01-29"])[-1] == "next"


@pytest.mark.asyncio
async def test_the_earnings_title_says_the_eps_currency_is_not_stored(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "UK")

        assert "EPS currency not stored" in _row_with(app, "Earnings")


# --- units -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_pence_listing_labels_its_dividends_pence(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "UK")

        assert "per share in pence" in _row_with(app, "Dividends (")
        assert "54.00 pence" in _row_with(app, "last 12 months")
        assert "4.50" in _row_with(app, "2026-12-01")
        assert not _has(app, "GBp")


@pytest.mark.asyncio
async def test_a_dollar_listing_labels_its_dividends_usd(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert "per share in USD" in _row_with(app, "Dividends (")
        assert "3.00 USD" in _row_with(app, "last 12 months")


@pytest.mark.asyncio
async def test_a_listing_with_no_currency_says_so_in_the_dividend_title(
    evt_env, world
) -> None:
    world.add_instrument("NOCUR", name="No Currency Inc", currency=None)
    _store(world, "NOCUR", _events())
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "NOCUR")

        assert "per share, currency not stored" in _row_with(app, "Dividends (")
        assert _row_with(app, "last 12 months").split()[-1] == "3.00"


@pytest.mark.asyncio
async def test_a_dividend_list_cut_at_its_cap_says_how_many_are_stored(
    evt_env, world
) -> None:
    _store(world, "AAA", _events(count=DIVIDEND_LIMIT, dividends_total=93))
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        rows = await _scrolled_rows(app, pilot, view)
        assert any(
            f"showing {DIVIDEND_LIMIT} of 93 (newest {DIVIDEND_LIMIT})" in r
            for r in rows
        )


@pytest.mark.asyncio
async def test_a_missing_estimate_a_missing_amount_and_a_missing_factor_print_dashes(
    evt_env, world
) -> None:
    bare = _events(
        earnings=(EarningsEvent(dt.date(2027, 1, 29), None, None, None),),
        dividends=(Dividend(dt.date(2026, 11, 20), None),),
        dividends_total=1,
        splits=(Split(dt.date(2020, 8, 31), None),),
    )
    _store(world, "AAA", bare)
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        rows = await _scrolled_rows(app, pilot, view)
        assert any(row.split() == ["2026-11-20", "-"] for row in rows)
        assert any(row.split() == ["2020-08-31", "-", "-"] for row in rows)
        assert not any("None" in row or "nan" in row.lower() for row in rows)


# --- text that came from the database ----------------------------------------------


@pytest.mark.asyncio
async def test_markup_and_an_escape_in_the_name_are_drawn_as_literal_text(
    evt_env, world
) -> None:
    world.add_instrument("EVIL", name="[red]Evil[/] [link=x]y[/]\x1b[2J\nCorp\x9b")
    _store(world, "EVIL", _events())
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "EVIL")

        rows = _screen_lines(app)
        assert not any("\x1b" in row or "\x9b" in row for row in rows)
        assert any("[red]Evil[/] [link=x]y[/][2J Corp" in row for row in rows)


# --- a listing that has little or nothing stored -----------------------------------


@pytest.mark.asyncio
async def test_a_listing_with_no_event_says_none_are_stored(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "EMPTY")

        assert _has(app, no_data("events", "EMPTY"))
        assert not _has(app, "EVT EMPTY")
        assert not view.query_one(_SCROLL, VerticalScroll).display


@pytest.mark.asyncio
async def test_a_listing_with_only_past_earnings_has_a_sentence_for_the_other_blocks(
    evt_env, world
) -> None:
    past = EarningsEvent(
        dt.date(2026, 10, 30), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
    )
    only_past = EventsView((past,), (), 0, (), _STAMP)
    _store(world, "AAA", only_past)
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _row_with(app, "2026-10-30").split()[-1] == "reported"
        assert not any(row.split()[-1:] == ["next"] for row in _screen_lines(app))
        assert _has(app, "no dividends stored for AAA")
        assert _has(app, "no splits stored for AAA")


@pytest.mark.asyncio
async def test_a_listing_with_only_a_split_keeps_the_sentences_for_the_other_blocks(
    evt_env, world
) -> None:
    only_split = EventsView(
        (), (), 0, (Split(dt.date(2020, 8, 31), Decimal(4)),), _STAMP
    )
    _store(world, "AAA", only_split)
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        assert _has(app, "no earnings dates stored for AAA")
        assert _has(app, "no dividends stored for AAA")
        assert _has(app, "forward split 4:1")


@pytest.mark.asyncio
async def test_a_delisted_listing_shows_the_banner_above_the_events_it_has(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        banner = delisted_banner("OLD", _DELISTED_ON)
        assert view.banner_text == banner
        rows = _screen_lines(app)
        banner_at = next(at for at, row in enumerate(rows) if banner in row)
        header_at = next(at for at, row in enumerate(rows) if "EVT OLD" in row)
        assert banner_at < header_at
        assert any("forward split 4:1" in row for row in rows)


@pytest.mark.asyncio
async def test_a_delisted_listing_without_events_shows_banner_and_sentence(
    evt_env, world
) -> None:
    del world.events[world.instruments["OLD"].id]
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "OLD")

        assert view.banner_text == delisted_banner("OLD", _DELISTED_ON)
        assert _has(app, no_data("events", "OLD"))


@pytest.mark.asyncio
async def test_a_failed_read_says_so_without_the_cause_and_reload_recovers(
    evt_env, world
) -> None:
    world.errors["events"] = RuntimeError("connect to db.internal:5432 refused")
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")

        assert _has(app, "could not read AAA")
        assert not _has(app, "5432")
        assert not _has(app, "EVT AAA")

        del world.errors["events"]
        view.action_reload()
        await _load(app, pilot)

        assert _has(app, "EVT AAA")
        assert not _has(app, "could not read")


# --- the 80x24 terminal ------------------------------------------------------------


@pytest.mark.asyncio
async def test_at_80_by_24_every_line_fits_and_the_body_scrolls(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)

        assert layout_width(view.size.width) == LINE_WIDTH
        assert scroll.max_scroll_y > 0
        assert not _has(app, "forward split 4:1")

        rows = await _scrolled_rows(app, pilot, view)

        assert max(len(row) for row in rows) <= _COLUMNS
        for line in _model_lines(world, view, "AAA"):
            assert max(len(line), 1) <= LINE_WIDTH
            assert any(line.rstrip() in row for row in rows), line


@pytest.mark.asyncio
async def test_at_80_by_24_the_first_columns_and_the_reload_control_are_visible(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot, "AAA")

        assert _has_headings(app)
        assert _row_with(app, "2026-10-30").strip().startswith("2026-10-30")
        assert _row_with(app, "2026-10-30").split()[-1] == "reported"
        assert _has(app, "Reload")


@pytest.mark.asyncio
async def test_the_arrow_and_page_keys_scroll_the_body(evt_env, world) -> None:
    app = _make_shell(evt_env)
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
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        scroll = view.query_one(_SCROLL, VerticalScroll)
        scroll.scroll_end(animate=False)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)

        app.workspace.set_ticker("BBB")
        await _load(app, pilot)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)

        assert _has(app, "EVT BBB")
        assert not _has(app, "EVT AAA")
        rows = await _scrolled_rows(app, pilot, view)
        assert any("0.75" in row for row in rows)
        assert not any("0.25" in row for row in rows)


@pytest.mark.asyncio
async def test_a_symbol_without_events_replaces_the_one_before_it(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot, "AAA")

        app.workspace.set_ticker("EMPTY")
        await _load(app, pilot)

        assert _has(app, no_data("events", "EMPTY"))
        assert not _has(app, "EVT AAA")
        assert not _has(app, "Dividends (")

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)

        assert _has(app, "EVT AAA")
        assert not _has(app, no_data("events", "EMPTY"))


@pytest.mark.asyncio
async def test_the_panel_lays_the_text_out_again_when_it_grows(evt_env, world) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot, "AAA")
        narrow = _row_with(app, "Earnings (")

        await pilot.resize_terminal(*_FULL)
        await pilot.pause()
        await pilot.pause()

        assert layout_width(view.size.width) > LINE_WIDTH
        assert len(_row_with(app, "Earnings (").rstrip()) > len(narrow.rstrip())


# --- what it reads -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_events_are_read_once_for_a_symbol_and_again_only_on_reload(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot, "AAA")
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("events") == 1

        view.action_reload()
        await _load(app, pilot)

        assert world.calls.count("events") == 2


@pytest.mark.asyncio
async def test_a_hidden_panel_reads_nothing_and_reads_once_when_shown(
    evt_env, world
) -> None:
    app = _make_shell(evt_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "evt", pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display

        app.workspace.set_ticker("AAA")
        await _load(app, pilot)
        assert "events" not in world.calls

        app.workspace.show("evt")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls.count("events") == 1
        assert _has(app, "EVT AAA")
