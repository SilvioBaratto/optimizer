"""The CAL screen: the four market-wide calendars drawn as chips and a paged table.

The shell runs under Textual's headless pilot with the in-memory readers of
``FakeStoredWorld``, and a poll tick is driven by hand so a test decides when the read
starts and when its answer is painted. What each figure is spelled as is decided by the
pure model (``test_cal_model.py``) and when a read is wanted by the pure bookkeeping
(``test_cal_reads.py``); here the question is that the right lines reach the screen, at
80x24 as well as at the full size, that the keys and the chips choose a calendar, a
window, a page and a row, that a click on a ticker links the workspace only for a stored
listing, and that the sentences for a failed read and an empty window say no more than
they should.
"""

from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

import pytest
from _stored_fakes import FakeStoredWorld, make_calendar
from _workspace_helpers import open_view
from portopt_db.stored_views import (
    CALENDAR_MAX_DAYS,
    CALENDAR_ROW_LIMIT,
    CalendarKind,
    EarningsCalendarRow,
    EconomicCalendarRow,
    IpoCalendarRow,
    SplitCalendarRow,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``cal_env``)
from textual.pilot import Pilot
from textual.widgets import Button, Static

from fund import observe
from fund.tui import views as tui_views
from fund.tui._views.cal import CalView
from fund.tui._views.cal_model import CALENDAR_LABELS, Window, window_dates
from fund.tui._views.instrument_view import InstrumentView
from fund.tui._views.list_paging import PAGE_SIZE
from fund.tui.app import ShellApp
from fund.tui.workspace.ticker import TickerAware

_FULL = (188, 48)
_COMPACT = (80, 24)
_COLUMNS = 80
_WAIT_SECONDS = 10.0
_LOGGER = "fund.tui.views"
_TODAY = dt.date(2026, 12, 12)
_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_ELEVEN_DAYS_LATER = dt.datetime(2026, 12, 23, 7, 0, tzinfo=dt.timezone.utc)
_LOOKUP = "instrument_for"
_KNOWN = "AAPL"
_UNKNOWN = "ZZZZ"
_ROWS_ON_TWO_PAGES = 60
_ECONOMIC_ROWS_ABOVE_THE_CAP = 2_100
_HEADINGS = {
    CalendarKind.EARNINGS: [
        "date",
        "ticker",
        "company",
        "estimate",
        "actual",
        "surprise",
    ],
    CalendarKind.IPO: ["date", "ticker", "company", "exchange", "currency"],
    CalendarKind.SPLITS: ["date", "ticker", "company", "ratio"],
    CalendarKind.ECONOMIC: ["date", "country", "event", "actual", "prior"],
}
# Every text column of each calendar holds text that would raise or attach an action if
# it were read as markup; the words are what the rows must show unchanged.
_HOSTILE_ROWS = {
    CalendarKind.EARNINGS: (
        (EarningsCalendarRow(_TODAY, "[/b]", "[red]Co[/]", None, None, None),),
        ("[/b]", "[red]Co[/]"),
    ),
    CalendarKind.IPO: (
        (IpoCalendarRow(_TODAY, "[/b]", "[red]Co[/]", "[i]NYQ", "[link=x]USD"),),
        ("[/b]", "[red]Co[/]", "[i]NYQ", "[link=x]USD"),
    ),
    CalendarKind.SPLITS: (
        (SplitCalendarRow(_TODAY, "[/b]", "[red]Co[/]", "[b]4:1"),),
        ("[/b]", "[red]Co[/]", "[b]4:1"),
    ),
    CalendarKind.ECONOMIC: (
        (EconomicCalendarRow(_TODAY, "[red]US", "[/b]Rate", "[i]3%", "[link=x]2%"),),
        ("[red]US", "[/b]Rate", "[i]3%", "[link=x]2%"),
    ),
}
_KIND_KEYS = {
    CalendarKind.EARNINGS: "1",
    CalendarKind.IPO: "2",
    CalendarKind.SPLITS: "3",
    CalendarKind.ECONOMIC: "4",
}
_BUTTON_LIT_SECONDS = 0.3
_NOTE = "#cal-note"
_MESSAGE = "#cal-message"
_STATUS = "#cal-status"
_NEXT = "#cal-next"
_PAGER = "#cal-pager"
_CONTENT = "#cal-content"


@dataclass
class _Gate:
    """A read that a test holds at the database until it lets it go."""

    entered: threading.Event
    release: threading.Event


@pytest.fixture(autouse=True)
def _pinned_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix the time and the day the windows are counted from."""
    monkeypatch.setattr(CalView, "_now", lambda self: _NOW)
    monkeypatch.setattr(CalView, "_today", lambda self: _TODAY)


@pytest.fixture
def cal_env(request):
    """The shell's isolated SQLite and in-memory LangGraph handles."""
    return request.getfixturevalue("shell_env")


def _earnings_rows(count: int) -> tuple[EarningsCalendarRow, ...]:
    """Rows whose first ticker is stored in the universe and whose second is not."""
    tickers = {0: _KNOWN, 1: _UNKNOWN}
    return tuple(
        EarningsCalendarRow(
            _TODAY + dt.timedelta(days=number % 7),
            tickers.get(number, f"T{number:03d}"),
            f"Company {number}",
            Decimal("1.5"),
            None,
            None,
        )
        for number in range(count)
    )


def _economic_rows(count: int) -> tuple[EconomicCalendarRow, ...]:
    return tuple(
        EconomicCalendarRow(_TODAY, "US", f"Release {number}", None, "3.1%")
        for number in range(count)
    )


def _seed(
    world: FakeStoredWorld,
    kind: CalendarKind,
    rows,
    *,
    window: Window = Window.NEXT_7,
    total: int | None = None,
    **overrides,
) -> None:
    """Store the calendar ``kind`` for ``window`` as of the pinned day."""
    start, end = window_dates(window, _TODAY)
    world.calendars[(kind, start, end)] = make_calendar(
        kind,
        start=start,
        end=end,
        rows=rows,
        total=len(rows) if total is None else total,
        **overrides,
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """A world with two listings and the coming week of each calendar."""
    world = FakeStoredWorld()
    world.install(monkeypatch)
    world.add_instrument(_KNOWN, name="Apple Inc.")
    world.add_instrument("MSFT", name="Microsoft")
    _seed(world, CalendarKind.EARNINGS, _earnings_rows(_ROWS_ON_TWO_PAGES))
    _seed(world, CalendarKind.IPO, make_calendar(CalendarKind.IPO).rows)
    _seed(world, CalendarKind.SPLITS, make_calendar(CalendarKind.SPLITS).rows)
    _seed(world, CalendarKind.ECONOMIC, _economic_rows(3))
    return world


async def _settle(app: ShellApp, pilot: Pilot) -> None:
    """Wait for every worker, then for the paint that follows."""
    await app.workers.wait_for_complete()
    await pilot.pause()


async def _load(app: ShellApp, pilot: Pilot) -> None:
    """Run one poll tick and wait for its off-loop read and the paint that follows."""
    app._poll()
    await _settle(app, pilot)


async def _until(pilot: Pilot, condition: Callable[[], bool]) -> None:
    end = time.monotonic() + _WAIT_SECONDS
    while not condition():
        assert time.monotonic() < end, "timed out waiting for the condition"
        await pilot.pause(0.02)


async def _show(app: ShellApp, pilot: Pilot) -> CalView:
    """Open CAL as the menu does and draw its first read."""
    view = await open_view(app, "cal", pilot)
    assert isinstance(view, CalView)
    await _load(app, pilot)
    return view


async def _press(app: ShellApp, pilot: Pilot, *keys: str) -> None:
    await pilot.press(*keys)
    await _settle(app, pilot)


async def _click_text(app: ShellApp, pilot: Pilot, text: str) -> None:
    rows = _screen_lines(app)
    at = next(number for number, row in enumerate(rows) if text in row)
    await pilot.click(offset=(rows[at].index(text) + 1, at))
    await _settle(app, pilot)


def _row_with(app: ShellApp, text: str) -> str:
    return next(row for row in _screen_lines(app) if text in row)


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


def _cursor_row(app: ShellApp) -> str:
    # The panel's own title carries a ▸ too, but never one followed by a space.
    return next(row for row in _screen_lines(app) if "▸ " in row)


def _line(view: CalView, selector: str) -> str:
    return str(view.query_one(selector, Static).render())


def _requests(world: FakeStoredWorld) -> list[tuple[CalendarKind, dt.date, dt.date]]:
    return world.calendar_requests


def _gate_reads(
    monkeypatch: pytest.MonkeyPatch, *kinds: CalendarKind
) -> dict[CalendarKind, _Gate]:
    """Hold the read of each of ``kinds`` at the database until its gate is released."""
    gates = {kind: _Gate(threading.Event(), threading.Event()) for kind in kinds}
    real = observe.calendar_rows

    def gated(session, kind, start, end):
        gate = gates.get(kind)
        if gate is not None:
            gate.entered.set()
            assert gate.release.wait(_WAIT_SECONDS)
        return real(session, kind, start, end)

    monkeypatch.setattr(observe, "calendar_rows", gated)
    return gates


# --- the registry ----------------------------------------------------------------


def test_the_cal_key_builds_a_cal_view_that_follows_no_instrument() -> None:
    assert tui_views._VIEW_CLASSES["cal"] is CalView
    assert not issubclass(CalView, InstrumentView)
    assert not issubclass(CalView, TickerAware)


# --- the first read ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_opening_reads_the_coming_week_of_the_earnings_once(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _load(app, pilot)
        await _load(app, pilot)

        assert _requests(world) == [
            (CalendarKind.EARNINGS, _TODAY, _TODAY + dt.timedelta(days=7))
        ]
        assert _row_with(app, "CAL  Earnings").strip() == (
            "CAL  Earnings  next 7 days  updated 2026-12-12  age 4 h"
        )
        assert "Earnings 2026-12-12 to 2026-12-19" in _row_with(app, "─ Earnings")
        assert "EPS currency not stored" in _row_with(app, "─ Earnings")
        assert _has(app, "showing 1-25 of 60")


@pytest.mark.asyncio
async def test_a_window_stored_ten_days_ago_shows_the_stale_flag(
    cal_env, world, monkeypatch
) -> None:
    monkeypatch.setattr(CalView, "_now", lambda self: _ELEVEN_DAYS_LATER)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        assert "stale, age 11.0 d" in _row_with(app, "CAL  Earnings")


@pytest.mark.asyncio
async def test_a_screen_left_open_past_midnight_reads_the_new_window(
    cal_env, world, monkeypatch
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        tomorrow = _TODAY + dt.timedelta(days=1)
        monkeypatch.setattr(CalView, "_today", lambda self: tomorrow)

        await _load(app, pilot)
        await _load(app, pilot)

        assert _requests(world)[-1] == (
            CalendarKind.EARNINGS,
            tomorrow,
            tomorrow + dt.timedelta(days=7),
        )
        assert len(_requests(world)) == 2


# --- the calendars and the windows ----------------------------------------------


@pytest.mark.asyncio
async def test_the_keys_one_to_four_read_each_calendar_once(cal_env, world) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        for kind in (CalendarKind.IPO, CalendarKind.SPLITS, CalendarKind.ECONOMIC):
            await _press(app, pilot, _KIND_KEYS[kind])
            assert _has(app, f"CAL  {CALENDAR_LABELS[kind]}  next 7 days")

        window = (_TODAY, _TODAY + dt.timedelta(days=7))
        assert _requests(world) == [
            (CalendarKind.EARNINGS, *window),
            (CalendarKind.IPO, *window),
            (CalendarKind.SPLITS, *window),
            (CalendarKind.ECONOMIC, *window),
        ]


@pytest.mark.asyncio
async def test_the_window_key_cycles_the_three_windows_inside_the_reader_limit(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        for _ in range(3):
            await _press(app, pilot, "w")

        windows = [(start, end) for _kind, start, end in _requests(world)]
        assert windows == [
            window_dates(Window.NEXT_7, _TODAY),
            window_dates(Window.NEXT_30, _TODAY),
            window_dates(Window.PAST_7, _TODAY),
            window_dates(Window.NEXT_7, _TODAY),
        ]
        assert all((end - start).days <= CALENDAR_MAX_DAYS for start, end in windows)
        assert _has(app, "CAL  Earnings  next 7 days")


@pytest.mark.asyncio
async def test_each_window_names_itself_in_the_header_and_its_dates_in_the_title(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        await _press(app, pilot, "w")
        assert _has(app, "no earnings between 2026-12-12 and 2027-01-11")
        assert _has(app, "no rows")
        await _press(app, pilot, "w")
        assert _has(app, "no earnings between 2026-12-05 and 2026-12-12")
        assert "CAL  Earnings  past 7 days" in _row_with(app, "CAL  Earnings")


@pytest.mark.asyncio
async def test_the_chips_choose_a_calendar_a_window_and_reload(cal_env, world) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        await pilot.click("#cal-kind-1")
        await _settle(app, pilot)
        await pilot.click("#cal-window-2")
        await _settle(app, pilot)
        await pilot.click("#cal-reload")
        await _settle(app, pilot)

        past = window_dates(Window.PAST_7, _TODAY)
        assert [(kind, (start, end)) for kind, start, end in _requests(world)] == [
            (CalendarKind.EARNINGS, window_dates(Window.NEXT_7, _TODAY)),
            (CalendarKind.IPO, window_dates(Window.NEXT_7, _TODAY)),
            (CalendarKind.IPO, past),
            (CalendarKind.IPO, past),
        ]


@pytest.mark.asyncio
async def test_the_chosen_calendar_and_window_are_marked_in_their_chips(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _press(app, pilot, "3", "w")

        screen = "\n".join(_screen_lines(app))
        assert "● 3 Splits" in screen
        assert "● next 30 days" in screen
        assert "  1 Earnings" in screen
        assert "● 1 Earnings" not in screen
        assert "● next 7 days" not in screen


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_COMPACT, _FULL])
@pytest.mark.parametrize("kind", list(CalendarKind))
async def test_each_calendar_shows_its_columns_whole_at_both_sizes(
    cal_env, world, kind, size
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=size) as pilot:
        await _show(app, pilot)
        await _press(app, pilot, _KIND_KEYS[kind])

        rows = _screen_lines(app)
        assert any(row.split() == _HEADINGS[kind] for row in rows)
        assert max(len(row.rstrip()) for row in rows) <= size[0]
        assert not _has(app, "None")


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [_COMPACT, _FULL])
async def test_the_key_hints_are_on_screen_at_both_sizes(cal_env, world, size) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=size) as pilot:
        await _show(app, pilot)

        screen = "\n".join(_screen_lines(app))
        for hint in (
            "1 Earnings",
            "2 IPO",
            "3 Splits",
            "4 Economic",
            "window (w)",
            "Reload",
            "Previous (p)",
            "Next (n)",
        ):
            assert hint in screen


@pytest.mark.asyncio
async def test_a_narrow_panel_still_shows_the_rows_under_the_controls(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _show(app, pilot)

        assert _has(app, "2026-12-12")
        assert _has(app, "showing 1-25 of 60")
        assert _cursor_row(app).split()[1:3] == ["2026-12-12", _KNOWN]


@pytest.mark.asyncio
async def test_the_layout_follows_the_terminal_when_it_is_narrowed(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        await pilot.resize_terminal(*_COMPACT)
        await pilot.pause()
        await pilot.pause()

        rows = _screen_lines(app)
        assert any(row.split() == _HEADINGS[CalendarKind.EARNINGS] for row in rows)
        assert max(len(row.rstrip()) for row in rows) <= _COLUMNS


# --- paging ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_keys_n_and_p_turn_the_pages_and_stop_at_the_ends(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        assert _has(app, "T002")
        assert not _has(app, "T025")

        await _press(app, pilot, "p")
        assert _has(app, "showing 1-25 of 60")

        await _press(app, pilot, "n")
        assert _has(app, "showing 26-50 of 60")
        assert _has(app, "T025")
        assert not _has(app, "T002")

        await _press(app, pilot, "n")
        assert _has(app, "showing 51-60 of 60")
        await _press(app, pilot, "n")
        assert _has(app, "showing 51-60 of 60")

        await _press(app, pilot, "p", "p")
        assert _has(app, "showing 1-25 of 60")
        assert len(_requests(world)) == 1


@pytest.mark.asyncio
async def test_the_buttons_turn_the_pages_and_the_end_ones_are_disabled(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        assert view.query_one("#cal-previous", Button).disabled
        assert not view.query_one(_NEXT, Button).disabled

        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert _has(app, "showing 26-50 of 60")
        assert not view.query_one("#cal-previous", Button).disabled

        # A button that is still lit from the first press ignores a second click.
        await pilot.click(_NEXT)
        await pilot.pause(_BUTTON_LIT_SECONDS)
        assert view.query_one(_NEXT, Button).disabled
        assert _has(app, "showing 51-60 of 60")


@pytest.mark.asyncio
async def test_a_new_calendar_or_window_starts_on_the_first_page(
    cal_env, world
) -> None:
    _seed(world, CalendarKind.EARNINGS, _earnings_rows(60), window=Window.NEXT_30)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _press(app, pilot, "n")
        assert _has(app, "showing 26-50 of 60")

        await _press(app, pilot, "w")

        assert _has(app, "showing 1-25 of 60")


@pytest.mark.asyncio
async def test_the_cursor_moves_by_arrow_and_page_keys_and_stops_at_the_page_ends(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        assert _KNOWN in _cursor_row(app)

        await _press(app, pilot, "up")
        assert _KNOWN in _cursor_row(app)
        await _press(app, pilot, "down")
        assert _UNKNOWN in _cursor_row(app)
        await _press(app, pilot, "end")
        assert "T024" in _cursor_row(app)
        await _press(app, pilot, "down")
        assert "T024" in _cursor_row(app)
        await _press(app, pilot, "home")
        assert _KNOWN in _cursor_row(app)
        await _press(app, pilot, "pagedown")
        assert "T008" in _cursor_row(app)
        await _press(app, pilot, "pageup")
        assert _KNOWN in _cursor_row(app)


# --- the cap and the empty window -----------------------------------------------


@pytest.mark.asyncio
async def test_a_window_above_the_cap_says_so_and_still_pages_the_loaded_rows(
    cal_env, world
) -> None:
    _seed(
        world,
        CalendarKind.ECONOMIC,
        _economic_rows(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_ROWS_ABOVE_THE_CAP,
    )
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        await _press(app, pilot, "4")

        assert _line(view, _STATUS) == "first 2,000 of 2,100; narrow window  rows 1-25"

        await _press(app, pilot, "n")
        assert _line(view, _STATUS).endswith("rows 26-50")


@pytest.mark.asyncio
@pytest.mark.parametrize("turns", [0, 1, 4])
async def test_at_80_by_24_the_cap_sentence_fits_the_pager_on_one_line(
    cal_env, world, turns: int
) -> None:
    _seed(
        world,
        CalendarKind.ECONOMIC,
        _economic_rows(CALENDAR_ROW_LIMIT),
        total=_ECONOMIC_ROWS_ABOVE_THE_CAP,
    )
    app = _make_shell(cal_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _show(app, pilot)
        await _press(app, pilot, "4")
        for _ in range(turns):
            await _press(app, pilot, "n")

        status = view.query_one(_STATUS)
        first = turns * PAGE_SIZE + 1
        assert str(status.render()).endswith(f"rows {first}-{first + PAGE_SIZE - 1}")
        assert status.size.height == 1


@pytest.mark.asyncio
async def test_a_window_with_no_rows_says_which_calendar_and_days_and_hides_the_pager(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        await _press(app, pilot, "w")

        assert _has(app, "no earnings between 2026-12-12 and 2027-01-11")
        assert _row_with(app, "CAL  Earnings").strip() == (
            "CAL  Earnings  next 30 days  no rows"
        )
        assert not view.query_one(_PAGER).display
        assert not any("▸ " in row for row in _screen_lines(app))


# --- a failed read --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_failed_read_says_so_in_one_sentence_and_names_no_cause(
    cal_env, world, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["calendar"] = ConnectionError(
        'connection to server at "10.0.0.5", port 5432 failed'
    )
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)

        assert _line(view, _MESSAGE) == "could not read the calendar; press Reload (r)"
        assert _has(app, "could not read the calendar; press Reload (r)")
        assert not view.query_one(_CONTENT).display
        screen = "\n".join(_screen_lines(app))
        for detail in ("10.0.0.5", "5432", "ConnectionError"):
            assert detail not in screen
    assert any("10.0.0.5" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_failure_is_not_read_again_until_reload_and_is_logged_once(
    cal_env, world, caplog
) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    world.errors["calendar"] = ConnectionError("down")
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _load(app, pilot)
        await _load(app, pilot)
        assert world.calls.count("calendar") == 1

        for _ in range(3):
            await _press(app, pilot, "r")

        assert world.calls.count("calendar") == 4
    failures = [r for r in caplog.records if r.name == _LOGGER]
    assert len(failures) == 1


@pytest.mark.asyncio
async def test_a_failed_reload_keeps_the_rows_on_screen_under_the_sentence(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        assert _has(app, "Company 2")

        world.errors["calendar"] = ConnectionError("down")
        await _press(app, pilot, "r")

        assert _has(app, "could not read the calendar; press Reload (r)")
        assert _has(app, "Company 2")
        assert view.query_one(_CONTENT).display


@pytest.mark.asyncio
async def test_a_reload_that_works_clears_the_sentence(cal_env, world) -> None:
    world.errors["calendar"] = ConnectionError("down")
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        assert _has(app, "could not read the calendar")

        del world.errors["calendar"]
        await _press(app, pilot, "r")

        assert _line(view, _MESSAGE) == ""
        assert not _has(app, "could not read the calendar")
        assert _has(app, "Company 2")


@pytest.mark.asyncio
async def test_a_calendar_that_failed_does_not_show_the_rows_of_another(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        world.errors["calendar"] = ConnectionError("down")

        await _press(app, pilot, "2")

        assert _has(app, "could not read the calendar; press Reload (r)")
        assert not _has(app, "Company 2")
        assert not _has(app, "CAL  Earnings")


# --- answers that arrive late ---------------------------------------------------


@pytest.mark.asyncio
async def test_an_answer_for_a_calendar_left_meanwhile_is_dropped(
    cal_env, world, monkeypatch
) -> None:
    gates = _gate_reads(monkeypatch, CalendarKind.EARNINGS)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "cal", pilot)
        await _until(pilot, gates[CalendarKind.EARNINGS].entered.is_set)

        await pilot.press("2")
        gates[CalendarKind.EARNINGS].release.set()
        await _until(pilot, lambda: len(_requests(world)) == 2)
        await _settle(app, pilot)

        assert [kind for kind, _start, _end in _requests(world)] == [
            CalendarKind.EARNINGS,
            CalendarKind.IPO,
        ]
        assert _has(app, "CAL  IPO")
        assert not _has(app, "CAL  Earnings")
        assert not _has(app, "Company 2")


@pytest.mark.asyncio
async def test_an_answer_for_a_window_left_meanwhile_is_dropped(
    cal_env, world, monkeypatch
) -> None:
    _seed(world, CalendarKind.EARNINGS, _earnings_rows(3), window=Window.PAST_7)
    gates = _gate_reads(monkeypatch, CalendarKind.EARNINGS)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await open_view(app, "cal", pilot)
        await _until(pilot, gates[CalendarKind.EARNINGS].entered.is_set)

        await pilot.press("w", "w")
        gates[CalendarKind.EARNINGS].release.set()
        await _until(pilot, lambda: len(_requests(world)) == 2)
        await _settle(app, pilot)

        assert [(start, end) for _kind, start, end in _requests(world)] == [
            window_dates(Window.NEXT_7, _TODAY),
            window_dates(Window.PAST_7, _TODAY),
        ]
        assert _has(app, "CAL  Earnings  past 7 days")
        assert not _has(app, "showing 1-25 of 60")


# --- the linked ticker and a hidden panel ---------------------------------------


@pytest.mark.asyncio
async def test_a_linked_workspace_ticker_is_ignored_by_the_reads(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        before = list(world.calls)

        app.workspace.set_ticker("MSFT")
        await _load(app, pilot)
        app.workspace.set_ticker(_KNOWN)
        await _load(app, pilot)
        await _load(app, pilot)

        assert world.calls == before
        assert len(_requests(world)) == 1
        assert _has(app, "CAL  Earnings")


@pytest.mark.asyncio
async def test_a_hidden_panel_makes_no_read_and_reads_once_when_shown(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await open_view(app, "cal", pilot)
        await _settle(app, pilot)
        app.workspace.show("posture")
        await pilot.pause()
        assert not view.display
        world.calendar_requests.clear()

        for _ in range(3):
            await _load(app, pilot)
        view.refresh_view()
        view.action_reload()
        await _settle(app, pilot)
        assert view.poll_task() is None
        assert _requests(world) == []

        app.workspace.show("cal")
        await pilot.pause()
        await _load(app, pilot)
        await _load(app, pilot)

        assert len(_requests(world)) == 1


@pytest.mark.asyncio
async def test_a_hidden_screen_that_never_read_makes_no_read_until_shown(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await pilot.pause()
        for _ in range(3):
            await _load(app, pilot)
        assert _requests(world) == []

        view = await _show(app, pilot)

        assert len(_requests(world)) == 1
        assert view.display


# --- a click on a ticker --------------------------------------------------------


@pytest.mark.asyncio
async def test_reading_a_page_looks_up_no_ticker(cal_env, world) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _press(app, pilot, "n")

        assert world.calls.count(_LOOKUP) == 0


@pytest.mark.asyncio
async def test_a_click_on_a_stored_ticker_links_the_workspace(cal_env, world) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        assert app.workspace.ticker is None

        await _click_text(app, pilot, _KNOWN)

        assert app.workspace.ticker == _KNOWN
        assert world.calls.count(_LOOKUP) == 1
        assert _line(view, _NOTE) == ""


@pytest.mark.asyncio
async def test_a_click_on_a_ticker_outside_the_universe_says_so_and_links_nothing(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)

        await _click_text(app, pilot, _UNKNOWN)

        assert app.workspace.ticker is None
        assert _line(view, _NOTE) == f"{_UNKNOWN} is not in the universe"
        assert _has(app, f"{_UNKNOWN} is not in the universe")
        assert world.calls.count(_LOOKUP) == 1


@pytest.mark.asyncio
async def test_enter_acts_on_the_row_under_the_cursor(cal_env, world) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        await _press(app, pilot, "down", "enter")
        assert app.workspace.ticker is None
        assert _has(app, f"{_UNKNOWN} is not in the universe")

        await _press(app, pilot, "up", "enter")
        assert app.workspace.ticker == _KNOWN


@pytest.mark.asyncio
async def test_the_note_goes_when_the_cursor_moves_to_another_row(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        await _press(app, pilot, "down", "enter")
        assert _line(view, _NOTE) != ""

        await _press(app, pilot, "down")

        assert not view.query_one(_NOTE).display
        assert not _has(app, "is not in the universe")


@pytest.mark.asyncio
async def test_an_economic_row_has_no_ticker_and_nothing_happens(
    cal_env, world
) -> None:
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        await _press(app, pilot, "4")

        await _click_text(app, pilot, "Release 1")
        await _press(app, pilot, "enter")

        assert app.workspace.ticker is None
        assert world.calls.count(_LOOKUP) == 0
        assert _line(view, _NOTE) == ""
        assert "Release 1" in _cursor_row(app)


@pytest.mark.asyncio
async def test_the_answer_of_a_check_the_user_moved_on_from_is_dropped(
    cal_env, world, monkeypatch
) -> None:
    release = threading.Event()
    entered = threading.Event()
    real = observe.calendar_ticker_known

    def gated(session, symbol):
        entered.set()
        assert release.wait(_WAIT_SECONDS)
        return real(session, symbol)

    monkeypatch.setattr(observe, "calendar_ticker_known", gated)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        await pilot.press("enter")
        await _until(pilot, entered.is_set)
        await pilot.press("down")
        release.set()
        await _settle(app, pilot)

        assert app.workspace.ticker is None


@pytest.mark.asyncio
async def test_a_failed_check_says_so_without_the_cause(cal_env, world, caplog) -> None:
    caplog.set_level(logging.WARNING, logger=_LOGGER)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        view = await _show(app, pilot)
        world.errors[_LOOKUP] = ConnectionError('server at "10.0.0.5", port 5432')

        await _click_text(app, pilot, _KNOWN)

        assert app.workspace.ticker is None
        assert _line(view, _NOTE) == f"could not look up {_KNOWN}; click it again"
        screen = "\n".join(_screen_lines(app))
        assert "10.0.0.5" not in screen
        assert "5432" not in screen
    assert any("10.0.0.5" in record.getMessage() for record in caplog.records)


# --- text from the database -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(_HOSTILE_ROWS))
async def test_markup_in_every_text_column_of_each_calendar_is_drawn_literally(
    cal_env, world, kind
) -> None:
    rows, literals = _HOSTILE_ROWS[kind]
    _seed(world, kind, rows)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)
        await _press(app, pilot, _KIND_KEYS[kind])

        row = _row_with(app, literals[0])
        assert all(literal in row for literal in literals)
        assert app.is_running


@pytest.mark.asyncio
async def test_markup_and_escapes_in_a_company_name_are_drawn_literally(
    cal_env, world
) -> None:
    hostile = (
        EarningsCalendarRow(_TODAY, "BAD", "[red]Evil[/]\x1b[2J Co", None, None, None),
    )
    _seed(world, CalendarKind.EARNINGS, hostile)
    app = _make_shell(cal_env)
    async with app.run_test(size=_FULL) as pilot:
        await _show(app, pilot)

        rows = _screen_lines(app)
        assert any("[red]Evil[/][2J Co" in row for row in rows)
        assert not any(mark in row for row in rows for mark in "\x1b\x9b")
