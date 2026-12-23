"""The TICKETS screen: the header portfolio's paper tickets, to read and to follow.

The shell runs under Textual's headless pilot over an SQLite database holding two
tickets of one portfolio, priced and journalled as ``test_observe_tickets.py`` does, so
the screen is driven through the real read. What each figure is spelled as is decided
by the pure model (``test_tickets_model.py``); here the question is that the lines reach
the screen, that a ticket and a ticker can be chosen by key and by click, and that the
screen follows the header portfolio. A read starts as soon as the screen is shown, so
the tests wait for what they check instead of driving poll ticks.
"""

from __future__ import annotations

import datetime as dt
import threading
import uuid
from dataclasses import replace
from typing import Any

import pytest
from _fund_fakes import make_mandate
from _workspace_helpers import open_view, scrolled_until, waited_until
from sqlalchemy.exc import OperationalError
from test_observe_tickets import (
    _NEXT_BAR,
    _OTHER,
    _PID,
    _THIRD_BAR,
    _at,
    _journal,
    _list_instrument,
    _place,
)
from test_tui import _screen_lines
from test_tui_workspace import _make_shell, shell_env  # noqa: F401  (``tickets_env``)
from textual.containers import VerticalScroll
from textual.pilot import Pilot

from fund import observe
from fund.audit.mandate_repository import MandateRepository
from fund.tui import views as tui_views
from fund.tui._views.tickets import TicketsView
from fund.tui.app import ShellApp

_FULL = (188, 48)
_COMPACT = (80, 24)
_LIST_ROWS = "#tickets-list #pick-rows"
_DETAIL_ROWS = "#tickets-detail #pick-rows"
_DETAIL_SCROLL = "#tickets-detail VerticalScroll"
# A column of the rows widget that every row covers, so a click lands on a row's text.
_CLICK_COLUMN = 3
# The scrolled rows of the newest ticket: the column names, its two lines, then the
# sentence about its sold-out name.
_HEADING_ROW = 0
_AAA_ROW = 1
_BBB_ROW = 2
_EXIT_NOTE_ROW = 3
_TALL_LINES = 24
_WAIT_SECONDS = 10.0
_NEWEST = "ticket 1 of 2  bar 2026-12-08"
_OLDER = "ticket 2 of 2  bar 2026-12-01"
_EMPTY = "no paper tickets for this portfolio yet"
_BBB_UNKNOWN = "BBB is not in the universe"
_NO_PORTFOLIO = "(no portfolio focused — pick one in the header)"
_FIRST = {"AAA": 0.75, "BBB": 0.25}
_SECOND = {"AAA": 1.0, "BBB": 0.0}


@pytest.fixture
def tickets_env(request):
    """Two portfolios with a mandate; ``_PID`` has two tickets, the other none.

    AAA is a listing of the universe and BBB, sold out by the newest ticket, is not.
    """
    env = request.getfixturevalue("shell_env")
    with env.get_session() as session:
        _list_instrument(session, "AAA")
        for portfolio_id in (_PID, _OTHER):
            mandate = make_mandate(portfolio_id)
            MandateRepository(session).upsert(
                mandate.model_copy(update={"base_currency": "GBP"})
            )
        _place(session, _FIRST, created_at=_at(1))
        _place(session, _SECOND, prior=_FIRST, asof=_NEXT_BAR, created_at=_at(8))
        _journal(session, _SECOND, prior=_FIRST, asof=_NEXT_BAR)
        session.commit()
    return env


def _shell(env: Any, portfolio_id: uuid.UUID = _PID) -> ShellApp:
    return ShellApp(
        portfolio_id,
        session_factory=env.get_session,
        persistence=env.persistence,
        model_factory=lambda: None,
        poll_interval=30.0,
    )


def _store_third_ticket(env: Any) -> None:
    with env.get_session() as session:
        _place(
            session,
            {"AAA": 0.5, "CCC": 0.5},
            prior=_SECOND,
            asof=_THIRD_BAR,
            created_at=_at(15),
        )
        session.commit()


def _has(app: ShellApp, text: str) -> bool:
    return any(text in row for row in _screen_lines(app))


async def _shows(pilot: Pilot, app: ShellApp, text: str) -> None:
    await waited_until(pilot, lambda: _has(app, text), f"{text!r} on screen")


async def _open(app: ShellApp, pilot: Pilot) -> TicketsView:
    view = await open_view(app, "tickets", pilot)
    assert isinstance(view, TicketsView)
    return view


async def _click(pilot: Pilot, rows: str, row: int) -> None:
    await pilot.click(rows, offset=(_CLICK_COLUMN, row))
    await pilot.pause()


async def _des_shows(pilot: Pilot, app: ShellApp, symbol: str) -> None:
    await waited_until(
        pilot,
        lambda: app.workspace.active_key == "des" and app.workspace.ticker == symbol,
        f"DES on {symbol}",
    )


def _failing_read(session: Any, portfolio_id: uuid.UUID) -> observe.TicketBook:
    raise OperationalError(
        "SELECT * FROM paper_orders WHERE token = :p",
        {"p": "hunter2"},
        Exception("could not connect to db.internal"),
    )


def _long_book(session: Any, portfolio_id: uuid.UUID) -> observe.TicketBook:
    """One ticket whose narrative is far taller than a terminal."""
    line = observe.TicketLineRow(
        "AAA", 1.0, 100.0, 100.0, 1.0, 100.0, 100.1, 0.1, 0.1, "EUR"
    )
    ticket = observe.Ticket(
        asof=dt.date(2026, 12, 8),
        fill_date=dt.date(2026, 12, 9),
        status="filled",
        notional=100.0,
        commission=0.1,
        slippage_cost=0.1,
        slippage_bps=10.0,
        rows=(line,),
        journal=observe.JournalMatch.MATCHED,
        drift=(),
        narrative="\n".join(f"paragraph {number}" for number in range(60)),
    )
    return observe.TicketBook("EUR", (ticket,), 1)


def _tall_book(session: Any, portfolio_id: uuid.UUID) -> observe.TicketBook:
    """One ticket whose lines and drift are each taller than an 80 by 24 panel."""
    ticket = _long_book(session, portfolio_id).tickets[0]
    tickers = [f"T{number:02}" for number in range(_TALL_LINES)]
    rows = tuple(replace(ticket.rows[0], ticker=ticker) for ticker in tickers)
    drift = tuple(observe.DriftRow(ticker, 0.04, 0.05, 0.01) for ticker in tickers)
    tall = replace(ticket, rows=rows, drift=drift, narrative=None)
    return observe.TicketBook("EUR", (tall,), 1)


def _row_under_title(app: ShellApp) -> str:
    lines = _screen_lines(app)
    title = next(at for at, line in enumerate(lines) if "ticket 1 of" in line)
    return lines[title + 1]


# --- the registry ----------------------------------------------------------------


def test_the_tickets_key_builds_a_tickets_view() -> None:
    assert tui_views._VIEW_CLASSES["tickets"] is TicketsView


def test_the_screen_binds_reload_selection_and_opening_only() -> None:
    bound = {binding.key for binding in TicketsView.BINDINGS}

    assert bound == {"r", "up", "down", "enter"}


# --- what a portfolio shows ------------------------------------------------------


@pytest.mark.asyncio
async def test_the_newest_ticket_is_open(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _shows(pilot, app, _NEWEST)

        assert _has(app, "2 paper tickets, newest first  money in GBP")
        assert _has(app, "▸ 2026-12-08")
        assert _has(app, "2026-12-01")
        assert _has(app, "exited -25,000.00")
        assert _has(app, "exited names have no stored line")


@pytest.mark.asyncio
async def test_choosing_an_older_ticket_shows_its_lines(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await _click(pilot, _LIST_ROWS, 1)

        await _shows(pilot, app, _OLDER)
        assert _has(app, "▸ 2026-12-01")
        assert _has(app, "buy +25,000.00")
        assert _has(app, "200.00 pence")
        assert not _has(app, "exited")


@pytest.mark.asyncio
async def test_enter_opens_the_ticket_under_the_cursor(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await pilot.press("down")
        await _shows(pilot, app, "▸ 2026-12-01")
        assert _has(app, _NEWEST)

        await pilot.press("enter")
        await _shows(pilot, app, _OLDER)


@pytest.mark.asyncio
async def test_tickets_past_the_fourth_scroll_into_sight(
    tickets_env, monkeypatch
) -> None:
    book = _long_book(None, _PID)
    days = [dt.date(2026, 11, day) for day in range(20, 12, -1)]
    tickets = tuple(replace(book.tickets[0], asof=day) for day in days)
    monkeypatch.setattr(
        observe,
        "ticket_book",
        lambda session, portfolio_id: observe.TicketBook("EUR", tickets, 8),
    )
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "ticket 1 of 8")
        assert not _has(app, "2026-11-13")

        await pilot.press(*["down"] * 7, "enter")
        await _shows(pilot, app, "▸ 2026-11-13")
        assert _has(app, "ticket 8 of 8  bar 2026-11-13")

        await pilot.press("down")
        await _shows(pilot, app, "▸ AAA")
        # The open ticket stays in sight while the cursor is among its lines.
        assert _has(app, "  2026-11-13")


@pytest.mark.asyncio
async def test_a_wide_panel_shows_every_column(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)
        assert not _has(app, "effective")

        await pilot.resize_terminal(*_FULL)

        await _shows(pilot, app, "effective")
        assert _has(app, "200.20 pence")


@pytest.mark.asyncio
async def test_an_empty_portfolio_says_so(tickets_env) -> None:
    app = _shell(tickets_env, _OTHER)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _shows(pilot, app, _EMPTY)

        assert not _has(app, "ticket 1 of")


@pytest.mark.asyncio
async def test_no_portfolio_says_the_sentence_performance_uses(request) -> None:
    app = _make_shell(request.getfixturevalue("shell_env"))
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _shows(pilot, app, _NO_PORTFOLIO)


@pytest.mark.asyncio
async def test_a_portfolio_switch_replaces_the_tickets(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        app.focus_portfolio(_OTHER)
        await _shows(pilot, app, _EMPTY)
        assert not _has(app, "2026-12-08")

        app.focus_portfolio(_PID)
        await _shows(pilot, app, _NEWEST)


# --- the way to an instrument ----------------------------------------------------


@pytest.mark.asyncio
async def test_a_ticker_click_opens_des(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await _click(pilot, _DETAIL_ROWS, _AAA_ROW)

        await _des_shows(pilot, app, "AAA")


@pytest.mark.asyncio
@pytest.mark.parametrize("row", [_HEADING_ROW, _EXIT_NOTE_ROW])
async def test_a_click_on_a_row_without_a_ticker_opens_nothing(
    tickets_env, row: int
) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await _click(pilot, _DETAIL_ROWS, row)

        assert app.workspace.ticker is None
        assert app.workspace.visible_keys() == ("tickets",)


@pytest.mark.asyncio
async def test_the_cursor_runs_from_the_tickets_into_the_lines(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await pilot.press("down", "down", "down")
        await _shows(pilot, app, "▸ BBB")
        assert not _has(app, "▸ 2026-12")

        await pilot.press("up", "up")
        await _shows(pilot, app, "▸ 2026-12-01")
        assert not _has(app, "▸ AAA")

        await pilot.press("down", "enter")
        await _des_shows(pilot, app, "AAA")


@pytest.mark.asyncio
async def test_down_past_the_last_ticker_scrolls_to_the_narrative(
    tickets_env, monkeypatch
) -> None:
    monkeypatch.setattr(observe, "ticket_book", _long_book)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "ticket 1 of 1")
        scroll = app.query_one(_DETAIL_SCROLL, VerticalScroll)

        await pilot.press(*["down"] * 12)
        await scrolled_until(pilot, scroll, lambda: _has(app, "paragraph 10"))
        assert scroll.scroll_y > 0

        await pilot.press("up")
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y == 0)
        assert _has(app, "▸ 2026-12-08")


@pytest.mark.asyncio
async def test_the_lines_heading_scrolls_away_with_its_lines(
    tickets_env, monkeypatch
) -> None:
    monkeypatch.setattr(observe, "ticket_book", _tall_book)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "ticket 1 of 1")
        assert "weight" in _row_under_title(app)
        scroll = app.query_one(_DETAIL_SCROLL, VerticalScroll)

        scroll.scroll_end(animate=False)
        await scrolled_until(
            pilot, scroll, lambda: 0 < scroll.scroll_y == scroll.max_scroll_y
        )

        # Only drift figures are left, which the lines' heading must not sit over.
        assert _has(app, "+1.0%")
        assert not _has(app, "weight")


@pytest.mark.asyncio
async def test_the_cursor_brings_the_lines_heading_back_with_the_first_line(
    tickets_env, monkeypatch
) -> None:
    monkeypatch.setattr(observe, "ticket_book", _tall_book)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "ticket 1 of 1")
        scroll = app.query_one(_DETAIL_SCROLL, VerticalScroll)
        await pilot.press(*["down"] * _TALL_LINES)
        await scrolled_until(pilot, scroll, lambda: _has(app, "▸ T23"))
        assert not _has(app, "weight")

        await pilot.press(*["up"] * (_TALL_LINES - 1))
        await scrolled_until(pilot, scroll, lambda: _has(app, "▸ T00"))

        assert "weight" in _row_under_title(app)


@pytest.mark.asyncio
async def test_a_ticker_outside_the_universe_says_so(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        await _click(pilot, _DETAIL_ROWS, _BBB_ROW)

        await _shows(pilot, app, _BBB_UNKNOWN)
        assert app.workspace.ticker is None
        assert app.workspace.visible_keys() == ("tickets",)


@pytest.mark.asyncio
@pytest.mark.parametrize("move", ["the cursor", "the ticket", "the portfolio"])
async def test_the_universe_sentence_goes_when_the_reader_moves_on(
    tickets_env, move: str
) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)
        await pilot.press("down", "down", "down", "enter")
        await _shows(pilot, app, _BBB_UNKNOWN)

        if move == "the cursor":
            await pilot.press("up")
        elif move == "the ticket":
            await _click(pilot, _LIST_ROWS, 1)
        else:
            app.focus_portfolio(_OTHER)
            await _shows(pilot, app, _EMPTY)
            app.focus_portfolio(_PID)
            await _shows(pilot, app, _NEWEST)

        await waited_until(
            pilot, lambda: not _has(app, _BBB_UNKNOWN), "the sentence to go"
        )


# --- reads -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_screen_says_it_is_reading_until_the_answer_comes(
    tickets_env, monkeypatch
) -> None:
    release = threading.Event()
    real = observe.ticket_book

    def held(session: Any, portfolio_id: uuid.UUID) -> observe.TicketBook:
        assert release.wait(_WAIT_SECONDS)
        return real(session, portfolio_id)

    monkeypatch.setattr(observe, "ticket_book", held)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "reading the tickets…")

        release.set()

        await _shows(pilot, app, _NEWEST)
        assert not _has(app, "reading the tickets…")


@pytest.mark.asyncio
async def test_a_late_answer_for_another_portfolio_is_dropped(
    tickets_env, monkeypatch
) -> None:
    with tickets_env.get_session() as session:
        _place(session, {"ZZZ": 1.0}, portfolio_id=_OTHER, created_at=_at(3))
        session.commit()
    real = observe.ticket_book
    started = {_PID: threading.Event(), _OTHER: threading.Event()}
    release = {_PID: threading.Event(), _OTHER: threading.Event()}

    def held(session: Any, portfolio_id: uuid.UUID) -> observe.TicketBook:
        started[portfolio_id].set()
        assert release[portfolio_id].wait(_WAIT_SECONDS)
        return real(session, portfolio_id)

    monkeypatch.setattr(observe, "ticket_book", held)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await waited_until(pilot, started[_PID].is_set, "the first read to start")
        app.focus_portfolio(_OTHER)
        await pilot.pause()

        release[_PID].set()
        # The second read starts only once the first answer has been dealt with.
        await waited_until(pilot, started[_OTHER].is_set, "the second read to start")

        assert not _has(app, "2026-12-08")
        assert _has(app, "reading the tickets…")
        release[_OTHER].set()
        await _shows(pilot, app, "ticket 1 of 1")
        assert _has(app, "ZZZ")


@pytest.mark.asyncio
async def test_a_failed_read_says_so_and_r_reads_again(
    tickets_env, monkeypatch
) -> None:
    real = observe.ticket_book
    monkeypatch.setattr(observe, "ticket_book", _failing_read)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, "could not read the tickets")
        assert not _has(app, "hunter2")
        assert not _has(app, "db.internal")

        monkeypatch.setattr(observe, "ticket_book", real)
        await pilot.press("r")

        await _shows(pilot, app, _NEWEST)
        assert not _has(app, "could not read")


@pytest.mark.asyncio
async def test_a_failed_refresh_keeps_the_last_read(tickets_env, monkeypatch) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)

        monkeypatch.setattr(observe, "ticket_book", _failing_read)
        await pilot.press("r")

        await _shows(pilot, app, "could not refresh the tickets")
        assert _has(app, _NEWEST)


@pytest.mark.asyncio
async def test_the_reload_button_reads_again(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)
        _store_third_ticket(tickets_env)

        await pilot.click("#tickets-reload")

        await _shows(pilot, app, "ticket 1 of 3  bar 2026-12-15")


@pytest.mark.asyncio
async def test_a_new_ticket_keeps_the_chosen_one_open(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)
        await _click(pilot, _LIST_ROWS, 1)
        await _shows(pilot, app, _OLDER)
        _store_third_ticket(tickets_env)

        await pilot.press("r")

        await _shows(pilot, app, "ticket 3 of 3  bar 2026-12-01")
        assert _has(app, "▸ 2026-12-01")


@pytest.mark.asyncio
async def test_an_unchanged_read_leaves_the_screen_as_it_was(
    tickets_env, monkeypatch
) -> None:
    monkeypatch.setattr(observe, "ticket_book", _long_book)
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        view = await _open(app, pilot)
        await _shows(pilot, app, "ticket 1 of 1")
        scroll = app.query_one(_DETAIL_SCROLL, VerticalScroll)
        await pilot.press(*["down"] * 12)
        await scrolled_until(pilot, scroll, lambda: scroll.scroll_y > 0)
        place = scroll.scroll_y
        painted = view.render_count

        await pilot.press("r")
        await waited_until(
            pilot, lambda: view.render_count > painted, "the second answer"
        )

        assert scroll.scroll_y == place


@pytest.mark.asyncio
async def test_a_ticket_without_a_journal_entry_says_so(tickets_env) -> None:
    app = _shell(tickets_env)
    async with app.run_test(size=_FULL) as pilot:
        await _open(app, pilot)
        await _shows(pilot, app, _NEWEST)
        assert _has(app, "+25.0%")

        await _click(pilot, _LIST_ROWS, 1)

        await _shows(pilot, app, "no journal entry for this bar")
        assert not _has(app, "+25.0%")


@pytest.mark.asyncio
async def test_a_narrative_is_drawn_literally(tickets_env, monkeypatch) -> None:
    book = _long_book(None, _PID)
    hostile = replace(book.tickets[0], narrative="[red]x[/] \x1b\x07done")
    monkeypatch.setattr(
        observe,
        "ticket_book",
        lambda session, portfolio_id: replace(book, tickets=(hostile,)),
    )
    app = _shell(tickets_env)
    async with app.run_test(size=_COMPACT) as pilot:
        await _open(app, pilot)

        await _shows(pilot, app, "[red]x[/] done")
