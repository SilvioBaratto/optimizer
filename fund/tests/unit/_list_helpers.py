"""What the tests of the list screens share: the seeds and the readers of a screen."""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from typing import Any

from _workspace_helpers import open_view, waited_until
from test_observe_analysis import _book_of, _closes, _listing, _mandate, _run
from test_tui_workspace import _make_shell
from textual.pilot import Pilot
from textual.widgets import Static

from fund.lab_types import InstrumentList
from fund.tui._views.lab_view import LabView
from fund.tui._views.list_screen import InstrumentListView
from fund.tui.app import ShellApp
from fund.tui.list_store import ListStore

PID = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
OTHER = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000002")
TODAY = dt.date.today()
FULL = (188, 48)
COMPACT = (80, 24)
LONG_DAYS = 400
YOUNG_DAYS = 40
TOO_FEW_DAYS = 10


def seeded(env: Any) -> Any:
    """Add two portfolios with a mandate and three listings to a shell environment.

    Args:
        env: What the ``shell_env`` fixture gives.

    Returns:
        ``env``, holding a long, a young and a very young price history.
    """
    with env.get_session() as session:
        for ticker, name, days in (
            ("AAA", "Alpha Bank", LONG_DAYS),
            ("NEWF", "New Fineco", YOUNG_DAYS),
            ("TINY", "Tiny Bank", TOO_FEW_DAYS),
        ):
            _listing(session, ticker, _closes(days, end=TODAY)).name = name
        _mandate(session, PID)
        _mandate(session, OTHER)
        session.commit()
    return env


def save(env: Any, name: str, *tickers: str) -> None:
    """Put a list straight into the store."""
    assert ListStore(env.persistence.store).save(InstrumentList(name, tickers))


def hold(env: Any, ticker: str = "NEWF", *, portfolio_id: uuid.UUID = PID) -> None:
    """Make a portfolio hold one name."""
    filled = min(_closes(5, end=TODAY))
    with env.get_session() as session:
        _book_of(session, portfolio_id, {ticker: 200.0}, filled=filled)
        session.commit()


def propose(env: Any) -> None:
    """Store a run with candidates for the first portfolio."""
    with env.get_session() as session:
        _run(session, PID, TODAY, {"AAA": 0.6, "NEWF": 0.4})
        session.commit()


def shell(env: Any, portfolio_id: uuid.UUID | None = None) -> ShellApp:
    """Build the cockpit over the fixture, focused on a portfolio or on none."""
    return _make_shell(env, portfolio_id=portfolio_id)


def _text(view: LabView, selector: str) -> str:
    widget = view.query_one(selector, Static)
    return str(widget.render()) if widget.display else ""


def chips(view: LabView) -> str:
    """The chips line."""
    return _text(view, "#analysis-chips")


def header(view: LabView) -> str:
    """The header lines, or nothing while there are no figures."""
    return _text(view, "#analysis-header")


def notes(view: LabView) -> str:
    """The line above the header."""
    return _text(view, "#analysis-notes")


def message(view: LabView) -> str:
    """The sentence about what is missing."""
    return _text(view, "#analysis-message")


def footnote(view: LabView) -> str:
    """What the columns of LIST mean."""
    return _text(view, "#list-footnote")


def choice(view: LabView) -> str:
    """The line about the row that was chosen."""
    return _text(view, "#list-choice")


def rows(view: LabView) -> str:
    """The table on screen, or nothing while the body is hidden."""
    if not view.query_one("#analysis-body").display:
        return ""
    return str(view.query_one("#pick-rows", Static).render())


async def shows(pilot: Pilot, read: Callable[[], str], words: str) -> None:
    """Wait until what ``read`` returns holds ``words``."""
    await waited_until(pilot, lambda: words in read(), repr(words))


async def open_list(app: ShellApp, pilot: Pilot) -> InstrumentListView:
    """Open LIST."""
    view = await open_view(app, "list", pilot)
    assert isinstance(view, InstrumentListView)
    return view


async def ready(app: ShellApp, pilot: Pilot, ticker: str) -> InstrumentListView:
    """Open LIST and wait until the row of ``ticker`` is drawn."""
    view = await open_list(app, pilot)
    await shows(pilot, lambda: rows(view), ticker)
    return view
