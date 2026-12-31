"""LIST: the user makes, renames and deletes lists and changes their names.

The shell runs under Textual's headless pilot over an SQLite database and an in-memory
LangGraph store. Lists are written on the layout thread and read back from the store, so
the tests wait for what they check.
"""

from __future__ import annotations

import threading
from typing import Any, ClassVar

import pytest
from _list_helpers import (
    COMPACT,
    FULL,
    PID,
    TODAY,
    chips,
    choice,
    hold,
    message,
    notes,
    open_list,
    ready,
    rows,
    save,
    seeded,
    shell,
    shows,
)
from _workspace_helpers import waited_until
from langgraph.store.memory import InMemoryStore
from portopt_db.ports import InstrumentHit
from test_list_store import RaisingStore
from test_observe_analysis import _closes, _listing
from test_tui import _screen_lines
from test_tui_workspace import (
    _make_shell,
    shell_env,  # noqa: F401  (``lists_env``)
)
from textual.pilot import Pilot
from textual.widgets import Input, OptionList, Static

from fund.lab_types import MAX_LIST_NAMES, LabSource
from fund.tui import views
from fund.tui._views.analysis_reads import answering
from fund.tui._views.instrument_detail import DetailIdentity
from fund.tui._views.lab_view import LabView
from fund.tui.app import ShellApp
from fund.tui.list_edit_dialogs import AddNameScreen, NameListScreen
from fund.tui.list_store import ListStore
from fund.tui.screens import ConfirmScreen
from fund.tui.workspace import Arrangement
from fund.tui.workspace.chips import ChipButton
from fund.tui.workspace.panel import Panel

_NAMESPACE = ("workspace", "lists")
_NEEDS_A_LIST = (
    "rename_list",
    "delete_list",
    "add_name",
    "add_linked",
    "remove_name",
)


@pytest.fixture
def lists_env(request) -> Any:
    """Two portfolios with a mandate over three listings."""
    return seeded(request.getfixturevalue("shell_env"))


class _PutFails(InMemoryStore):
    """A store that reads well and, once broken, cannot write."""

    broken = False

    def put(self, *args: Any, **kwargs: Any) -> None:
        if self.broken:
            raise ConnectionError("store down")
        super().put(*args, **kwargs)


def _kept(env: Any, name: str) -> tuple[str, ...] | None:
    kept = ListStore(env.persistence.store).load(name)
    return None if kept is None else kept.tickers


def _toasts(app: ShellApp) -> str:
    return "\n".join(toast.message for toast in app._notifications)


def _greyed(app: ShellApp, action: str) -> bool:
    buttons = app.query_one("#panel-list", Panel).query(ChipButton)
    return next(each for each in buttons if each.chip.action == action).disabled


async def _asked(app: ShellApp, pilot: Pilot, dialog: type) -> None:
    await waited_until(pilot, lambda: isinstance(app.screen, dialog), dialog.__name__)


async def _name_it(app: ShellApp, pilot: Pilot, key: str, name: str) -> None:
    """Press ``key``, type ``name`` into the dialog it opens and submit it."""
    await pilot.press(key)
    await _asked(app, pilot, NameListScreen)
    app.screen.query_one(Input).value = name
    await pilot.press("enter")
    await pilot.pause()


async def _search_for(app: ShellApp, pilot: Pilot, words: str) -> OptionList:
    """Press ``plus``, search for ``words`` and wait for the hits."""
    await pilot.press("plus")
    await _asked(app, pilot, AddNameScreen)
    app.screen.query_one(Input).value = words
    hits = app.screen.query_one(OptionList)
    await waited_until(pilot, lambda: hits.option_count > 0, "the hits")
    return hits


# --- making and changing a list ------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_list_takes_a_searched_name(lists_env) -> None:
    with lists_env.get_session() as session:
        bank = _listing(session, "UCG", _closes(40, end=TODAY))
        bank.name, bank.yfinance_ticker = "UniCredit", "UCG.MI"
        session.commit()

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)
        await shows(pilot, lambda: message(view), "make one on LIST")

        await _name_it(app, pilot, "c", "mine")
        await shows(pilot, lambda: message(view), "this list has no names yet")
        assert "● List: mine" in chips(view)
        assert app.lab_selection.source == LabSource(list_name="mine")

        await _search_for(app, pilot, "UniCredit")
        await pilot.press("enter")

        await shows(pilot, lambda: rows(view), "UCG.MI")
        assert _kept(lists_env, "mine") == ("UCG.MI",)
        assert "UniCredit" in rows(view)


@pytest.mark.asyncio
async def test_the_search_runs_off_the_event_loop_and_a_failure_is_one_line(
    lists_env,
) -> None:
    save(lists_env, "banks", "AAA")
    searched: list[int] = []

    def search(query: str, limit: int) -> list[InstrumentHit]:
        searched.append(threading.get_ident())
        if query == "broken":
            raise ConnectionError("secret detail")
        return [InstrumentHit("NEWF", "New Fineco", None, "STOCK", "NEWF")]

    app = _make_shell(lists_env, instrument_search=search)
    async with app.run_test(size=FULL) as pilot:
        await ready(app, pilot, "AAA")
        await pilot.press("plus")
        await _asked(app, pilot, AddNameScreen)
        status = app.screen.query_one("#add-status", Static)

        app.screen.query_one(Input).value = "broken"
        await waited_until(
            pilot, lambda: "search failed" in str(status.render()), "the failure"
        )
        assert "secret detail" not in str(status.render())

        app.screen.query_one(Input).value = "new"
        hits = app.screen.query_one(OptionList)
        await waited_until(pilot, lambda: hits.option_count == 1, "the hit")
        await pilot.press("escape")
        await pilot.pause()

        assert searched and threading.get_ident() not in searched
        assert _kept(lists_env, "banks") == ("AAA",)


@pytest.mark.asyncio
async def test_add_selected_is_greyed_without_a_linked_instrument(lists_env) -> None:
    save(lists_env, "banks", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")
        assert _greyed(app, "add_linked")
        await pilot.press("i")
        await pilot.pause()
        assert _kept(lists_env, "banks") == ("NEWF",)

        app.workspace.set_ticker("AAA")
        await waited_until(pilot, lambda: not _greyed(app, "add_linked"), "the chip")
        await pilot.press("i")

        await shows(pilot, lambda: rows(view), "AAA")
        assert _kept(lists_env, "banks") == ("NEWF", "AAA")


@pytest.mark.asyncio
async def test_remove_takes_the_name_under_the_cursor(lists_env) -> None:
    save(lists_env, "banks", "AAA", "NEWF", "TINY")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "TINY")

        await pilot.press("down", "minus")

        await waited_until(
            pilot,
            lambda: "TINY" in rows(view) and "NEWF" not in rows(view),
            "the row to go",
        )
        assert _kept(lists_env, "banks") == ("AAA", "TINY")


@pytest.mark.asyncio
async def test_removing_a_row_takes_its_note_with_it(lists_env) -> None:
    save(lists_env, "banks", "GONE", "AAA")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        await pilot.press("enter")
        await shows(pilot, lambda: choice(view), "GONE is not in the universe")

        await pilot.press("minus")

        await waited_until(
            pilot,
            lambda: "AAA" in rows(view) and "GONE" not in rows(view),
            "the row to go",
        )
        assert choice(view) == ""


@pytest.mark.asyncio
async def test_every_chip_shows_its_key_on_a_small_terminal(lists_env) -> None:
    save(lists_env, "banks", "AAA")

    app = shell(lists_env)
    async with app.run_test(size=COMPACT) as pilot:
        await ready(app, pilot, "AAA")

        labels = [str(b.label) for b in app.query(ChipButton) if b.region.width]
        drawn = "\n".join(_screen_lines(app))

        assert len(labels) == 10
        assert [label for label in labels if label not in drawn] == []


@pytest.mark.asyncio
async def test_delete_asks_first(lists_env) -> None:
    save(lists_env, "alpha", "AAA")
    save(lists_env, "zeta", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")

        await pilot.press("d")
        await _asked(app, pilot, ConfirmScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert _kept(lists_env, "alpha") == ("AAA",)

        await pilot.press("d")
        await _asked(app, pilot, ConfirmScreen)
        await pilot.click("#confirm-yes")

        await shows(pilot, lambda: message(view), "press l to pick one")
        assert _kept(lists_env, "alpha") is None
        assert _kept(lists_env, "zeta") == ("NEWF",)
        assert rows(view) == ""
        assert _greyed(app, "delete_list")


# --- what is refused ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_list_with_a_taken_name_is_refused(lists_env) -> None:
    save(lists_env, "banks", "AAA")
    save(lists_env, "zeta", "NEWF")
    lists_env.persistence.store.put(_NAMESPACE, "broken", {"tickers": 1})

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        await ready(app, pilot, "AAA")

        for key, name in (("c", "zeta"), ("c", "broken"), ("m", "zeta")):
            app.clear_notifications()
            await _name_it(app, pilot, key, name)
            await waited_until(
                pilot, lambda: "already exists" in _toasts(app), "the refusal"
            )

        assert _kept(lists_env, "banks") == ("AAA",)
        assert _kept(lists_env, "zeta") == ("NEWF",)
        item = lists_env.persistence.store.get(_NAMESPACE, "broken")
        assert item.value == {"tickers": 1}
        assert app.lab_selection.source in (None, LabSource(list_name="banks"))


@pytest.mark.asyncio
async def test_a_list_takes_no_name_past_the_limit(lists_env) -> None:
    held = tuple(f"T{number:03d}" for number in range(MAX_LIST_NAMES))
    save(lists_env, "big", *held)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        await ready(app, pilot, "T000")
        app.workspace.set_ticker("AAA")

        await pilot.press("i")
        await waited_until(
            pilot, lambda: "at most 200 names" in _toasts(app), "the limit"
        )

        app.clear_notifications()
        await pilot.press("plus")
        await waited_until(
            pilot, lambda: "at most 200 names" in _toasts(app), "the limit"
        )
        assert not isinstance(app.screen, AddNameScreen)
        assert _kept(lists_env, "big") == held


@pytest.mark.asyncio
async def test_a_name_is_needed(lists_env) -> None:
    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        await open_list(app, pilot)

        await _name_it(app, pilot, "c", "   ")

        assert isinstance(app.screen, NameListScreen)
        error = app.screen.query_one("#list-name-error", Static)
        assert "needs a name" in str(error.render())


@pytest.mark.asyncio
async def test_a_typed_name_is_never_read_as_markup(lists_env) -> None:
    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)

        await _name_it(app, pilot, "c", "[bold]x[/]")
        await shows(pilot, lambda: chips(view), "List: [bold]x[/]")

        await pilot.press("d")
        await _asked(app, pilot, ConfirmScreen)
        prompt = app.screen.query_one(".confirm-prompt", Static)
        assert '"[bold]x[/]"' in str(prompt.render())


# --- read-only sources -----------------------------------------------------------


@pytest.mark.asyncio
async def test_with_holdings_the_rows_are_read_only(lists_env) -> None:
    hold(lists_env, "NEWF")
    save(lists_env, "banks", "AAA")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")
        app.workspace.set_ticker("AAA")
        await pilot.pause()

        assert all(_greyed(app, action) for action in _NEEDS_A_LIST)
        assert not _greyed(app, "new_list")
        for key in ("m", "d", "plus", "i", "minus"):
            await pilot.press(key)
            await pilot.pause()
            assert len(app.screen_stack) == 1, key
        assert _kept(lists_env, "banks") == ("AAA",)
        assert "NEWF" in rows(view)

        await _name_it(app, pilot, "c", "new one")
        await shows(pilot, lambda: chips(view), "● List: new one")
        assert not _greyed(app, "delete_list")


# --- a store that fails ----------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unsaved_change_is_said(lists_env) -> None:
    store = _PutFails()
    lists_env.persistence.store = store
    save(lists_env, "banks", "AAA", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")
        store.broken = True

        await pilot.press("minus")
        await waited_until(pilot, lambda: "not saved" in _toasts(app), "the warning")
        await shows(pilot, lambda: rows(view), "AAA")
        assert _kept(lists_env, "banks") == ("AAA", "NEWF")

        app.clear_notifications()
        await _name_it(app, pilot, "c", "other")
        await waited_until(pilot, lambda: "not saved" in _toasts(app), "the warning")
        assert _kept(lists_env, "other") is None
        assert "store down" not in _toasts(app)


@pytest.mark.asyncio
async def test_a_new_list_on_a_store_that_is_down_is_not_saved(lists_env) -> None:
    lists_env.persistence.store = RaisingStore()

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)
        await shows(pilot, lambda: notes(view), "Lists are not saved")

        await _name_it(app, pilot, "c", "mine")

        await waited_until(pilot, lambda: "not saved" in _toasts(app), "the warning")
        assert app.lab_selection.source is None


# --- the other panel --------------------------------------------------------------


class _Follower(LabView):
    """A second screen over the shared choice, as the later screens will be."""

    UNIDENTIFIED_SENTENCE: ClassVar[str] = "waiting"

    def compute(self, request: int, identity: DetailIdentity, book: Any) -> Any:
        return answering(request, identity, lambda: book.tickers)

    def header_lines(self, read: Any, analysis: Any) -> Any:
        return (f"follows {read.book.source.list_name}: {' '.join(analysis)}",)

    def limiters(self, analysis: Any) -> tuple[str, ...]:
        return ()

    def figures_sentence(self, book: Any, analysis: Any) -> str:
        return ""

    def draw_body(self, analysis: Any, book: Any) -> None:
        return None


@pytest.mark.asyncio
async def test_a_renamed_or_deleted_list_is_followed_by_the_other_panel(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA")
    save(lists_env, "energy", "NEWF")
    monkeypatch.setitem(views._VIEW_CLASSES, "risk", _Follower)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=FULL[0], height=FULL[1]
        )
        app.workspace.show("risk", slot=1)
        app.workspace.activate("list")
        view.focus()
        other = app.workspace.view("risk")
        assert isinstance(other, _Follower)
        other.update_analysis()
        await shows(pilot, lambda: _header(other), "follows banks: AAA")

        await _name_it(app, pilot, "m", "zulu")

        await shows(pilot, lambda: _header(other), "follows zulu: AAA")
        assert "● List: zulu" in chips(view)
        assert app.last_list == "zulu"

        view.focus()
        await pilot.press("d")
        await _asked(app, pilot, ConfirmScreen)
        await pilot.click("#confirm-yes")

        await shows(pilot, lambda: message(other), "press l to pick one")
        await shows(pilot, lambda: message(view), "press l to pick one")


def _header(view: LabView) -> str:
    widget = view.query_one("#analysis-header", Static)
    return str(widget.render()) if widget.display else ""
