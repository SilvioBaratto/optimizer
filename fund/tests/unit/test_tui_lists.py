"""LIST: its place in the cockpit and which source it shows.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store holding the lists, so the screen is
driven through the real reads and the real computation. Reads run on worker threads, so
the tests wait for what they check.
"""

from __future__ import annotations

from typing import Any

import pytest
from _list_helpers import (
    COMPACT,
    FULL,
    LONG_DAYS,
    OTHER,
    PID,
    TODAY,
    YOUNG_DAYS,
    chips,
    footnote,
    header,
    hold,
    message,
    notes,
    open_list,
    propose,
    ready,
    rows,
    save,
    seeded,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from test_list_store import RaisingStore
from test_observe_analysis import _closes
from test_tui import _screen_lines
from test_tui_workspace import shell_env  # noqa: F401  (``lists_env``)
from textual.binding import Binding
from textual.widgets import OptionList, Static

from fund.lab_types import LabSource
from fund.tui._views.lab_view import LabView
from fund.tui._views.list_dialogs import ChooseListScreen
from fund.tui._views.list_screen import InstrumentListView
from fund.tui.app import ShellApp
from fund.tui.list_store import ListStore
from fund.tui.workspace import FUNCTIONS, Accepts, functions_by_group, get_function


@pytest.fixture
def lists_env(request) -> Any:
    """Two portfolios with a mandate over three listings."""
    return seeded(request.getfixturevalue("shell_env"))


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_list_is_in_the_analytics_menu(lists_env) -> None:
    assert len(FUNCTIONS) == 38
    analytics = functions_by_group()["Analytics"]
    codes = [spec.code for spec in analytics]
    assert codes == ["RISK", "PORT", "LIST", "CORR", "EST", "VIEWS", "OPT", "FRONT"]
    spec = get_function("list")
    assert (spec.title, spec.accepts, spec.singleton) == ("Lists", Accepts.NONE, True)
    hints = [chip.key_hint for chip in spec.actions]
    assert hints == ["s", "w", "l", "r", "c", "m", "d", "+", "i", "-"]
    assert FUNCTIONS[-7] is spec

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "list", pilot), InstrumentListView)


def _bound_keys(view_class: type) -> set[str]:
    return {
        key
        for klass in view_class.__mro__
        if issubclass(klass, LabView) or klass.__name__ == "SourcedView"
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }


def test_no_lab_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }

    keys = _bound_keys(InstrumentListView)

    assert {"l", "c", "m", "d", "plus", "i", "minus"} <= keys
    assert keys & app_keys == {"r"}


def test_list_binds_no_key_to_leave_a_name_out() -> None:
    assert not _bound_keys(InstrumentListView) & {"x", "X"}


# --- states ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_portfolio_and_no_list_says_to_make_one(lists_env) -> None:
    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)

        await shows(pilot, lambda: message(view), "make one on LIST")
        assert "⊘ List: none saved" in chips(view)
        assert (rows(view), header(view), notes(view)) == ("", "", "")


@pytest.mark.asyncio
async def test_a_saved_list_shows_each_name_from_its_own_history(lists_env) -> None:
    save(lists_env, "banks", "AAA", "NEWF", "TINY", "GONE")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")

        lines = rows(view).splitlines()
        assert [line.split()[0] for line in lines] == ["▸", "NEWF", "TINY", "GONE"]
        assert "Alpha Bank" in lines[0]
        assert str(min(_closes(LONG_DAYS, end=TODAY))) in lines[0]
        assert str(min(_closes(YOUNG_DAYS, end=TODAY))) in lines[1]
        assert lines[2].split()[-2:] == ["—", "—"]
        assert lines[3].endswith("no prices")
        assert "returns in EUR" in header(view)
        assert "own history" in header(view)
        assert "● List: banks" in chips(view)
        assert "holiday counts" in footnote(view)


@pytest.mark.asyncio
async def test_an_empty_list_says_it_has_no_names(lists_env) -> None:
    save(lists_env, "empty")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)

        await shows(pilot, lambda: message(view), "this list has no names yet")
        assert rows(view) == ""


@pytest.mark.asyncio
async def test_a_narrow_terminal_still_draws_the_rows(lists_env) -> None:
    save(lists_env, "banks", "AAA", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=COMPACT) as pilot:
        await ready(app, pilot, "AAA")

        screen = "\n".join(_screen_lines(app))
        assert "NEWF" in screen
        assert "Volat" in screen


# --- which source ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_holdings_come_before_the_lists(lists_env) -> None:
    hold(lists_env, "NEWF")
    save(lists_env, "banks", "AAA")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")

        assert "● Holdings" in chips(view)
        assert "  List: banks" in chips(view)
        assert "AAA" not in rows(view)


@pytest.mark.asyncio
async def test_without_holdings_a_candidate_comes_before_the_lists(lists_env) -> None:
    propose(lists_env)
    save(lists_env, "banks", "TINY")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")

        assert "● HRP" in chips(view)
        assert "Candidate of the run decided" in header(view)
        assert "Holdings: nothing held" in notes(view)


@pytest.mark.asyncio
async def test_the_next_source_key_reaches_the_list_and_returns(lists_env) -> None:
    hold(lists_env, "NEWF")
    save(lists_env, "banks", "AAA")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")

        await pilot.press("s")
        await shows(pilot, lambda: rows(view), "AAA")
        assert "● List: banks" in chips(view)

        await pilot.press("s")
        await shows(pilot, lambda: rows(view), "NEWF")
        assert "● Holdings" in chips(view)


@pytest.mark.asyncio
async def test_the_list_key_opens_a_chooser_of_the_saved_lists(lists_env) -> None:
    save(lists_env, "alpha", "AAA")
    save(lists_env, "zeta", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")

        await pilot.press("l")
        await waited_until(
            pilot, lambda: isinstance(app.screen, ChooseListScreen), "the chooser"
        )
        options = app.screen.query_one(OptionList)
        prompts = [
            str(options.get_option_at_index(at).prompt)
            for at in range(options.option_count)
        ]
        assert prompts == ["alpha", "zeta"]

        await pilot.press("down", "enter")

        await shows(pilot, lambda: rows(view), "NEWF")
        assert app.lab_selection.source == LabSource(list_name="zeta")
        assert "● List: zeta" in chips(view)


@pytest.mark.asyncio
async def test_a_click_on_the_list_chip_opens_the_chooser(lists_env) -> None:
    save(lists_env, "banks", "AAA")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        line = view.query_one("#analysis-chips", Static)
        column = chips(view).splitlines()[0].index("List:")

        await pilot.click(line, offset=(column, 0))

        await waited_until(
            pilot, lambda: isinstance(app.screen, ChooseListScreen), "the chooser"
        )
        await pilot.press("escape")
        await pilot.pause()
        assert app.lab_selection.source is None


@pytest.mark.asyncio
async def test_the_list_used_last_comes_back_for_a_portfolio_without_weights(
    lists_env,
) -> None:
    hold(lists_env, "NEWF")
    save(lists_env, "alpha", "AAA")
    save(lists_env, "zeta", "TINY")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")
        app.choose_lab(app.lab_selection.with_list("zeta"))
        await shows(pilot, lambda: rows(view), "TINY")
        await pilot.press("s")
        await shows(pilot, lambda: rows(view), "NEWF")

        app.focus_portfolio(OTHER)

        await shows(pilot, lambda: rows(view), "TINY")


@pytest.mark.asyncio
async def test_another_portfolio_keeps_the_picked_list(lists_env) -> None:
    hold(lists_env, "NEWF", portfolio_id=OTHER)
    save(lists_env, "banks", "AAA")

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        app.choose_lab(app.lab_selection.with_list("banks"))

        app.focus_portfolio(OTHER)

        await shows(pilot, lambda: rows(view), "AAA")
        await shows(pilot, lambda: chips(view), "  Holdings")
        assert app.lab_selection.source == LabSource(list_name="banks")


@pytest.mark.asyncio
async def test_a_list_gone_from_the_store_asks_to_pick_one(lists_env) -> None:
    save(lists_env, "alpha", "AAA")
    save(lists_env, "zeta", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        app.choose_lab(app.lab_selection.with_list("zeta"))
        await shows(pilot, lambda: rows(view), "NEWF")
        assert ListStore(lists_env.persistence.store).delete("zeta")

        await pilot.press("r")

        await shows(pilot, lambda: message(view), "press l to pick one")
        assert rows(view) == ""
        assert "List: choose" in chips(view)


# --- a store that fails ---------------------------------------------------------


@pytest.mark.asyncio
async def test_a_store_that_cannot_be_read_says_lists_are_not_saved(lists_env) -> None:
    hold(lists_env, "NEWF")
    lists_env.persistence.store = RaisingStore()

    app = shell(lists_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")

        assert "Lists are not saved" in notes(view)
        assert "store down" not in "\n".join(_screen_lines(app))


@pytest.mark.asyncio
async def test_without_a_store_the_screen_says_lists_cannot_be_read(lists_env) -> None:
    lists_env.persistence.store = None

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_list(app, pilot)

        await shows(pilot, lambda: message(view), "cannot be read")
        assert "Lists are not saved" in notes(view)
