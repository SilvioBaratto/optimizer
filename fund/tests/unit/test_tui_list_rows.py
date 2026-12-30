"""The rows of LIST, its reads and the shared period of the screens that compare."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from _list_helpers import (
    FULL,
    choice,
    header,
    message,
    ready,
    rows,
    save,
    seeded,
    shell,
    shows,
)
from _workspace_helpers import open_view, waited_until
from test_tui_workspace import shell_env  # noqa: F401  (``lists_env``)
from textual.binding import BindingType
from textual.widgets import Static

from fund import observe_lab
from fund.analysis_period import shared_period
from fund.tui import views
from fund.tui._views.analysis_reads import answering
from fund.tui._views.instrument_detail import DetailIdentity
from fund.tui._views.lab_view import LabView
from fund.tui._views.list_screen import InstrumentListView
from fund.tui._views.sourced_view import FIGURES_ID, LEAVE_OUT_BINDINGS
from fund.tui.list_store import ListStore
from fund.tui.workspace import Arrangement

_CALCULATING = "calculating"


@pytest.fixture
def lists_env(request) -> Any:
    """Two portfolios with a mandate over three listings."""
    return seeded(request.getfixturevalue("shell_env"))


class _Reads:
    """Counts the reads of the lists and of the prices."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lists = 0
        self.books = 0
        load_all, lab_book = ListStore.load_all, observe_lab.lab_book

        def counted_lists(store: ListStore) -> Any:
            self.lists += 1
            return load_all(store)

        def counted_book(*args: Any, **kwargs: Any) -> Any:
            self.books += 1
            return lab_book(*args, **kwargs)

        monkeypatch.setattr(ListStore, "load_all", counted_lists)
        monkeypatch.setattr(observe_lab, "lab_book", counted_book)

    @property
    def counts(self) -> tuple[int, int]:
        return self.lists, self.books


# --- rows -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_opens_the_instrument(lists_env) -> None:
    save(lists_env, "banks", "AAA", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        await ready(app, pilot, "NEWF")

        await pilot.press("down", "down", "enter")

        await waited_until(pilot, lambda: app.workspace.ticker == "NEWF", "the link")
        assert app.workspace.active_key == "des"


@pytest.mark.asyncio
async def test_a_click_on_a_row_opens_it(lists_env) -> None:
    save(lists_env, "banks", "AAA", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "NEWF")

        await pilot.click(view.query_one("#pick-rows"), offset=(4, 1))

        await waited_until(pilot, lambda: app.workspace.ticker == "NEWF", "the link")


@pytest.mark.asyncio
async def test_a_name_outside_the_universe_is_not_opened(lists_env) -> None:
    save(lists_env, "banks", "GONE")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "GONE")

        await pilot.press("enter")
        await pilot.pause()

        assert "GONE is not in the universe" in choice(view)
        assert app.workspace.ticker is None


# --- reading --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_poll_tick_reads_nothing(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA")
    reads = _Reads(monkeypatch)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        await app.workers.wait_for_complete()
        before = reads.counts

        app._poll()
        app._poll()
        await pilot.pause()

        assert reads.counts == before == (1, 1)
        assert _CALCULATING not in message(view)


@pytest.mark.asyncio
async def test_reload_reads_the_lists_and_the_prices_again(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA")
    reads = _Reads(monkeypatch)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        save(lists_env, "banks", "AAA", "NEWF")

        await pilot.press("r")

        await shows(pilot, lambda: rows(view), "NEWF")
        assert reads.lists == 2
        assert reads.books >= 2


@pytest.mark.asyncio
async def test_another_window_computes_again_without_reading(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA")
    reads = _Reads(monkeypatch)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await ready(app, pilot, "AAA")
        whole = rows(view)

        await pilot.press("w")

        await waited_until(
            pilot, lambda: rows(view) not in ("", whole), "the shorter window"
        )
        assert reads.counts == (1, 1)


@pytest.mark.asyncio
async def test_two_panels_follow_one_choice(lists_env) -> None:
    save(lists_env, "alpha", "AAA")
    save(lists_env, "zeta", "NEWF")

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        await ready(app, pilot, "AAA")
        app.workspace.set_arrangement(
            Arrangement.SIDE_BY_SIDE, width=FULL[0], height=FULL[1]
        )
        app.workspace.show("risk", slot=1)
        await pilot.pause()

        app.choose_lab(app.lab_selection.with_list("zeta"))

        view = app.workspace.view("list")
        assert isinstance(view, InstrumentListView)
        await shows(pilot, lambda: rows(view), "NEWF")


# --- the period the names share, for the screens that compare them ---------------


class _Compared(LabView):
    """A screen that computes over the days its names share, as later ones will."""

    BINDINGS: ClassVar[list[BindingType]] = [*LEAVE_OUT_BINDINGS]

    def compute(self, request: int, identity: DetailIdentity, book: Any) -> Any:
        key: Any = identity.detail_key

        def work() -> Any:
            _, period = shared_period(
                book.prices, window=key.window, dropped=key.dropped
            )
            return SimpleNamespace(period=period)

        return answering(request, identity, work)

    def draw_body(self, analysis: Any, book: Any) -> None:
        self.query_one(f"#{FIGURES_ID}", Static).update("figures")


@pytest.mark.asyncio
async def test_a_comparing_screen_names_and_leaves_out_the_youngest_name(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA", "NEWF")
    monkeypatch.setitem(views._VIEW_CLASSES, "list", _Compared)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "list", pilot)
        await shows(pilot, lambda: header(view), "limited by NEWF")

        await pilot.press("x")
        await shows(pilot, lambda: header(view), "not your full list")
        assert "Without NEWF" in header(view)

        await pilot.press("X")
        await shows(pilot, lambda: header(view), "limited by NEWF")
        assert "Without" not in header(view)


@pytest.mark.asyncio
async def test_a_comparing_screen_needs_twenty_shared_days(
    lists_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    save(lists_env, "banks", "AAA", "TINY")
    monkeypatch.setitem(views._VIEW_CLASSES, "list", _Compared)

    app = shell(lists_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_view(app, "list", pilot)

        await shows(pilot, lambda: message(view), "fewer than 20 shared days")
