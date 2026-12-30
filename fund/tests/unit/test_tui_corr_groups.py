"""CORR: opening groups of names, and when the heatmap is computed."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from _corr_helpers import (
    SECTORS,
    TWELVE,
    drawn,
    grid,
    heatmap,
    labels,
    notes,
    open_corr,
    readout,
    rows,
    says,
    seeded,
    until,
)
from _list_helpers import COMPACT, FULL, save, shell, shows
from test_tui_workspace import shell_env  # noqa: F401  (``corr_env``)

from fund import lab_correlation
from fund.tui._views.corr import CorrelationView
from fund.tui.app import ShellApp
from fund.tui.workspace.chips import ChipButton

_GROUP_OF_FOUR = "Inside a group of 4 names"


@pytest.fixture
def corr_env(request) -> Any:
    """Listings in three sectors, and two portfolios with a mandate."""
    return seeded(request.getfixturevalue("shell_env"))


class _Computations:
    """Counts the computations of the heatmap and the threads they run on."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.threads: list[int] = []
        real = lab_correlation.book_correlation

        def counting(*args: Any, **kwargs: Any) -> Any:
            self.threads.append(threading.get_ident())
            return real(*args, **kwargs)

        monkeypatch.setattr(lab_correlation, "book_correlation", counting)

    @property
    def count(self) -> int:
        return len(self.threads)


def _chip(app: ShellApp, action: str) -> ChipButton:
    return next(
        button
        for button in app.query("#panel-corr ChipButton").results(ChipButton)
        if button.chip.action == action
    )


async def _open_first_group(app: ShellApp, pilot: Any) -> CorrelationView:
    view = await drawn(app, pilot, "+3")
    await pilot.press("enter")
    await shows(pilot, lambda: notes(view), _GROUP_OF_FOUR)
    return view


# --- groups ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_opens_a_group_and_backspace_returns(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await drawn(app, pilot, "+3")
        top = rows(view)
        assert len(top) == len(SECTORS)
        assert "average correlation" in readout(view)
        assert not _chip(app, "open_group").disabled
        assert _chip(app, "close_group").disabled

        await pilot.press("down")
        await shows(pilot, lambda: rows(view)[1], "▸")
        await pilot.press("enter")

        await shows(pilot, lambda: notes(view), _GROUP_OF_FOUR)
        inside = set(labels(view))
        assert inside in [set(sector) for sector in SECTORS]
        assert not _chip(app, "close_group").disabled
        assert _chip(app, "open_group").disabled

        await pilot.press("backspace")

        await until(pilot, lambda: _GROUP_OF_FOUR not in notes(view), "the top level")
        await shows(pilot, lambda: rows(view)[1], "▸")
        assert [line.replace("▸", " ") for line in rows(view)] == [
            line.replace("▸", " ") for line in top
        ]


@pytest.mark.asyncio
async def test_a_click_on_a_groups_label_opens_it(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await drawn(app, pilot, "+3")
        column = rows(view)[2].index("+3")

        await pilot.click(heatmap(view), offset=(column, 3))

        await shows(pilot, lambda: notes(view), _GROUP_OF_FOUR)


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["m", "h", "w"])
async def test_the_opened_group_is_left_when_the_tree_changes(
    corr_env, key: str
) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _open_first_group(app, pilot)

        await pilot.press(key)

        await until(
            pilot,
            lambda: bool(rows(view)) and "Inside" not in notes(view),
            "the top level",
        )


@pytest.mark.asyncio
async def test_v_keeps_the_opened_group(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _open_first_group(app, pilot)

        await pilot.press("v")

        await shows(pilot, lambda: readout(view), "covariance")
        assert _GROUP_OF_FOUR in notes(view)


@pytest.mark.asyncio
async def test_the_opened_group_is_left_when_the_names_change(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _open_first_group(app, pilot)

        app.remove_from_list("big", "UTL4")

        await until(
            pilot,
            lambda: bool(rows(view)) and "Inside" not in notes(view),
            "the top level",
        )


@pytest.mark.asyncio
async def test_the_opened_group_is_left_when_the_rows_that_fit_change(
    corr_env,
) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await _open_first_group(app, pilot)

        await pilot.resize_terminal(*FULL)

        await until(pilot, lambda: len(rows(view)) == len(TWELVE), "every name")
        assert "Inside" not in notes(view)
        await pilot.resize_terminal(*COMPACT)
        await until(pilot, lambda: len(rows(view)) == len(SECTORS), "the groups")
        assert "Inside" not in notes(view)


# --- when it computes -------------------------------------------------------------


@pytest.mark.asyncio
async def test_it_computes_off_the_loop_and_only_when_an_input_changes(
    corr_env, monkeypatch
) -> None:
    save(corr_env, "big", *TWELVE)
    computations = _Computations(monkeypatch)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await drawn(app, pilot, "+3")
        for _ in range(3):
            app._poll()
            await pilot.pause()
        await app.workers.wait_for_complete()
        assert computations.count == 1
        assert threading.get_ident() not in computations.threads

        await pilot.press("right")
        await pilot.press("enter")
        await shows(pilot, lambda: notes(view), _GROUP_OF_FOUR)
        assert computations.count == 2

        # A level already worked out is kept while its inputs are unchanged.
        await pilot.press("backspace")
        await until(pilot, lambda: len(rows(view)) == len(SECTORS), "the top level")
        await app.workers.wait_for_complete()
        assert computations.count == 2

        await pilot.press("v")
        await shows(pilot, lambda: readout(view), "covariance")
        assert computations.count == 3


@pytest.mark.asyncio
async def test_while_it_works_the_screen_says_what_it_is_doing(
    corr_env, monkeypatch
) -> None:
    save(corr_env, "mix", "BNK1", "BNK2", "TEC1")
    release = threading.Event()
    real = lab_correlation.book_correlation

    def held_back(*args: Any, **kwargs: Any) -> Any:
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(lab_correlation, "book_correlation", held_back)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_corr(app, pilot)

        await says(
            pilot, view, "calculating the correlations of 3 names (Pearson, Ward)…"
        )
        assert grid(view) == ""
        release.set()
        await shows(pilot, lambda: grid(view), "TEC1")
