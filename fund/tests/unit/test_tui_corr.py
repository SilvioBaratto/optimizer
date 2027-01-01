"""CORR: the heatmap of a source, its tree, its readout and what it shares.

The shell runs under Textual's headless pilot over an SQLite database holding built
price histories and an in-memory LangGraph store holding the lists, so the screen is
driven through the real reads and the real computation. Both run on worker threads, so
the tests wait for what they check.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from _corr_helpers import (
    BANKS,
    MARKUP,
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
    settings,
    until,
)
from _list_helpers import (
    COMPACT,
    FULL,
    PID,
    chips,
    header,
    hold,
    message,
    save,
    shell,
    shows,
)
from _list_helpers import notes as frame_notes
from _workspace_helpers import open_view
from test_list_store import RaisingStore
from test_tui import _screen_lines
from test_tui_workspace import shell_env  # noqa: F401  (``corr_env``)
from textual.binding import Binding
from textual.widgets import Button, Select

from fund.analysis_types import Window
from fund.lab_types import Similarity
from fund.tui._views import corr_model
from fund.tui._views.analysis_view import AnalysisView
from fund.tui._views.corr import CorrelationView
from fund.tui._views.list_screen import InstrumentListView
from fund.tui.app import ShellApp
from fund.tui.charts.theme import HEAT_PALETTE
from fund.tui.workspace import Accepts, Arrangement, functions_by_group, get_function

_THREE = ("BNK1", "BNK2", "TEC1")
# The multiplication sign between the two sides of a cell.
_BY = "\u00d7"


@pytest.fixture
def corr_env(request) -> Any:
    """Listings in three sectors, and two portfolios with a mandate."""
    return seeded(request.getfixturevalue("shell_env"))


def _side_by_side(app: ShellApp) -> None:
    app.query_one("#hdr-layout", Select).value = Arrangement.SIDE_BY_SIDE


# --- the menu and the keys ------------------------------------------------------


@pytest.mark.asyncio
async def test_corr_is_in_the_analytics_menu(corr_env) -> None:
    analytics = functions_by_group()["Analytics"]
    codes = [spec.code for spec in analytics]
    assert codes == ["RISK", "PORT", "LIST", "CORR", "EST", "VIEWS", "OPT", "FRONT"]
    spec = get_function("corr")
    assert (spec.title, spec.accepts, spec.singleton) == (
        "Correlation",
        Accepts.NONE,
        True,
    )
    hints = [chip.key_hint for chip in spec.actions]
    assert hints == ["s", "w", "l", "x", "X", "r", "v", "m", "h", "↵", "⌫"]

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        assert isinstance(await open_view(app, "corr", pilot), CorrelationView)


def test_no_corr_key_is_an_app_key() -> None:
    app_keys = {
        binding[0] if isinstance(binding, tuple) else binding.key
        for binding in ShellApp.BINDINGS
    }
    keys = {
        key
        for klass in CorrelationView.__mro__
        for binding in vars(klass).get("BINDINGS", ())
        if isinstance(binding, Binding)
        for key in binding.key.split(",")
    }

    assert {"v", "m", "h", "enter", "backspace", "x", "X", "l"} <= keys
    assert keys & app_keys == {"r"}


# --- the heatmap ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_list_is_drawn_with_its_tree_and_its_header(corr_env) -> None:
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")

        assert sorted(labels(view)) == sorted(_THREE)
        # The two banks sit together and share a junction of the tree.
        order = labels(view)
        assert abs(order.index("BNK1") - order.index("BNK2")) == 1
        second_bank = rows(view)[max(order.index("BNK1"), order.index("BNK2"))]
        assert "└" in second_bank
        assert re.match(r"Since \d{4}-\d\d-\d\d · prices to ", header(view))
        assert "● List: mix" in chips(view)
        assert "● Correlation" in settings(view)
        assert "Similarity: Pearson   Grouping: Ward" in settings(view)


@pytest.mark.asyncio
async def test_the_cells_are_coloured_from_the_heat_palette(corr_env) -> None:
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")

        painted = heatmap(view).render()
        colours = {
            span.style.color.name
            for span in painted.spans
            if getattr(span.style, "color", None) is not None
        }
        assert colours
        assert colours <= set(HEAT_PALETTE)
        # Each name with itself is the top of the scale.
        assert HEAT_PALETTE[-1] in colours


@pytest.mark.asyncio
async def test_the_readout_names_both_and_signs_the_figure(corr_env) -> None:
    save(corr_env, "mix", "BNK1", "BNK2", MARKUP)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "BNK2")
        order = labels(view)
        first, second = order[0], order[1]

        await shows(pilot, lambda: readout(view), f"{first} {_BY} {second}")
        assert re.search(r"correlation [+-]\d\.\d\d$", readout(view))

        await pilot.press("left")
        await shows(pilot, lambda: readout(view), f"{first} {_BY} {first}")
        assert readout(view).endswith("correlation +1.00")

        opposite = order.index(MARKUP)
        for _ in range(opposite):
            await pilot.press("down")
        # A ticker that reads as markup is shown as it is written.
        await shows(pilot, lambda: readout(view), f"{MARKUP} {_BY} {first}")
        assert MARKUP in grid(view)
        if first != MARKUP:
            assert " correlation -" in readout(view)


@pytest.mark.asyncio
async def test_a_click_chooses_a_cell(corr_env) -> None:
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")
        order = labels(view)
        # The mark of the cursor's column, the second, is two characters a column in.
        first_cell = grid(view).splitlines()[0].index("▼") - 2

        await pilot.click(heatmap(view), offset=(first_cell, 3))

        await shows(pilot, lambda: readout(view), f"{order[2]} {_BY} {order[0]}")
        assert "▸" in rows(view)[2]


@pytest.mark.asyncio
async def test_v_switches_between_correlation_and_covariance(corr_env) -> None:
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")

        await pilot.press("v")

        await shows(pilot, lambda: settings(view), "● Covariance")
        await shows(pilot, lambda: readout(view), "covariance a year")
        assert re.search(r"covariance a year [+-]\d\.\d{4}$", readout(view))


@pytest.mark.asyncio
async def test_m_and_h_change_the_similarity_and_the_grouping(corr_env) -> None:
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")

        await pilot.press("m")
        await shows(pilot, lambda: settings(view), "Similarity: Kendall")
        await pilot.press("h")
        await shows(pilot, lambda: settings(view), "Grouping: single")
        for name in ("Spearman", "Gerber covariance", "Distance correlation"):
            await pilot.press("m")
            await shows(pilot, lambda: settings(view), f"Similarity: {name}")
        await shows(pilot, lambda: notes(view), "ignores the sign")


@pytest.mark.asyncio
async def test_two_listings_of_one_company_still_draw(corr_env) -> None:
    save(corr_env, "twins", "BNK1", "TWIN", "TEC1")

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TWIN")
        order = labels(view)
        twin = order.index("TWIN")
        partner = order.index("BNK1")

        assert abs(twin - partner) == 1
        for _ in range(twin):
            await pilot.press("down")
        await pilot.press("left")
        for _ in range(partner):
            await pilot.press("right")
        await shows(
            pilot, lambda: readout(view), f"TWIN {_BY} BNK1   correlation +1.00"
        )


# --- what is left out, missing or greyed ----------------------------------------


@pytest.mark.asyncio
async def test_under_20_shared_days_names_the_limiter(corr_env) -> None:
    save(corr_env, "young", "BNK1", "BNK2", "YNG")

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_corr(app, pilot)

        await says(pilot, view, "fewer than 20 shared days, limited by YNG: no figures")
        assert grid(view) == ""
        assert view.query_one("#analysis-leave", Button).display

        await pilot.press("x")

        await shows(pilot, lambda: grid(view), "BNK2")
        assert "Without YNG: not your full list" in header(view)
        await pilot.press("X")
        await says(pilot, view, "limited by YNG")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tickers", "sentence"),
    [
        (("BNK1",), "a correlation needs at least two names with prices"),
        (
            ("BNK1", "FLAT"),
            "at least two names whose price moves. No movement: FLAT",
        ),
    ],
)
async def test_fewer_than_two_names_is_one_sentence(
    corr_env, tickers: tuple[str, ...], sentence: str
) -> None:
    save(corr_env, "one", *tickers)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await open_corr(app, pilot)

        await says(pilot, view, sentence)
        assert grid(view) == ""


@pytest.mark.asyncio
async def test_a_name_that_never_moves_is_named_and_not_drawn(corr_env) -> None:
    save(corr_env, "mix", "BNK1", "BNK2", "FLAT")

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "BNK2")

        assert "No movement: FLAT" in notes(view)
        assert "FLAT" not in grid(view)


@pytest.mark.asyncio
async def test_a_slow_similarity_is_greyed_with_the_reason(
    corr_env, monkeypatch
) -> None:
    monkeypatch.setattr(corr_model, "SLOW_LIMITS", {Similarity.DISTANCE_CORRELATION: 2})
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        view = await drawn(app, pilot, "TEC1")
        assert "⊘ Distance correlation: too slow above 2 names" in notes(view)

        for name in ("Kendall", "Spearman", "Gerber covariance", "Mutual"):
            await pilot.press("m")
            await shows(pilot, lambda: settings(view), f"Similarity: {name}")


@pytest.mark.asyncio
async def test_a_similarity_too_slow_for_a_larger_source_gives_way_to_pearson(
    corr_env, monkeypatch
) -> None:
    monkeypatch.setattr(corr_model, "SLOW_LIMITS", {Similarity.DISTANCE_CORRELATION: 3})
    save(corr_env, "big", *BANKS)
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        app.choose_lab(app.lab_selection.with_list("mix"))
        view = await drawn(app, pilot, "TEC1")
        for name in ("Kendall", "Spearman", "Gerber", "Distance correlation"):
            await pilot.press("m")
            await shows(pilot, lambda: settings(view), f"Similarity: {name}")

        app.choose_lab(app.lab_selection.with_list("big"))

        await shows(pilot, lambda: grid(view), "BNK4")
        assert "Similarity: Pearson" in settings(view)
        assert "so Pearson is used" in notes(view)

        app.choose_lab(app.lab_selection.with_list("mix"))

        await shows(pilot, lambda: grid(view), "TEC1")
        assert "Similarity: Distance correlation" in settings(view)


# --- what it shares ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_screens_share_source_window_and_left_out(corr_env) -> None:
    save(corr_env, "young", "BNK1", "BNK2", "YNG")
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        _side_by_side(app)
        await pilot.pause()
        app.workspace.show("list", slot=0)
        app.workspace.show("corr", slot=1)
        app._refresh()
        listed = app.workspace.view("list")
        view = app.workspace.view("corr")
        assert isinstance(listed, InstrumentListView)
        assert isinstance(view, CorrelationView)

        app.choose_lab(app.lab_selection.with_list("young"))
        await says(pilot, view, "limited by YNG")
        view.focus_primary()
        await pilot.press("x")
        await shows(pilot, lambda: header(view), "Without YNG")
        assert app.lab_selection.dropped == {"YNG"}

        listed.focus_primary()
        await pilot.press("w")

        await shows(pilot, lambda: chips(view), "● 1Y")
        await shows(pilot, lambda: header(view), "Without YNG")
        assert app.lab_selection.window is Window.ONE_YEAR

        app.choose_lab(app.lab_selection.with_list("mix"))

        await shows(pilot, lambda: grid(view), "TEC1")
        await shows(pilot, lambda: chips(listed), "● List: mix")
        assert app.lab_selection.dropped == frozenset()


@pytest.mark.asyncio
async def test_risk_keeps_its_own_source(corr_env) -> None:
    hold(corr_env, "BNK1")
    save(corr_env, "mix", *_THREE)

    app = shell(corr_env, PID)
    async with app.run_test(size=FULL) as pilot:
        _side_by_side(app)
        await pilot.pause()
        app.workspace.show("risk", slot=0)
        app.workspace.show("corr", slot=1)
        app._refresh()
        risk = app.workspace.view("risk")
        view = app.workspace.view("corr")
        assert isinstance(risk, AnalysisView)
        assert isinstance(view, CorrelationView)
        app.choose_lab(app.lab_selection.with_list("mix"))
        await shows(pilot, lambda: grid(view), "TEC1")
        view.focus_primary()

        await pilot.press("w")

        await shows(pilot, lambda: chips(view), "● 1Y")
        await shows(pilot, lambda: chips(risk), "● MAX")
        assert app.analysis_selection.window is Window.MAX
        assert app.analysis_selection.source is None
        assert "● Holdings" in chips(risk)


@pytest.mark.asyncio
async def test_a_renamed_or_deleted_list_is_followed(corr_env) -> None:
    save(corr_env, "mix", *_THREE)
    save(corr_env, "other", *BANKS)

    app = shell(corr_env)
    async with app.run_test(size=FULL) as pilot:
        app.choose_lab(app.lab_selection.with_list("mix"))
        view = await drawn(app, pilot, "TEC1")

        app.rename_list("mix", "zulu")

        await shows(pilot, lambda: chips(view), "● List: zulu")
        assert "TEC1" in grid(view)

        app.delete_list("zulu")

        await shows(pilot, lambda: message(view), "press l to pick one")
        assert grid(view) == ""


@pytest.mark.asyncio
async def test_a_store_that_cannot_be_read_says_lists_are_not_saved(
    corr_env,
) -> None:
    hold(corr_env, "BNK1")
    corr_env.persistence.store = RaisingStore()

    app = shell(corr_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await open_corr(app, pilot)

        await shows(pilot, lambda: frame_notes(view), "Lists are not saved")


# --- the size of the terminal -----------------------------------------------------


def _assert_on_screen(app: ShellApp, *texts: str) -> None:
    # A line that did not fit would be wrapped or cut, and so not be found whole.
    painted = "\n".join(_screen_lines(app))
    for text in texts:
        for line in text.splitlines():
            assert line.rstrip() in painted


@pytest.mark.asyncio
async def test_at_80x24_the_screen_fits(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=COMPACT) as pilot:
        view = await drawn(app, pilot, "+3")

        _assert_on_screen(app, grid(view), readout(view), settings(view))


@pytest.mark.asyncio
async def test_two_panels_at_160_columns_both_fit(corr_env) -> None:
    save(corr_env, "big", *TWELVE)

    app = shell(corr_env)
    async with app.run_test(size=(160, 45)) as pilot:
        _side_by_side(app)
        await pilot.pause()
        app.workspace.show("list", slot=0)
        app.workspace.show("corr", slot=1)
        app._refresh()
        view = app.workspace.view("corr")
        assert isinstance(view, CorrelationView)
        await until(pilot, lambda: len(rows(view)) == len(TWELVE), "every name")

        _assert_on_screen(app, grid(view), readout(view), settings(view))
