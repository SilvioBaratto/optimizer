"""OPT's editing: adding, changing and removing rows, and restoring the fund's four.

The shell runs under Textual's headless pilot over the same seeded database and
in-memory store as ``test_tui_opt``. The rows are written off the event loop, so the
tests wait for what they check.
"""

from __future__ import annotations

from typing import Any, TypeVar

import pytest
from _list_helpers import COMPACT, FULL, PID, shell
from _workspace_helpers import waited_until
from test_tui_opt import (
    _computed,
    _detail,
    _drawn,
    _hold_two,
    _numbers,
    _open,
    opt_env,  # noqa: F401  (``form_env`` asks for it)
)
from test_tui_workspace import shell_env  # noqa: F401  (``opt_env`` asks for it)
from textual.containers import VerticalScroll
from textual.pilot import Pilot
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Input, OptionList, Select, Static

from fund.opt_types import FrontierChoice, Optimiser, OptRow, starting_rows
from fund.tui._views.opt_dialogs import ChooseOptimiserScreen, RowFormScreen
from fund.tui.app import ShellApp
from fund.tui.row_store import RowStore, SavedRows
from fund.tui.screens import ConfirmScreen

_Screen = TypeVar("_Screen", bound=ModalScreen[Any])


@pytest.fixture
def form_env(request) -> Any:
    """The seeded database and store that the table's tests use."""
    return request.getfixturevalue("opt_env")


async def _dialog(pilot: Pilot, kind: type[_Screen]) -> _Screen:
    await waited_until(pilot, lambda: isinstance(pilot.app.screen, kind), kind.__name__)
    screen = pilot.app.screen
    assert isinstance(screen, kind)
    return screen


async def _closed(pilot: Pilot) -> None:
    await waited_until(
        pilot,
        lambda: not isinstance(pilot.app.screen, ModalScreen),
        "the dialog closed",
    )


async def _chosen_form(pilot: Pilot, optimiser: Optimiser) -> RowFormScreen:
    """Press ``c`` and pick an optimiser, as the owner does."""
    await pilot.press("c")
    chooser = await _dialog(pilot, ChooseOptimiserScreen)
    chooser.query_one(OptionList).highlighted = list(Optimiser).index(optimiser)
    await pilot.press("enter")
    return await _dialog(pilot, RowFormScreen)


def _rows(app: ShellApp) -> tuple[OptRow, ...]:
    return () if app.saved_rows is None else app.saved_rows.rows


def _stored(env: Any, *rows: OptRow) -> None:
    assert RowStore(env.persistence.store).save(SavedRows(rows, FrontierChoice()))


def _field(form: RowFormScreen, key: str) -> Any:
    return form.query_one(f"#opt-field-{key}")


def _why(form: RowFormScreen, key: str) -> str:
    reason = form.query_one(f"#opt-why-{key}", Static)
    return str(reason.render()) if reason.display else ""


def _error(form: RowFormScreen) -> str:
    return str(form.query_one("#opt-error", Static).render())


def _toasts(app: ShellApp) -> str:
    return "\n".join(toast.message for toast in app._notifications)


# --- adding ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_new_row_is_added_with_only_what_was_changed(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)

        form = await _chosen_form(pilot, Optimiser.HERC)
        form.query_one("#opt-field-cap", Input).value = "40"
        await pilot.click("#opt-save")
        await _closed(pilot)
        await waited_until(pilot, lambda: len(_rows(app)) == 5, "the row added")

        assert _rows(app)[-1] == OptRow(Optimiser.HERC, "HERC", (("cap", 0.4),))
        await waited_until(
            pilot,
            lambda: len(_numbers(view)) == 5 and _computed(view),
            "the row computed",
        )


@pytest.mark.asyncio
async def test_cancelling_adds_nothing(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("c")
        await _dialog(pilot, ChooseOptimiserScreen)
        await pilot.press("escape")
        await _closed(pilot)
        await _chosen_form(pilot, Optimiser.HRP)
        await pilot.press("escape")
        await _closed(pilot)

        assert _rows(app) == starting_rows()


@pytest.mark.asyncio
async def test_a_13th_row_is_refused(form_env) -> None:
    twelve = (*starting_rows(), *[OptRow(Optimiser.HRP, "HRP")] * 8)
    _stored(form_env, *twelve)

    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("c")
        await waited_until(pilot, lambda: "12 rows" in _toasts(app), "the refusal")

        assert not isinstance(app.screen, ModalScreen)
        assert _rows(app) == twelve


@pytest.mark.asyncio
async def test_a_row_can_be_added_when_there_are_none(form_env) -> None:
    _stored(form_env)

    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _open(app, pilot)
        await waited_until(
            pilot, lambda: view.check_action("add_row", ()), "the screen read"
        )

        await _chosen_form(pilot, Optimiser.EQUAL_WEIGHT)
        await pilot.click("#opt-save")
        await waited_until(pilot, lambda: len(_rows(app)) == 1, "the row added")


# --- changing -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enter_and_m_change_the_row_under_the_cursor(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        await pilot.press("down", "enter")
        form = await _dialog(pilot, RowFormScreen)
        assert form.query_one("#opt-label", Input).value == "Mean-risk"
        await pilot.press("escape")
        await _closed(pilot)

        await pilot.press("m")
        form = await _dialog(pilot, RowFormScreen)
        form.query_one("#opt-field-cap", Input).value = "35"
        await pilot.click("#opt-save")
        await waited_until(
            pilot, lambda: _rows(app)[1].settings == (("cap", 0.35),), "changed"
        )

        assert _rows(app)[1].starting == "mean_risk"
        await waited_until(
            pilot, lambda: "cap 35%" in _detail(view), "the changed row shown"
        )


@pytest.mark.asyncio
async def test_a_greyed_field_shows_its_reason_and_takes_no_input(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("down", "down", "m")
        form = await _dialog(pilot, RowFormScreen)

        aversion = _field(form, "risk_aversion")
        assert aversion.disabled and not aversion.focusable
        assert "maximum utility" in _why(form, "risk_aversion")
        estimate = _field(form, "risk_method")
        assert not estimate.disabled


@pytest.mark.asyncio
async def test_changing_the_objective_regreys_the_fields(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)
        form = await _chosen_form(pilot, Optimiser.MEAN_RISK)
        objective = form.query_one("#opt-field-objective", Select)
        aversion, measure = _field(form, "risk_aversion"), _field(form, "risk_measure")
        assert aversion.disabled and not measure.disabled

        objective.value = "maximize_utility"
        await waited_until(pilot, lambda: not aversion.disabled, "aversion open")
        assert _why(form, "risk_aversion") == ""

        objective.value = "maximize_return"
        await waited_until(pilot, lambda: measure.disabled, "the measure greyed")
        form.query_one("#opt-field-most_risk", Input).value = "15"
        await waited_until(pilot, lambda: not measure.disabled, "the measure open")


@pytest.mark.asyncio
async def test_a_bad_number_says_what_is_wrong(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)
        form = await _chosen_form(pilot, Optimiser.HRP)

        form.query_one("#opt-field-cap", Input).value = "ten"
        await pilot.click("#opt-save")
        await waited_until(
            pilot, lambda: "Cap per name: type a number" in _error(form), "the error"
        )

        assert pilot.app.screen is form
        assert _rows(app) == starting_rows()
        form.query_one("#opt-field-cap", Input).value = "10"
        await waited_until(pilot, lambda: _error(form) == "", "the error gone")
        await pilot.click("#opt-save")
        await waited_until(pilot, lambda: len(_rows(app)) == 5, "the row added")


@pytest.mark.asyncio
async def test_the_now_line_cannot_be_edited_or_removed(form_env) -> None:
    _hold_two(form_env)

    app = shell(form_env, PID)
    async with app.run_test(size=FULL) as pilot:
        view = await _drawn(app, pilot)
        assert _detail(view).startswith("now · As held")
        assert not view.check_action("edit_row", ())
        assert not view.check_action("remove_row", ())

        await pilot.press("m", "enter", "d", "down")
        await waited_until(
            pilot, lambda: _detail(view).startswith("Row 1"), "the keys handled"
        )

        assert not isinstance(app.screen, ModalScreen)
        assert _rows(app) == starting_rows()
        assert view.check_action("edit_row", ())
        assert view.check_action("remove_row", ())


# --- removing and restoring -----------------------------------------------------


@pytest.mark.asyncio
async def test_removing_a_row_asks_first(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("down", "d")
        question = await _dialog(pilot, ConfirmScreen)
        asked = str(question.query_one(".confirm-prompt", Static).render())
        assert "Mean-risk" in asked
        await pilot.press("escape")
        await _closed(pilot)
        assert _rows(app) == starting_rows()

        await pilot.press("d")
        await _dialog(pilot, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await waited_until(pilot, lambda: len(_rows(app)) == 3, "the row removed")

        assert [row.label for row in _rows(app)] == [
            "HRP",
            "Min variance",
            "Risk parity",
        ]


@pytest.mark.asyncio
async def test_the_funds_four_restores_them(form_env) -> None:
    changed = OptRow(Optimiser.HRP, "HRP", (("cap", 0.5),), "hrp")
    own = OptRow(Optimiser.EQUAL_WEIGHT, "Mine")
    _stored(form_env, changed, own)

    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("h")
        await waited_until(pilot, lambda: len(_rows(app)) == 5, "the four restored")

        hrp, *others = starting_rows()
        assert _rows(app) == (hrp, own, *others)


@pytest.mark.asyncio
async def test_the_funds_four_say_when_they_do_not_all_fit(form_env) -> None:
    full = tuple(OptRow(Optimiser.HRP, f"Mine {number}") for number in range(12))
    _stored(form_env, *full)

    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)

        await pilot.press("h")
        await waited_until(pilot, lambda: "12 rows" in _toasts(app), "said")

        assert _rows(app) == full


# --- stacking -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_stacking_row_copies_its_members(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)
        form = await _chosen_form(pilot, Optimiser.STACKING)
        for member in ("#opt-member-0", "#opt-member-2"):
            form.query_one(member, Checkbox).value = True

        await pilot.click("#opt-save")
        await waited_until(pilot, lambda: len(_rows(app)) == 5, "the stack added")
        hrp, _mean_risk, min_risk, _parity = starting_rows()
        assert _rows(app)[-1].members == (hrp, min_risk)

        await pilot.press("d")
        await _dialog(pilot, ConfirmScreen)
        await pilot.click("#confirm-yes")
        await waited_until(pilot, lambda: len(_rows(app)) == 4, "a member removed")

        assert _rows(app)[-1].members == (hrp, min_risk)


@pytest.mark.asyncio
async def test_a_stack_of_one_row_is_refused(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)
        form = await _chosen_form(pilot, Optimiser.STACKING)
        form.query_one("#opt-member-0", Checkbox).value = True

        await pilot.click("#opt-save")
        await waited_until(pilot, lambda: "two or more" in _error(form), "refused")

        assert _rows(app) == starting_rows()


@pytest.mark.asyncio
async def test_a_ticked_box_says_so_without_colour(form_env) -> None:
    app = shell(form_env)
    async with app.run_test(size=FULL) as pilot:
        await _drawn(app, pilot)
        stack = await _chosen_form(pilot, Optimiser.STACKING)
        member = stack.query_one("#opt-member-0", Checkbox)
        assert str(member.label) == "  1 HRP"
        member.value = True
        await waited_until(pilot, lambda: str(member.label) == "● 1 HRP", "marked")
        await pilot.press("escape")
        await _closed(pilot)

        schur = await _chosen_form(pilot, Optimiser.SCHUR)
        flag = _field(schur, "keep_monotonic")
        assert str(flag.label) == "yes"
        flag.value = False
        await waited_until(pilot, lambda: str(flag.label) == "no", "said no")


# --- the size of the screen -----------------------------------------------------


def _on_screen(widget: Any) -> bool:
    region = widget.region
    width, height = COMPACT
    return region.height > 0 and region.bottom <= height and region.right <= width


@pytest.mark.asyncio
@pytest.mark.parametrize("optimiser", [Optimiser.MEAN_RISK, Optimiser.STACKING])
async def test_the_dialogs_fit_80x24(form_env, optimiser) -> None:
    app = shell(form_env)
    async with app.run_test(size=COMPACT) as pilot:
        await _drawn(app, pilot)
        await pilot.press("c")
        chooser = await _dialog(pilot, ChooseOptimiserScreen)
        await waited_until(
            pilot, lambda: _on_screen(chooser.query_one(Button)), "Cancel on screen"
        )
        chooser.query_one(OptionList).highlighted = list(Optimiser).index(optimiser)
        await pilot.press("enter")
        form = await _dialog(pilot, RowFormScreen)

        buttons = ("#opt-save", "#opt-cancel")
        await waited_until(
            pilot,
            lambda: all(_on_screen(form.query_one(each)) for each in buttons),
            "Save and Cancel on screen",
        )
        body = form.query_one("#opt-form-body", VerticalScroll)
        assert body.region.height >= 8
