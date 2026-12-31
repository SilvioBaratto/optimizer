"""Tests for the rules of the form that adds or changes an optimiser row.

Covers ``fund.tui._views.opt_form_model``. The failures these guard against are a row
that stores what the owner did not change (so it stops following the profile), a value
kept from a greyed field, a figure read in the wrong unit and a stored row that cannot
be loaded back.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from fund.opt_rules import RowContext, settings_of
from fund.opt_types import (
    FrontierChoice,
    Optimiser,
    OptRow,
    SettingValue,
    starting_rows,
)
from fund.tools.universe import _SECTOR_NAME_BY_GICS
from fund.tui._views.opt_form_model import (
    OPTIMISER_NAMES,
    SECTOR_NAMES,
    FormError,
    FormSource,
    RowForm,
    member_choices,
    takes_input,
)
from fund.tui.row_store import RowStore, SavedRows

_CONTEXT = RowContext(
    has_benchmark=True,
    has_weights=True,
    names=8,
    days=500,
    has_views=True,
    black_litterman_ok=True,
)
_MEAN_RISK = OptRow(Optimiser.MEAN_RISK, "")


def _source(profile: dict[str, SettingValue] | None = None, **changed: Any):
    return FormSource(
        context=replace(_CONTEXT, **changed),
        profile=profile or {},
        tickers=("AAA.MI", "BBB.MI"),
        sectors=("Energy",),
    )


def _typed(form: RowForm, **changes: Any) -> dict[str, Any]:
    return {**form.opening, **changes}


def _saved(
    row: OptRow,
    source: FormSource | None = None,
    label: str | None = None,
    members: tuple[OptRow, ...] = (),
    **changes: Any,
) -> OptRow:
    form = RowForm(row, source or _source())
    typed_label = row.label if label is None else label
    return form.row_from(typed_label, _typed(form, **changes), members)


# --- the fields -----------------------------------------------------------------


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_setting_of_an_optimiser_has_a_field(optimiser) -> None:
    form = RowForm(OptRow(optimiser, ""), _source())

    assert [field.key for field in form.fields] == list(settings_of(optimiser))


@pytest.mark.parametrize(
    "row", [*[OptRow(each, "") for each in Optimiser], *starting_rows()]
)
def test_every_choice_opens_on_one_of_its_choices(row) -> None:
    form = RowForm(row, _source())

    for field in form.fields:
        offered = {value for _words, value in field.choices}
        assert not offered or form.opening[field.key] in offered, field.key


def test_the_sector_names_are_those_a_listing_is_stored_under() -> None:
    assert set(SECTOR_NAMES) == set(_SECTOR_NAME_BY_GICS.values())


# --- only what changed ----------------------------------------------------------


def test_only_changes_are_stored() -> None:
    unchanged = _saved(_MEAN_RISK)
    assert (unchanged.settings, unchanged.label) == ((), "Mean-risk")

    capped = _saved(_MEAN_RISK, cap="40")
    assert capped.settings == (("cap", 0.4),)
    assert RowForm(capped, _source()).opening["cap"] == "40"
    assert _saved(capped) == capped


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_a_new_row_saved_as_it_opens_stores_nothing(optimiser) -> None:
    members = (OptRow(Optimiser.HRP, "A"), OptRow(Optimiser.HERC, "B"))

    saved = _saved(OptRow(optimiser, ""), members=members)

    assert saved.settings == ()


@pytest.mark.parametrize("typed", ["100", "100.0", ""])
def test_a_field_put_back_to_the_default_follows_it_again(typed) -> None:
    capped = _saved(_MEAN_RISK, cap="40")

    assert _saved(capped, cap=typed).settings == ()


def test_a_value_of_the_profile_is_shown_and_not_stored() -> None:
    source = _source({"cap": 0.25, "floor": 0.02, "budget": 1.0})

    form = RowForm(OptRow(Optimiser.HRP, ""), source)

    assert (form.opening["cap"], form.opening["floor"]) == ("25", "2")
    assert form.row_from("", _typed(form, cap="25.0")).settings == ()


def test_an_edit_that_changes_nothing_gives_the_row_back() -> None:
    row = OptRow(Optimiser.MEAN_RISK, "Min variance", (("cap", 0.3),), "min_risk")

    assert _saved(row) == row


def test_a_percentage_is_typed_as_a_percentage() -> None:
    row = OptRow(Optimiser.MEAN_RISK, "", (("objective", "maximize_ratio"),))

    saved = _saved(row, risk_free_rate="2.5%", turnover="20", cost="0.2")

    stored = dict(saved.settings)
    assert stored["risk_free_rate"] == pytest.approx(0.025)
    assert stored["turnover"] == pytest.approx(0.2)
    assert stored["cost"] == pytest.approx(0.002)


def test_sector_and_ticker_names_are_spelled_as_they_are_stored() -> None:
    capped = _saved(_MEAN_RISK, sector_caps="energy 20, real estate 10")
    budgeted = _saved(OptRow(Optimiser.RISK_BUDGETING, ""), budgets="aaa.mi 40, zzz 10")

    assert dict(capped.settings)["sector_caps"] == (
        ("Energy", 0.2),
        ("Real Estate", 0.1),
    )
    assert dict(budgeted.settings)["budgets"] == (("AAA.MI", 0.4), ("ZZZ", 0.1))
    opened = RowForm(capped, _source()).opening["sector_caps"]
    assert opened == "Energy 20, Real Estate 10"


def test_a_label_is_cleaned_and_named_after_the_optimiser() -> None:
    assert _saved(_MEAN_RISK, label="  Capped\n at\x07 ten ").label == "Capped at ten"
    assert _saved(_MEAN_RISK, label=" \x1b ").label == "Mean-risk"
    assert OPTIMISER_NAMES[Optimiser.ROBUST_CVAR] == "Robust CVaR"


# --- greyed fields --------------------------------------------------------------


def test_a_greyed_field_shows_its_reason_and_takes_no_input() -> None:
    form = RowForm(_MEAN_RISK, _source())

    reasons = form.reasons(form.opening)

    assert "maximum utility" in reasons["risk_aversion"]
    assert not takes_input("risk_aversion", reasons)
    assert form.row_from("", _typed(form, risk_aversion="9")).settings == ()


def test_a_greyed_field_keeps_what_the_row_stored() -> None:
    row = OptRow(
        Optimiser.MEAN_RISK,
        "Cheap",
        (("objective", "maximize_ratio"), ("cost", 0.002)),
    )

    saved = _saved(row, _source(has_weights=False), cost="9", cap="50")

    assert dict(saved.settings)["cost"] == 0.002
    assert dict(saved.settings)["cap"] == 0.5


def test_the_estimates_stay_open_when_greyed_for_the_value_chosen() -> None:
    row = OptRow(
        Optimiser.HRP,
        "HRP",
        (("risk_measure", "cvar"), ("views_method", "black_litterman")),
    )
    form = RowForm(row, _source())

    reasons = form.reasons(form.opening)

    assert "entropy pooling can" in reasons["views_method"]
    for key in ("views_method", "risk_method", "similarity"):
        assert takes_input(key, reasons)
    changed = form.row_from("HRP", _typed(form, views_method="entropy_pooling"))
    assert ("views_method", "entropy_pooling") in changed.settings
    unused = form.row_from("HRP", _typed(form, views_method=""))
    assert unused.settings == (("risk_measure", "cvar"),)


def test_changing_the_objective_regreys_the_fields() -> None:
    form = RowForm(_MEAN_RISK, _source())

    utility = _typed(form, objective="maximize_utility")
    most = _typed(form, objective="maximize_return")

    assert "risk_aversion" not in form.reasons(utility)
    assert "risk_measure" in form.reasons(most)
    assert "risk_measure" not in form.reasons({**most, "most_risk": "15"})


def test_a_field_typed_badly_does_not_stop_the_greying() -> None:
    form = RowForm(_MEAN_RISK, _source())

    typed = _typed(form, objective="maximize_utility", cap="ten")

    assert "risk_aversion" not in form.reasons(typed)


@pytest.mark.parametrize(
    ("measure", "unit"),
    [
        ("variance", "% volatility a year"),
        ("semi_deviation", "% volatility a year"),
        ("cvar", "% a day"),
        ("max_drawdown", "% drawdown"),
    ],
)
def test_the_unit_of_the_most_risk_follows_the_measure(measure, unit) -> None:
    form = RowForm(_MEAN_RISK, _source())
    most_risk = next(field for field in form.fields if field.key == "most_risk")

    assert form.unit_of(most_risk, _typed(form, risk_measure=measure)) == unit


# --- what is refused ------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "typed", "words"),
    [
        ("cap", "ten", "Cap per name: type a number"),
        ("cap", "150", "Cap per name: must be above 0 and at most 100"),
        ("cap", "0", "Cap per name: must be above 0"),
        ("floor", "-1", "Floor per name: must be at least 0 and at most 100"),
        ("most_names", "2.5", "Most names: type a whole number"),
        ("most_names", "0", "Most names: type a whole number"),
        ("risk_aversion", "nan", "Risk aversion: type a number"),
        ("risk_aversion", "0", "Risk aversion: must be above 0"),
        ("sector_caps", "Energy", "a name and a share"),
        ("sector_caps", "Enery 10", "Enery is not a sector"),
        ("sector_caps", "Energy ten", "type a number"),
        ("sector_caps", "Energy 10, energy 20", "twice"),
        ("sector_floors", "Energy 120", "at most 100"),
    ],
)
def test_a_bad_number_says_what_is_wrong(key, typed, words) -> None:
    row = OptRow(
        Optimiser.MEAN_RISK,
        "",
        (("objective", "maximize_utility"), ("risk_measure", "cvar")),
    )

    with pytest.raises(FormError) as raised:
        _saved(row, **{key: typed})

    assert words in str(raised.value)
    assert raised.value.key == key


def test_a_floor_above_the_cap_is_refused() -> None:
    with pytest.raises(FormError, match="above the cap"):
        _saved(_MEAN_RISK, floor="30", cap="20")


# --- stacking -------------------------------------------------------------------


def test_a_stack_needs_two_members() -> None:
    hrp = OptRow(Optimiser.HRP, "HRP")

    with pytest.raises(FormError, match="two or more"):
        _saved(OptRow(Optimiser.STACKING, ""), members=(hrp,))


def test_a_stack_offers_its_members_first_and_keeps_a_copy() -> None:
    first = OptRow(Optimiser.HRP, "A")
    second = OptRow(Optimiser.HERC, "B")
    third = OptRow(Optimiser.SCHUR, "C")
    removed = OptRow(Optimiser.EQUAL_WEIGHT, "Gone")
    stack = OptRow(Optimiser.STACKING, "S", members=(third, removed))

    choices = member_choices(stack, [("1", first), ("2", second), ("3", third)])

    assert [each.words for each in choices] == [
        "3 C",
        "Gone (kept copy)",
        "1 A",
        "2 B",
    ]
    assert [each.chosen for each in choices] == [True, True, False, False]
    assert [each.row for each in choices if each.chosen] == [third, removed]


# --- every value survives -------------------------------------------------------


def _every_kind_of_row() -> tuple[OptRow, ...]:
    """Rows that between them store every setting there is, typed through the form."""
    ratio = _saved(
        _MEAN_RISK,
        label="Ratio",
        objective="maximize_ratio",
        cap="40",
        floor="1",
        sector_caps="Energy 40",
        sector_floors="Energy 5",
        cost="0.5",
        holding_years="2",
        turnover="20",
        tracking_error="5",
        l1="0.01",
        l2="0.02",
        risk_free_rate="2",
        least_return="4",
        returns_method="ew",
        risk_method="oas",
    )
    utility = _saved(
        _MEAN_RISK,
        label="Utility",
        objective="maximize_utility",
        risk_measure="cvar",
        risk_aversion="3",
        tail_level="90",
        most_names="5",
        most_risk="3",
    )
    robust = _saved(
        OptRow(Optimiser.ROBUST_MEAN_RISK, ""),
        mu_confidence="90",
        risk_uncertain=True,
    )
    budgeted = _saved(
        OptRow(Optimiser.RISK_BUDGETING, ""),
        budgets="AAA.MI 40",
        views_method="black_litterman",
        views_start="equilibrium",
    )
    hrp = _saved(OptRow(Optimiser.HRP, ""), similarity="kendall", grouping="average")
    schur = _saved(OptRow(Optimiser.SCHUR, ""), gamma="0.8", keep_monotonic=False)
    nested = _saved(
        OptRow(Optimiser.NESTED_CLUSTERS, ""),
        inner_objective="maximize_ratio",
        inner_measure="cvar",
        outer_objective="maximize_utility",
        outer_measure="semi_variance",
    )
    inverse = _saved(OptRow(Optimiser.INVERSE_VOLATILITY, ""), half_life="30")
    cvar = _saved(OptRow(Optimiser.ROBUST_CVAR, ""), radius="0.1")
    stack = _saved(
        OptRow(Optimiser.STACKING, ""),
        members=(ratio, hrp),
        outer_objective="maximize_ratio",
    )
    return (ratio, utility, robust, budgeted, hrp, schur, nested, inverse, cvar, stack)


def test_every_value_the_form_stores_survives_a_save_and_a_load() -> None:
    rows = _every_kind_of_row()
    stored = {key for row in rows for key, _value in row.settings}
    assert stored == {key for each in Optimiser for key in settings_of(each)}
    kept = SavedRows(rows, FrontierChoice())
    store = RowStore(InMemoryStore())

    assert store.save(kept)

    assert store.load() == kept
