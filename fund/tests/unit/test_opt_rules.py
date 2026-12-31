"""Tests for what an optimiser row is, and for which of its settings act on it.

Covers ``fund.opt_types`` and ``fund.opt_rules``. A wrong rule shows a setting that is
silently ignored, so each rule is held from both sides: where it greys and where the
setting acts.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import textwrap
from typing import Any

import pytest
from _fund_fakes import make_constraint_set
from optimizer.cluster import HierarchicalClusteringConfig
from optimizer.distance import DistanceConfig
from optimizer.moments import MomentEstimationConfig
from optimizer.optimization import (
    BenchmarkTrackerConfig,
    DRCVaRConfig,
    HERCConfig,
    HRPConfig,
    MeanRiskConfig,
    ObjectiveFunctionType,
    RiskMeasureType,
    SchurComplementaryConfig,
)
from optimizer.uncertainty_set import MuUncertaintySetConfig

from fund.lab_types import RETURN_METHODS, RISK_METHODS, SLOW_LIMITS, ViewStart
from fund.opt_rules import (
    RowContext,
    greyed,
    profile_values,
    refusal,
    row_values,
    settings_of,
)
from fund.opt_types import (
    MAX_ROWS,
    OBJECTIVES,
    RISK_MEASURES,
    FrontierChoice,
    Optimiser,
    OptRow,
    RowFit,
    restore_starting,
    starting_rows,
)
from fund.schemas.candidates import CANDIDATE_IDS
from fund.schemas.constraint_set import Bounds, UniverseFilters
from fund.schemas.enums import MomentsEstimator, ObjectiveChoice, RiskMeasureChoice

_MR = Optimiser.MEAN_RISK
_ROBUST = Optimiser.ROBUST_MEAN_RISK
_BUDGET = Optimiser.RISK_BUDGETING
_MAXDIV = Optimiser.MAX_DIVERSIFICATION
_DRCVAR = Optimiser.ROBUST_CVAR
_TRACKER = Optimiser.BENCHMARK_TRACKER
_HRP = Optimiser.HRP
_HERC = Optimiser.HERC
_SCHUR = Optimiser.SCHUR
_NCO = Optimiser.NESTED_CLUSTERS
_STACK = Optimiser.STACKING
_INVVOL = Optimiser.INVERSE_VOLATILITY
_EQUAL = Optimiser.EQUAL_WEIGHT
_RANDOM = Optimiser.RANDOM


def _context(**changes: Any) -> RowContext:
    """A source on which every setting that depends on it can act."""
    full: dict[str, Any] = {
        "has_benchmark": True,
        "has_weights": True,
        "names": 20,
        "days": 750,
        "has_views": True,
        "black_litterman_ok": True,
    }
    return RowContext(**{**full, **changes})


def _mr(objective: str, measure: str = "variance", **more: Any) -> dict[str, Any]:
    return {"objective": objective, "risk_measure": measure, **more}


_RATIO = _mr("maximize_ratio")
_UTILITY = _mr("maximize_utility")
_MIN = _mr("minimize_risk")
_MAX = _mr("maximize_return")
_CEILING = {"most_risk": 0.02}
_EP = {"views_method": "entropy_pooling"}
_BL = {"views_method": "black_litterman"}


_GREYED: list[tuple[Optimiser, dict[str, Any], dict[str, Any], str]] = [
    *[
        (optimiser, {}, {}, key)
        for optimiser in (_NCO, _STACK, _INVVOL, _EQUAL, _RANDOM)
        for key in ("floor", "cap")
    ],
    (_HRP, {}, {}, "sector_caps"),
    (_NCO, {}, {}, "sector_floors"),
    (_MR, _MIN, {}, "cost"),
    (_MR, _MIN, {}, "holding_years"),
    (_MAXDIV, {}, {}, "cost"),
    (_MAXDIV, {}, {}, "holding_years"),
    (_MR, _RATIO, {"has_weights": False}, "cost"),
    (_MR, _RATIO, {"has_weights": False}, "holding_years"),
    (_MAXDIV, {}, {}, "turnover"),
    (_MR, _MIN, {"has_weights": False}, "turnover"),
    (_HRP, {}, {}, "tracking_error"),
    (_MR, _MIN, {"has_benchmark": False}, "tracking_error"),
    (_MR, {**_RATIO, **_EP}, {}, "tracking_error"),
    (_MR, _MIN, {}, "l1"),
    (_TRACKER, {}, {}, "l1"),
    *[
        (optimiser, {}, {}, "l2")
        for optimiser in (_BUDGET, _DRCVAR, _HRP, _HERC, _SCHUR, _NCO, _STACK)
    ],
    *[(optimiser, {}, {}, "l2") for optimiser in (_INVVOL, _EQUAL, _RANDOM)],
    (_MR, _RATIO, {}, "risk_aversion"),
    (_HRP, {}, {}, "risk_aversion"),
    (_MR, _UTILITY, {}, "risk_free_rate"),
    *[
        (optimiser, _mr("maximize_return", "cvar"), {}, key)
        for optimiser in (_MR, _ROBUST)
        for key in ("risk_measure", "tail_level")
    ],
    (_MR, _MAX, {}, "risk_method"),
    (_ROBUST, _MAX, {}, "risk_method"),
    (_MR, _mr("maximize_return", "cvar", **_CEILING), {}, "risk_method"),
    (_MR, _mr("maximize_return", **_CEILING), {}, "tail_level"),
    (_MR, _MIN, {}, "tail_level"),
    (_MR, _mr("minimize_risk", "max_drawdown"), {}, "tail_level"),
    (_HRP, {}, {}, "tail_level"),
    (_MR, _MIN, {}, "most_risk"),
    (_MR, _MAX, {}, "least_return"),
    (_MR, _MIN, {}, "most_names"),
    (_MR, _mr("minimize_risk", "evar"), {}, "most_names"),
    (_MR, _mr("minimize_risk", "cvar", l2=0.01), {}, "most_names"),
    (_HRP, {"risk_measure": "cvar"}, {}, "most_names"),
    (_MR, _MIN, {}, "returns_method"),
    (_MR, _mr("minimize_risk", "cvar"), {}, "returns_method"),
    (_BUDGET, {}, {}, "returns_method"),
    (_MR, {**_RATIO, **_EP}, {}, "returns_method"),
    (_MR, _mr("minimize_risk", "cvar"), {}, "risk_method"),
    (_HRP, {"risk_measure": "cvar"}, {}, "risk_method"),
    (_EQUAL, {}, {}, "risk_method"),
    (_MR, {**_MIN, **_EP}, {}, "risk_method"),
    (_INVVOL, {"half_life": 60.0}, {}, "risk_method"),
    (_INVVOL, {"half_life": 60.0, **_EP}, {}, "half_life"),
    *[
        (optimiser, {}, {}, "views_method")
        for optimiser in (_TRACKER, _NCO, _STACK, _EQUAL, _RANDOM)
    ],
    (_MR, _MIN, {"has_views": False}, "views_method"),
    (_MR, _mr("minimize_risk", "worst_realization"), {}, "views_method"),
    (_HRP, {"risk_measure": "max_drawdown"}, {}, "views_method"),
    (_HERC, {"risk_measure": "gini_mean_difference"}, {}, "views_method"),
    (_MR, {**_mr("minimize_risk", "cvar"), **_BL}, {}, "views_method"),
    (_ROBUST, {**_mr("minimize_risk", "cdar"), **_BL}, {}, "views_method"),
    (_HRP, {"risk_measure": "cvar", **_BL}, {}, "views_method"),
    (_HERC, {"risk_measure": "cdar", **_BL}, {}, "views_method"),
    (_DRCVAR, _BL, {}, "views_method"),
    (_MR, {**_RATIO, **_BL}, {"black_litterman_ok": False}, "views_method"),
    (_MR, {**_RATIO, **_EP}, {}, "views_start"),
    (_MR, {**_mr("minimize_risk", "cvar"), **_BL}, {}, "views_start"),
    (_TRACKER, _BL, {}, "views_start"),
    (_ROBUST, _MIN, {}, "mu_confidence"),
    (_ROBUST, _mr("maximize_utility", "semi_variance"), {}, "risk_uncertain"),
    (_ROBUST, _MAX, {}, "risk_uncertain"),
    (_HRP, {"similarity": "distance_correlation"}, {"names": 51}, "similarity"),
    (_MR, {**_MIN, "risk_method": "graphical_lasso_cv"}, {"names": 301}, "risk_method"),
    # A variance measure needs no rescaled risk aversion.
    (_MR, _mr("maximize_utility", "semi_variance"), {}, "risk_method"),
    # The solver that counts names takes neither a robust return nor a tracking limit.
    (_ROBUST, _mr("maximize_utility", "cvar"), {}, "most_names"),
    (_ROBUST, _mr("minimize_risk", "cvar", least_return=0.1), {}, "most_names"),
    (_MR, _mr("minimize_risk", "cvar", tracking_error=0.05), {}, "most_names"),
]

_ACTS: list[tuple[Optimiser, dict[str, Any], dict[str, Any], str]] = [
    *[
        (optimiser, _mr("maximize_utility", measure), {}, "risk_method")
        for optimiser in (_MR, _ROBUST)
        for measure in ("cvar", "evar", "cdar", "max_drawdown", "semi_deviation")
    ],
    (_MR, {**_MIN, "least_return": 0.1}, {}, "returns_method"),
    (_ROBUST, {**_MIN, "least_return": 0.1}, {}, "mu_confidence"),
    (_ROBUST, _mr("maximize_return", **_CEILING), {}, "risk_uncertain"),
    (_ROBUST, _mr("minimize_risk", "cvar"), {}, "most_names"),
    # A tracking limit that is not applied leaves the limit on the names in use.
    (
        _MR,
        _mr("minimize_risk", "cvar", tracking_error=0.05),
        {"has_benchmark": False},
        "most_names",
    ),
    (_MR, _MIN, {}, "floor"),
    (_HRP, {}, {}, "cap"),
    (_TRACKER, {}, {}, "sector_caps"),
    (_DRCVAR, {}, {}, "sector_floors"),
    (_MR, _RATIO, {}, "cost"),
    (_MR, _UTILITY, {}, "holding_years"),
    (_MR, _MAX, {}, "cost"),
    (_MR, _MIN, {}, "turnover"),
    (_MR, _MIN, {}, "tracking_error"),
    (_MR, _RATIO, {}, "l1"),
    (_MAXDIV, {}, {}, "l1"),
    (_MR, _MIN, {}, "l2"),
    (_TRACKER, {}, {}, "l2"),
    (_MAXDIV, {}, {}, "l2"),
    (_MR, _UTILITY, {}, "risk_aversion"),
    (_DRCVAR, {}, {}, "risk_aversion"),
    (_MR, _RATIO, {}, "risk_free_rate"),
    (_MR, _MIN, {}, "risk_measure"),
    *[
        (_MR, _mr("minimize_risk", measure), {}, "tail_level")
        for measure in ("cvar", "evar", "cdar", "edar")
    ],
    (_DRCVAR, {}, {}, "tail_level"),
    *[
        (optimiser, _mr("maximize_return", "cvar", **_CEILING), {}, key)
        for optimiser in (_MR, _ROBUST)
        for key in ("risk_measure", "tail_level")
    ],
    (_MR, _mr("maximize_return", **_CEILING), {}, "risk_method"),
    (_MR, _mr("maximize_return", "standard_deviation", **_CEILING), {}, "risk_method"),
    # A tail measure ignores Black-Litterman, but the expected return does not.
    *[
        (optimiser, {**_mr(objective, "cvar"), **_BL}, {}, key)
        for optimiser in (_MR, _ROBUST)
        for objective in ("maximize_return", "maximize_utility", "maximize_ratio")
        for key in ("views_method", "views_start")
    ],
    (_MR, _MAX, {}, "most_risk"),
    (_MR, _MIN, {}, "least_return"),
    *[
        (_MR, _mr("minimize_risk", measure), {}, "most_names")
        for measure in (
            "cvar",
            "mean_absolute_deviation",
            "first_lower_partial_moment",
            "worst_realization",
            "cdar",
            "max_drawdown",
            "average_drawdown",
        )
    ],
    (_MR, _mr("maximize_ratio", "cvar"), {}, "returns_method"),
    (_MR, _UTILITY, {}, "returns_method"),
    (_MR, _MAX, {}, "returns_method"),
    *[
        (_MR, _mr("minimize_risk", measure), {}, "returns_method")
        for measure in (
            "semi_variance",
            "semi_deviation",
            "mean_absolute_deviation",
            "first_lower_partial_moment",
        )
    ],
    (_MR, _MIN, {}, "risk_method"),
    (_MR, _mr("maximize_ratio", "standard_deviation"), {}, "risk_method"),
    *[
        (optimiser, {}, {}, "risk_method")
        for optimiser in (_MAXDIV, _BUDGET, _TRACKER, _HRP, _HERC, _SCHUR, _INVVOL)
    ],
    (_INVVOL, {"half_life": 60.0}, {}, "half_life"),
    (_MR, {**_RATIO, **_EP}, {}, "views_method"),
    (_MR, {**_mr("maximize_return", "worst_realization"), **_EP}, {}, "views_method"),
    (_MR, {**_MIN, **_BL}, {}, "views_method"),
    (_MR, _mr("minimize_risk", "cvar"), {}, "views_method"),
    (_DRCVAR, _EP, {}, "views_method"),
    (_BUDGET, _BL, {}, "views_method"),
    (_INVVOL, _EP, {}, "views_method"),
    (_MR, {**_MIN, **_EP}, {"black_litterman_ok": False}, "views_method"),
    (_MR, {**_MIN, **_BL}, {}, "views_start"),
    (_ROBUST, _UTILITY, {}, "mu_confidence"),
    (_ROBUST, _UTILITY, {}, "risk_uncertain"),
    (_HRP, {"similarity": "distance_correlation"}, {"names": 50}, "similarity"),
    (_HRP, {"similarity": "pearson"}, {"names": 5000}, "similarity"),
    (_MR, {**_MIN, "risk_method": "graphical_lasso_cv"}, {"names": 300}, "risk_method"),
    # Views that cannot act leave the row's own estimates in use.
    (_MR, {**_RATIO, **_BL}, {"black_litterman_ok": False}, "returns_method"),
    (_MR, {**_MIN, **_EP}, {"has_views": False}, "risk_method"),
]


@pytest.mark.parametrize(("optimiser", "values", "changes", "key"), _GREYED)
def test_each_grey_rule(
    optimiser: Optimiser,
    values: dict[str, Any],
    changes: dict[str, Any],
    key: str,
) -> None:
    reasons = greyed(optimiser, values, _context(**changes))

    reason = reasons.get(key)
    assert reason, f"{key} is not greyed"
    assert "\n" not in reason


@pytest.mark.parametrize(("optimiser", "values", "changes", "key"), _ACTS)
def test_a_setting_that_acts_is_not_greyed(
    optimiser: Optimiser,
    values: dict[str, Any],
    changes: dict[str, Any],
    key: str,
) -> None:
    assert key not in greyed(optimiser, values, _context(**changes))


@pytest.mark.parametrize(
    ("optimiser", "values"),
    [
        (_TRACKER, _EP),
        (_MR, {**_mr("minimize_risk", "worst_realization"), **_EP}),
        (_HRP, {"risk_measure": "max_drawdown", **_EP}),
        (_MR, {**_mr("minimize_risk", "cvar"), **_BL}),
        (_DRCVAR, _BL),
    ],
)
def test_a_row_the_views_cannot_move_gives_one_reason_typed_or_not(
    optimiser: Optimiser, values: dict[str, Any]
) -> None:
    typed = greyed(optimiser, values, _context())
    none_typed = greyed(optimiser, values, _context(has_views=False))

    assert none_typed["views_method"] == typed["views_method"]


def test_a_tail_level_is_offered_where_the_library_has_one() -> None:
    with_a_level = {
        field.name.removesuffix("_beta")
        for field in dataclasses.fields(MeanRiskConfig)
        if field.name.endswith("_beta")
    }

    offered = {
        measure
        for measure in RISK_MEASURES
        if "tail_level" not in greyed(_MR, _mr("minimize_risk", measure), _context())
    }

    assert offered == with_a_level


def test_a_maximum_return_row_says_what_would_bring_its_measure_in() -> None:
    reasons = greyed(_MR, _mr("maximize_return", "cvar"), _context())

    assert "most risk" in reasons["risk_measure"]
    assert "most risk" in reasons["tail_level"]


def test_the_turnover_reason_is_worded_most_change_per_name() -> None:
    reasons = greyed(_MAXDIV, {}, _context())

    assert "most change per name" in reasons["turnover"].lower()


@pytest.mark.parametrize("key", ["cost", "turnover"])
def test_a_source_without_current_weights_is_not_called_a_list(key: str) -> None:
    # Holdings or a candidate with every weighted name left out has none either.
    reason = greyed(_MR, _RATIO, _context(has_weights=False))[key]

    assert "no current weights to measure from" in reason
    assert "list" not in reason


@pytest.mark.parametrize(
    ("optimiser", "key", "value", "names", "words"),
    [
        (_HRP, "similarity", "distance_correlation", 51, ("50 names", "Pearson")),
        (_SCHUR, "risk_method", "graphical_lasso_cv", 301, ("300 names",)),
    ],
)
def test_a_slow_choice_names_its_limit(
    optimiser: Optimiser, key: str, value: str, names: int, words: tuple[str, ...]
) -> None:
    reason = greyed(optimiser, {key: value}, _context(names=names))[key]

    assert all(word in reason for word in words)


def test_every_slow_choice_has_a_reason() -> None:
    for choice, limit in SLOW_LIMITS.items():
        key = "risk_method" if choice in RISK_METHODS else "similarity"

        reasons = greyed(_HRP, {key: choice}, _context(names=limit + 1))

        assert str(limit) in reasons[key]


_ESTIMATES = ("returns_method", "risk_method", "views_method", "views_start")
_SECTORS = ("sector_caps", "sector_floors")
_MEAN_RISK_SETTINGS = (
    "objective",
    "risk_measure",
    "risk_aversion",
    "tail_level",
    "floor",
    "cap",
    "most_names",
    *_SECTORS,
    "cost",
    "holding_years",
    "turnover",
    "tracking_error",
    "l1",
    "l2",
    "risk_free_rate",
    "most_risk",
    "least_return",
    *_ESTIMATES,
)
_HIERARCHICAL_SETTINGS = (
    "risk_measure",
    "similarity",
    "grouping",
    "floor",
    "cap",
    *_ESTIMATES,
)
_SPEC_TABLE: dict[Optimiser, tuple[str, ...]] = {
    _MR: _MEAN_RISK_SETTINGS,
    _ROBUST: (*_MEAN_RISK_SETTINGS, "mu_confidence", "risk_uncertain"),
    _BUDGET: ("budgets", "floor", "cap", *_SECTORS, *_ESTIMATES),
    _MAXDIV: (
        "floor",
        "cap",
        *_SECTORS,
        "l1",
        "l2",
        "cost",
        "holding_years",
        *_ESTIMATES,
    ),
    # Entropy pooling re-weights the days this optimiser reads, so it is offered.
    _DRCVAR: (
        "radius",
        "tail_level",
        "risk_aversion",
        "floor",
        "cap",
        *_SECTORS,
        "views_method",
    ),
    _TRACKER: ("risk_measure", "floor", "cap", *_SECTORS, "l1", "l2", *_ESTIMATES),
    _HRP: _HIERARCHICAL_SETTINGS,
    _HERC: _HIERARCHICAL_SETTINGS,
    _SCHUR: (
        "gamma",
        "keep_monotonic",
        "similarity",
        "grouping",
        "floor",
        "cap",
        *_ESTIMATES,
    ),
    _NCO: (
        "similarity",
        "grouping",
        "inner_objective",
        "inner_measure",
        "outer_objective",
        "outer_measure",
    ),
    _STACK: ("outer_objective", "outer_measure"),
    _INVVOL: (*_ESTIMATES, "half_life"),
    _EQUAL: (),
    _RANDOM: (),
}


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_setting_of_the_specs_table_is_listed_for_its_optimiser(
    optimiser: Optimiser,
) -> None:
    assert settings_of(optimiser) == _SPEC_TABLE[optimiser]


def test_the_funds_four_resets_and_restores_without_passing_12() -> None:
    hrp, mean_risk, min_risk, risk_parity = starting_rows()
    changed = OptRow(_MR, "Mine", (("cap", 0.1),), starting="min_risk")
    own = OptRow(_EQUAL, "Equal")

    restored = restore_starting((own, changed, hrp))

    assert restored == (own, min_risk, hrp, mean_risk, risk_parity)
    nearly_full = restore_starting((changed, *[own] * (MAX_ROWS - 3)))
    assert len(nearly_full) == MAX_ROWS
    assert nearly_full[0] == min_risk
    assert nearly_full[-2:] == (hrp, mean_risk)
    full = (*[own] * (MAX_ROWS - 1), changed)
    assert restore_starting(full) == (*full[:-1], min_risk)


def test_the_starting_rows_are_the_runs_four_candidates() -> None:
    rows = starting_rows()

    assert [row.starting for row in rows] == list(CANDIDATE_IDS)
    assert [row.label for row in rows] == [
        "HRP",
        "Mean-risk",
        "Min variance",
        "Risk parity",
    ]
    assert [row.optimiser for row in rows] == [_HRP, _MR, _MR, _BUDGET]
    assert not any(row.settings or row.members for row in rows)


def test_a_new_frontier_choice_and_a_fit_hold_nothing_unsaid() -> None:
    assert FrontierChoice() == FrontierChoice("variance", ())
    assert RowFit(None, "No solution.").notes == ()


_REFUSALS: list[tuple[Optimiser, dict[str, Any], dict[str, Any], bool]] = [
    (_TRACKER, {}, {"has_benchmark": False}, True),
    (_TRACKER, {}, {}, False),
    (_DRCVAR, {}, {"names": 1, "days": 30_000}, False),
    (_DRCVAR, {}, {"names": 1, "days": 30_001}, True),
    (_DRCVAR, {}, {"names": 24, "days": 1250}, False),
    (_DRCVAR, {}, {"names": 25, "days": 1250}, True),
    (_HRP, {"risk_measure": "gini_mean_difference"}, {"names": 25}, False),
    (_HRP, {"risk_measure": "gini_mean_difference"}, {"names": 26}, True),
    (_NCO, {"inner_measure": "gini_mean_difference"}, {"names": 26}, True),
    (_STACK, {"outer_measure": "gini_mean_difference"}, {"names": 26}, True),
    (_MR, _mr("maximize_return", "gini_mean_difference"), {"names": 26}, False),
    (
        _MR,
        _mr("maximize_return", "gini_mean_difference", most_risk=0.02),
        {"names": 26},
        True,
    ),
    (_MR, _mr("minimize_risk", "cvar", most_names=10), {"names": 100}, False),
    (_MR, _mr("minimize_risk", "cvar", most_names=10), {"names": 101}, True),
    # A greyed limit is never passed on, so it cannot stop the row.
    (_MR, _mr("minimize_risk", "variance", most_names=10), {"names": 101}, False),
    (_HRP, {"most_names": 10}, {"names": 101}, False),
]


@pytest.mark.parametrize(("optimiser", "values", "changes", "refused"), _REFUSALS)
def test_each_refusal_and_its_boundary(
    optimiser: Optimiser,
    values: dict[str, Any],
    changes: dict[str, Any],
    refused: bool,
) -> None:
    reason = refusal(optimiser, values, _context(**changes))

    assert bool(reason) is refused, reason


def test_the_written_choices_are_the_librarys() -> None:
    objectives = tuple(choice.value for choice in ObjectiveFunctionType)
    measures = tuple(choice.value for choice in RiskMeasureType)

    assert (objectives, measures) == (OBJECTIVES, RISK_MEASURES)


def _library_defaults() -> dict[tuple[Optimiser, str], Any]:
    mean_risk = MeanRiskConfig()
    cvar = DRCVaRConfig()
    schur = SchurComplementaryConfig()
    moments = MomentEstimationConfig()
    return {
        (_MR, "objective"): mean_risk.objective.value,
        (_MR, "risk_measure"): mean_risk.risk_measure.value,
        (_MR, "risk_aversion"): mean_risk.risk_aversion,
        (_MR, "tail_level"): mean_risk.cvar_beta,
        (_MR, "l1"): mean_risk.l1_coef,
        (_MR, "l2"): mean_risk.l2_coef,
        (_MR, "cost"): mean_risk.transaction_costs,
        (_MR, "risk_free_rate"): mean_risk.risk_free_rate,
        (_MR, "floor"): mean_risk.min_weights,
        (_MR, "cap"): mean_risk.max_weights,
        (_MR, "returns_method"): moments.mu_estimator.value,
        (_MR, "risk_method"): moments.cov_estimator.value,
        (_HRP, "risk_measure"): HRPConfig().risk_measure.value,
        (_HERC, "risk_measure"): HERCConfig().risk_measure.value,
        (_TRACKER, "risk_measure"): BenchmarkTrackerConfig().risk_measure.value,
        (_DRCVAR, "radius"): cvar.epsilon,
        (_DRCVAR, "tail_level"): cvar.cvar_beta,
        (_DRCVAR, "risk_aversion"): cvar.risk_aversion,
        (_SCHUR, "gamma"): schur.gamma,
        (_SCHUR, "keep_monotonic"): schur.keep_monotonic,
        (_HRP, "similarity"): DistanceConfig().estimator.value,
        (_HRP, "grouping"): HierarchicalClusteringConfig().linkage_method.value,
        (_ROBUST, "mu_confidence"): MuUncertaintySetConfig().confidence_level,
        (_NCO, "inner_objective"): mean_risk.objective.value,
        (_NCO, "inner_measure"): mean_risk.risk_measure.value,
        (_NCO, "outer_objective"): mean_risk.objective.value,
        (_NCO, "outer_measure"): mean_risk.risk_measure.value,
    }


def test_an_unchanged_row_holds_the_librarys_defaults() -> None:
    for (optimiser, key), value in _library_defaults().items():
        values = row_values(OptRow(optimiser, "x"), {})

        assert values[key] == value, (optimiser, key)


def test_an_unchanged_row_starts_on_estimates_the_screens_offer() -> None:
    values = row_values(OptRow(_MR, "x"), {})

    assert values["returns_method"] in RETURN_METHODS
    assert values["risk_method"] in RISK_METHODS
    assert values["views_start"] == ViewStart.CANDIDATES.value
    assert "views_method" not in values
    assert values["holding_years"] == 1.0
    assert values["budget"] == 1.0


@pytest.mark.parametrize("objective", list(ObjectiveChoice))
@pytest.mark.parametrize("measure", list(RiskMeasureChoice))
@pytest.mark.parametrize("estimator", list(MomentsEstimator))
def test_a_profile_is_read_as_a_run_reads_it(
    objective: ObjectiveChoice,
    measure: RiskMeasureChoice,
    estimator: MomentsEstimator,
) -> None:
    constraint_set = make_constraint_set().model_copy(
        update={
            "objective": objective,
            "risk_measure": measure,
            "moments_estimator": estimator,
        }
    )
    config = constraint_set.to_mean_risk_config()
    prior = constraint_set.to_moment_estimation_config()

    values = profile_values(constraint_set)

    assert values["objective"] == config.objective.value
    assert values["risk_measure"] == config.risk_measure.value
    assert values["returns_method"] == prior.mu_estimator.value
    assert values["risk_method"] == prior.cov_estimator.value


def _full_profile() -> Any:
    return make_constraint_set().model_copy(
        update={
            "a_gamma": 3.5,
            "objective": ObjectiveChoice.GROWTH,
            "risk_measure": RiskMeasureChoice.CVAR,
            "beta": 0.9,
            "bounds": Bounds(min_weights=0.01, max_weights=0.8, budget=0.95),
            "universe_filters": UniverseFilters(max_position_cap=0.3),
            "cardinality": 7,
            "moments_estimator": MomentsEstimator.EW,
            "l1_coef": 0.002,
            "l2_coef": 0.003,
            "risk_free_rate": 0.04,
        }
    )


_LIMITS_TAKEN = {"floor": 0.01, "cap": 0.3, "most_names": 7, "budget": 0.95}
_ESTIMATES_TAKEN = {"returns_method": "ew", "risk_method": "ew"}
_MEAN_RISK_TAKEN = {
    "objective": "maximize_utility",
    "risk_measure": "cvar",
    "risk_aversion": 3.5,
    "tail_level": 0.9,
    "l1": 0.002,
    "l2": 0.003,
    "risk_free_rate": 0.04,
    **_ESTIMATES_TAKEN,
}


def test_the_profile_gives_its_limits_and_its_own_scales() -> None:
    values = profile_values(_full_profile())

    assert values == {**_LIMITS_TAKEN, **_MEAN_RISK_TAKEN}


def test_no_profile_sets_nothing_and_no_most_names_is_left_out() -> None:
    assert profile_values(None) == {}
    assert "most_names" not in profile_values(make_constraint_set())
    assert profile_values(make_constraint_set())["risk_free_rate"] == 0.0


@pytest.mark.parametrize(
    ("starting", "expected"),
    [
        ("mean_risk", {**_LIMITS_TAKEN, **_MEAN_RISK_TAKEN}),
        (
            "min_risk",
            {
                **_LIMITS_TAKEN,
                **_MEAN_RISK_TAKEN,
                "objective": "minimize_risk",
                "risk_measure": "variance",
                "l1": 0.0,
                "l2": 0.0,
            },
        ),
        ("hrp", {**_LIMITS_TAKEN, **_ESTIMATES_TAKEN, "risk_measure": "variance"}),
        ("risk_parity", {**_LIMITS_TAKEN, **_ESTIMATES_TAKEN}),
    ],
)
def test_a_starting_row_takes_what_its_run_candidate_takes(
    starting: str, expected: dict[str, Any]
) -> None:
    row = next(row for row in starting_rows() if row.starting == starting)

    values = row_values(row, profile_values(_full_profile()))

    assert {key: values[key] for key in expected} == expected


def test_an_added_row_takes_only_the_profiles_limits() -> None:
    values = row_values(OptRow(_MR, "x"), profile_values(_full_profile()))

    assert {key: values[key] for key in _LIMITS_TAKEN} == _LIMITS_TAKEN
    assert values["objective"] == "minimize_risk"
    assert values["risk_measure"] == "variance"
    assert values["risk_method"] == "ledoit_wolf"
    assert values["l2"] == 0.0


def test_without_a_profile_the_mean_risk_row_is_max_ratio_on_variance() -> None:
    _, mean_risk, min_risk, _ = starting_rows()

    assert row_values(mean_risk, {})["objective"] == "maximize_ratio"
    assert row_values(mean_risk, {})["risk_measure"] == "variance"
    assert row_values(min_risk, {})["objective"] == "minimize_risk"


def test_a_robust_row_starts_at_maximum_utility() -> None:
    assert row_values(OptRow(_ROBUST, "x"), {})["objective"] == "maximize_utility"


@pytest.mark.parametrize("row", starting_rows(), ids=lambda row: row.starting)
def test_the_owners_change_wins(row: OptRow) -> None:
    changed = OptRow(row.optimiser, row.label, (("cap", 0.11),), row.starting)

    assert row_values(changed, profile_values(_full_profile()))["cap"] == 0.11


def test_the_rules_load_no_third_party_module() -> None:
    code = textwrap.dedent(
        """
        import sys

        before = set(sys.modules)
        import fund.opt_rules
        import fund.opt_types

        roots = {name.split(".")[0] for name in set(sys.modules) - before}
        extra = sorted(roots - set(sys.stdlib_module_names) - {"fund"})
        assert not extra, extra
        print("ok")
        """
    )

    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
