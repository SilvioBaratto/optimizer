"""Every optimiser with every setting its rows offer.

The failure these guard against is a setting or limit a row shows that the
optimiser silently did not apply.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from functools import cache
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _fund_fakes import make_constraint_set
from optimizer.moments import MomentEstimationConfig
from optimizer.optimization import (
    MeanRiskConfig,
    NCOConfig,
    ObjectiveFunctionType,
    RiskMeasureType,
    build_nco,
)

from fund import lab_optimise_models as models
from fund.lab_optimise import OptInputs, fit_row
from fund.lab_optimise_kwargs import sector_rows
from fund.lab_types import black_litterman_allows
from fund.opt_rules import RowContext, greyed, row_values, settings_of
from fund.opt_types import Optimiser, OptRow, RowFit, SettingValue
from fund.schemas.constraint_set import Bounds
from fund.tools.optimize import calibrate_risk_aversion

_PERIODS = 252
_MOVED = 1e-6
_DAYS = 320
_NAMES = tuple(f"T{i:02d}" for i in range(8))
_SPLIT: Mapping[str, Mapping[str, float]] = {
    "T00": {"Technology": 1.0},
    "T01": {"Technology": 1.0},
    "T02": {"Technology": 0.3, "Energy": 0.5},
    "T03": {"Health": 1.0},
    "T04": {"Health": 1.0},
    "T05": {"Energy": 1.0},
    "T06": {"Energy": 1.0},
    "T07": {"Energy": 1.0},
}
_TECHNOLOGY_CAP = (("Technology", 0.1),)
_ENERGY_FLOOR = (("Energy", 0.6),)


@cache
def _returns() -> pd.DataFrame:
    """Two common factors and fat tails, so names cluster and the tail matters."""
    rng = np.random.default_rng(11)
    market = rng.normal(0.0, 0.008, _DAYS)
    second = rng.normal(0.0, 0.007, _DAYS)
    own = rng.standard_t(4, (_DAYS, len(_NAMES))) * np.linspace(0.003, 0.011, 8)
    betas = np.array([0.4, 0.5, 0.7, 0.9, 1.0, 1.1, 1.3, 1.4])
    tilts = np.array([0.9, -0.3, 0.8, 0.1, -0.6, 0.7, -0.2, 0.4])
    drift = np.array([9, 5, 7, 12, 8, 20, 14, 25]) * 1e-4
    values = market[:, None] * betas + second[:, None] * tilts + own + drift
    days = pd.bdate_range("2023-01-02", periods=_DAYS)
    return pd.DataFrame(values, index=days, columns=list(_NAMES))


def _benchmark(returns: pd.DataFrame) -> pd.Series:
    noise = np.random.default_rng(3).normal(0.0, 0.001, len(returns))
    return returns[["T04", "T06", "T07"]].mean(axis=1) + noise


def _inputs(**changes: Any) -> OptInputs:
    returns = changes.pop("returns", _returns())
    fields: dict[str, Any] = {
        "returns": returns,
        "periods": _PERIODS,
        "constraint_set": None,
        "current": dict.fromkeys(returns.columns, 1 / len(returns.columns)),
        "sector_split": _SPLIT,
        "benchmark": _benchmark(returns),
    }
    return OptInputs(**(fields | changes))


def _row(
    optimiser: Optimiser,
    settings: Mapping[str, SettingValue] | None = None,
    **more: Any,
) -> OptRow:
    return OptRow(optimiser, "row", settings=tuple((settings or {}).items()), **more)


_MEMBERS = (
    _row(Optimiser.HRP),
    _row(Optimiser.MEAN_RISK, {"objective": "maximize_ratio"}),
)


def _row_of(
    optimiser: Optimiser, settings: Mapping[str, SettingValue] | None = None
) -> OptRow:
    members = _MEMBERS if optimiser is Optimiser.STACKING else ()
    return _row(optimiser, settings, members=members)


def _solved(row: OptRow, inputs: OptInputs | None = None) -> np.ndarray:
    fit = fit_row(row, inputs or _inputs())
    assert fit.weights is not None, fit.reason
    return np.array(list(fit.weights.values()))


def _profile(**bounds: float) -> Any:
    limits = Bounds(**({"min_weights": 0.0, "max_weights": 1.0} | bounds))
    return make_constraint_set().model_copy(update={"bounds": limits})


def _greyed(row: OptRow) -> dict[str, str]:
    context = RowContext(
        has_benchmark=True,
        has_weights=True,
        names=len(_NAMES),
        days=_DAYS,
        has_views=False,
        black_litterman_ok=black_litterman_allows(()),
    )
    return greyed(row.optimiser, row_values(row, {}), context)


_UTILITY = {"objective": "maximize_utility"}
_RATIO = {"objective": "maximize_ratio"}
_CVAR = {"risk_measure": "cvar"}

_Case = tuple[str, Mapping[str, SettingValue], SettingValue]

_LIMIT_CASES: tuple[_Case, ...] = (
    ("floor", {}, 0.08),
    ("cap", {}, 0.16),
)
_SECTOR_CASES: tuple[_Case, ...] = (
    ("sector_caps", {}, _TECHNOLOGY_CAP),
    ("sector_floors", {}, _ENERGY_FLOOR),
)
_MEAN_RISK_CASES: tuple[_Case, ...] = (
    ("objective", {}, "maximize_ratio"),
    ("risk_measure", {}, "cvar"),
    ("risk_aversion", _UTILITY, 20.0),
    ("tail_level", _CVAR, 0.8),
    *_LIMIT_CASES,
    ("most_names", _CVAR, 2),
    *_SECTOR_CASES,
    ("cost", _UTILITY, 0.05),
    ("holding_years", {**_UTILITY, "cost": 0.05}, 5.0),
    ("turnover", {}, 0.03),
    ("tracking_error", {}, 0.05),
    ("l1", _RATIO, 0.002),
    ("l2", {}, 0.001),
    ("risk_free_rate", _RATIO, 0.08),
    ("most_risk", {"objective": "maximize_return"}, 0.15),
    ("least_return", {}, 0.4),
    ("returns_method", _RATIO, "ew"),
    ("returns_method", {"least_return": 0.4}, "ew"),
    ("risk_method", {}, "empirical"),
    # Averse enough that the answer is no corner, so the rescaled aversion shows.
    ("risk_method", {**_UTILITY, **_CVAR, "risk_aversion": 40.0}, "ew"),
)


def _as_robust(case: _Case) -> _Case:
    """Start a shared case at minimum risk, as a mean-risk row does.

    A robust estimate is below the sample's, so a least return is set lower.
    """
    key, base, value = case
    base = {"objective": "minimize_risk", **base}
    if "least_return" in base:
        base["least_return"] = 0.1
    return key, base, 0.1 if key == "least_return" else value


_ROBUST_CASES: tuple[_Case, ...] = (
    *map(_as_robust, _MEAN_RISK_CASES),
    ("mu_confidence", _UTILITY, 0.5),
    ("mu_confidence", {"objective": "minimize_risk", "least_return": 0.1}, 0.5),
    ("risk_uncertain", {"objective": "minimize_risk"}, True),
    ("risk_uncertain", {"objective": "maximize_return", "most_risk": 0.11}, True),
)
_HIERARCHICAL_CASES: tuple[_Case, ...] = (
    ("risk_measure", {}, "cvar"),
    ("similarity", {}, "mutual_information"),
    ("grouping", {}, "single"),
    *_LIMIT_CASES,
    ("risk_method", {}, "empirical"),
)
_CASES: Mapping[Optimiser, tuple[_Case, ...]] = {
    Optimiser.MEAN_RISK: _MEAN_RISK_CASES,
    Optimiser.ROBUST_MEAN_RISK: _ROBUST_CASES,
    Optimiser.RISK_BUDGETING: (
        ("budgets", {}, (("T00", 0.5),)),
        *_LIMIT_CASES,
        *_SECTOR_CASES,
        ("risk_method", {}, "empirical"),
    ),
    Optimiser.MAX_DIVERSIFICATION: (
        *_LIMIT_CASES,
        *_SECTOR_CASES,
        ("l1", {}, 0.01),
        ("l2", {}, 0.001),
        ("risk_method", {}, "empirical"),
    ),
    Optimiser.ROBUST_CVAR: (
        ("radius", {}, 0.002),
        ("tail_level", {}, 0.8),
        ("risk_aversion", {}, 20.0),
        *_LIMIT_CASES,
        *_SECTOR_CASES,
    ),
    Optimiser.BENCHMARK_TRACKER: (
        ("risk_measure", {}, "cvar"),
        *_LIMIT_CASES,
        *_SECTOR_CASES,
        ("l2", {}, 0.001),
        ("risk_method", {}, "empirical"),
    ),
    Optimiser.HRP: _HIERARCHICAL_CASES,
    Optimiser.HERC: _HIERARCHICAL_CASES,
    Optimiser.SCHUR: (
        ("gamma", {}, 0.9),
        ("keep_monotonic", {"gamma": 1.0, "risk_method": "empirical"}, False),
        ("similarity", {}, "mutual_information"),
        ("grouping", {}, "single"),
        *_LIMIT_CASES,
        ("risk_method", {}, "empirical"),
    ),
    Optimiser.NESTED_CLUSTERS: (
        ("similarity", {}, "distance_correlation"),
        ("grouping", {}, "single"),
        ("inner_objective", {}, "maximize_ratio"),
        ("inner_measure", {}, "cvar"),
        ("outer_objective", {}, "maximize_ratio"),
        ("outer_measure", {}, "cvar"),
    ),
    Optimiser.STACKING: (
        ("outer_objective", {}, "maximize_ratio"),
        ("outer_measure", {}, "cvar"),
    ),
    Optimiser.INVERSE_VOLATILITY: (
        ("risk_method", {}, "empirical"),
        ("half_life", {}, 10.0),
    ),
    Optimiser.EQUAL_WEIGHT: (),
    Optimiser.RANDOM: (),
}
_VIEW_SETTINGS = {"views_method", "views_start"}


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_optimiser_gives_long_only_weights_summing_to_one(
    optimiser: Optimiser,
) -> None:
    weights = _solved(_row_of(optimiser))

    assert weights.min() >= -1e-9
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_optimiser_invests_the_profiles_share(optimiser: Optimiser) -> None:
    inputs = _inputs(constraint_set=_profile(budget=0.8))

    weights = _solved(_row_of(optimiser), inputs)

    assert weights.sum() == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize("optimiser", list(Optimiser))
def test_every_setting_a_row_offers_has_a_case(optimiser: Optimiser) -> None:
    covered = {key for key, _, _ in _CASES[optimiser]}
    missing = set(settings_of(optimiser)) - covered - _VIEW_SETTINGS

    assert missing <= set(_greyed(_row_of(optimiser)))


@pytest.mark.parametrize(
    ("optimiser", "key", "base", "value"),
    [
        pytest.param(optimiser, key, base, value, id=f"{optimiser.value}-{key}-{index}")
        for optimiser, cases in _CASES.items()
        for index, (key, base, value) in enumerate(cases)
    ],
)
def test_every_offered_setting_changes_the_weights(
    optimiser: Optimiser,
    key: str,
    base: Mapping[str, SettingValue],
    value: SettingValue,
) -> None:
    changed = _row_of(optimiser, {**base, key: value})

    assert key not in _greyed(changed)
    moved = np.abs(_solved(changed) - _solved(_row_of(optimiser, base))).sum() / 2
    assert moved > _MOVED


@pytest.mark.parametrize(
    "optimiser",
    [Optimiser.HRP, Optimiser.HERC, Optimiser.SCHUR, Optimiser.NESTED_CLUSTERS],
)
def test_a_changed_grouping_passes_no_deprecated_argument(
    optimiser: Optimiser,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        _solved(_row(optimiser, {"grouping": "single"}))


class _Spy:
    """A builder that records what it is given and then builds."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self._build = getattr(models, name)
        monkeypatch.setattr(models, name, self)

    def __call__(self, config: Any = None, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((config, kwargs))
        return self._build(config, *args, **kwargs)


def test_a_greyed_setting_is_never_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = _Spy(monkeypatch, "build_mean_risk")
    typed: dict[str, SettingValue] = {
        "cost": 0.05,
        "holding_years": 2.0,
        "risk_aversion": 7.0,
        "risk_free_rate": 0.03,
        "tail_level": 0.8,
        "most_names": 3,
        "l1": 0.5,
    }

    _solved(_row(Optimiser.MEAN_RISK, typed))

    config, kwargs = spy.calls[-1]
    assert config.transaction_costs == 0.0
    assert config.risk_aversion == 1.0
    assert config.risk_free_rate == 0.0
    assert config.cvar_beta == 0.95
    assert config.cardinality is None
    assert config.solver == "CLARABEL"
    assert config.l1_coef == 0.0
    assert not kwargs


def test_a_limit_a_risk_budgeting_row_cannot_take_is_not_forwarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _Spy(monkeypatch, "build_risk_budgeting")
    typed: dict[str, SettingValue] = {
        "turnover": 0.01,
        "cost": 0.05,
        "tracking_error": 0.01,
        "least_return": 9.0,
    }

    _solved(_row(Optimiser.RISK_BUDGETING, typed))

    config, kwargs = spy.calls[-1]
    assert config.transaction_costs == 0.0
    assert not kwargs


def test_a_floor_or_cap_never_reaches_a_nested_clusters_row() -> None:
    limited: dict[str, SettingValue] = {
        "floor": 0.1,
        "cap": 0.15,
        "sector_caps": _TECHNOLOGY_CAP,
    }

    np.testing.assert_allclose(
        _solved(_row(Optimiser.NESTED_CLUSTERS, limited)),
        _solved(_row(Optimiser.NESTED_CLUSTERS)),
    )


def test_a_profile_cap_is_not_clipped_onto_a_row_that_takes_none() -> None:
    inputs = _inputs(constraint_set=_profile(max_weights=0.13))

    weights = _solved(_row(Optimiser.INVERSE_VOLATILITY), inputs)

    assert weights.max() > 0.13
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_sector_rows_write_a_floor_as_a_negated_ceiling() -> None:
    split = {"A": {"Technology": 0.3}, "B": {"Energy": 1.0}}

    rows = sector_rows(split, ["A", "B", "C"], {"Technology": 0.2}, {"Energy": 0.1})

    assert rows is not None
    np.testing.assert_allclose(rows[0], [[0.3, 0.0, 0.0], [0.0, -1.0, 0.0]])
    np.testing.assert_allclose(rows[1], [0.2, -0.1])


def test_sector_rows_are_none_without_a_sector_limit() -> None:
    assert sector_rows(_SPLIT, list(_NAMES), {}, {}) is None


def test_a_fund_counts_toward_a_sector_cap_by_its_share() -> None:
    split = {"T00": {"Technology": 0.3}, "T01": {"Technology": 1.0}}
    share = np.array([0.3, 1.0, 0, 0, 0, 0, 0, 0])
    inputs = _inputs(sector_split=split)
    capped = _row(Optimiser.MEAN_RISK, {"sector_caps": (("Technology", 0.2),)})

    assert share @ _solved(_row(Optimiser.MEAN_RISK), inputs) > 0.2 + 1e-3
    assert share @ _solved(capped, inputs) <= 0.2 + 1e-6


def test_a_fund_with_no_sector_weights_is_named_on_a_row_with_a_sector_limit() -> None:
    split = {name: _SPLIT[name] for name in _NAMES if name != "T03"}
    inputs = _inputs(sector_split=split)
    capped = _row(Optimiser.MEAN_RISK, {"sector_caps": (("Technology", 0.2),)})

    assert fit_row(capped, inputs).notes == (
        "Not counted in any sector, none is stored: T03.",
    )
    assert fit_row(_row(Optimiser.MEAN_RISK), inputs).notes == ()


def test_a_floor_on_a_sector_no_name_is_in_is_named() -> None:
    row = _row(Optimiser.MEAN_RISK, {"sector_floors": (("Utilities", 0.1),)})

    assert fit_row(row, _inputs()) == RowFit(
        None, "No name counts in Utilities, so its floor of 10% cannot be met."
    )


def test_the_tracking_limit_holds_against_the_benchmark() -> None:
    returns = _returns()
    benchmark = _benchmark(returns).to_numpy()

    def tracking(weights: np.ndarray) -> float:
        excess = returns.to_numpy() @ weights - benchmark
        return float(np.sqrt(excess @ excess / (len(excess) - 1) * _PERIODS))

    limited = _row(Optimiser.MEAN_RISK, {"tracking_error": 0.05})

    assert tracking(_solved(_row(Optimiser.MEAN_RISK))) > 0.06
    assert tracking(_solved(limited)) <= 0.05 * (1 + 1e-4)


def test_a_typed_budget_for_an_absent_name_computes_nothing() -> None:
    row = _row(Optimiser.RISK_BUDGETING, {"budgets": (("ZZZ", 0.2),)})

    assert fit_row(row, _inputs()) == RowFit(
        None, "A budget is typed for ZZZ, which this source does not hold."
    )


@pytest.mark.parametrize(
    ("budgets", "reason"),
    [
        (
            (("T00", 0.7), ("T01", 0.6)),
            "The typed budgets add to 130%, more than 100%.",
        ),
        (
            tuple((name, 0.1) for name in _NAMES),
            "Every name has a typed budget and they add to 80%, not 100%.",
        ),
    ],
)
def test_typed_budgets_that_cannot_be_shared_out_are_named(
    budgets: tuple[tuple[str, float], ...], reason: str
) -> None:
    row = _row(Optimiser.RISK_BUDGETING, {"budgets": budgets})

    assert fit_row(row, _inputs()) == RowFit(None, reason)


def test_a_zero_sector_cap_on_risk_budgeting_says_to_leave_the_names_out() -> None:
    row = _row(Optimiser.RISK_BUDGETING, {"sector_caps": (("Technology", 0.0),)})

    fit = fit_row(row, _inputs())

    assert fit.weights is None
    assert fit.reason is not None
    assert "leave those names out" in fit.reason


def test_capped_stacking_members_keep_the_cap() -> None:
    members = (
        _row(Optimiser.HRP, {"cap": 0.16}),
        _row(Optimiser.MEAN_RISK, {"cap": 0.16}),
    )

    assert _solved(_row(Optimiser.STACKING, members=members)).max() <= 0.16 + 1e-6


def test_capped_stacking_members_keep_the_cap_of_a_partly_invested_profile() -> None:
    inputs = _inputs(constraint_set=_profile(max_weights=0.13, budget=0.8))

    weights = _solved(_row(Optimiser.STACKING, members=_MEMBERS), inputs)

    assert weights.max() <= 0.13 + 1e-6
    assert weights.sum() == pytest.approx(0.8, abs=1e-6)


@pytest.mark.parametrize("members", [(), (_row(Optimiser.HRP),)])
def test_a_stack_of_fewer_than_two_rows_computes_nothing(
    members: tuple[OptRow, ...],
) -> None:
    fit = fit_row(_row(Optimiser.STACKING, members=members), _inputs())

    assert fit == RowFit(None, "A stack needs two or more member rows.")


def test_a_member_that_cannot_be_computed_is_named() -> None:
    members = (_row(Optimiser.HRP), _row(Optimiser.BENCHMARK_TRACKER))
    stack = _row(Optimiser.STACKING, members=members)

    assert fit_row(stack, _inputs(benchmark=None)) == RowFit(
        None, "Member row: The benchmark tracker needs the portfolio's benchmark."
    )


def test_an_added_cvar_utility_row_rescales_its_risk_aversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _Spy(monkeypatch, "build_mean_risk")
    typed = MeanRiskConfig(
        objective=ObjectiveFunctionType.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasureType.CVAR,
        risk_aversion=4.0,
        prior_config=MomentEstimationConfig(),
    )
    row = _row(Optimiser.MEAN_RISK, {**_UTILITY, **_CVAR, "risk_aversion": 4.0})

    _solved(row)

    expected = calibrate_risk_aversion(typed, _returns()).risk_aversion
    assert expected != pytest.approx(4.0, rel=0.1)
    assert spy.calls[-1][0].risk_aversion == pytest.approx(expected, rel=1e-6)


def _calm_returns() -> pd.DataFrame:
    """The same days with yearly returns of 1% to 13%, as real names have."""
    drift = np.array([1.0, 0.5, 2.0, 3.0, 1.5, 4.0, 2.0, 5.0]) * 1e-4
    return _returns() - _returns().mean() + drift


def _nested_on_cvar(objective: str) -> OptRow:
    parts = ("inner", "outer")
    settings = {f"{side}_objective": objective for side in parts}
    settings |= {f"{side}_measure": "cvar" for side in parts}
    return _row(Optimiser.NESTED_CLUSTERS, settings)


def test_a_nested_clusters_utility_row_on_cvar_rescales_its_risk_aversion() -> None:
    calm = _inputs(returns=_calm_returns())
    part = calibrate_risk_aversion(
        MeanRiskConfig(
            objective=ObjectiveFunctionType.MAXIMIZE_UTILITY,
            risk_measure=RiskMeasureType.CVAR,
            prior_config=MomentEstimationConfig(),
        ),
        _calm_returns(),
    )
    expected = build_nco(NCOConfig(inner_default=part, outer_default=part))

    weights = _solved(_nested_on_cvar("maximize_utility"), calm)

    assert weights == pytest.approx(expected.fit(_calm_returns()).weights_, abs=_MOVED)
    for extreme in ("maximize_return", "minimize_risk"):
        other = _solved(_nested_on_cvar(extreme), calm)
        assert np.abs(weights - other).max() > 0.1, extreme


def test_a_stacking_utility_row_on_cvar_rescales_its_final_optimiser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = _Spy(monkeypatch, "build_mean_risk")
    utility = {"outer_objective": "maximize_utility", "outer_measure": "cvar"}

    _solved(_row_of(Optimiser.STACKING, utility))

    final = spy.calls[-1][0]
    unscaled = replace(final, risk_aversion=1.0)
    expected = calibrate_risk_aversion(unscaled, _returns()).risk_aversion
    assert final.risk_measure is RiskMeasureType.CVAR
    assert final.risk_aversion == pytest.approx(expected, rel=1e-6)
    assert expected != pytest.approx(1.0, rel=0.1)


def test_most_names_with_a_floor_holds_few_names_each_at_least_the_floor() -> None:
    row = _row(Optimiser.MEAN_RISK, {**_CVAR, "most_names": 3, "floor": 0.1})

    weights = _solved(row)

    held = weights[weights > 1e-6]
    assert len(held) <= 3
    assert held.min() >= 0.1 - 1e-6
    assert held.sum() == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("starting", [None, "mean_risk", "min_risk"])
def test_most_names_with_a_floor_solves_at_maximum_utility(
    starting: str | None,
) -> None:
    # The floor on every one of the 8 names would be more than the money there is.
    settings = {**_CVAR, "objective": "maximize_utility", "most_names": 3}
    row = _row(Optimiser.MEAN_RISK, {**settings, "floor": 0.15}, starting=starting)

    weights = _solved(row)

    held = weights[weights > 1e-6]
    assert len(held) <= 3
    assert held.min() >= 0.15 - 1e-6
    assert held.sum() == pytest.approx(1.0, abs=1e-6)


def test_a_cap_too_low_for_the_most_names_is_named() -> None:
    row = _row(Optimiser.MEAN_RISK, {**_CVAR, "most_names": 3, "cap": 0.2})

    assert fit_row(row, _inputs()) == RowFit(
        None,
        "With a cap of 20%, 3 names hold at most 60%, not the 100% to invest.",
    )


def test_a_solve_stopped_at_its_time_limit_is_noted_as_unproven(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = models.build_mean_risk

    def stopped(config: Any, *args: Any, **kwargs: Any) -> Any:
        model = build(config, *args, **kwargs)
        fit = model.fit

        def fit_then_stop(*data: Any) -> Any:
            fitted = fit(*data)
            model.problem_ = SimpleNamespace(status="optimal_inaccurate")
            return fitted

        model.fit = fit_then_stop
        return model

    monkeypatch.setattr(models, "build_mean_risk", stopped)
    row = _row(Optimiser.MEAN_RISK, {**_CVAR, "most_names": 2})

    assert fit_row(row, _inputs()).notes == (
        "The solver stopped early: not proven the best.",
    )


@pytest.mark.parametrize(
    ("optimiser", "settings"),
    [
        (Optimiser.ROBUST_MEAN_RISK, {**_UTILITY, **_CVAR}),
        (Optimiser.ROBUST_MEAN_RISK, {**_CVAR, **_UTILITY, "least_return": 0.1}),
        (
            Optimiser.ROBUST_MEAN_RISK,
            {"objective": "minimize_risk", **_CVAR, "least_return": 0.1},
        ),
        (Optimiser.MEAN_RISK, {**_CVAR, "tracking_error": 0.05}),
    ],
    ids=["robust-utility", "robust-floored-utility", "robust-floored", "tracking"],
)
def test_most_names_a_setting_cannot_be_solved_with_is_left_out_and_noted(
    optimiser: Optimiser, settings: Mapping[str, SettingValue]
) -> None:
    fit = fit_row(_row(optimiser, {**settings, "most_names": 2}), _inputs())

    assert fit.weights is not None, fit.reason
    assert fit.notes[0].startswith("The limit of 2 names is not applied.")


@pytest.mark.parametrize("radius", [0.00005, 0.01])
def test_a_robust_cvar_radius_outside_its_range_computes_nothing(
    radius: float,
) -> None:
    fit = fit_row(_row(Optimiser.ROBUST_CVAR, {"radius": radius}), _inputs())

    assert fit == RowFit(None, "The radius must be between 0.01% and 0.2%.")


def test_a_row_no_weights_can_meet_names_its_limits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    row = _row(Optimiser.MEAN_RISK, {"least_return": 9.0, "cap": 0.5})

    assert fit_row(row, _inputs()) == RowFit(
        None,
        "The optimiser could not solve this row with its limits: "
        "a cap of 50%, a least return.",
    )
    assert caplog.records[-1].exc_info
