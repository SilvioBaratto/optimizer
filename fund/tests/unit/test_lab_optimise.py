"""Tests for fitting the screen's four starting rows.

Covers ``fund.lab_optimise``. The equality test drives ``compute_candidates`` and
``fit_row`` over one seeded SQLite panel; the others fit synthetic returns and compare
with the library called directly.
"""

from __future__ import annotations

import datetime as dt
import logging
import subprocess
import sys
import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _fund_fakes import ASOF, START, make_constraint_set
from optimizer.cluster import HierarchicalClusteringConfig, LinkageMethodType
from optimizer.distance import DistanceConfig, DistanceEstimatorType
from optimizer.moments import (
    CovEstimatorType,
    MomentEstimationConfig,
    MuEstimatorType,
)
from optimizer.optimization import (
    HRPConfig,
    MeanRiskConfig,
    ObjectiveFunctionType,
    RiskBudgetingConfig,
    RiskMeasureType,
    build_hrp,
    build_mean_risk,
    build_risk_budgeting,
)
from portopt_db.models.market_data.yfinance_data import PriceHistory
from portopt_db.models.universe.universe import Exchange, Instrument

from fund.lab_optimise import OptInputs, fit_row
from fund.opt_types import Optimiser, OptRow, RowFit, SettingValue, starting_rows
from fund.schemas.constraint_set import Bounds, ConstraintSet
from fund.schemas.enums import MomentsEstimator, ObjectiveChoice, RiskMeasureChoice
from fund.tools.candidates import compute_candidates
from fund.tools.optimize import (
    calibrate_risk_aversion,
    load_returns_panel,
    profile_config,
    profile_constraints,
)

# A QP solver reaches its optimum only to about this precision.
_SOLVER_TOLERANCE = 1e-6
_STARTING = ("hrp", "mean_risk", "min_risk", "risk_parity")
_MEAN_RISK_STARTING = ("mean_risk", "min_risk")
_PANEL_NAMES = ["AAA", "BBB", "CCC", "DDD", "EEE"]
_PANEL_DAYS = 500
_FAILED = "The optimiser could not solve this row."


def _returns(names: int = 6, days: int = 300, seed: int = 7) -> pd.DataFrame:
    """Linear returns of ``names`` names that share a market factor."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0003, 0.008, days)
    own = rng.standard_t(4, (days, names)) * np.linspace(0.004, 0.014, names)
    drift = np.linspace(0.0001, 0.0012, names)
    values = market[:, None] * np.linspace(0.4, 1.4, names) + own + drift
    return pd.DataFrame(
        values,
        index=pd.bdate_range("2023-01-02", periods=days),
        columns=[f"T{i:02d}" for i in range(names)],
    )


def _inputs(returns: pd.DataFrame, **changes: Any) -> OptInputs:
    inputs = OptInputs(
        returns=returns,
        periods=252,
        constraint_set=None,
        current=None,
        sector_split={},
        benchmark=None,
    )
    return replace(inputs, **changes)


def _row(starting: str, *settings: tuple[str, SettingValue]) -> OptRow:
    row = next(row for row in starting_rows() if row.starting == starting)
    return replace(row, settings=settings)


def _weights(fit: RowFit) -> list[float]:
    assert fit.weights is not None, fit.reason
    return list(fit.weights.values())


def _solved(model: Any, returns: pd.DataFrame) -> list[float]:
    return list(model.fit(returns).weights_)


def _close(weights: list[float], expected: list[float]) -> bool:
    return weights == pytest.approx(expected, abs=_SOLVER_TOLERANCE)


def _profile(**overrides: Any) -> ConstraintSet:
    return make_constraint_set().model_copy(update=overrides)


def _seed(session: Any) -> None:
    """Store a close panel whose names differ enough for the methods to disagree."""
    # Raised so that every name earns something: a maximum ratio needs it under a cap.
    returns = _returns(len(_PANEL_NAMES), _PANEL_DAYS) + 0.0012
    closes = 100.0 * (1.0 + returns).cumprod()
    first = START - dt.timedelta(days=_PANEL_DAYS - 100)
    for position, ticker in enumerate(_PANEL_NAMES):
        exchange = Exchange(name=f"EX-{ticker}")
        session.add(exchange)
        session.flush()
        instrument = Instrument(
            ticker=ticker,
            short_name=ticker,
            exchange_id=exchange.id,
            instrument_type="EQUITY",
            asset_class="equity",
            yfinance_ticker=ticker,
        )
        session.add(instrument)
        session.flush()
        session.add_all(
            PriceHistory(
                instrument_id=instrument.id,
                date=first + dt.timedelta(days=day),
                close=float(close),
                volume=1000,
            )
            for day, close in enumerate(closes.iloc[:, position])
        )
    session.flush()


_PROFILES = {
    "utility on CVaR": {
        "risk_measure": RiskMeasureChoice.CVAR,
        "bounds": Bounds(max_weights=0.3),
        "l2_coef": 0.05,
    },
    # The penalty above holds every weight near an equal share; here the cap binds.
    "utility on CVaR, cautious": {
        "risk_measure": RiskMeasureChoice.CVAR,
        "a_gamma": 20.0,
        "bounds": Bounds(max_weights=0.3),
    },
    "utility on CVaR, exponentially weighted": {
        "risk_measure": RiskMeasureChoice.CVAR,
        "moments_estimator": MomentsEstimator.EW,
    },
    "maximum ratio with a rate, a floor and a part budget": {
        "objective": ObjectiveChoice.MAX,
        "bounds": Bounds(min_weights=0.05, max_weights=0.4, budget=0.95),
        "risk_free_rate": 0.03,
        "l1_coef": 0.001,
    },
}


@pytest.mark.parametrize("overrides", _PROFILES.values(), ids=_PROFILES.keys())
def test_the_four_starting_rows_give_a_runs_candidates(
    db_session: Any, overrides: dict[str, Any]
) -> None:
    _seed(db_session)
    profile = _profile(**overrides)
    constraints = profile_constraints(profile)
    panel = load_returns_panel(
        db_session,
        ASOF,
        _PANEL_NAMES,
        constraints=constraints,
        base_currency=None,
        action="optimize",
    )
    assert not isinstance(panel, str), panel
    result = compute_candidates(db_session, ASOF, _PANEL_NAMES, constraints=constraints)
    assert result["ok"] is True, result
    candidates = {c["candidate_id"]: c for c in result["data"]["candidates"]}
    inputs = _inputs(panel.returns, periods=panel.periods, constraint_set=profile)

    for row in starting_rows():
        fit = fit_row(row, inputs)

        assert fit.weights is not None, fit.reason
        assert dict(fit.weights) == pytest.approx(
            candidates[row.starting]["weights"], abs=_SOLVER_TOLERANCE
        ), row.label


def test_a_starting_row_keeps_the_profiles_estimator_even_when_greyed() -> None:
    # A CVaR utility row greys the risk method, yet the covariance solves the anchor
    # its risk aversion is calibrated on, so a run's weights depend on it.
    returns = _returns()
    returns.iloc[-60:, -3:] *= 3.0
    profile = _profile(
        risk_measure=RiskMeasureChoice.CVAR,
        moments_estimator=MomentsEstimator.EW,
        a_gamma=20.0,
    )
    run = profile_config(profile, 252)
    library_covariance = replace(
        run, prior_config=MomentEstimationConfig(mu_estimator=MuEstimatorType.EW)
    )

    fit = fit_row(_row("mean_risk"), _inputs(returns, constraint_set=profile))

    weights = _weights(fit)
    expected = build_mean_risk(calibrate_risk_aversion(run, returns))
    other = build_mean_risk(calibrate_risk_aversion(library_covariance, returns))
    assert _close(weights, _solved(expected, returns))
    assert not _close(weights, _solved(other, returns))


def test_without_a_profile_mean_risk_is_max_ratio_on_variance() -> None:
    returns = _returns()
    expected = build_mean_risk(
        MeanRiskConfig(
            objective=ObjectiveFunctionType.MAXIMIZE_RATIO,
            prior_config=MomentEstimationConfig(),
        )
    )

    fit = fit_row(_row("mean_risk"), _inputs(returns))

    assert _close(_weights(fit), _solved(expected, returns))
    assert list(fit.weights or {}) == list(returns.columns)
    assert fit.reason is None
    assert fit.notes == ()


def test_without_a_profile_the_other_rows_use_the_library_defaults() -> None:
    returns = _returns()
    prior = MomentEstimationConfig()
    models = {
        "hrp": build_hrp(HRPConfig(prior_config=prior)),
        "min_risk": build_mean_risk(MeanRiskConfig(prior_config=prior)),
        "risk_parity": build_risk_budgeting(RiskBudgetingConfig(prior_config=prior)),
    }

    for starting, model in models.items():
        fit = fit_row(_row(starting), _inputs(returns))

        assert _close(_weights(fit), _solved(model, returns)), starting


@pytest.mark.parametrize("starting", _MEAN_RISK_STARTING)
def test_a_changed_objective_takes_effect_on_each_mean_risk_starting_row(
    starting: str,
) -> None:
    returns = _returns()
    expected = build_mean_risk(
        MeanRiskConfig(
            objective=ObjectiveFunctionType.MAXIMIZE_RETURN,
            prior_config=MomentEstimationConfig(),
        )
    )
    changed = _row(starting, ("objective", "maximize_return"))

    weights = _weights(fit_row(changed, _inputs(returns)))

    assert _close(weights, _solved(expected, returns))
    assert not _close(weights, _weights(fit_row(_row(starting), _inputs(returns))))


@pytest.mark.parametrize("starting", _MEAN_RISK_STARTING)
def test_a_changed_utility_row_has_its_risk_aversion_calibrated_once(
    starting: str,
) -> None:
    returns = _returns()
    config = MeanRiskConfig(
        objective=ObjectiveFunctionType.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasureType.CVAR,
        prior_config=MomentEstimationConfig(),
    )
    once = calibrate_risk_aversion(config, returns)
    twice = calibrate_risk_aversion(once, returns)
    row = _row(starting, ("objective", "maximize_utility"), ("risk_measure", "cvar"))

    weights = _weights(fit_row(row, _inputs(returns)))

    assert _close(weights, _solved(build_mean_risk(once), returns))
    assert not _close(weights, _solved(build_mean_risk(twice), returns))


def test_a_changed_measure_takes_effect_on_the_hrp_row() -> None:
    returns = _returns()
    expected = build_hrp(
        HRPConfig(
            risk_measure=RiskMeasureType.CVAR, prior_config=MomentEstimationConfig()
        )
    )

    weights = _weights(fit_row(_row("hrp", ("risk_measure", "cvar")), _inputs(returns)))

    assert _close(weights, _solved(expected, returns))
    assert not _close(weights, _weights(fit_row(_row("hrp"), _inputs(returns))))


@pytest.mark.parametrize(
    ("setting", "method_config"),
    [
        (
            ("similarity", "kendall"),
            {
                "distance_config": DistanceConfig(
                    estimator=DistanceEstimatorType.KENDALL
                )
            },
        ),
        (
            ("grouping", "single"),
            {
                "clustering_config": HierarchicalClusteringConfig(
                    linkage_method=LinkageMethodType.SINGLE
                )
            },
        ),
    ],
    ids=["similarity", "grouping"],
)
def test_a_changed_similarity_or_grouping_takes_effect_on_the_hrp_row(
    setting: tuple[str, str], method_config: dict[str, Any]
) -> None:
    returns = _returns(seed=3)
    expected = build_hrp(
        HRPConfig(prior_config=MomentEstimationConfig(), **method_config)
    )

    weights = _weights(fit_row(_row("hrp", setting), _inputs(returns)))

    assert _close(weights, _solved(expected, returns))
    assert not _close(weights, _weights(fit_row(_row("hrp"), _inputs(returns))))


def test_the_hrp_row_at_its_defaults_passes_no_deprecated_argument() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        fit = fit_row(_row("hrp"), _inputs(_returns()))

    assert fit.weights is not None, fit.reason


def test_a_row_that_cannot_be_computed_says_so_without_raising() -> None:
    fit = fit_row(OptRow(Optimiser.STACKING, "Stack"), _inputs(_returns()))

    assert fit.weights is None
    assert fit.reason is not None


def test_a_changed_estimator_takes_effect_on_the_risk_parity_row() -> None:
    returns = _returns(6, days=40)
    expected = build_risk_budgeting(
        RiskBudgetingConfig(
            prior_config=MomentEstimationConfig(
                cov_estimator=CovEstimatorType.EMPIRICAL
            )
        )
    )
    row = _row("risk_parity", ("risk_method", "empirical"))

    weights = _weights(fit_row(row, _inputs(returns)))

    assert _close(weights, _solved(expected, returns))
    assert not _close(weights, _weights(fit_row(_row("risk_parity"), _inputs(returns))))


@pytest.mark.parametrize("starting", _STARTING)
def test_a_changed_cap_binds_on_each_starting_row(starting: str) -> None:
    returns = _returns()

    weights = _weights(fit_row(_row(starting, ("cap", 0.2)), _inputs(returns)))

    assert max(weights) <= 0.2 + _SOLVER_TOLERANCE
    assert sum(weights) == pytest.approx(1.0, abs=_SOLVER_TOLERANCE)


@pytest.mark.parametrize("starting", _STARTING)
def test_a_most_names_profile_on_a_variance_row_is_noted_not_failed(
    starting: str,
) -> None:
    inputs = _inputs(_returns(), constraint_set=_profile(cardinality=3))

    fit = fit_row(_row(starting), inputs)

    assert fit.weights is not None, fit.reason
    assert len(fit.notes) == 1
    assert "limit of 3 names is not applied" in fit.notes[0]


@pytest.mark.parametrize("starting", _STARTING)
def test_a_cap_that_cannot_be_met_is_named(starting: str) -> None:
    profile = _profile(bounds=Bounds(max_weights=0.05))
    inputs = _inputs(_returns(10), constraint_set=profile)

    fit = fit_row(_row(starting), inputs)

    assert fit.weights is None
    assert fit.reason is not None
    assert "cap of 5%" in fit.reason


def test_a_floor_that_cannot_be_met_is_named() -> None:
    fit = fit_row(_row("min_risk", ("floor", 0.2)), _inputs(_returns()))

    assert fit.weights is None
    assert fit.reason is not None
    assert "floor of 20%" in fit.reason


def test_a_setting_the_rules_grey_never_reaches_the_library() -> None:
    returns = _returns(51)
    row = _row("hrp", ("similarity", "distance_correlation"))

    weights = _weights(fit_row(row, _inputs(returns)))

    assert weights == _weights(fit_row(_row("hrp"), _inputs(returns)))


def test_a_row_the_rules_refuse_says_why() -> None:
    row = _row("hrp", ("risk_measure", "gini_mean_difference"))

    fit = fit_row(row, _inputs(_returns(26)))

    assert fit.weights is None
    assert fit.reason is not None
    assert "Gini mean difference" in fit.reason


def test_an_unexpected_failure_gives_a_fixed_sentence_and_logs_its_cause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    returns = _returns()
    returns.iloc[3, 2] = np.nan

    with caplog.at_level(logging.WARNING, logger="fund.lab_optimise"):
        fit = fit_row(_row("min_risk"), _inputs(returns))

    assert fit == RowFit(None, _FAILED)
    assert caplog.records[-1].exc_info is not None


def test_the_module_loads_no_agent_stack_or_cockpit() -> None:
    probe = (
        "import sys; import fund.lab_optimise; "
        "banned = ('deepagents', 'langgraph', 'fund.agents', 'fund.tui'); "
        "print([m for m in sys.modules if m.startswith(banned)])"
    )

    completed = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )

    assert completed.stdout.strip() == "[]"
