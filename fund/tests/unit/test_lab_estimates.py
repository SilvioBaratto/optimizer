"""``fund.lab_estimates``: every name's figures under each estimation method.

The hand-worked series are sums of up/down patterns that average to nothing over the
sample and are orthogonal to each other, around a chosen mean, so a sample mean,
deviation and correlation can be read off their loads.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import pytest
from optimizer.moments import CovEstimatorType, MuEstimatorType

from fund.lab_estimates import METHOD_FAILED, candidate_marks, estimates
from fund.lab_types import RETURN_METHODS, RISK_METHODS, Estimates
from fund.schemas import ConstraintSet, MomentsEstimator

_PERIODS = 252
# A multiple of the patterns' period, and enough days for the weighted methods.
_DAYS = 64
# Daily variance of a series loading 1% on one pattern, with the sample correction.
_UNIT_VARIANCE = 0.01**2 * _DAYS / (_DAYS - 1)


def _pattern(number: int) -> np.ndarray:
    return np.array(
        [-1.0 if bin(day & number).count("1") % 2 else 1.0 for day in range(_DAYS)]
    )


def _two_names() -> pd.DataFrame:
    """A: 25.2% a year. B: 50.4% a year, twice as volatile, correlated 0.6 with A."""
    return pd.DataFrame(
        {
            "A": 0.001 + 0.01 * _pattern(1),
            "B": 0.002 + 0.012 * _pattern(1) + 0.016 * _pattern(2),
        }
    )


def _noise(names: int, days: int) -> pd.DataFrame:
    values = np.random.default_rng(7).normal(0.0005, 0.01, (days, names))
    return pd.DataFrame(values, columns=[f"N{i}" for i in range(names)])


def _all_methods(
    returns: pd.DataFrame, weights: Mapping[str, float] | None = None
) -> Estimates:
    return estimates(
        returns,
        weights,
        return_methods=RETURN_METHODS,
        risk_methods=RISK_METHODS,
        periods=_PERIODS,
    )


def _equilibrium(figures: Estimates, shares: Sequence[float]) -> list[float]:
    """Work out A's and B's equilibrium returns from the same run's Ledoit-Wolf.

    Equilibrium returns are the covariance times the weights, and a year of the
    covariance is the two volatilities times the correlation.
    """
    volatility = figures.volatility_by_method["ledoit_wolf"]
    a, b = volatility["A"], volatility["B"]
    both = figures.average_correlation["ledoit_wolf"] * a * b
    return [shares[0] * a**2 + shares[1] * both, shares[0] * both + shares[1] * b**2]


def test_the_methods_are_the_librarys_without_implied() -> None:
    assert set(RETURN_METHODS) == {kind.value for kind in MuEstimatorType}
    assert set(RISK_METHODS) == {
        kind.value for kind in CovEstimatorType if kind is not CovEstimatorType.IMPLIED
    }


def test_sample_figures_match_hand_worked_ones() -> None:
    figures = _all_methods(_two_names())

    assert figures.names == ("A", "B")
    assert figures.flat == ()
    assert figures.failed == {}
    assert set(figures.returns_by_method) == set(RETURN_METHODS)
    assert set(figures.volatility_by_method) == set(RISK_METHODS)
    assert figures.returns_by_method["empirical"] == pytest.approx(
        {"A": 0.252, "B": 0.504}
    )
    deviation = math.sqrt(_UNIT_VARIANCE * _PERIODS)
    assert figures.volatility_by_method["empirical"] == pytest.approx(
        {"A": deviation, "B": 2 * deviation}
    )
    assert figures.average_correlation["empirical"] == pytest.approx(0.6)


def test_only_the_methods_asked_for_are_computed() -> None:
    figures = estimates(
        _two_names(),
        {"A": 1.0},
        return_methods=("ew",),
        risk_methods=("oas",),
        periods=_PERIODS,
    )

    assert set(figures.returns_by_method) == set(figures.portfolio_return) == {"ew"}
    assert set(figures.volatility_by_method) == {"oas"}
    assert set(figures.portfolio_volatility) == {"oas"}


def test_cash_earns_nothing_in_the_portfolio() -> None:
    figures = _all_methods(_two_names(), {"A": 0.5, "B": 0.3})

    assert figures.portfolio_return["empirical"] == pytest.approx(
        0.5 * 0.252 + 0.3 * 0.504
    )
    # 0.25 + 0.09 * 4 + 2 * 0.5 * 0.3 * 0.6 * 2 units of variance.
    assert figures.portfolio_volatility["empirical"] == pytest.approx(
        math.sqrt(0.97 * _UNIT_VARIANCE * _PERIODS)
    )


def test_a_list_has_no_portfolio_line() -> None:
    figures = _all_methods(_two_names())

    assert figures.portfolio_return == {}
    assert figures.portfolio_volatility == {}


def test_equilibrium_on_a_list_uses_equal_weights() -> None:
    figures = _all_methods(_two_names())

    held = figures.returns_by_method["equilibrium"]
    assert [held["A"], held["B"]] == pytest.approx(_equilibrium(figures, (0.5, 0.5)))


def test_equilibrium_takes_the_sources_invested_weights() -> None:
    figures = _all_methods(_two_names(), {"A": 0.6, "B": 0.2})

    held = figures.returns_by_method["equilibrium"]
    assert [held["A"], held["B"]] == pytest.approx(_equilibrium(figures, (0.75, 0.25)))


def test_more_names_than_days_fails_only_the_methods_that_need_them() -> None:
    # The exponentially weighted methods give nothing under 40 days.
    figures = _all_methods(_noise(names=40, days=25))

    assert figures.failed == {
        "return:ew": METHOD_FAILED,
        "risk:ew": METHOD_FAILED,
        "risk:regime_adjusted_ew": METHOD_FAILED,
    }
    assert set(figures.returns_by_method) == set(RETURN_METHODS) - {"ew"}
    assert set(figures.volatility_by_method) == set(RISK_METHODS) - {
        "ew",
        "regime_adjusted_ew",
    }
    assert set(figures.average_correlation) == set(figures.volatility_by_method)
    assert all(len(column) == 40 for column in figures.volatility_by_method.values())


def test_one_name_has_no_average_correlation() -> None:
    figures = _all_methods(_two_names()[["A"]], {"A": 1.0})

    assert figures.average_correlation == {}
    assert figures.volatility_by_method["empirical"] == pytest.approx(
        {"A": math.sqrt(_UNIT_VARIANCE * _PERIODS)}
    )
    # Both sides have a "shrunk": only the mean one needs a second name.
    assert figures.return_failure("shrunk") == METHOD_FAILED
    assert figures.risk_failure("shrunk") is None
    assert figures.risk_failure("graphical_lasso_cv") == METHOD_FAILED
    assert figures.return_failure("empirical") is None
    assert "shrunk" not in figures.returns_by_method
    assert "shrunk" not in figures.portfolio_return
    assert "graphical_lasso_cv" not in figures.volatility_by_method
    assert "graphical_lasso_cv" not in figures.portfolio_volatility


def test_a_flat_series_is_named_and_left_out() -> None:
    returns = _two_names()
    returns.insert(1, "F", 0.0)

    figures = _all_methods(returns, {"A": 0.5, "B": 0.3, "F": 0.2})

    assert figures.flat == ("F",)
    assert figures.names == ("A", "B")
    for columns in (figures.returns_by_method, figures.volatility_by_method):
        assert all(set(column) == {"A", "B"} for column in columns.values())
    # What a name that never moves holds earns and risks nothing, like cash.
    without = _all_methods(_two_names(), {"A": 0.5, "B": 0.3})
    assert figures.portfolio_return == pytest.approx(without.portfolio_return)
    assert figures.portfolio_volatility == pytest.approx(without.portfolio_volatility)


def test_nothing_that_moves_gives_no_figures_and_no_failure() -> None:
    figures = _all_methods(pd.DataFrame({"F": [0.0] * _DAYS}), {"F": 1.0})

    assert figures == Estimates({}, {}, {}, {}, {}, {}, names=(), flat=("F",))


@pytest.mark.parametrize("side", ["return_methods", "risk_methods"])
def test_an_unknown_method_is_refused(side: str) -> None:
    choices: dict[str, Sequence[str]] = {"return_methods": (), "risk_methods": ()}
    choices[side] = ("nonsense",)

    with pytest.raises(ValueError, match="nonsense"):
        estimates(_two_names(), None, periods=_PERIODS, **choices)


# --- the methods behind the candidates ------------------------------------------


def test_an_ew_run_marks_ew() -> None:
    assert candidate_marks("ew") == ("ew", "ew", False)


@pytest.mark.parametrize("recorded", [None, "nonsense"])
def test_an_unknown_run_marks_the_default_as_default(recorded: str | None) -> None:
    assert candidate_marks(recorded) == ("empirical", "ledoit_wolf", True)


@pytest.mark.parametrize("recorded", list(MomentsEstimator))
def test_a_runs_marks_are_what_its_optimizer_used(recorded: MomentsEstimator) -> None:
    used = ConstraintSet.model_construct(
        moments_estimator=recorded
    ).to_moment_estimation_config()

    assert candidate_marks(recorded.value) == (
        used.mu_estimator.value,
        used.cov_estimator.value,
        False,
    )
