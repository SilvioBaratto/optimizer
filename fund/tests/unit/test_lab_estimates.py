"""``fund.lab_estimates``: every name's figures under each estimation method.

The hand-worked series are sums of up/down patterns that average to nothing over the
sample and are orthogonal to each other, around a chosen mean, so a sample mean,
deviation and correlation can be read off their loads.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence

import numpy as np
import optimizer.moments
import pandas as pd
import pytest
from optimizer.moments import CovEstimatorType, MuEstimatorType

from fund.analysis_types import Window
from fund.lab_estimates import (
    METHOD_FAILED,
    book_estimates,
    candidate_marks,
    estimates,
)
from fund.lab_types import (
    NEEDS_SHARED_DAYS,
    RETURN_METHODS,
    RISK_METHODS,
    EstAnalysis,
    Estimates,
    LabBook,
    LabSource,
)
from fund.periods import periods_per_year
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
        "return:ew": NEEDS_SHARED_DAYS,
        "risk:ew": NEEDS_SHARED_DAYS,
        "risk:regime_adjusted_ew": NEEDS_SHARED_DAYS,
    }
    assert set(figures.returns_by_method) == set(RETURN_METHODS) - {"ew"}
    assert set(figures.volatility_by_method) == set(RISK_METHODS) - {
        "ew",
        "regime_adjusted_ew",
    }
    assert set(figures.average_correlation) == set(figures.volatility_by_method)
    assert all(len(column) == 40 for column in figures.volatility_by_method.values())


@pytest.mark.parametrize(("days", "computed"), [(39, False), (40, True)])
def test_a_weighted_method_says_it_needs_40_days(days: int, computed: bool) -> None:
    figures = _all_methods(_noise(names=3, days=days))

    needing = None if computed else NEEDS_SHARED_DAYS
    assert figures.return_failure("ew") == needing
    assert figures.risk_failure("ew") == needing
    assert figures.risk_failure("regime_adjusted_ew") == needing
    assert ("ew" in figures.volatility_by_method) is computed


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


def _logged(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "fund.lab_estimates"]


def test_a_recorded_method_that_is_not_known_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    candidate_marks("nonsense")

    [record] = _logged(caplog)
    assert record.levelno == logging.WARNING
    assert record.exc_info is not None and record.exc_info[0] is ValueError


def test_no_recorded_method_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    candidate_marks(None)

    assert _logged(caplog) == []


class _NotFinite:
    """A covariance estimator whose every figure is not a number."""

    def fit(self, returns: pd.DataFrame) -> _NotFinite:
        self.covariance_ = np.full((returns.shape[1], returns.shape[1]), np.nan)
        return self


def test_a_method_whose_figures_are_not_finite_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        optimizer.moments, "build_cov_estimator", lambda _: _NotFinite()
    )

    figures = estimates(
        _two_names(),
        None,
        return_methods=(),
        risk_methods=("ledoit_wolf",),
        periods=_PERIODS,
    )

    assert figures.risk_failure("ledoit_wolf") == METHOD_FAILED
    [record] = _logged(caplog)
    assert record.levelno == logging.WARNING
    assert "risk:ledoit_wolf" in record.getMessage()
    assert "not finite" in record.getMessage()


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


# --- from a book ----------------------------------------------------------------


def _priced(returns: pd.DataFrame) -> pd.DataFrame:
    """Return closes on weekdays whose daily returns are ``returns``."""
    opening = pd.DataFrame(0.0, index=[0], columns=returns.columns)
    closes = (1 + pd.concat([opening, returns])).cumprod() * 100
    closes.index = pd.bdate_range("2025-01-06", periods=len(closes))
    return closes


def _book(prices: pd.DataFrame, weights: Mapping[str, float] | None = None) -> LabBook:
    return LabBook(
        source=LabSource(list_name="made up"),
        tickers=tuple(prices.columns),
        weights=weights,
        base_currency="EUR",
        run_asof=None,
        candidate_method=None,
        prices=prices,
        left_out=(),
        asof=prices.index[-1].date(),
        names={},
        currencies={},
        sectors={},
    )


def _from_book(book: LabBook, *dropped: str) -> EstAnalysis:
    return book_estimates(
        book,
        window=Window.MAX,
        dropped=frozenset(dropped),
        return_methods=("empirical",),
        risk_methods=("empirical",),
    )


def test_a_book_is_estimated_over_its_shared_days_and_calendar() -> None:
    prices = _priced(_noise(names=3, days=60))

    analysis = _from_book(_book(prices))

    assert analysis.period.days == 60
    assert analysis.figures is not None
    daily = prices.pct_change().iloc[1:]
    yearly = periods_per_year(daily.index)
    assert analysis.figures.returns_by_method["empirical"]["N0"] == pytest.approx(
        daily["N0"].mean() * yearly
    )
    assert analysis.figures.portfolio_return == {}


def test_a_left_out_names_weight_goes_to_the_names_that_stay() -> None:
    prices = _priced(_noise(names=3, days=60))
    weights = {"N0": 0.5, "N1": 0.3, "N2": 0.1}

    analysis = _from_book(_book(prices, weights), "N2")

    assert analysis.figures is not None
    own = analysis.figures.returns_by_method["empirical"]
    assert analysis.figures.portfolio_return["empirical"] == pytest.approx(
        0.9 * (0.5 * own["N0"] + 0.3 * own["N1"]) / 0.8
    )


def test_under_20_shared_days_there_are_no_figures() -> None:
    analysis = _from_book(_book(_priced(_noise(names=2, days=19))))

    assert (analysis.period.days, analysis.figures) == (19, None)


def test_weights_that_leave_nothing_give_no_figures() -> None:
    prices = _priced(_noise(names=2, days=60))

    analysis = _from_book(_book(prices, {"N0": 1.0, "N1": 0.0}), "N0")

    assert analysis.figures is None
