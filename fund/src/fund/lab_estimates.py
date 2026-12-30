"""The EST screen's figures: each name's return and volatility under each method."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from fund.lab_types import RETURN_FAILURE, RISK_FAILURE, Estimates
from fund.schemas import MOMENT_ESTIMATOR_MAP, MomentsEstimator

if TYPE_CHECKING:
    from optimizer.moments import CovEstimatorType, MuEstimatorType

METHOD_FAILED = "Could not be computed from these days and names."

_log = logging.getLogger(__name__)

_Array = npt.NDArray[np.floating[Any]]


class _ReturnFigures(NamedTuple):
    by_name: _Array
    portfolio: float | None


class _RiskFigures(NamedTuple):
    by_name: _Array
    average_correlation: float | None
    portfolio: float | None


_Figures = TypeVar("_Figures", _ReturnFigures, _RiskFigures)


def _attempt(
    key: str, compute: Callable[[], _Figures], failed: dict[str, str]
) -> _Figures | None:
    """Compute one method's figures, or note that there are none."""
    try:
        figures = compute()
    # The library raises many kinds on data it cannot use, none worth showing.
    except Exception:
        _log.warning("estimates: %s could not be computed", key, exc_info=True)
    else:
        if all(np.isfinite(part).all() for part in figures if part is not None):
            return figures
    failed[key] = METHOD_FAILED
    return None


def _return_figures(
    returns: pd.DataFrame,
    method: MuEstimatorType,
    held: _Array | None,
    market_weights: pd.Series,
    periods: int,
) -> _ReturnFigures:
    from optimizer.moments import MomentEstimationConfig, build_mu_estimator

    config = MomentEstimationConfig(mu_estimator=method)
    estimator = build_mu_estimator(config, market_weights=market_weights)
    yearly = np.asarray(estimator.fit(returns).mu_) * periods
    return _ReturnFigures(yearly, None if held is None else float(held @ yearly))


def _average_correlation(covariance: _Array, volatility: _Array) -> float | None:
    if len(volatility) < 2:
        return None
    correlation = covariance / np.outer(volatility, volatility)
    return float(correlation[~np.eye(len(volatility), dtype=bool)].mean())


def _risk_figures(
    returns: pd.DataFrame,
    method: CovEstimatorType,
    held: _Array | None,
    periods: int,
) -> _RiskFigures:
    from optimizer.moments import MomentEstimationConfig, build_cov_estimator

    estimator = build_cov_estimator(MomentEstimationConfig(cov_estimator=method))
    covariance = np.asarray(estimator.fit(returns).covariance_) * periods
    # A figure that is not finite fails the method, so numpy need not warn of it.
    with np.errstate(divide="ignore", invalid="ignore"):
        volatility = np.sqrt(np.diag(covariance))
        average = _average_correlation(covariance, volatility)
        portfolio = None if held is None else float(np.sqrt(held @ covariance @ held))
    return _RiskFigures(volatility, average, portfolio)


def _fitted(
    returns: pd.DataFrame,
    weights: Mapping[str, float] | None,
    return_types: Sequence[MuEstimatorType],
    risk_types: Sequence[CovEstimatorType],
    periods: int,
) -> tuple[dict[str, _ReturnFigures], dict[str, _RiskFigures], dict[str, str]]:
    """Run every method, keeping the figures of those that could be computed."""
    held = (
        None
        if weights is None
        else np.array([weights.get(str(name), 0.0) for name in returns.columns])
    )
    market = pd.Series(1.0 if held is None else held, index=returns.columns)
    failed: dict[str, str] = {}
    by_return: dict[str, _ReturnFigures] = {}
    for mu in return_types:
        compute = partial(_return_figures, returns, mu, held, market, periods)
        if figures := _attempt(RETURN_FAILURE + mu.value, compute, failed):
            by_return[mu.value] = figures
    by_risk: dict[str, _RiskFigures] = {}
    for cov in risk_types:
        compute_risk = partial(_risk_figures, returns, cov, held, periods)
        if risk := _attempt(RISK_FAILURE + cov.value, compute_risk, failed):
            by_risk[cov.value] = risk
    return by_return, by_risk, failed


def _columns(
    names: tuple[str, ...], fitted: Mapping[str, _Figures]
) -> dict[str, dict[str, float]]:
    return {
        method: dict(zip(names, figures.by_name.tolist(), strict=True))
        for method, figures in fitted.items()
    }


def _portfolios(fitted: Mapping[str, _Figures]) -> dict[str, float]:
    return {
        method: figures.portfolio
        for method, figures in fitted.items()
        if figures.portfolio is not None
    }


def estimates(
    returns: pd.DataFrame,
    weights: Mapping[str, float] | None,
    *,
    return_methods: Sequence[str],
    risk_methods: Sequence[str],
    periods: int,
) -> Estimates:
    """Estimate each name's yearly return and volatility under each method.

    Every method runs with the library's default settings. One that cannot use these
    returns is reported in ``failed`` and leaves the others untouched.

    Args:
        returns: Linear daily returns, one column per name, without gaps, over two
            days or more. A name whose return never changes is reported in ``flat``
            and left out of every figure.
        weights: Each name's share of the portfolio, or ``None`` for a list, which
            then has no portfolio figures. What the shares lack to 1 is cash and
            earns nothing, as does the share of a name in ``flat``. A name without a
            share has none, and a share without a column is ignored. Equilibrium
            returns are worked from these shares scaled to 1, or from equal ones
            without ``weights``.
        return_methods: Values of ``RETURN_METHODS`` to compute.
        risk_methods: Values of ``RISK_METHODS`` to compute.
        periods: Trading days in a year, by which daily figures are annualised.

    Returns:
        The figures of the methods that could be computed.

    Raises:
        ValueError: A method is not one the library knows.
    """
    # Loads skfolio, which importing this module must not.
    from optimizer.moments import CovEstimatorType, MuEstimatorType

    return_types = [MuEstimatorType(method) for method in return_methods]
    risk_types = [CovEstimatorType(method) for method in risk_methods]
    moving = returns.nunique() > 1
    names = tuple(str(name) for name in returns.columns[moving])
    flat = tuple(str(name) for name in returns.columns[~moving])
    if not names:
        return Estimates({}, {}, {}, {}, {}, {}, names, flat)
    by_return, by_risk, failed = _fitted(
        returns.loc[:, moving], weights, return_types, risk_types, periods
    )
    return Estimates(
        returns_by_method=_columns(names, by_return),
        volatility_by_method=_columns(names, by_risk),
        average_correlation={
            method: figures.average_correlation
            for method, figures in by_risk.items()
            if figures.average_correlation is not None
        },
        portfolio_return=_portfolios(by_return),
        portfolio_volatility=_portfolios(by_risk),
        failed=failed,
        names=names,
        flat=flat,
    )


def candidate_marks(candidate_method: str | None) -> tuple[str, str, bool]:
    """Name the methods to mark as the ones behind the candidates.

    Args:
        candidate_method: The moment estimator recorded for a run's candidates, as in
            ``LabBook.candidate_method``.

    Returns:
        The return method, the risk method, and whether they are the default rather
        than the run's own choice, which is so when nothing usable is recorded.
    """
    try:
        recorded = MomentsEstimator(candidate_method)
    except ValueError:
        return (*MOMENT_ESTIMATOR_MAP[MomentsEstimator.LEDOIT_WOLF], True)
    return (*MOMENT_ESTIMATOR_MAP[recorded], False)


__all__ = ["METHOD_FAILED", "candidate_marks", "estimates"]
