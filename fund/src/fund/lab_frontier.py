"""Compute the efficient frontier of a source's names under the frontier's limits.

Each portfolio of a curve is a mean-risk row of the optimiser screen, so it gets that
row's estimates, limits, solver and floor handling (``fund.lab_optimise``). Every point
is measured the same way, on history (``history_point``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from optimizer.optimization import (
    MeanRiskConfig,
    ObjectiveFunctionType,
    build_mean_risk,
)
from skfolio import Portfolio

from fund.analysis_types import MIN_SHARED_DAYS
from fund.lab_opt_figures import first_days, history_reason
from fund.lab_optimise import OptInputs, named_weights, prepare_row
from fund.lab_optimise_kwargs import binding_most_names
from fund.lab_optimise_models import RowSetup, mean_risk_parts
from fund.lab_optimise_reasons import failure_reason
from fund.opt_rules import profile_values
from fund.opt_types import (
    RISK_MEASURES,
    Curve,
    CurveKind,
    CurvePoint,
    FrontierChoice,
    Optimiser,
    OptRow,
    held_out_days,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["curve", "history_point"]

logger = logging.getLogger(__name__)

# The least-risk portfolio and one for each of the targets above its expected return.
_MOST_POINTS = 20
# Expected returns this close are one target, and weights this close one portfolio.
_SAME_EXPECTED_RETURN = 1e-9
_SAME_WEIGHTS = 1e-4
_SUBJECT = "the frontier"
_NO_NAME_GAINS = "No name is expected to gain, so there is no frontier."
_TOO_FEW_KEPT_BACK = (
    f"Fewer than {MIN_SHARED_DAYS} days are kept back to measure it on."
)
_MOST_NAMES_NOTE = (
    "Each most-names solve has a time limit, so a portfolio may not be the best."
)
_METHOD_KEYS = ("returns_method", "risk_method")
# The expected return and risk method of each curve drawn by estimate.
_METHODS_BY_KIND: Mapping[CurveKind, tuple[str, str]] = MappingProxyType(
    {
        CurveKind.SAMPLE: ("empirical", "empirical"),
        CurveKind.LEDOIT_WOLF: ("empirical", "ledoit_wolf"),
        CurveKind.EW: ("ew", "ew"),
    }
)
# The measures drawn as a volatility a year, by the figure that says it. Any other is
# drawn as the library measures it: a drawdown over the period, the rest a day.
_YEARLY_FIGURES: Mapping[str, str] = MappingProxyType(
    {
        "variance": "annualized_standard_deviation",
        "standard_deviation": "annualized_standard_deviation",
        "semi_variance": "annualized_semi_deviation",
        "semi_deviation": "annualized_semi_deviation",
    }
)


def curve(kind: CurveKind, inputs: OptInputs, choice: FrontierChoice) -> Curve:
    """Compute one curve of the frontier screen.

    The first portfolio is the least risky one the limits allow; the others have the
    least risk at each of up to 19 evenly spaced expected returns, up to the highest.

    Args:
        kind: Which curve. ``WITHOUT_LIMITS`` is long only and fully invested, whatever
            the profile and ``choice`` limit; ``SAMPLE``, ``LEDOIT_WOLF`` and ``EW``
            replace the profile's estimates; ``HELD_OUT`` is fitted on the first three
            quarters of the days and measured on the last.
        inputs: The source's returns and what its portfolio's profile sets.
        choice: The risk measure and the limits changed from the profile's. The name
            limits the screen puts on a measure are not checked here.

    Returns:
        The curve's points in the order to draw them, or why it has none. Never raises:
        the cause of a failure is logged and the reason names the limits.
    """
    try:
        return _computed(kind, inputs, choice)
    except Exception:
        # The screen computes curves on a worker, where a raised error loses the curve.
        logger.warning("the %s curve could not be computed", kind, exc_info=True)
        return Curve(kind, (), failure_reason({}, _SUBJECT))


def history_point(
    returns: pd.DataFrame, weights: Mapping[str, float], measure: str, periods: int
) -> tuple[float, float]:
    """Measure weights held constant over ``returns``, as every point is drawn.

    Args:
        returns: Daily linear returns without gaps, one column per name.
        weights: Weight of each name held, at least one, every one a column of
            ``returns``. What they leave of 1 is cash earning nothing.
        measure: A value of ``RISK_MEASURES``.
        periods: Bars of ``returns`` in a year.

    Returns:
        The average return a year and the risk: a volatility a year for variance,
        standard deviation and the semi forms, which count what falls below the mean;
        a drawdown measure over the whole period, compounded; any other a day. Tail
        levels are 95%.

    Raises:
        KeyError: A weight has no column in ``returns``.
        ValueError: ``measure`` is not a risk measure.
    """
    if measure not in RISK_MEASURES:
        raise ValueError(f"{measure!r} is not a risk measure")
    portfolio = Portfolio(
        returns[list(weights)],
        list(weights.values()),
        annualization_factor=periods,
        # Left to its default skfolio sums returns into drawdowns; every other screen
        # compounds them.
        compounded=True,
    )
    risk = getattr(portfolio, _YEARLY_FIGURES.get(measure, measure))
    return float(portfolio.annualized_mean), float(risk)


def _computed(kind: CurveKind, inputs: OptInputs, choice: FrontierChoice) -> Curve:
    split = _fitted_and_measured(kind, inputs)
    if isinstance(split, str):
        return Curve(kind, (), split)
    fitted, measured = split
    setup = history_reason(fitted) or _prepared(kind, fitted, choice)
    if isinstance(setup, str):
        return Curve(kind, (), setup)
    try:
        solved, missed = _solved(setup)
    except Exception:
        logger.warning("the %s curve could not be solved", kind, exc_info=True)
        return Curve(kind, (), failure_reason(setup.values, _SUBJECT))
    if not solved:
        return Curve(kind, (), _NO_NAME_GAINS)
    if missed:
        logger.warning("the %s curve has no portfolio for %d targets", kind, missed)
    points = tuple(
        _point(weights, setup, measured, choice.risk_measure) for weights in solved
    )
    return Curve(kind, points, notes=_notes(setup, missed))


def _fitted_and_measured(
    kind: CurveKind, inputs: OptInputs
) -> tuple[OptInputs, pd.DataFrame] | str:
    """Return what a curve is fitted on and the returns it is measured on."""
    if kind is not CurveKind.HELD_OUT:
        return inputs, inputs.returns
    days = len(inputs.returns)
    kept_back = held_out_days(days)
    if kept_back < MIN_SHARED_DAYS:
        return _TOO_FEW_KEPT_BACK
    return first_days(inputs, days - kept_back), inputs.returns.iloc[-kept_back:]


def _prepared(
    kind: CurveKind, inputs: OptInputs, choice: FrontierChoice
) -> RowSetup | str:
    """Return a curve as a mean-risk row ready to be solved, or why it cannot be."""
    profile = profile_values(inputs.constraint_set)
    estimates = {key: profile[key] for key in _METHOD_KEYS if key in profile}
    if methods := _METHODS_BY_KIND.get(kind):
        estimates = dict(zip(_METHOD_KEYS, methods, strict=True))
    limits = dict(choice.limits)
    if kind is CurveKind.WITHOUT_LIMITS:
        inputs, limits = replace(inputs, constraint_set=None), {}
    settings = (
        # Only which estimates act is read from this: each solve sets its own
        # objective. Maximum ratio reads the expected returns and the risk, as the
        # frontier does, where minimum risk would drop the expected returns.
        ("objective", ObjectiveFunctionType.MAXIMIZE_RATIO.value),
        ("risk_measure", choice.risk_measure),
        *estimates.items(),
        *limits.items(),
    )
    return prepare_row(OptRow(Optimiser.MEAN_RISK, _SUBJECT, settings), inputs)


def _solved(setup: RowSetup) -> tuple[list[np.ndarray], int]:
    """Return the weights of each portfolio, the least risky first, and the lost ones.

    The second value counts the targets the solver found no portfolio for. The list is
    empty when no name is expected to gain. The library's own frontier is not used: it
    does not start at the least risk.
    """
    config, arguments = mean_risk_parts(setup)

    def fit(changed: MeanRiskConfig, **targets: Any) -> Any:
        model = build_mean_risk(changed, **arguments, **targets)
        return model.fit(setup.inputs.returns)

    least = replace(config, objective=ObjectiveFunctionType.MINIMIZE_RISK)
    low = fit(least)
    if not np.any(low.prior_estimator_.return_distribution_.mu > 0.0):
        return [], 0
    high = fit(replace(config, objective=ObjectiveFunctionType.MAXIMIZE_RETURN))
    bottom = low.problem_values_["expected_return"]
    top = high.problem_values_["expected_return"]
    if top - bottom <= _SAME_EXPECTED_RETURN:
        return [low.weights_], 0
    targets = np.linspace(bottom, top, _MOST_POINTS)[1:]
    sweep = fit(replace(least, raise_on_failure=False), min_return=targets)
    found = _found(sweep.weights_)
    return _distinct(low.weights_, found), len(targets) - len(found)


def _found(swept: np.ndarray | None) -> list[np.ndarray]:
    """Return the portfolios of the targets a sweep solved.

    skfolio gives ``None`` when every target failed, one row for a single target, and
    otherwise has a row of NaN for each target that failed.
    """
    rows = [] if swept is None else np.atleast_2d(swept)
    return [row for row in rows if np.all(np.isfinite(row))]


def _distinct(first: np.ndarray, rest: list[np.ndarray]) -> list[np.ndarray]:
    """Keep each portfolio that differs from the one kept before it."""
    kept = [first]
    for weights in rest:
        if np.max(np.abs(weights - kept[-1])) > _SAME_WEIGHTS:
            kept.append(weights)
    return kept


def _point(
    weights: np.ndarray, setup: RowSetup, measured: pd.DataFrame, measure: str
) -> CurvePoint:
    named = named_weights(weights, setup)
    periods = setup.inputs.periods
    return CurvePoint(named, *history_point(measured, named, measure, periods))


def _notes(setup: RowSetup, missed: int) -> tuple[str, ...]:
    notes = setup.notes
    if binding_most_names(setup.values, setup.inputs.returns.shape[1]) is not None:
        notes += (_MOST_NAMES_NOTE,)
    if missed:
        targets = _MOST_POINTS - 1
        notes += (
            f"The solver found no portfolio for {missed} of the {targets} target "
            "returns.",
        )
    return notes
