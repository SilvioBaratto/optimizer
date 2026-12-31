"""What typed views do to each name's return and risk.

``apply_views`` gives the figures the VIEWS screen shows; ``viewed_prior`` gives the
same figures with the prior estimator an optimiser row is fitted with.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from fund.lab_estimates import candidate_marks
from fund.lab_types import (
    TAIL_CONFIDENCE,
    Relation,
    View,
    ViewKind,
    ViewMethod,
    ViewRefusal,
    ViewResult,
    ViewStart,
    YearFigures,
    black_litterman_allows,
)
from fund.lab_view_figures import (
    TOLERANCES,
    History,
    Loadings,
    is_beyond,
    is_certain,
    library_frame,
    miss,
    place,
    with_a_second_column,
)

if TYPE_CHECKING:
    from optimizer.moments import MomentEstimationConfig
    from optimizer.views import EntropyPoolingConfig
    from skfolio.prior import BasePrior

_log = logging.getLogger(__name__)

_Array = npt.NDArray[np.floating[Any]]
# Each name's yearly return and the yearly covariance.
_Moments = tuple[_Array, _Array]

_OPERATORS = MappingProxyType(
    {Relation.IS: "==", Relation.AT_LEAST: ">=", Relation.AT_MOST: "<="}
)
# The library's default solver, then its slower one: the first gives up on, or misses,
# about one view in twenty that holds.
_SOLVERS = ("TNC", "CLARABEL")
# On fewer days there is no spread left: a solver can put all the weight on one day
# and pass rounding noise off as the figure asked for.
_MIN_EFFECTIVE_DAYS = 2.0


@dataclass(frozen=True, eq=False)
class _Case:
    """The names that move, their days counting the same, and the views on them."""

    names: tuple[str, ...]
    history: History
    held: _Array | None
    views: tuple[View, ...]
    placed: Mapping[int, Loadings]


@dataclass(frozen=True, eq=False)
class _Applied:
    """What applying the views gave: the moments with them, or why there are none."""

    before: _Moments | None
    viewed: Mapping[int, tuple[float, float | None]] = field(default_factory=dict)
    after: _Moments | None = None
    effective_days: float | None = None
    unmet: tuple[int, ...] = ()
    refusal: ViewRefusal | None = None
    # The library's prior that gave ``after``; ``None`` when the days count the same.
    model: BasePrior | None = None

    def is_finite(self) -> bool:
        pairs = self.viewed.values()
        figures = [figure for pair in pairs for figure in pair if figure is not None]
        moments = (*(self.before or ()), *(self.after or ()))
        return all(np.isfinite(part).all() for part in (figures, *moments))


@dataclass(frozen=True, eq=False)
class ViewedPrior:
    """Typed views ready to be the estimates of an optimiser.

    Attributes:
        names: The names that move, in the order of the columns ``prior`` accepts.
        prior: An unfitted prior estimator that gives the figures of ``result.after``;
            ``None`` when the views were refused or no name moves.
        result: What applying the views gave, as ``apply_views`` reports it.
    """

    names: tuple[str, ...]
    prior: BasePrior | None
    result: ViewResult


def apply_views(
    returns: pd.DataFrame,
    views: Sequence[View],
    *,
    method: ViewMethod,
    start: ViewStart,
    sectors: Mapping[str, str],
    weights: Mapping[str, float] | None,
    candidate_method: str | None,
    periods: int,
) -> ViewResult:
    """Apply typed views to a history and report what they do to each name.

    Entropy pooling re-weights the days until the views hold, starting from every
    day counting the same, and checks each view on the result. Black-Litterman
    moves a starting estimate part of the way towards the views. A name whose
    return never changes is left out, and views on it are inactive.

    Args:
        returns: Linear daily returns, one column per name, without gaps, over two
            days or more.
        views: The views typed; positions in the result refer to this order.
        method: How to apply them.
        start: What Black-Litterman starts from; entropy pooling ignores it.
        sectors: Sector of each ticker that has one.
        weights: Each name's share of the portfolio, or ``None`` for a list, which
            then has no portfolio figures. What the shares lack to 1 is cash.
            Equilibrium returns are worked from these shares, or from equal ones
            without ``weights``.
        candidate_method: The moment estimator recorded for a run's candidates, as
            in ``LabBook.candidate_method``; decides Black-Litterman's estimates.
        periods: Trading days in a year, by which daily figures are annualised.

    Returns:
        The figures before and after, or ``before`` with the reason for having no
        ``after``. A library failure is a refusal, never an exception.
    """
    case = _case(returns, views, sectors=sectors, weights=weights, periods=periods)
    return _result(case, _applied(case, method, start, candidate_method))


def viewed_prior(
    returns: pd.DataFrame,
    views: Sequence[View],
    *,
    method: ViewMethod,
    start: ViewStart,
    sectors: Mapping[str, str],
    weights: Mapping[str, float] | None,
    candidate_method: str | None,
    periods: int,
) -> ViewedPrior:
    """Apply typed views to a history, for an optimiser to be fitted with them.

    Fit the optimiser on ``returns[list(names)]``: its prior refuses other columns. A
    name whose return never changes is in neither.

    Args:
        returns: As for ``apply_views``.
        views: The views typed.
        method: How to apply them.
        start: What Black-Litterman starts from; entropy pooling ignores it.
        sectors: Sector of each ticker that has one.
        weights: Each name's share of the portfolio, or ``None`` for a list.
        candidate_method: The moment estimator recorded for a run's candidates.
        periods: Trading days in a year, by which daily figures are annualised.

    Returns:
        The figures ``apply_views`` gives and the prior that reproduces those with the
        views applied, solved as the views were when they were checked. A library
        failure is a refusal without a prior, never an exception.
    """
    case = _case(returns, views, sectors=sectors, weights=weights, periods=periods)
    applied = _applied(case, method, start, candidate_method)
    prior = None
    if applied.refusal is None and case.names:
        # Loads skfolio, which importing this module must not.
        from fund.lab_view_prior import ViewsPrior

        pooled = method is ViewMethod.ENTROPY_POOLING
        prior = ViewsPrior(applied.model, case.names, from_day_weights=pooled)
    return ViewedPrior(case.names, prior, _result(case, applied))


def _case(
    returns: pd.DataFrame,
    views: Sequence[View],
    *,
    sectors: Mapping[str, str],
    weights: Mapping[str, float] | None,
    periods: int,
) -> _Case:
    moving = returns.nunique() > 1
    names = tuple(str(name) for name in returns.columns[moving])
    values = returns.loc[:, moving].to_numpy(dtype=float)
    held = None if weights is None else np.array([weights.get(n, 0.0) for n in names])
    return _Case(
        names,
        History(values, np.full(len(values), 1.0 / len(values)), periods),
        held,
        tuple(views),
        place(views, names, sectors),
    )


def _applied(
    case: _Case, method: ViewMethod, start: ViewStart, candidate_method: str | None
) -> _Applied:
    if method is ViewMethod.BLACK_LITTERMAN:
        return _black_litterman(case, start, candidate_method)
    return _entropy_pooling(case)


def _guarded(step: str, solve: Callable[[], _Applied], unsolved: _Applied) -> _Applied:
    """Run a step of the library, falling back to ``unsolved`` as a failure."""
    try:
        applied = solve()
    # The library raises many kinds on data it cannot use, none worth showing.
    except Exception:
        _log.warning("views: %s could not be computed", step, exc_info=True)
    else:
        if applied.is_finite():
            return applied
        _log.warning("views: %s gave figures that are not finite", step)
    return replace(unsolved, refusal=ViewRefusal.FAILED)


def _target(view: View, current: float) -> float:
    return view.value * current if view.times_current else view.value


def _entropy_pooling(case: _Case) -> _Applied:
    current = {
        index: case.history.readings(case.views[index].kind, loadings)[0]
        for index, loadings in case.placed.items()
    }
    unsolved = _Applied(
        case.history.moments(), {index: (now, None) for index, now in current.items()}
    )
    targets = {index: _target(case.views[index], now) for index, now in current.items()}
    return _guarded(
        "entropy pooling", lambda: _pooled(case, unsolved, targets), unsolved
    )


def _kinds(case: _Case, positions: Iterable[int]) -> str:
    """Name what some views are about, for the log: no names, no figures."""
    return ", ".join(sorted({case.views[index].kind.value for index in positions}))


def _pooled(case: _Case, unsolved: _Applied, targets: Mapping[int, float]) -> _Applied:
    if not np.isfinite(list(targets.values())).all():
        _log.warning(
            "views: a target of the %s views is not finite", _kinds(case, targets)
        )
        return replace(unsolved, refusal=ViewRefusal.FAILED)
    bounds = {
        index: (
            case.views[index].relation,
            target,
            case.history.reach(case.views[index].kind, case.placed[index]),
        )
        for index, target in targets.items()
    }
    beyond = tuple(index for index, bound in bounds.items() if is_beyond(*bound))
    if beyond:
        return replace(unsolved, unmet=beyond, refusal=ViewRefusal.BEYOND_HISTORY)
    clashing = _clashing_shortfalls(case, targets)
    if clashing:
        return replace(unsolved, unmet=clashing, refusal=ViewRefusal.CANNOT_HOLD)
    # What holds under any weighting is not sent: the library raises on some.
    sent = tuple(index for index, bound in bounds.items() if not is_certain(*bound))
    return _solved(case, unsolved, targets, sent)


def _solved(
    case: _Case,
    unsolved: _Applied,
    targets: Mapping[int, float],
    sent: Sequence[int],
) -> _Applied:
    """Try the solvers in turn until every view holds on the weights found."""
    outcome = replace(unsolved, unmet=tuple(sent), refusal=ViewRefusal.CANNOT_HOLD)
    for solver in _SOLVERS:
        solved = _reweighted(case, targets, sent, solver)
        if solved is None:
            continue
        outcome = _checked(case, unsolved, targets, *solved)
        if outcome.refusal is None:
            break
        _log_solver_failure(solver, "missed", _kinds(case, outcome.unmet))
    return outcome


def _log_solver_failure(
    solver: str, failure: str, kinds: str, *, with_error: bool = False
) -> None:
    """Log that one solver did not meet the views."""
    # A solver that a later one makes up for is routine; the last one failing is what
    # leaves the user without figures.
    level = logging.WARNING if solver == _SOLVERS[-1] else logging.INFO
    _log.log(
        level,
        "views: solver %s %s the %s views",
        solver,
        failure,
        kinds,
        exc_info=with_error,
    )


def _clashing_shortfalls(case: _Case, targets: Mapping[int, float]) -> tuple[int, ...]:
    """Find shortfall views that state two figures for one name.

    The library cannot take two shortfall views of a name, even to find no solution.
    """
    by_name: dict[Loadings, list[int]] = {}
    for index, loadings in case.placed.items():
        if case.views[index].kind is ViewKind.SHORTFALL:
            by_name.setdefault(loadings, []).append(index)
    clashing = [
        index
        for group in by_name.values()
        if len({targets[index] for index in group}) > 1
        for index in group
    ]
    return tuple(sorted(clashing))


def _reweighted(
    case: _Case, targets: Mapping[int, float], sent: Sequence[int], solver: str
) -> tuple[History, float, BasePrior | None] | None:
    """Give the days the weights that meet the views sent, if any can be found."""
    if not sent:
        return case.history, float(len(case.history.weights)), None
    # Loads skfolio, which importing this module must not.
    from optimizer.views import build_entropy_pooling
    from skfolio.exceptions import SolverError

    model = build_entropy_pooling(_pooling_config(case, targets, sent, solver))
    try:
        model.fit(library_frame(with_a_second_column(case.history.returns)))
    except SolverError:
        _log_solver_failure(
            solver, "could not meet", _kinds(case, sent), with_error=True
        )
        return None
    weights = np.asarray(model.return_distribution_.sample_weight, dtype=float)
    effective_days = float(model.effective_number_of_scenarios_)
    if effective_days < _MIN_EFFECTIVE_DAYS:
        _log_solver_failure(solver, "left too few days for", _kinds(case, sent))
        return None
    return replace(case.history, weights=weights), effective_days, model


def _pooling_config(
    case: _Case, targets: Mapping[int, float], sent: Sequence[int], solver: str
) -> EntropyPoolingConfig:
    from optimizer.views import EntropyPoolingConfig

    written: dict[ViewKind, dict[str, None]] = {kind: {} for kind in ViewKind}
    # The library pairs shortfall views with names in column order, not as written.
    for index in sorted(sent, key=lambda at: case.placed[at]):
        view = case.views[index]
        bound = _daily(view.kind, targets[index], case.history.periods)
        written[view.kind][_expression(view, case.placed[index], bound)] = None

    def written_views_of(kind: ViewKind) -> tuple[str, ...] | None:
        return tuple(written[kind]) or None

    return EntropyPoolingConfig(
        mean_views=written_views_of(ViewKind.RETURN),
        variance_views=written_views_of(ViewKind.VOLATILITY),
        correlation_views=written_views_of(ViewKind.CORRELATION),
        skew_views=written_views_of(ViewKind.SKEW),
        kurtosis_views=written_views_of(ViewKind.KURTOSIS),
        value_at_risk_views=written_views_of(ViewKind.VALUE_AT_RISK),
        cvar_views=written_views_of(ViewKind.SHORTFALL),
        value_at_risk_beta=TAIL_CONFIDENCE,
        cvar_beta=TAIL_CONFIDENCE,
        solver=solver,
    )


def _daily(kind: ViewKind, figure: float, periods: int) -> float:
    """Turn a view's figure into the units the library reads off daily returns."""
    if kind is ViewKind.RETURN:
        return float(figure) / periods
    if kind is ViewKind.VOLATILITY:
        return float(figure) ** 2 / periods
    return float(figure)


def _expression(view: View, loadings: Loadings, bound: float) -> str:
    """Write a view for the library, naming columns by ``library_frame``'s labels."""
    if view.kind is ViewKind.CORRELATION:
        left = "({}, {})".format(*(f"a{column}" for column, _ in loadings))
    elif view.kind is ViewKind.RETURN:
        left = " + ".join(f"{load!r}*a{column}" for column, load in loadings)
    else:
        left = f"a{loadings[0][0]}"
    return f"{left} {_OPERATORS[view.relation]} {bound!r}"


def _checked(
    case: _Case,
    unsolved: _Applied,
    targets: Mapping[int, float],
    history: History,
    effective_days: float,
    model: BasePrior | None,
) -> _Applied:
    """Measure every view on the new weights: the library can claim one it missed."""
    viewed: dict[int, tuple[float, float | None]] = {}
    unmet: list[int] = []
    for index, loadings in case.placed.items():
        view = case.views[index]
        readings = history.readings(view.kind, loadings)
        figure, missed_by = _nearest(view.relation, readings, targets[index])
        viewed[index] = (unsolved.viewed[index][0], figure)
        if missed_by > TOLERANCES[view.kind]:
            unmet.append(index)
    if unmet:
        return replace(unsolved, unmet=tuple(unmet), refusal=ViewRefusal.CANNOT_HOLD)
    return replace(
        unsolved,
        viewed=viewed,
        after=history.moments(),
        effective_days=effective_days,
        model=model,
    )


def _nearest(
    relation: Relation, readings: Sequence[float], target: float
) -> tuple[float, float]:
    """Pick the reading closest to the view, the first of equals, and its miss."""
    figure = min(readings, key=lambda reading: miss(relation, reading, target))
    return figure, miss(relation, figure, target)


def _black_litterman(
    case: _Case, start: ViewStart, candidate_method: str | None
) -> _Applied:
    if not case.names:
        return _Applied(case.history.moments(), after=case.history.moments())
    config = _starting_config(start, candidate_method)
    market = pd.Series(
        1.0 if case.held is None else case.held,
        index=library_frame(case.history.returns).columns,
    )
    started = _guarded(
        "the Black-Litterman start",
        lambda: _estimated(case, config, market),
        _Applied(None),
    )
    before = started.before
    if before is None:
        return started
    current = {
        index: _blended_return(before[0], loadings)
        for index, loadings in case.placed.items()
        if case.views[index].kind is ViewKind.RETURN
    }
    viewed = {index: (now, None) for index, now in current.items()}
    unsolved = replace(started, viewed=viewed)
    if not black_litterman_allows([case.views[index] for index in case.placed]):
        return replace(unsolved, refusal=ViewRefusal.NEEDS_ENTROPY_POOLING)
    return _guarded(
        "the Black-Litterman views",
        lambda: _posterior(case, unsolved, before, current, config, market),
        unsolved,
    )


def _estimated(
    case: _Case, config: MomentEstimationConfig, market: pd.Series
) -> _Applied:
    """Fit the estimate Black-Litterman starts from."""
    # Loads skfolio, which importing this module must not.
    from optimizer.moments import build_prior

    prior = build_prior(config, market_weights=market)
    return _Applied(_fitted_moments(prior, case), model=prior)


def _starting_config(
    start: ViewStart, candidate_method: str | None
) -> MomentEstimationConfig:
    from optimizer.moments import (
        CovEstimatorType,
        MomentEstimationConfig,
        MuEstimatorType,
    )

    expected, risk, _ = candidate_marks(candidate_method)
    if start is ViewStart.EQUILIBRIUM:
        expected = MuEstimatorType.EQUILIBRIUM.value
    return MomentEstimationConfig(
        mu_estimator=MuEstimatorType(expected), cov_estimator=CovEstimatorType(risk)
    )


def _fitted_moments(prior: Any, case: _Case) -> _Moments:
    distribution = prior.fit(library_frame(case.history.returns)).return_distribution_
    periods = case.history.periods
    return (
        np.asarray(distribution.mu) * periods,
        np.asarray(distribution.covariance) * periods,
    )


def _blended_return(mean: _Array, loadings: Loadings) -> float:
    return float(sum(load * mean[column] for column, load in loadings))


def _posterior(
    case: _Case,
    unsolved: _Applied,
    before: _Moments,
    current: Mapping[int, float],
    config: MomentEstimationConfig,
    market: pd.Series,
) -> _Applied:
    """Move the starting estimate towards the views, each a return that is."""
    from optimizer.views import BlackLittermanConfig, build_black_litterman

    written = tuple(
        _expression(
            case.views[index],
            case.placed[index],
            _daily(
                ViewKind.RETURN,
                _target(case.views[index], now),
                case.history.periods,
            ),
        )
        for index, now in current.items()
        # A view of names against themselves has nothing to move.
        if case.placed[index]
    )
    after, model = before, unsolved.model
    if written:
        model = build_black_litterman(
            BlackLittermanConfig(views=written, prior_config=config),
            market_weights=market,
        )
        after = _fitted_moments(model, case)
    viewed = {
        index: (now, _blended_return(after[0], case.placed[index]))
        for index, now in current.items()
    }
    return replace(unsolved, viewed=viewed, after=after, model=model)


def _result(case: _Case, applied: _Applied) -> ViewResult:
    positions = range(len(case.views))
    return ViewResult(
        before={} if applied.before is None else _by_name(case.names, applied.before),
        after=None if applied.after is None else _by_name(case.names, applied.after),
        viewed=tuple(applied.viewed.get(at, (None, None)) for at in positions),
        portfolio_before=_portfolio(case.held, applied.before),
        portfolio_after=_portfolio(case.held, applied.after),
        effective_days=applied.effective_days,
        unmet=applied.unmet,
        inactive=tuple(at for at in positions if at not in case.placed),
        refusal=applied.refusal,
    )


def _by_name(names: Sequence[str], moments: _Moments) -> dict[str, YearFigures]:
    mean, covariance = moments
    return {
        name: YearFigures(float(expected), math.sqrt(variance))
        for name, expected, variance in zip(
            names, mean, np.diag(covariance), strict=True
        )
    }


def _portfolio(held: _Array | None, moments: _Moments | None) -> YearFigures | None:
    if held is None or moments is None or not held.size:
        return None
    mean, covariance = moments
    # Rounding can leave a variance just under zero.
    variance = max(float(held @ covariance @ held), 0.0)
    return YearFigures(float(held @ mean), math.sqrt(variance))


__all__ = ["ViewedPrior", "apply_views", "black_litterman_allows", "viewed_prior"]
