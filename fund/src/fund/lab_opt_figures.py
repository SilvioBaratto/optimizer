"""Measure what a row of the optimiser screen gives, and name the limits it breaks.

Every figure is ``PORT``'s, of weights held constant (``fund.analysis_measures``), so
the two screens agree. A row is fitted twice: on every day, and on the first three
quarters alone, whose weights are then measured on the last quarter.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast

from fund.analysis_measures import behaviour_figures, risk_figures
from fund.analysis_types import MIN_SHARED_DAYS, RiskMeasureName, RollingFigure
from fund.lab_optimise import OptInputs, fit_row
from fund.lab_optimise_reasons import percent, thin_reason
from fund.opt_rules import profile_values
from fund.opt_types import (
    HELD_FROM,
    Figures,
    OptRow,
    RowFit,
    RowResult,
    held_out_days,
)

if TYPE_CHECKING:
    import pandas as pd

__all__ = ["first_days", "held_out_days", "history_reason", "now_result", "row_result"]

logger = logging.getLogger(__name__)

_NO_DAYS = "No shared days of prices to fit on."
_NOTHING_HELD = "Nothing is held in these names."
_TOO_FEW_DAYS = f"Fewer than {MIN_SHARED_DAYS} shared days, so no figures."
_NOT_MEASURED = "The figures could not be computed."
# A weight this close past a limit is the solver's rounding, not a broken limit.
_TOLERANCE = 1e-6
# Names a breach spells out before it only counts the rest.
_NAMED = 3


def row_result(row: OptRow, inputs: OptInputs, *, barred: frozenset[str]) -> RowResult:
    """Fit a row, measure it on its fitted and held-out days and check the limits.

    Args:
        row: The row.
        inputs: The source's returns and what its portfolio's profile sets.
        barred: Names the mandate bars. They stay in the fit; holding one is a breach.

    Returns:
        The row's weights and figures, or why it has none. The held-out figures are
        ``None`` under ``MIN_SHARED_DAYS`` held-out days, and also, with a note, when
        the earlier days give no weights. Never raises: the cause of a failure is
        logged and the line says in its reason that it has no figures.
    """
    try:
        return _row_line(row, inputs, barred)
    except Exception:
        # The screen computes rows on a worker, where a raised error loses the line.
        logger.warning("row %r could not be measured", row.label, exc_info=True)
        return _unsolved(row, RowFit(None, _NOT_MEASURED))


def now_result(
    weights: Mapping[str, float], inputs: OptInputs, *, barred: frozenset[str]
) -> RowResult:
    """Measure the source's own weights, as the ``now`` line.

    Args:
        weights: The source's weights, every name a column of ``inputs.returns``.
            What they leave of 1 is cash earning nothing.
        inputs: The source's returns and what its portfolio's profile sets.
        barred: Names the mandate bars; holding one is a breach.

    Returns:
        The line, whose held-out figures are the same weights over the last quarter.
        With nothing held, or under ``MIN_SHARED_DAYS`` days, it has no figures and
        says why. Never raises, as :func:`row_result`.
    """
    try:
        return _now_line(weights, inputs, barred)
    except Exception:
        logger.warning("the source's weights could not be measured", exc_info=True)
        return _unsolved(None, RowFit(None, _NOT_MEASURED))


def _row_line(row: OptRow, inputs: OptInputs, barred: frozenset[str]) -> RowResult:
    fit = _fit(row, inputs)
    if fit.weights is None:
        return _unsolved(row, fit)
    held_out, why = _held_out(row, inputs)
    line = _weighed(row, fit.weights, inputs, barred)
    line = _measured(line, fit.weights, inputs)
    return replace(line, held_out=held_out, notes=(*fit.notes, *why))


def _now_line(
    weights: Mapping[str, float], inputs: OptInputs, barred: frozenset[str]
) -> RowResult:
    line = _weighed(None, weights, inputs, barred)
    if not line.names:
        return replace(line, breaches=(), reason=_NOTHING_HELD)
    if len(inputs.returns) < MIN_SHARED_DAYS:
        return replace(line, reason=_TOO_FEW_DAYS)
    line = _measured(line, weights, inputs)
    return replace(line, held_out=_over_last_quarter(weights, inputs))


def history_reason(inputs: OptInputs) -> str | None:
    """Say why the history is less deep than a run needs to fit on.

    Args:
        inputs: The returns to fit on and the prices behind them.

    Returns:
        The reason in one line; ``None`` when the history is deep enough.
    """
    returns = inputs.returns
    if returns.empty:
        return _NO_DAYS
    priced = returns if inputs.prices is None else inputs.prices[returns.columns]
    return thin_reason(priced, returns)


def _fit(row: OptRow, inputs: OptInputs) -> RowFit:
    """Fit the row when its history is as deep as a run would need."""
    reason = history_reason(inputs)
    return fit_row(row, inputs) if reason is None else RowFit(None, reason)


def _held_out(row: OptRow, inputs: OptInputs) -> tuple[Figures | None, tuple[str, ...]]:
    """Return the held-out figures, or a note on why the earlier days give none."""
    days = len(inputs.returns)
    kept_back = held_out_days(days)
    if kept_back < MIN_SHARED_DAYS:
        return None, ()
    fit = _fit(row, first_days(inputs, days - kept_back))
    if fit.weights is None:
        return None, (f"No held-out figures: {fit.reason}",)
    return _over_last_quarter(fit.weights, inputs), ()


def first_days(inputs: OptInputs, days: int) -> OptInputs:
    """Cut the inputs to their first days, so that a fit sees nothing later.

    Args:
        inputs: The whole period.
        days: How many days of returns to keep, at least one.

    Returns:
        The inputs with returns, benchmark and prices up to the last day kept.
    """
    returns = inputs.returns.iloc[:days]
    last = returns.index[-1]
    benchmark, prices = inputs.benchmark, inputs.prices
    return replace(
        inputs,
        returns=returns,
        benchmark=None if benchmark is None else benchmark.loc[:last],
        prices=None if prices is None else prices.loc[:last],
    )


def _over_last_quarter(
    weights: Mapping[str, float], inputs: OptInputs
) -> Figures | None:
    days = held_out_days(len(inputs.returns))
    if days < MIN_SHARED_DAYS:
        return None
    return _figures(inputs.returns.iloc[-days:], _positive(weights), inputs.periods)


def _figures(
    returns: pd.DataFrame, weights: Mapping[str, float], periods: int
) -> Figures:
    behaviour = behaviour_figures(
        returns, weights, None, rolling=RollingFigure.VOLATILITY, periods=periods
    )
    return Figures(behaviour.annual_return, behaviour.volatility, behaviour.sharpe)


def _positive(weights: Mapping[str, float]) -> dict[str, float]:
    """Return every weight that moves the figures, traces included."""
    return {name: weight for name, weight in weights.items() if weight > 0.0}


def _held(weights: Mapping[str, float]) -> dict[str, float]:
    """Return the weights of the names that count as held."""
    return {name: weight for name, weight in weights.items() if weight >= HELD_FROM}


def _unsolved(row: OptRow | None, fit: RowFit) -> RowResult:
    return RowResult(
        row=row,
        weights=None,
        fitted=None,
        held_out=None,
        max_drawdown=None,
        cvar_95=None,
        largest=None,
        names=0,
        effective_names=None,
        breaches=(),
        reason=fit.reason,
        notes=fit.notes,
    )


def _weighed(
    row: OptRow | None,
    weights: Mapping[str, float],
    inputs: OptInputs,
    barred: frozenset[str],
) -> RowResult:
    """Return the line with what the weights tell without any history."""
    held = _held(weights)
    squares = sum(weight**2 for weight in held.values())
    return RowResult(
        row=row,
        weights=weights,
        fitted=None,
        held_out=None,
        max_drawdown=None,
        cvar_95=None,
        largest=max(held.values(), default=None),
        names=len(held),
        effective_names=sum(held.values()) ** 2 / squares if held else None,
        breaches=_breaches(weights, inputs, barred),
        reason=None,
        notes=(),
    )


def _measured(
    line: RowResult, weights: Mapping[str, float], inputs: OptInputs
) -> RowResult:
    """Return the line with the figures of its weights over every day."""
    held = _positive(weights)
    # The risk shared out between names is not shown here; the measure is arbitrary.
    risk = risk_figures(
        inputs.returns,
        held,
        measure=RiskMeasureName.VOLATILITY,
        periods=inputs.periods,
    )
    return replace(
        line,
        fitted=_figures(inputs.returns, held, inputs.periods),
        max_drawdown=risk.max_drawdown,
        cvar_95=risk.tails[0].expected_shortfall,
    )


def _breaches(
    weights: Mapping[str, float], inputs: OptInputs, barred: frozenset[str]
) -> tuple[str, ...]:
    """Name each limit of the profile, and each barred name, that the weights break."""
    profile = profile_values(inputs.constraint_set)
    floor = cast("float", profile.get("floor", 0.0))
    cap = cast("float", profile.get("cap", 1.0))
    most = cast("int | None", profile.get("most_names"))
    held = list(_held(weights))
    # Under a limit on the names, one not held is left out by design, not under it.
    floored = held if most is not None else list(inputs.returns.columns)
    under = [name for name in floored if weights.get(name, 0.0) < floor - _TOLERANCE]
    over = [name for name in held if weights[name] > cap + _TOLERANCE]
    return (
        *_naming(f"Under the profile's floor of {percent(floor)}", under),
        *_naming(f"Over the profile's cap of {percent(cap)}", over),
        *_too_many(len(held), most),
        *_naming("Barred by the mandate", [name for name in held if name in barred]),
    )


def _naming(breach: str, names: Sequence[str]) -> tuple[str, ...]:
    """Return the line for a breach, or none when no name breaks it."""
    if not names:
        return ()
    listed = ", ".join(names[:_NAMED])
    if (rest := len(names) - _NAMED) > 0:
        listed += f" and {rest} more"
    return (f"{breach}: {listed}.",)


def _too_many(held: int, most: int | None) -> tuple[str, ...]:
    if most is None or held <= most:
        return ()
    return (f"Holds {held} names; the profile allows at most {most}.",)
