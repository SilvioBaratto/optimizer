"""Turn a row's limits and costs into what an optimiser's builder takes.

A limit is typed on the row's whole share to invest. Some optimisers solve for a
share of 1 that is scaled down afterwards, so each limit is divided by ``scale``,
the factor their weights are later multiplied by.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fund.opt_types import SettingValue

if TYPE_CHECKING:
    from optimizer.optimization import MeanRiskConfig

    from fund.lab_optimise import OptInputs

__all__ = [
    "binding_most_names",
    "limit_arguments",
    "limited_config",
    "sector_rows",
    "shared_budgets",
    "typed_pairs",
]

_SOLVE_SECONDS = 10.0
_VARIANCES = frozenset({"variance", "semi_variance"})
_DEVIATIONS = frozenset({"standard_deviation", "semi_deviation"})


def typed_pairs(values: Mapping[str, SettingValue], key: str) -> dict[str, float]:
    """Return a setting typed as (name, share) pairs, by name.

    Args:
        values: A row's values.
        key: ``budgets``, ``sector_caps`` or ``sector_floors``.

    Returns:
        The shares by name; empty when the row holds none.
    """
    return dict(cast("tuple[tuple[str, float], ...]", values.get(key, ())))


def binding_most_names(values: Mapping[str, SettingValue], names: int) -> int | None:
    """Return the most names a row may hold, when that leaves some name out.

    Args:
        values: The row's live values.
        names: How many names the row is fitted on.

    Returns:
        The limit, or ``None`` when there is none or every name fits within it.
    """
    limit = cast("int | None", values.get("most_names"))
    return limit if limit is not None and limit < names else None


def sector_rows(
    split: Mapping[str, Mapping[str, float]],
    names: Sequence[str],
    caps: Mapping[str, float],
    floors: Mapping[str, float],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return sector limits as the rows of ``A @ weights <= b``.

    A floor is written as a ceiling on the negated exposure. A name counts in each
    sector by its share there; what is not reported counts in none.

    Args:
        split: Each name's share in each sector, by name and then sector.
        names: The names in the order of the weights.
        caps: The most to hold in a sector.
        floors: The least to hold in a sector.

    Returns:
        ``A`` and ``b``, caps first; ``None`` without any limit.
    """
    limits = [(sector, 1.0, share) for sector, share in caps.items()]
    limits += [(sector, -1.0, -share) for sector, share in floors.items()]
    if not limits:
        return None
    exposures = [
        [sign * split.get(name, {}).get(sector, 0.0) for name in names]
        for sector, sign, _ in limits
    ]
    return np.array(exposures), np.array([bound for _, _, bound in limits])


def shared_budgets(
    typed: Mapping[str, float], names: Sequence[str]
) -> tuple[tuple[str, float], ...]:
    """Give every name a risk budget: the typed ones, then equal parts of the rest.

    Args:
        typed: The shares typed, by name; every one is among ``names``.
        names: Every name of the row.

    Returns:
        One (name, share) pair a name, in the order of ``names``.
    """
    rest = [name for name in names if name not in typed]
    left = max(1.0 - sum(typed.values()), 0.0)
    each = left / len(rest) if rest else 0.0
    return tuple((name, typed.get(name, each)) for name in names)


def limited_config(
    config: MeanRiskConfig,
    values: Mapping[str, SettingValue],
    periods: int,
    names: int,
) -> MeanRiskConfig:
    """Write the limits a mean-risk config holds itself onto ``config``.

    These are the cost, the tracking error and the most names. They go on after the
    risk aversion is calibrated, whose anchor solve can take none of them.

    Args:
        config: The row's config.
        values: The row's live values.
        periods: How many bars of returns make a year.
        names: How many names the row is fitted on.

    Returns:
        The config with those limits.
    """
    changes: dict[str, Any] = {"cardinality": binding_most_names(values, names)}
    if "cost" in values:
        held = periods * cast("float", values["holding_years"])
        changes["transaction_costs"] = cast("float", values["cost"]) / held
    if "tracking_error" in values:
        yearly = cast("float", values["tracking_error"])
        changes["max_tracking_error"] = yearly / math.sqrt(periods)
    if changes["cardinality"] is not None:
        # Only the mixed-integer solver counts names, and it takes no floor on every
        # name; the floor goes to the builder as a threshold on the names held.
        changes["solver"] = "SCIPY"
        changes["solver_params"] = {"scipy_options": {"time_limit": _SOLVE_SECONDS}}
        changes["min_weights"] = 0.0
    return replace(config, **changes)


def limit_arguments(
    values: Mapping[str, SettingValue], inputs: OptInputs, scale: float
) -> dict[str, Any]:
    """Return the builder arguments for the limits a config cannot hold.

    Args:
        values: The row's live values, only of settings its optimiser has.
        inputs: The source the row is fitted on.
        scale: What a solved weight is multiplied by to be the row's.

    Returns:
        Keyword arguments for the builder; empty when no limit applies.
    """
    return {
        **_sector_arguments(values, inputs, scale),
        **_trade_arguments(values, inputs, scale),
        **_frontier_arguments(values, inputs.periods, scale),
        **_most_names_arguments(values, inputs.returns.shape[1], scale),
    }


def _sector_arguments(
    values: Mapping[str, SettingValue], inputs: OptInputs, scale: float
) -> dict[str, Any]:
    rows = sector_rows(
        inputs.sector_split,
        list(inputs.returns.columns),
        typed_pairs(values, "sector_caps"),
        typed_pairs(values, "sector_floors"),
    )
    if rows is None:
        return {}
    # Both sides, always: the library ignores one that comes alone.
    return {"left_inequality": rows[0], "right_inequality": rows[1] / scale}


def _trade_arguments(
    values: Mapping[str, SettingValue], inputs: OptInputs, scale: float
) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    if "turnover" in values:
        arguments["max_turnover"] = cast("float", values["turnover"]) / scale
    if inputs.current is not None and ("turnover" in values or values.get("cost")):
        held = [inputs.current.get(name, 0.0) for name in inputs.returns.columns]
        arguments["previous_weights"] = np.array(held) / scale
    return arguments


def _frontier_arguments(
    values: Mapping[str, SettingValue], periods: int, scale: float
) -> dict[str, Any]:
    arguments: dict[str, Any] = {}
    if "least_return" in values:
        yearly = cast("float", values["least_return"])
        arguments["min_return"] = yearly / periods / scale
    if "most_risk" in values:
        measure = cast("str", values["risk_measure"])
        ceiling = cast("float", values["most_risk"])
        arguments[f"max_{measure}"] = _per_period(measure, ceiling, periods, scale)
    return arguments


def _per_period(measure: str, typed: float, periods: int, scale: float) -> float:
    """Convert a ceiling on risk to the unit the library solves in.

    Variance and semi-variance are typed as a volatility a year, like the two
    deviations; every other measure is typed a day, as it is shown.
    """
    if measure in _VARIANCES:
        return (typed / scale) ** 2 / periods
    if measure in _DEVIATIONS:
        return typed / math.sqrt(periods) / scale
    return typed / scale


def _most_names_arguments(
    values: Mapping[str, SettingValue], names: int, scale: float
) -> dict[str, Any]:
    if binding_most_names(values, names) is None:
        return {}
    # The saved problem says whether the solver proved its answer the best.
    arguments: dict[str, Any] = {"save_problem": True}
    floor = cast("float", values.get("floor", 0.0))
    if floor > 0.0:
        arguments["threshold_long"] = floor / scale
    return arguments
