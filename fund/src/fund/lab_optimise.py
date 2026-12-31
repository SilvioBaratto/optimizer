"""Fit one row of the optimiser screen on the returns of the source's names.

A starting row goes through the settings and the solve of its run candidate
(``fund.tools.candidates``), so on the same returns it gives the same weights.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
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
    build_risk_budgeting,
)

from fund.lab_types import Grouping, Similarity, black_litterman_allows
from fund.opt_rules import RowContext, greyed, profile_values, refusal, row_values
from fund.opt_types import OptRow, RowFit, SettingValue
from fund.schemas.candidates import CANDIDATE_IDS, CandidateId
from fund.tools._base import per_period_rate
from fund.tools.candidates import candidate_config
from fund.tools.optimize import (
    calibrate_risk_aversion,
    clean_weights,
    fit_mean_risk,
    profile_config,
)

if TYPE_CHECKING:
    import pandas as pd

    from fund.lab_types import View
    from fund.schemas.constraint_set import ConstraintSet

__all__ = ["OptInputs", "fit_row"]

logger = logging.getLogger(__name__)

_FAILED = "The optimiser could not solve this row."
_NO_WEIGHTS = "the method produced no weights"
_NON_FINITE = "the method returned non-finite weights"
_BUDGET_TOLERANCE = 1e-9

# The settings a mean-risk config holds as they are, with the fields each one writes.
# The tail level is the confidence of whichever measure the row uses.
_PLAIN_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "floor": ("min_weights",),
        "cap": ("max_weights",),
        "budget": ("budget",),
        "risk_aversion": ("risk_aversion",),
        "tail_level": ("cvar_beta", "evar_beta", "cdar_beta", "edar_beta"),
        "l1": ("l1_coef",),
        "l2": ("l2_coef",),
    }
)


@dataclass(frozen=True)
class OptInputs:
    """What the rows of one source are fitted on.

    Attributes:
        returns: Linear returns, one column per name, on the days every name has.
        periods: How many bars of ``returns`` make a year.
        constraint_set: The header portfolio's profile; ``None`` without one.
        current: The source's weights by name; ``None`` for a list, which has none.
        sector_split: Each name's share in each sector, by name and then sector.
        benchmark: The benchmark's returns on the days of ``returns``; ``None``
            without one.
        views: The views typed on this source.
        sectors: The sector of each company, by name.
        candidate_method: The estimator the run's candidates recorded, if any.
    """

    returns: pd.DataFrame
    periods: int
    constraint_set: ConstraintSet | None
    current: Mapping[str, float] | None
    sector_split: Mapping[str, Mapping[str, float]]
    benchmark: pd.Series | None
    views: tuple[View, ...] = ()
    sectors: Mapping[str, str] = field(default_factory=dict)
    candidate_method: str | None = None


def fit_row(row: OptRow, inputs: OptInputs) -> RowFit:
    """Compute the weights of ``row`` on ``inputs``.

    Only the four starting rows are computed; any other row gets a reason.

    Args:
        row: The row; a setting the rules grey on this source is not used.
        inputs: The source's returns and what its portfolio's profile sets.

    Returns:
        The weights of every name, with a note on a most-names limit that was left
        out, or why there are none. Never raises: the cause of an unexpected
        failure is logged and the reason is a fixed sentence.
    """
    try:
        return _fit(row, inputs)
    except Exception:
        # Whatever the library raises, the screen shows one line, never its trace.
        logger.warning("row %r could not be fitted", row.label, exc_info=True)
        return RowFit(None, _FAILED)


def _fit(row: OptRow, inputs: OptInputs) -> RowFit:
    if row.starting not in CANDIDATE_IDS:
        return RowFit(None, _FAILED)
    values = row_values(row, profile_values(inputs.constraint_set))
    context = _context(inputs)
    if (reason := refusal(row.optimiser, values, context)) is not None:
        return RowFit(None, reason)
    unused = greyed(row.optimiser, values, context)
    live = {key: value for key, value in values.items() if key not in unused}
    if (reason := _bounds_reason(live, context.names)) is not None:
        return RowFit(None, reason)
    return RowFit(_weights(row.starting, live, inputs), notes=_notes(values, unused))


def _context(inputs: OptInputs) -> RowContext:
    days, names = inputs.returns.shape
    return RowContext(
        has_benchmark=inputs.benchmark is not None,
        has_weights=inputs.current is not None,
        names=names,
        days=days,
        has_views=bool(inputs.views),
        black_litterman_ok=black_litterman_allows(inputs.views),
    )


def _percent(share: float) -> str:
    return f"{share * 100:g}%"


def _bounds_reason(values: Mapping[str, SettingValue], names: int) -> str | None:
    """Name a floor or cap no weights can meet, which a solver only calls a failure."""
    budget = cast("float", values["budget"])
    cap = cast("float | None", values.get("cap"))
    if cap is not None and cap * names < budget - _BUDGET_TOLERANCE:
        return (
            f"With a cap of {_percent(cap)}, {names} names hold at most "
            f"{_percent(cap * names)}, not the {_percent(budget)} to invest."
        )
    floor = cast("float | None", values.get("floor"))
    if floor is not None and floor * names > budget + _BUDGET_TOLERANCE:
        return (
            f"With a floor of {_percent(floor)}, {names} names need at least "
            f"{_percent(floor * names)}, more than the {_percent(budget)} to invest."
        )
    return None


def _notes(
    values: Mapping[str, SettingValue], unused: Mapping[str, str]
) -> tuple[str, ...]:
    if "most_names" not in values or "most_names" not in unused:
        return ()
    limit = values["most_names"]
    return (f"The limit of {limit} names is not applied. {unused['most_names']}",)


def _weights(
    candidate_id: CandidateId,
    values: Mapping[str, SettingValue],
    inputs: OptInputs,
) -> dict[str, float]:
    returns = inputs.returns
    shared = _with_row_values(_run_config(inputs), values, inputs.periods)
    config = candidate_config(candidate_id, returns, shared)
    if candidate_id == "min_risk" and isinstance(config, MeanRiskConfig):
        # Minimum variance overwrites the objective, the measure and the penalties,
        # so the row's values go on again for the owner's changes to those to hold.
        changed = _with_row_values(config, values, inputs.periods)
        config = calibrate_risk_aversion(changed, returns)
    if isinstance(config, HRPConfig):
        config = _with_hrp_values(config, values)
    solved = _solve(config, returns)
    if not np.all(np.isfinite(solved)):
        raise ValueError(_NON_FINITE)
    return {
        str(name): float(weight)
        for name, weight in zip(
            returns.columns, clean_weights(solved, shared), strict=True
        )
    }


def _run_config(inputs: OptInputs) -> MeanRiskConfig:
    if inputs.constraint_set is None:
        return MeanRiskConfig(prior_config=MomentEstimationConfig())
    return profile_config(inputs.constraint_set, inputs.periods)


def _with_row_values(
    config: MeanRiskConfig, values: Mapping[str, SettingValue], periods: int
) -> MeanRiskConfig:
    """Write a row's values over ``config``.

    A setting the row does not use keeps what ``config`` holds, which is what a run
    fits with: a greyed estimator still moves a run's weights through the
    calibration of its risk aversion.
    """
    changes: dict[str, Any] = {
        name: values[key]
        for key, names in _PLAIN_FIELDS.items()
        if key in values
        for name in names
    }
    # Unlike the others, a limit the row cannot take must not stay on the config.
    changes["cardinality"] = values.get("most_names")
    if "objective" in values:
        changes["objective"] = ObjectiveFunctionType(values["objective"])
    if "risk_measure" in values:
        changes["risk_measure"] = RiskMeasureType(values["risk_measure"])
    if "risk_free_rate" in values:
        annual = cast("float", values["risk_free_rate"])
        changes["risk_free_rate"] = per_period_rate(annual, periods)
    prior = _with_row_estimates(config.prior_config, values)
    return replace(config, prior_config=prior, **changes)


def _with_row_estimates(
    prior: MomentEstimationConfig | None, values: Mapping[str, SettingValue]
) -> MomentEstimationConfig:
    changes: dict[str, Any] = {}
    if "returns_method" in values:
        changes["mu_estimator"] = MuEstimatorType(values["returns_method"])
    if "risk_method" in values:
        changes["cov_estimator"] = CovEstimatorType(values["risk_method"])
    return replace(prior or MomentEstimationConfig(), **changes)


def _with_hrp_values(
    config: HRPConfig, values: Mapping[str, SettingValue]
) -> HRPConfig:
    """Write the settings only HRP has, which the shared config cannot carry."""
    similarity = values.get("similarity", Similarity.PEARSON.value)
    # A run sets no clustering, and the library deprecates the argument this config
    # reaches it through, so it is set only for a grouping of the owner's.
    clustering = None
    if values["grouping"] != Grouping.WARD.value:
        clustering = HierarchicalClusteringConfig(
            linkage_method=LinkageMethodType(values["grouping"])
        )
    return replace(
        config,
        risk_measure=RiskMeasureType(values["risk_measure"]),
        distance_config=DistanceConfig(estimator=DistanceEstimatorType(similarity)),
        clustering_config=clustering,
    )


def _solve(
    config: HRPConfig | MeanRiskConfig | RiskBudgetingConfig, returns: pd.DataFrame
) -> np.ndarray:
    if isinstance(config, MeanRiskConfig):
        return fit_mean_risk(returns, config)
    if isinstance(config, HRPConfig):
        model = build_hrp(config)
    else:
        model = build_risk_budgeting(config)
    model.fit(returns)
    if model.weights_ is None:
        raise ValueError(_NO_WEIGHTS)
    return np.asarray(model.weights_, dtype=float)
