"""Build the unfitted estimator of each optimiser from a row ready to be fitted."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from optimizer.cluster import (
    HierarchicalClusteringConfig,
    LinkageMethodType,
    build_hierarchical_clustering,
)
from optimizer.distance import DistanceConfig, DistanceEstimatorType
from optimizer.moments import (
    CovEstimatorType,
    MomentEstimationConfig,
    MuEstimatorType,
)
from optimizer.optimization import (
    BenchmarkTrackerConfig,
    DRCVaRConfig,
    HERCConfig,
    HRPConfig,
    InverseVolatilityConfig,
    MaxDiversificationConfig,
    MeanRiskConfig,
    NCOConfig,
    ObjectiveFunctionType,
    RiskBudgetingConfig,
    RiskMeasureType,
    RobustMeanRiskConfig,
    SchurComplementaryConfig,
    build_benchmark_tracker,
    build_dr_cvar,
    build_equal_weighted,
    build_herc,
    build_hrp,
    build_inverse_volatility,
    build_max_diversification,
    build_mean_risk,
    build_nco,
    build_random,
    build_risk_budgeting,
    build_robust_mean_risk,
    build_schur_complementary,
    build_stacking,
)
from optimizer.uncertainty_set import (
    CovarianceUncertaintySetConfig,
    MuUncertaintySetConfig,
)
from skfolio.seriation import HierarchicalSeriation

from fund.lab_optimise_kwargs import (
    binding_most_names,
    limit_arguments,
    limited_config,
    shared_budgets,
    typed_pairs,
)
from fund.lab_types import Grouping, Similarity
from fund.opt_types import (
    DEFAULT_MU_CONFIDENCE,
    Optimiser,
    OptRow,
    SettingValue,
)
from fund.schemas.candidates import CandidateId
from fund.tools._base import per_period_rate
from fund.tools.candidates import candidate_config
from fund.tools.optimize import calibrate_risk_aversion

if TYPE_CHECKING:
    from skfolio.prior import BasePrior

    from fund.lab_optimise import OptInputs

__all__ = ["RowSetup", "build_estimator", "mean_risk_parts", "with_row_values"]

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
_SHARES_OF_THE_BUDGET = frozenset({"floor", "cap", "budget"})


@dataclass(frozen=True)
class RowSetup:
    """A row ready to be built.

    Attributes:
        row: The row.
        values: The values of the settings that act on it.
        inputs: The source it is fitted on.
        shared: Its floor, cap, budget, estimates and measure, on the budget the
            solve uses.
        scale: What a solved weight is multiplied by to be the row's.
        members: The rows a stacking row combines.
        notes: What the row does not do as it shows.
        prior: The estimates with the typed views, which replace those of ``shared``;
            ``None`` for a row that uses no views.
    """

    row: OptRow
    values: Mapping[str, SettingValue]
    inputs: OptInputs
    shared: MeanRiskConfig
    scale: float
    members: tuple[RowSetup, ...] = ()
    notes: tuple[str, ...] = ()
    prior: BasePrior | None = None

    @property
    def needs_benchmark(self) -> bool:
        """Whether the estimator is fitted against the benchmark's returns."""
        tracker = self.row.optimiser is Optimiser.BENCHMARK_TRACKER
        tracked = tracker or "tracking_error" in self.values
        return tracked or any(member.needs_benchmark for member in self.members)


def with_row_values(
    config: MeanRiskConfig,
    values: Mapping[str, SettingValue],
    periods: int,
    scale: float,
) -> MeanRiskConfig:
    """Write a row's values over ``config``.

    A setting the row does not use keeps what ``config`` holds, which for a starting
    row is what its run fits with.

    Args:
        config: The config to start from.
        values: The row's values.
        periods: How many bars of returns make a year.
        scale: What a solved weight is multiplied by to be the row's.

    Returns:
        The config of the row, its floor, cap and budget on the budget of the solve.
    """
    changes: dict[str, Any] = {
        name: _in_solve_units(key, values[key], scale)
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


def _in_solve_units(key: str, value: SettingValue, scale: float) -> SettingValue:
    if key not in _SHARES_OF_THE_BUDGET:
        return value
    share = cast("float", value) / scale
    # Solved for a share of 1, no name can hold more, and the library refuses a cap
    # above it.
    return min(share, 1.0) if key == "cap" else share


def _with_row_estimates(
    prior: MomentEstimationConfig | None, values: Mapping[str, SettingValue]
) -> MomentEstimationConfig:
    changes: dict[str, Any] = {}
    if "returns_method" in values:
        changes["mu_estimator"] = MuEstimatorType(values["returns_method"])
    if "risk_method" in values:
        changes["cov_estimator"] = CovEstimatorType(values["risk_method"])
    return replace(prior or MomentEstimationConfig(), **changes)


def build_estimator(setup: RowSetup) -> Any:
    """Return the unfitted estimator of a row.

    Args:
        setup: The row, its live settings and its source.

    Returns:
        A skfolio estimator, fitted by ``fit(returns)``, or by
        ``fit(returns, benchmark)`` when ``setup.needs_benchmark``.

    Raises:
        Exception: Whatever the library raises on settings it refuses, or on the
            solve a risk aversion is calibrated on.
    """
    return _BUILDERS[setup.row.optimiser](setup)


def _prior(setup: RowSetup) -> dict[str, Any]:
    return {} if setup.prior is None else {"prior_estimator": setup.prior}


def _arguments(setup: RowSetup) -> dict[str, Any]:
    limits = limit_arguments(setup.values, setup.inputs, setup.scale)
    return {**limits, **_prior(setup)}


def _mean_risk_config(setup: RowSetup) -> MeanRiskConfig:
    """Return the row's mean-risk config, its risk aversion calibrated once."""
    returns, periods = setup.inputs.returns, setup.inputs.periods
    setup = replace(
        setup, shared=_without_floor_if_names_are_counted(setup.shared, setup)
    )
    if setup.row.starting == "min_risk":
        # Minimum variance overwrites the objective, the measure and the penalties,
        # so the row's values go on again for the owner's changes to those to hold.
        least = cast("MeanRiskConfig", _starting_config(setup))
        changed = with_row_values(least, setup.values, periods, setup.scale)
        floorless = _without_floor_if_names_are_counted(changed, setup)
        return calibrate_risk_aversion(floorless, returns)
    if setup.row.starting == "mean_risk":
        return cast("MeanRiskConfig", _starting_config(setup))
    return calibrate_risk_aversion(setup.shared, returns)


def _without_floor_if_names_are_counted(
    config: MeanRiskConfig, setup: RowSetup
) -> MeanRiskConfig:
    """Take the floor off every name when a limit leaves some name out."""
    # The floor then holds only the names held. The solve a risk aversion is calibrated
    # on counts no names, so a floor on every one of them could have no solution.
    if binding_most_names(setup.values, setup.inputs.returns.shape[1]) is None:
        return config
    return replace(config, min_weights=0.0)


def _starting_config(setup: RowSetup) -> object:
    candidate_id = cast("CandidateId", setup.row.starting)
    return candidate_config(candidate_id, setup.inputs.returns, setup.shared)


def _limited(setup: RowSetup) -> MeanRiskConfig:
    inputs = setup.inputs
    config = _mean_risk_config(setup)
    return limited_config(config, setup.values, inputs.periods, inputs.returns.shape[1])


def mean_risk_parts(setup: RowSetup) -> tuple[MeanRiskConfig, dict[str, Any]]:
    """Return what a mean-risk row's estimator is built from.

    Args:
        setup: A mean-risk row, its live settings and its source.

    Returns:
        The config, with the row's limits, solver and risk aversion, and the keyword
        arguments of ``build_mean_risk`` for the limits a config cannot hold.

    Raises:
        Exception: Whatever the library raises on the solve a risk aversion is
            calibrated on.
    """
    return _limited(setup), _arguments(setup)


def _mean_risk(setup: RowSetup) -> Any:
    config, arguments = mean_risk_parts(setup)
    return build_mean_risk(config, **arguments)


def _robust(setup: RowSetup) -> Any:
    confidence = cast("float", setup.values.get("mu_confidence", DEFAULT_MU_CONFIDENCE))
    uncertain_risk = None
    if setup.values.get("risk_uncertain"):
        uncertain_risk = CovarianceUncertaintySetConfig()
    config = RobustMeanRiskConfig(
        mean_risk_config=_limited(setup),
        mu_uncertainty_set_config=MuUncertaintySetConfig(confidence_level=confidence),
        covariance_uncertainty_set_config=uncertain_risk,
    )
    return build_robust_mean_risk(config, **_arguments(setup))


def _risk_budgeting(setup: RowSetup) -> Any:
    shared = setup.shared
    if setup.row.starting is None:
        config = RiskBudgetingConfig(
            prior_config=shared.prior_config,
            min_weights=cast("float", shared.min_weights),
            max_weights=cast("float", shared.max_weights),
        )
    else:
        config = cast("RiskBudgetingConfig", _starting_config(setup))
    if typed := typed_pairs(setup.values, "budgets"):
        names = [str(name) for name in setup.inputs.returns.columns]
        config = replace(config, budgets=shared_budgets(typed, names))
    return build_risk_budgeting(config, **_arguments(setup))


def _max_diversification(setup: RowSetup) -> Any:
    shared = setup.shared
    config = MaxDiversificationConfig(
        prior_config=shared.prior_config,
        min_weights=cast("float", shared.min_weights),
        max_weights=cast("float", shared.max_weights),
        l1_coef=shared.l1_coef,
        l2_coef=shared.l2_coef,
    )
    return build_max_diversification(config, **_arguments(setup))


def _robust_cvar(setup: RowSetup) -> Any:
    shared = replace(
        setup.shared,
        objective=ObjectiveFunctionType.MAXIMIZE_UTILITY,
        risk_measure=RiskMeasureType.CVAR,
    )
    aversion = calibrate_risk_aversion(shared, setup.inputs.returns).risk_aversion
    config = DRCVaRConfig(
        epsilon=cast("float", setup.values["radius"]),
        cvar_beta=shared.cvar_beta,
        risk_aversion=aversion,
        min_weights=cast("float", shared.min_weights),
        max_weights=cast("float", shared.max_weights),
    )
    return build_dr_cvar(config, budget=shared.budget, **_arguments(setup))


def _tracker(setup: RowSetup) -> Any:
    shared = setup.shared
    config = BenchmarkTrackerConfig(
        risk_measure=shared.risk_measure,
        prior_config=shared.prior_config,
        min_weights=cast("float", shared.min_weights),
        max_weights=cast("float", shared.max_weights),
        l1_coef=shared.l1_coef,
        l2_coef=shared.l2_coef,
    )
    return build_benchmark_tracker(config, **_arguments(setup))


def _distance(values: Mapping[str, SettingValue]) -> DistanceConfig:
    similarity = values.get("similarity", Similarity.PEARSON.value)
    return DistanceConfig(estimator=DistanceEstimatorType(similarity))


def _clustering(
    values: Mapping[str, SettingValue],
) -> HierarchicalClusteringConfig | None:
    # The library's own clustering is Ward, so only another grouping is set.
    if values["grouping"] == Grouping.WARD.value:
        return None
    return HierarchicalClusteringConfig(
        linkage_method=LinkageMethodType(values["grouping"])
    )


def _seriation(values: Mapping[str, SettingValue]) -> dict[str, Any]:
    """Return the grouping as the argument HRP and Schur do not deprecate."""
    clustering = _clustering(values)
    if clustering is None:
        return {}
    built = build_hierarchical_clustering(clustering)
    ordering = HierarchicalSeriation(hierarchical_clustering_estimator=built)
    return {"seriation_estimator": ordering}


def _hrp(setup: RowSetup) -> Any:
    shared = setup.shared
    if setup.row.starting is None:
        config = HRPConfig(
            prior_config=shared.prior_config,
            min_weights=cast("float", shared.min_weights),
            max_weights=cast("float", shared.max_weights),
        )
    else:
        config = cast("HRPConfig", _starting_config(setup))
    config = replace(
        config,
        risk_measure=RiskMeasureType(setup.values["risk_measure"]),
        distance_config=_distance(setup.values),
    )
    return build_hrp(config, **_seriation(setup.values), **_prior(setup))


def _herc(setup: RowSetup) -> Any:
    shared = setup.shared
    config = HERCConfig(
        risk_measure=shared.risk_measure,
        prior_config=shared.prior_config,
        distance_config=_distance(setup.values),
        clustering_config=_clustering(setup.values),
        min_weights=cast("float", shared.min_weights),
        max_weights=cast("float", shared.max_weights),
    )
    return build_herc(config, **_prior(setup))


def _schur(setup: RowSetup) -> Any:
    shared = setup.shared
    config = SchurComplementaryConfig(
        gamma=cast("float", setup.values["gamma"]),
        keep_monotonic=cast("bool", setup.values["keep_monotonic"]),
        prior_config=shared.prior_config,
        distance_config=_distance(setup.values),
        min_weights=cast("float", shared.min_weights),
        max_weights=cast("float", shared.max_weights),
    )
    return build_schur_complementary(
        config, **_seriation(setup.values), **_prior(setup)
    )


def _part(setup: RowSetup, side: str) -> MeanRiskConfig:
    """Return the optimiser inside (``inner``) or across (``outer``) the groups."""
    config = MeanRiskConfig(
        objective=ObjectiveFunctionType(setup.values[f"{side}_objective"]),
        risk_measure=RiskMeasureType(setup.values[f"{side}_measure"]),
        prior_config=MomentEstimationConfig(),
    )
    # A part has no risk aversion of its own to type, so the library's is put on the
    # scale of its measure, as for every other mean-risk row.
    return calibrate_risk_aversion(config, setup.inputs.returns)


def _nested_clusters(setup: RowSetup) -> Any:
    config = NCOConfig(
        distance_config=_distance(setup.values),
        clustering_config=_clustering(setup.values),
        inner_default=_part(setup, "inner"),
        outer_default=_part(setup, "outer"),
    )
    return build_nco(config)


def _stacking(setup: RowSetup) -> Any:
    estimators = [
        (f"member_{index}", build_estimator(member))
        for index, member in enumerate(setup.members)
    ]
    final = build_mean_risk(_part(setup, "outer"))
    return build_stacking(estimators=estimators, final_estimator=final)


def _inverse_volatility(setup: RowSetup) -> Any:
    half_life = cast("float | None", setup.values.get("half_life"))
    # The library builds its own estimate from a half-life and takes no other.
    prior = None if half_life is not None else setup.shared.prior_config
    config = InverseVolatilityConfig(prior_config=prior, ew_half_life=half_life)
    return build_inverse_volatility(config, **_prior(setup))


def _equal_weight(_setup: RowSetup) -> Any:
    return build_equal_weighted()


def _random(_setup: RowSetup) -> Any:
    return build_random()


_BUILDERS: Mapping[Optimiser, Callable[[RowSetup], Any]] = MappingProxyType(
    {
        Optimiser.MEAN_RISK: _mean_risk,
        Optimiser.ROBUST_MEAN_RISK: _robust,
        Optimiser.RISK_BUDGETING: _risk_budgeting,
        Optimiser.MAX_DIVERSIFICATION: _max_diversification,
        Optimiser.ROBUST_CVAR: _robust_cvar,
        Optimiser.BENCHMARK_TRACKER: _tracker,
        Optimiser.HRP: _hrp,
        Optimiser.HERC: _herc,
        Optimiser.SCHUR: _schur,
        Optimiser.NESTED_CLUSTERS: _nested_clusters,
        Optimiser.STACKING: _stacking,
        Optimiser.INVERSE_VOLATILITY: _inverse_volatility,
        Optimiser.EQUAL_WEIGHT: _equal_weight,
        Optimiser.RANDOM: _random,
    }
)
