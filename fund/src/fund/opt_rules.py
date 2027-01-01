"""Which settings act on a row of the optimiser screen, and which rows are not computed.

A setting that would not change a row's weights, or would change its meaning, is
greyed with the reason and is never passed to the optimiser. The rules record how
skfolio 1.14.6 behaves, so they need checking again when it is upgraded.

Standard library only, so the screens can ask before the library is loaded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from fund.lab_types import SLOW_LIMITS, Grouping, Similarity, ViewMethod, ViewStart
from fund.opt_types import (
    DEFAULT_MU_CONFIDENCE,
    RISK_MEASURES,
    Optimiser,
    OptRow,
    SettingValue,
)

if TYPE_CHECKING:
    from fund.schemas.constraint_set import ConstraintSet

__all__ = [
    "NO_VIEWS_REASON",
    "RowContext",
    "greyed",
    "profile_values",
    "refusal",
    "row_values",
    "settings_of",
]

NO_VIEWS_REASON = "No views are typed on VIEWS for this source."

_MIN_RISK = "minimize_risk"
_MAX_RETURN = "maximize_return"
_MAX_UTILITY = "maximize_utility"
_MAX_RATIO = "maximize_ratio"
_VARIANCE = "variance"
_CVAR = "cvar"
_GINI = "gini_mean_difference"
# The measures the library has a confidence level for.
_MEASURES_WITH_A_LEVEL = frozenset({_CVAR, "evar", "cdar", "edar"})

_COVARIANCE_MEASURES = frozenset({_VARIANCE, "standard_deviation"})
# The measures a profile's risk aversion is already on the scale of.
_SECOND_MOMENT_MEASURES = frozenset({_VARIANCE, "semi_variance"})
# The library measures these below or around the expected return, so it moves them.
_MEASURES_AROUND_THE_MEAN = frozenset(
    {
        "semi_variance",
        "semi_deviation",
        "mean_absolute_deviation",
        "first_lower_partial_moment",
    }
)
# Read from the days alone: Black-Litterman, which moves only the mean and the
# covariance, cannot move them, though it still moves a row's expected return.
_TAIL_MEASURES = (
    frozenset(RISK_MEASURES) - _COVARIANCE_MEASURES - _MEASURES_AROUND_THE_MEAN
)
# A part of the tail measures, so no way of applying views moves these.
_POOLING_BLIND_MEASURES = frozenset({"worst_realization", "max_drawdown", _GINI})
# The linear measures the SciPy solver takes a whole-number limit with.
_MOST_NAMES_MEASURES = frozenset(
    {
        _CVAR,
        "mean_absolute_deviation",
        "first_lower_partial_moment",
        "worst_realization",
        "cdar",
        "max_drawdown",
        "average_drawdown",
    }
)

_MEAN_RISK_ROWS = frozenset({Optimiser.MEAN_RISK, Optimiser.ROBUST_MEAN_RISK})
_HRP_AND_HERC = frozenset({Optimiser.HRP, Optimiser.HERC})
_WITHOUT_WEIGHT_LIMITS = frozenset(
    {
        Optimiser.NESTED_CLUSTERS,
        Optimiser.STACKING,
        Optimiser.INVERSE_VOLATILITY,
        Optimiser.EQUAL_WEIGHT,
        Optimiser.RANDOM,
    }
)
_SECTOR_LIMITED = _MEAN_RISK_ROWS | {
    Optimiser.RISK_BUDGETING,
    Optimiser.MAX_DIVERSIFICATION,
    Optimiser.ROBUST_CVAR,
    Optimiser.BENCHMARK_TRACKER,
}
_L2_PENALISED = _MEAN_RISK_ROWS | {
    Optimiser.MAX_DIVERSIFICATION,
    Optimiser.BENCHMARK_TRACKER,
}
_ALWAYS_TAKE_RISK_METHOD = frozenset(
    {
        Optimiser.MAX_DIVERSIFICATION,
        Optimiser.RISK_BUDGETING,
        Optimiser.BENCHMARK_TRACKER,
        Optimiser.SCHUR,
        Optimiser.INVERSE_VOLATILITY,
    }
)
_WITHOUT_VIEWS = frozenset(
    {
        Optimiser.NESTED_CLUSTERS,
        Optimiser.STACKING,
        Optimiser.EQUAL_WEIGHT,
        Optimiser.RANDOM,
    }
)

_ESTIMATES = ("returns_method", "risk_method", "views_method", "views_start")
_WEIGHT_LIMITS = ("floor", "cap")
_SECTOR_LIMITS = ("sector_caps", "sector_floors")
_MEAN_RISK_SETTINGS = (
    "objective",
    "risk_measure",
    "risk_aversion",
    "tail_level",
    *_WEIGHT_LIMITS,
    "most_names",
    *_SECTOR_LIMITS,
    "cost",
    "holding_years",
    "turnover",
    "tracking_error",
    "l1",
    "l2",
    "risk_free_rate",
    "most_risk",
    "least_return",
    *_ESTIMATES,
)
_HIERARCHICAL_SETTINGS = (
    "risk_measure",
    "similarity",
    "grouping",
    *_WEIGHT_LIMITS,
    *_ESTIMATES,
)
_SETTINGS: Mapping[Optimiser, tuple[str, ...]] = MappingProxyType(
    {
        Optimiser.MEAN_RISK: _MEAN_RISK_SETTINGS,
        Optimiser.ROBUST_MEAN_RISK: (
            *_MEAN_RISK_SETTINGS,
            "mu_confidence",
            "risk_uncertain",
        ),
        Optimiser.RISK_BUDGETING: (
            "budgets",
            *_WEIGHT_LIMITS,
            *_SECTOR_LIMITS,
            *_ESTIMATES,
        ),
        Optimiser.MAX_DIVERSIFICATION: (
            *_WEIGHT_LIMITS,
            *_SECTOR_LIMITS,
            "l1",
            "l2",
            "cost",
            "holding_years",
            *_ESTIMATES,
        ),
        # It reads the days themselves, so of all the estimates only entropy pooling,
        # which re-weights them, reaches it.
        Optimiser.ROBUST_CVAR: (
            "radius",
            "tail_level",
            "risk_aversion",
            *_WEIGHT_LIMITS,
            *_SECTOR_LIMITS,
            "views_method",
        ),
        Optimiser.BENCHMARK_TRACKER: (
            "risk_measure",
            *_WEIGHT_LIMITS,
            *_SECTOR_LIMITS,
            "l1",
            "l2",
            *_ESTIMATES,
        ),
        Optimiser.HRP: _HIERARCHICAL_SETTINGS,
        Optimiser.HERC: _HIERARCHICAL_SETTINGS,
        Optimiser.SCHUR: (
            "gamma",
            "keep_monotonic",
            "similarity",
            "grouping",
            *_WEIGHT_LIMITS,
            *_ESTIMATES,
        ),
        Optimiser.NESTED_CLUSTERS: (
            "similarity",
            "grouping",
            "inner_objective",
            "inner_measure",
            "outer_objective",
            "outer_measure",
        ),
        Optimiser.STACKING: ("outer_objective", "outer_measure"),
        Optimiser.INVERSE_VOLATILITY: (*_ESTIMATES, "half_life"),
        Optimiser.EQUAL_WEIGHT: (),
        Optimiser.RANDOM: (),
    }
)

_DEFAULTS_OF_EVERY_ROW: Mapping[str, SettingValue] = MappingProxyType(
    {"floor": 0.0, "cap": 1.0, "budget": 1.0}
)
# The library's own, but for two it has none of: a cost is spread over one year, and
# Black-Litterman starts where VIEWS starts it.
_DEFAULTS: Mapping[str, SettingValue] = MappingProxyType(
    {
        "objective": _MIN_RISK,
        "risk_measure": _VARIANCE,
        "risk_aversion": 1.0,
        "tail_level": 0.95,
        "cost": 0.0,
        "holding_years": 1.0,
        "l1": 0.0,
        "l2": 0.0,
        "risk_free_rate": 0.0,
        "returns_method": "empirical",
        "risk_method": "ledoit_wolf",
        "views_start": ViewStart.CANDIDATES.value,
        "mu_confidence": DEFAULT_MU_CONFIDENCE,
        "risk_uncertain": False,
        "radius": 5e-4,
        "similarity": Similarity.PEARSON.value,
        "grouping": Grouping.WARD.value,
        "gamma": 0.5,
        "keep_monotonic": True,
        "inner_objective": _MIN_RISK,
        "inner_measure": _VARIANCE,
        "outer_objective": _MIN_RISK,
        "outer_measure": _VARIANCE,
    }
)
_DEFAULTS_BY_OPTIMISER: Mapping[Optimiser, Mapping[str, SettingValue]] = (
    MappingProxyType(
        {
            Optimiser.ROBUST_MEAN_RISK: {"objective": _MAX_UTILITY},
            Optimiser.BENCHMARK_TRACKER: {"risk_measure": "standard_deviation"},
        }
    )
)

# Copies of the profile's two mappings onto the library, because ``fund.schemas``
# loads pydantic; a test holds them equal to what a run fits with.
_PROFILE_OBJECTIVES: Mapping[str, str] = MappingProxyType(
    {
        "protection": _MIN_RISK,
        "income": _MAX_UTILITY,
        "growth": _MAX_UTILITY,
        "max": _MAX_RATIO,
    }
)
_PROFILE_ESTIMATES: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "ledoit_wolf": ("empirical", "ledoit_wolf"),
        "empirical": ("empirical", "empirical"),
        "ew": ("ew", "ew"),
    }
)

_LIMITS_TAKEN = (*_WEIGHT_LIMITS, "most_names", "budget")
_ESTIMATES_TAKEN = (*_LIMITS_TAKEN, "returns_method", "risk_method")
_MEAN_RISK_TAKEN = (
    *_ESTIMATES_TAKEN,
    "objective",
    "risk_measure",
    "risk_aversion",
    "tail_level",
    "l1",
    "l2",
    "risk_free_rate",
)
# A starting row takes from the profile what its run candidate takes; any other row
# takes the limits alone.
_TAKEN_BY_STARTING_ROW: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "hrp": _ESTIMATES_TAKEN,
        "mean_risk": _MEAN_RISK_TAKEN,
        "min_risk": _MEAN_RISK_TAKEN,
        "risk_parity": _ESTIMATES_TAKEN,
    }
)
_STARTING_DEFAULTS: Mapping[str, Mapping[str, SettingValue]] = MappingProxyType(
    {"mean_risk": {"objective": _MAX_RATIO}}
)
# What makes the minimum-variance row what it is, whatever the profile says.
_STARTING_OVER_PROFILE: Mapping[str, Mapping[str, SettingValue]] = MappingProxyType(
    {
        "min_risk": {
            "objective": _MIN_RISK,
            "risk_measure": _VARIANCE,
            "l1": 0.0,
            "l2": 0.0,
        }
    }
)

_ROBUST_CVAR_MOST_CELLS = 30_000
_GINI_MOST_NAMES = 25
_MOST_NAMES_MOST_NAMES = 100

_SLOW_CHOICE_NAMES: Mapping[str, str] = MappingProxyType(
    {
        Similarity.DISTANCE_CORRELATION.value: "Distance correlation",
        "graphical_lasso_cv": "Graphical lasso",
    }
)


@dataclass(frozen=True)
class RowContext:
    """What about the source decides which settings act and which rows are computed.

    Attributes:
        has_benchmark: Whether the header portfolio has a benchmark.
        has_weights: Whether there are current weights to measure trades from; a
            list has none, nor has a source whose weighted names are all left out.
        names: How many names a row would be fitted on.
        days: How many daily returns it would be fitted on.
        has_views: Whether views are typed on this source.
        black_litterman_ok: Whether Black-Litterman can take every one of those views
            (``lab_types.black_litterman_allows``).
    """

    has_benchmark: bool
    has_weights: bool
    names: int
    days: int
    has_views: bool
    black_litterman_ok: bool


@dataclass(frozen=True)
class _Case:
    """A row's optimiser, values and source, as the rules read them."""

    optimiser: Optimiser
    values: Mapping[str, SettingValue]
    context: RowContext

    @property
    def mean_risk(self) -> bool:
        return self.optimiser in _MEAN_RISK_ROWS

    @property
    def objective(self) -> SettingValue | None:
        # Only a mean-risk row has one, so no other passes for a minimum-risk row.
        return self.values.get("objective") if self.mean_risk else None

    @property
    def measure(self) -> SettingValue | None:
        return self.values.get("risk_measure")

    @property
    def measure_acts(self) -> bool:
        # A row that maximises return reads its measure only as the ceiling on risk.
        return self.objective != _MAX_RETURN or "most_risk" in self.values

    @property
    def fitted_on_risk_alone(self) -> bool:
        return self.objective == _MIN_RISK or self.optimiser in _HRP_AND_HERC

    @property
    def blends(self) -> bool:
        return self.values.get("views_method") == ViewMethod.BLACK_LITTERMAN.value

    @property
    def under_views(self) -> bool:
        return "views_method" in self.values and _views_ban(self) is None


_Rule = Callable[[_Case], str | None]


def _unless(acts: Callable[[_Case], bool], reason: str) -> _Rule:
    return lambda case: None if acts(case) else reason


def _takes_cost(case: _Case) -> bool:
    return case.mean_risk and case.objective != _MIN_RISK


def _takes_l1(case: _Case) -> bool:
    diversifies = case.optimiser is Optimiser.MAX_DIVERSIFICATION
    return diversifies or case.objective == _MAX_RATIO


def _takes_risk_aversion(case: _Case) -> bool:
    return case.optimiser is Optimiser.ROBUST_CVAR or case.objective == _MAX_UTILITY


def _has_tail_level(case: _Case) -> bool:
    robust_cvar = case.optimiser is Optimiser.ROBUST_CVAR
    return robust_cvar or case.measure in _MEASURES_WITH_A_LEVEL


def _takes_returns_method(case: _Case) -> bool:
    # A least return is a floor on the estimated return, even on a row that
    # otherwise reads none.
    if case.objective == _MIN_RISK and "least_return" not in case.values:
        return case.measure in _MEASURES_AROUND_THE_MEAN
    return case.mean_risk


def _takes_risk_method(case: _Case) -> bool:
    by_covariance = case.measure in _COVARIANCE_MEASURES
    if case.mean_risk:
        # A utility row on another measure rescales its risk aversion on a variance
        # solve over the estimates, so the method moves its weights too.
        rescaled = (
            case.objective == _MAX_UTILITY
            and case.measure not in _SECOND_MOMENT_MEASURES
        )
        return rescaled or (by_covariance and case.measure_acts)
    if case.optimiser in _HRP_AND_HERC:
        return by_covariance
    return case.optimiser in _ALWAYS_TAKE_RISK_METHOD


def _reads_a_robust_return(case: _Case) -> bool:
    return case.objective != _MIN_RISK or "least_return" in case.values


def _takes_uncertain_return(case: _Case) -> bool:
    robust = case.optimiser is Optimiser.ROBUST_MEAN_RISK
    return not robust or _reads_a_robust_return(case)


def _takes_uncertain_risk(case: _Case) -> bool:
    if case.optimiser is not Optimiser.ROBUST_MEAN_RISK:
        return True
    return case.measure == _VARIANCE and case.measure_acts


def _counting_clash(case: _Case) -> str | None:
    """Name the setting the solver that counts names cannot solve with."""
    robust = case.optimiser is Optimiser.ROBUST_MEAN_RISK
    if robust and _reads_a_robust_return(case):
        return "Most names cannot be solved with a robust estimate of the return."
    tracked = "tracking_error" in case.values and case.context.has_benchmark
    if tracked and not case.under_views:
        return "Most names cannot be solved with a tracking-error limit."
    return None


def _most_names_ban(case: _Case) -> str | None:
    if not case.mean_risk:
        return "Only a mean-risk row limits the number of names."
    if case.measure not in _MOST_NAMES_MEASURES:
        return (
            "Most names needs CVaR, CDaR, maximum or average drawdown, worst "
            "realisation, mean absolute deviation or first lower partial moment."
        )
    if case.values.get("l2"):
        return "Most names cannot be used with an L2 penalty."
    return _counting_clash(case)


def _unmoved_by_views(case: _Case) -> str | None:
    """Say why no view on any source could move the row; ``None`` when one could."""
    if case.optimiser is Optimiser.BENCHMARK_TRACKER:
        return (
            "It fits on returns over the benchmark, so a view on a name would mean "
            "something else."
        )
    if case.optimiser in _WITHOUT_VIEWS:
        return "This optimiser does not take your views."
    if case.fitted_on_risk_alone and case.measure in _POOLING_BLIND_MEASURES:
        return "Your views cannot move this risk measure on this row."
    unmoved = case.fitted_on_risk_alone and case.measure in _TAIL_MEASURES
    if case.blends and (case.optimiser is Optimiser.ROBUST_CVAR or unmoved):
        return "Black-Litterman cannot move this tail measure; entropy pooling can."
    return None


def _views_ban(case: _Case) -> str | None:
    """Say why the row's views cannot be applied; ``None`` when they can."""
    # Ahead of what the source lacks: a row no view could move says so either way.
    if (reason := _unmoved_by_views(case)) is not None:
        return reason
    if not case.context.has_views:
        return NO_VIEWS_REASON
    if case.blends and not case.context.black_litterman_ok:
        return "Black-Litterman takes only return views that say 'is'."
    return None


def _views_start_ban(case: _Case) -> str | None:
    if (reason := _views_ban(case)) is not None:
        return reason
    if not case.blends:
        return "Only Black-Litterman starts from an estimate."
    return None


def _too_slow(key: str, instead: str) -> _Rule:
    def rule(case: _Case) -> str | None:
        chosen = case.values.get(key)
        if not isinstance(chosen, str):
            return None
        limit = SLOW_LIMITS.get(chosen)
        if limit is None or case.context.names <= limit:
            return None
        name = _SLOW_CHOICE_NAMES[chosen]
        return f"{name} is too slow above {limit} names, so {instead} is used."

    return rule


# The first rule to speak for a key gives its reason, so what never acts on a row
# comes before what the source or another setting stops.
_RULES: tuple[tuple[tuple[str, ...], _Rule], ...] = (
    (
        _WEIGHT_LIMITS,
        _unless(
            lambda case: case.optimiser not in _WITHOUT_WEIGHT_LIMITS,
            "This optimiser takes no floor or cap.",
        ),
    ),
    (
        _SECTOR_LIMITS,
        _unless(
            lambda case: case.optimiser in _SECTOR_LIMITED,
            "This optimiser takes no sector limits.",
        ),
    ),
    (
        ("cost", "holding_years"),
        _unless(
            _takes_cost,
            "A cost needs a mean-risk row that maximises return, utility or ratio.",
        ),
    ),
    (
        ("cost", "holding_years"),
        _unless(
            lambda case: case.context.has_weights,
            "A cost on trades has no current weights to measure from.",
        ),
    ),
    (
        ("turnover",),
        _unless(
            lambda case: case.mean_risk,
            "Only a mean-risk row limits the most change per name.",
        ),
    ),
    (
        ("turnover",),
        _unless(
            lambda case: case.context.has_weights,
            "The most change per name has no current weights to measure from.",
        ),
    ),
    (
        ("tracking_error",),
        _unless(
            lambda case: case.mean_risk,
            "Only a mean-risk row takes a tracking-error limit.",
        ),
    ),
    (
        ("tracking_error",),
        _unless(
            lambda case: case.context.has_benchmark,
            "A tracking-error limit needs the portfolio's benchmark.",
        ),
    ),
    (
        ("tracking_error",),
        _unless(
            lambda case: not case.under_views,
            "A tracking-error limit is not used with your views.",
        ),
    ),
    (
        ("l1",),
        _unless(
            _takes_l1,
            "The L1 penalty acts only at maximum ratio and on max diversification.",
        ),
    ),
    (
        ("l2",),
        _unless(
            lambda case: case.optimiser in _L2_PENALISED,
            "This optimiser takes no L2 penalty.",
        ),
    ),
    (
        ("risk_aversion",),
        _unless(
            _takes_risk_aversion,
            "Risk aversion is used only at maximum utility and by robust CVaR.",
        ),
    ),
    (
        ("risk_free_rate",),
        _unless(
            lambda case: case.objective == _MAX_RATIO,
            "The risk-free rate is used only at maximum ratio.",
        ),
    ),
    (
        ("tail_level",),
        _unless(
            _has_tail_level,
            "A tail confidence level acts only with CVaR, EVaR, CDaR or EDaR.",
        ),
    ),
    (
        ("risk_measure", "tail_level"),
        _unless(
            lambda case: case.measure_acts,
            "A row that maximises return reads this only with a most risk ceiling.",
        ),
    ),
    (
        ("most_risk",),
        _unless(
            lambda case: case.objective != _MIN_RISK,
            "A row that minimises risk takes no ceiling on it.",
        ),
    ),
    (
        ("least_return",),
        _unless(
            lambda case: case.objective != _MAX_RETURN,
            "A row that maximises return takes no least return.",
        ),
    ),
    (("most_names",), _most_names_ban),
    (
        ("returns_method",),
        _unless(
            _takes_returns_method,
            "The return method does not change this row's weights.",
        ),
    ),
    (
        ("risk_method",),
        _unless(
            _takes_risk_method,
            "The risk method does not change this row's weights.",
        ),
    ),
    (
        ("returns_method", "risk_method", "half_life"),
        _unless(lambda case: not case.under_views, "Your views set the estimates."),
    ),
    # The library builds its own estimate from a half-life and reads no risk method.
    (
        ("risk_method",),
        _unless(
            lambda case: "half_life" not in case.values,
            "The half-life sets the risk estimate.",
        ),
    ),
    (("views_method",), _views_ban),
    (("views_start",), _views_start_ban),
    (
        ("mu_confidence",),
        _unless(
            _takes_uncertain_return,
            "A row that minimises risk uses no expected return without a least return.",
        ),
    ),
    (
        ("risk_uncertain",),
        _unless(
            _takes_uncertain_risk,
            "Only a variance row takes this; at maximum return it needs a most risk.",
        ),
    ),
    (("similarity",), _too_slow("similarity", "Pearson")),
    (("risk_method",), _too_slow("risk_method", "the usual risk method")),
)


def settings_of(optimiser: Optimiser) -> tuple[str, ...]:
    """Return the keys of the settings a row of ``optimiser`` has, in form order.

    A key listed here may still be greyed (``greyed``). The member rows of a stacking
    row are not a setting.

    Args:
        optimiser: The row's optimiser.
    """
    return _SETTINGS[optimiser]


def _defaults(optimiser: Optimiser) -> dict[str, SettingValue]:
    listed = settings_of(optimiser)
    return {
        **_DEFAULTS_OF_EVERY_ROW,
        **{key: value for key, value in _DEFAULTS.items() if key in listed},
        **_DEFAULTS_BY_OPTIMISER.get(optimiser, {}),
    }


def profile_values(constraint_set: ConstraintSet | None) -> dict[str, SettingValue]:
    """Return what a portfolio's profile sets on a row.

    Args:
        constraint_set: The header portfolio's profile, or ``None`` without one.

    Returns:
        Values by setting key, as a row holds them: the risk aversion on the
        profile's variance scale and the risk-free rate a year. ``budget``, the share
        to invest, is not a setting a row can change. ``most_names`` is absent when
        the profile sets none. Empty without a profile.

    Raises:
        KeyError: The profile holds an objective or estimator that has no mapping.
    """
    if constraint_set is None:
        return {}
    bounds = constraint_set.effective_bounds()
    estimator = constraint_set.moments_estimator.value
    returns_method, risk_method = _PROFILE_ESTIMATES[estimator]
    values: dict[str, SettingValue] = {
        "floor": bounds.min_weights,
        "cap": bounds.max_weights,
        "budget": bounds.budget,
        "objective": _PROFILE_OBJECTIVES[constraint_set.objective.value],
        "risk_measure": constraint_set.risk_measure.value,
        "risk_aversion": constraint_set.a_gamma,
        "tail_level": constraint_set.beta,
        "l1": constraint_set.l1_coef,
        "l2": constraint_set.l2_coef,
        "risk_free_rate": constraint_set.risk_free_rate or 0.0,
        "returns_method": returns_method,
        "risk_method": risk_method,
    }
    if constraint_set.cardinality is not None:
        values["most_names"] = constraint_set.cardinality
    return values


def row_values(
    row: OptRow, profile: Mapping[str, SettingValue]
) -> dict[str, SettingValue]:
    """Return the value of every setting a row is computed with.

    The defaults come first, then the profile's floor, cap, most names and share to
    invest, then the row's own changes. A starting row also takes from the profile
    what its run candidate takes: ``mean_risk`` all of it, ``min_risk`` the same but
    for minimum variance without penalties, ``hrp`` and ``risk_parity`` the
    estimates. Without a profile ``mean_risk`` is maximum ratio.

    Args:
        row: The row.
        profile: ``profile_values`` of the header portfolio's profile.

    Returns:
        Values by setting key, ``budget`` among them. A setting with no value until
        the owner types one is absent. Greyed settings are still here: drop what
        ``greyed`` names before passing anything to the optimiser.
    """
    starting = row.starting or ""
    taken = _TAKEN_BY_STARTING_ROW.get(starting, _LIMITS_TAKEN)
    values = _defaults(row.optimiser)
    values.update(_STARTING_DEFAULTS.get(starting, {}))
    values.update({key: profile[key] for key in taken if key in profile})
    values.update(_STARTING_OVER_PROFILE.get(starting, {}))
    values.update(row.settings)
    return values


def _case(
    optimiser: Optimiser,
    values: Mapping[str, SettingValue],
    context: RowContext,
) -> _Case:
    return _Case(optimiser, {**_defaults(optimiser), **values}, context)


def greyed(
    optimiser: Optimiser,
    values: Mapping[str, SettingValue],
    context: RowContext,
) -> dict[str, str]:
    """Say which settings do not act on a row, and why.

    Args:
        optimiser: The row's optimiser.
        values: The row's values, as ``row_values`` gives them; a setting left out
            takes its default.
        context: The source the row is computed on.

    Returns:
        A one-line reason by setting key. A key outside ``settings_of`` can be here
        too, so that a value the profile gave is dropped. ``views_method``,
        ``similarity`` and ``risk_method`` can be greyed for the value chosen while
        another value would act.
    """
    case = _case(optimiser, values, context)
    reasons: dict[str, str] = {}
    for keys, rule in _RULES:
        reason = rule(case)
        if reason is None:
            continue
        for key in keys:
            reasons.setdefault(key, reason)
    return reasons


def _tracker_without_benchmark(case: _Case) -> str | None:
    tracker = case.optimiser is Optimiser.BENCHMARK_TRACKER
    if tracker and not case.context.has_benchmark:
        return "The benchmark tracker needs the portfolio's benchmark."
    return None


def _robust_cvar_too_large(case: _Case) -> str | None:
    names, days = case.context.names, case.context.days
    too_large = names * days > _ROBUST_CVAR_MOST_CELLS
    if case.optimiser is Optimiser.ROBUST_CVAR and too_large:
        return (
            f"Robust CVaR is too slow for {names} names over {days} days; names "
            f"times days may be at most {_ROBUST_CVAR_MOST_CELLS:,}."
        )
    return None


def _measures_in_use(case: _Case) -> list[SettingValue | None]:
    measures = [case.values.get("inner_measure"), case.values.get("outer_measure")]
    if case.measure_acts:
        measures.append(case.measure)
    return measures


def _gini_too_large(case: _Case) -> str | None:
    names = case.context.names
    if names > _GINI_MOST_NAMES and _GINI in _measures_in_use(case):
        return (
            f"Gini mean difference is computed for at most {_GINI_MOST_NAMES} "
            f"names; this has {names}."
        )
    return None


def _most_names_too_large(case: _Case) -> str | None:
    names = case.context.names
    limited = "most_names" in case.values and _most_names_ban(case) is None
    if limited and names > _MOST_NAMES_MOST_NAMES:
        return (
            f"A most-names limit is computed for at most {_MOST_NAMES_MOST_NAMES} "
            f"names; this has {names}."
        )
    return None


_REFUSALS: tuple[_Rule, ...] = (
    _tracker_without_benchmark,
    _robust_cvar_too_large,
    _gini_too_large,
    _most_names_too_large,
)


def refusal(
    optimiser: Optimiser,
    values: Mapping[str, SettingValue],
    context: RowContext,
) -> str | None:
    """Say why a row is not computed at all.

    The member rows of a stacking row are not looked at; ask about each of them.

    Args:
        optimiser: The row's optimiser.
        values: The row's values, as ``row_values`` gives them.
        context: The source the row would be computed on.

    Returns:
        The reason in one line, or ``None`` when the row can be computed.
    """
    case = _case(optimiser, values, context)
    reasons = (check(case) for check in _REFUSALS)
    return next((reason for reason in reasons if reason is not None), None)
