"""MiFID risk-profile schema (deep_agent Fase-5 table) → optimizer knobs.

``ConstraintSet`` is the profiler's structured output: the double-binding
risk-aversion ``a_gamma`` (``min(tolerance, capacity)``), the objective and
downside risk-measure choices, the tail confidence ``beta``, the drawdown-ceiling
tiers ``nu1/nu2/nu3``, plus long-only bounds, ESG policy, universe filters and the
usual regularisation / estimator selectors. It is pure, serialisable, frozen
(hashable) pydantic-v2 data — constructing one imports **no** ``optimizer`` code.

``to_mean_risk_config`` is the bridge: it maps the MiFID vocabulary onto
``optimizer.optimization.MeanRiskConfig``, importing the optimizer **lazily inside
the method** so schema construction stays cheap and optimizer-free. The
``_OBJECTIVE_MAP`` / ``_RISK_MEASURE_MAP`` dicts hold plain enum-value strings (not
optimizer enum objects) for the same reason — they must be total (every fund enum
member maps; an unmapped member is a hard ``KeyError``, never a silent default).

Deliberately **not** mapped (``MeanRiskConfig`` has no field for them): the
``nu1/nu2/nu3`` drawdown ceilings, ``esg`` and ``universe_filters``, plus the
stored/validated-only ``horizon`` and ``uncertainty_level``.
The bound fund toolsets enforce the first three in code instead: ``esg`` exclusions
and the ``universe_filters`` instrument restrictions are screened
(``fund.tools.mandate``), ``universe_filters.max_position_cap`` tightens
``bounds.max_weights``, and ``backtest`` compares the worst loss inside any one-year
window with the ``nu`` ceilings, and ``risk_check`` blocks past ``nu2`` / ``nu3``
(``nu1`` only warns).
``beta`` **is** mapped onto ``cvar_beta`` / ``cdar_beta`` so a CVaR/CDaR profile
honours the client's chosen tail confidence (D34), and ``moments_estimator`` **is**
mapped onto ``prior_config`` (see ``to_moment_estimation_config``) so the covariance
the PM reads from ``estimate_moments`` is the covariance the optimizer solves under.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from fund.schemas.enums import (
    GicsSector,
    Horizon,
    MomentsEstimator,
    ObjectiveChoice,
    RiskMeasureChoice,
    UncertaintyLevel,
)

if TYPE_CHECKING:  # import only for the annotation; runtime import is method-local
    from optimizer.moments import MomentEstimationConfig
    from optimizer.optimization import MeanRiskConfig

__all__ = [
    "MOMENT_ESTIMATOR_MAP",
    "Bounds",
    "ConstraintSet",
    "EsgPolicy",
    "UniverseFilters",
]


class Bounds(BaseModel):
    """Per-asset weight bounds — long-only, fully invested, no leverage (D17)."""

    model_config = ConfigDict(frozen=True)

    min_weights: float = Field(default=0.0, ge=0.0)  # long-only: no shorts
    max_weights: float = Field(default=1.0, le=1.0)
    budget: float = Field(default=1.0, gt=0.0)  # fully invested


class EsgPolicy(BaseModel):
    """ESG constraints (D16): GICS-sector exclusions + optional thresholds.

    ``min_taxonomy`` / ``min_sfdr`` are proportions in ``[0, 1]`` (provider data
    lands later); ``pai_flags`` names the Principal Adverse Indicators to screen.
    ``look_through_tolerance`` is the largest share of a fund's weight allowed in an
    excluded sector, in ``[0, 1]``; the default 0.0 is the strictest reading, and a
    policy persisted without the field reads as that.
    """

    model_config = ConfigDict(frozen=True)

    exclusions: tuple[GicsSector, ...] = ()
    min_taxonomy: float | None = Field(default=None, ge=0.0, le=1.0)
    min_sfdr: float | None = Field(default=None, ge=0.0, le=1.0)
    pai_flags: tuple[str, ...] = ()
    look_through_tolerance: float = Field(default=0.0, ge=0.0, le=1.0)


class UniverseFilters(BaseModel):
    """Knowledge-&-experience universe restrictions (D32).

    Low K&E → exclude complex/leveraged instruments and cap per-position weight.
    Not mapped into ``MeanRiskConfig``: the fund toolsets enforce them in code —
    ``universe_filter`` drops, ``optimize_portfolio`` refuses and ``risk_check`` /
    ``place_orders`` fail a held complex or leveraged instrument, and
    ``max_position_cap`` tightens the optimizer's per-asset ceiling and the
    ``risk_check`` bound.
    """

    model_config = ConfigDict(frozen=True)

    no_complex: bool = False
    no_leverage: bool = False
    max_position_cap: float | None = Field(default=None, gt=0.0, le=1.0)


class ConstraintSet(BaseModel):
    """MiFID profile → optimizer knobs (deep_agent Fase-5 table).

    ``a_gamma`` is the ``min(risk_tolerance, loss_capacity)`` risk-aversion (the
    lower of the two binds), quoted on the variance-utility scale; the
    ``optimize_portfolio`` tool rescales it when ``risk_measure`` is a first-order
    one (CVaR, CDaR, max drawdown). ``beta`` is the tail-measure confidence used
    by CVaR/CDaR. ``nu1/nu2/nu3`` are escalating loss-ceiling tiers as fractions
    of capital (soft warning / hard ceiling / absolute stop) derived from the
    client's one-year loss tolerance; ``backtest`` compares the worst loss inside any
    one-year window with all three and reports the breached tiers, and
    ``risk_check`` blocks on the same comparison past ``nu2`` / ``nu3``. A ``nu2`` of
    0 means the client tolerates no loss at all and fails every invested book.
    """

    model_config = ConfigDict(frozen=True)

    portfolio_id: str
    base_currency: str = Field(pattern=r"^[A-Z]{3}$")  # ISO-4217
    a_gamma: float = Field(gt=0.0)
    objective: ObjectiveChoice
    risk_measure: RiskMeasureChoice
    beta: float = Field(default=0.95, gt=0.0, lt=1.0)  # tail confidence (CVaR/CDaR)
    nu1: float = Field(ge=0.0, le=1.0)  # loss ceiling tiers (fractions of
    nu2: float = Field(ge=0.0, le=1.0)  # capital) — mapped to nothing here;
    nu3: float = Field(ge=0.0, le=1.0)  # compared by ``backtest``/``risk_check``
    horizon: Horizon
    esg: EsgPolicy = EsgPolicy()
    universe_filters: UniverseFilters = UniverseFilters()
    bounds: Bounds = Bounds()
    cardinality: int | None = Field(default=None, gt=0)
    moments_estimator: MomentsEstimator = MomentsEstimator.LEDOIT_WOLF
    uncertainty_level: UncertaintyLevel = UncertaintyLevel.NONE
    l1_coef: float = Field(default=0.0, ge=0.0)
    l2_coef: float = Field(default=0.0, ge=0.0)
    risk_free_rate: float | None = None  # None → 0.0 at map time

    def effective_bounds(self) -> Bounds:
        """Weight bounds with the K&E per-position cap folded in.

        A low-knowledge client carries a hard ``universe_filters.max_position_cap``
        that must bind the optimizer and the risk gate like any other weight
        ceiling. The tighter of the explicit ``bounds.max_weights`` and the cap
        wins, so a cap can never loosen an explicit bound. Derived on read rather
        than baked into ``bounds`` so profiles already persisted without the cap
        are enforced too.

        Returns:
            ``bounds`` itself when no cap tightens it, else a copy whose
            ``max_weights`` is the cap.
        """
        cap = self.universe_filters.max_position_cap
        if cap is None or cap >= self.bounds.max_weights:
            return self.bounds
        return self.bounds.model_copy(update={"max_weights": cap})

    def to_moment_estimation_config(self) -> MomentEstimationConfig:
        """Map ``moments_estimator`` onto the optimizer's moment configuration.

        The one mapping behind both ``estimate_moments`` (what the PM reads) and the
        optimizer's prior (what it solves under), so the two cannot disagree.
        Imports ``optimizer`` lazily, like :meth:`to_mean_risk_config`.

        Returns:
            A ``MomentEstimationConfig`` selecting the mean and covariance estimators
            of ``moments_estimator``; every other knob keeps the library default.

        Raises:
            KeyError: If ``moments_estimator`` holds a value absent from the map.
        """
        from optimizer.moments import (
            CovEstimatorType,
            MomentEstimationConfig,
            MuEstimatorType,
        )

        mu, cov = MOMENT_ESTIMATOR_MAP[self.moments_estimator]
        return MomentEstimationConfig(
            mu_estimator=MuEstimatorType(mu), cov_estimator=CovEstimatorType(cov)
        )

    def to_mean_risk_config(self) -> MeanRiskConfig:
        """Map this constraint set onto a ``MeanRiskConfig``.

        Imports ``optimizer`` lazily so that constructing a ``ConstraintSet``
        never pulls in the optimizer stack; see module docstring for rationale.

        Returns:
            A ``MeanRiskConfig`` populated from this constraint set's fields.

        Raises:
            KeyError: If ``objective`` or ``risk_measure`` holds a value absent
                from the mapping tables.
        """
        from optimizer.optimization import (
            MeanRiskConfig,
            ObjectiveFunctionType,
            RiskMeasureType,
        )

        bounds = self.effective_bounds()
        return MeanRiskConfig(
            objective=ObjectiveFunctionType(_OBJECTIVE_MAP[self.objective]),
            risk_measure=RiskMeasureType(_RISK_MEASURE_MAP[self.risk_measure]),
            risk_aversion=self.a_gamma,
            min_weights=bounds.min_weights,
            max_weights=bounds.max_weights,
            budget=bounds.budget,
            cardinality=self.cardinality,
            cvar_beta=self.beta,
            cdar_beta=self.beta,
            l1_coef=self.l1_coef,
            l2_coef=self.l2_coef,
            risk_free_rate=0.0 if self.risk_free_rate is None else self.risk_free_rate,
            prior_config=self.to_moment_estimation_config(),
        )


# ---------------------------------------------------------------------------
# MiFID → optimizer enum maps (total; plain strings keep construction lazy).
# ---------------------------------------------------------------------------
# Objective spectrum: protection → MinRisk, the income/growth middle rides the
# risk-aversion slider via MAXIMIZE_UTILITY, max → MAXIMIZE_RATIO. Values are
# optimizer enum *strings*; to_mean_risk_config rebuilds the enum so this module
# imports no optimizer code at construction time.
_OBJECTIVE_MAP: dict[ObjectiveChoice, str] = {
    ObjectiveChoice.PROTECTION: "minimize_risk",
    ObjectiveChoice.INCOME: "maximize_utility",
    ObjectiveChoice.GROWTH: "maximize_utility",
    ObjectiveChoice.MAX: "maximize_ratio",
}

# Fund MomentsEstimator -> (optimizer mu estimator, covariance estimator) values.
# ``EW`` is the library's own adaptive pairing, exponentially weighted on both
# moments; the others keep the plain empirical mean and vary the covariance.
MOMENT_ESTIMATOR_MAP: Mapping[MomentsEstimator, tuple[str, str]] = MappingProxyType(
    {
        MomentsEstimator.LEDOIT_WOLF: ("empirical", "ledoit_wolf"),
        MomentsEstimator.EMPIRICAL: ("empirical", "empirical"),
        MomentsEstimator.EW: ("ew", "ew"),
    }
)

# The downside subset maps 1:1 by name onto RiskMeasureType.
_RISK_MEASURE_MAP: dict[RiskMeasureChoice, str] = {
    RiskMeasureChoice.VARIANCE: "variance",
    RiskMeasureChoice.SEMI_VARIANCE: "semi_variance",
    RiskMeasureChoice.CVAR: "cvar",
    RiskMeasureChoice.CDAR: "cdar",
    RiskMeasureChoice.MAX_DRAWDOWN: "max_drawdown",
}
