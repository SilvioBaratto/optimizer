"""Fit one row of the optimiser screen on the returns of the source's names.

A starting row goes through the settings and the solve of its run candidate
(``fund.tools.candidates``), so on the same returns it gives the same weights.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from optimizer.moments import MomentEstimationConfig
from optimizer.optimization import MeanRiskConfig
from optimizer.validation._factory import check_index_alignment

from fund.lab_optimise_kwargs import binding_most_names
from fund.lab_optimise_models import RowSetup, build_estimator, with_row_values
from fund.lab_optimise_reasons import (
    FAILED,
    failure_reason,
    limits_reason,
    row_notes,
)
from fund.lab_types import black_litterman_allows
from fund.opt_rules import (
    RowContext,
    greyed,
    profile_values,
    refusal,
    row_values,
    settings_of,
)
from fund.opt_types import Optimiser, OptRow, RowFit, SettingValue
from fund.schemas.candidates import CANDIDATE_IDS
from fund.tools.optimize import clean_weights, profile_config

if TYPE_CHECKING:
    import pandas as pd

    from fund.lab_types import View
    from fund.schemas.constraint_set import ConstraintSet

__all__ = ["OptInputs", "fit_row"]

logger = logging.getLogger(__name__)

_NO_WEIGHTS = "the method produced no weights"
_NON_FINITE = "the method returned non-finite weights"
_TOO_FEW_MEMBERS = "A stack needs two or more member rows."
_UNPROVEN = "The solver stopped early: not proven the best."
# Their weights are solved for a share of 1 and scaled to the share to invest.
_SOLVED_FOR_ONE = frozenset(Optimiser) - {
    Optimiser.MEAN_RISK,
    Optimiser.ROBUST_MEAN_RISK,
    Optimiser.ROBUST_CVAR,
}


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

    Args:
        row: The row; a setting the rules grey on this source is not used.
        inputs: The source's returns and what its portfolio's profile sets.

    Returns:
        The weights of every name, with a note on each limit the row shows but could
        not apply in full, or why there are none. Never raises: the cause of a failed
        solve is logged and the reason names the row's limits.
    """
    try:
        setup = _prepare(row, inputs, member=False)
        if isinstance(setup, str):
            return RowFit(None, setup)
        return _solved(setup)
    except Exception:
        # Whatever the library raises, the screen shows one line, never its trace.
        logger.warning("row %r could not be fitted", row.label, exc_info=True)
        return RowFit(None, FAILED)


def _solved(setup: RowSetup) -> RowFit:
    try:
        model = build_estimator(setup)
        weights = _weights(model, setup)
    except Exception:
        logger.warning("row %r could not be solved", setup.row.label, exc_info=True)
        return RowFit(None, failure_reason(setup.values))
    notes = setup.notes + ((_UNPROVEN,) if _stopped_early(model) else ())
    return RowFit(weights, notes=notes)


def _prepare(row: OptRow, inputs: OptInputs, *, member: bool) -> RowSetup | str:
    """Return the row ready to be built, or why it cannot be computed."""
    values = row_values(row, profile_values(inputs.constraint_set))
    context = _context(inputs)
    if (reason := refusal(row.optimiser, values, context)) is not None:
        return reason
    unused = greyed(row.optimiser, values, context)
    # A value for a setting the optimiser does not have must not reach it either.
    has = {*settings_of(row.optimiser), "budget"}
    live = {k: v for k, v in values.items() if k in has and k not in unused}
    if (reason := limits_reason(row.optimiser, live, inputs)) is not None:
        return reason
    unit = member or row.optimiser in _SOLVED_FOR_ONE
    scale = cast("float", live["budget"]) if unit else 1.0
    setup = RowSetup(
        row=row,
        values=live,
        inputs=inputs,
        shared=_shared_config(row, live, inputs, scale),
        scale=scale,
        notes=row_notes(values, unused, inputs),
    )
    return _with_members(setup) if row.optimiser is Optimiser.STACKING else setup


def _with_members(setup: RowSetup) -> RowSetup | str:
    if len(setup.row.members) < 2:
        return _TOO_FEW_MEMBERS
    members: list[RowSetup] = []
    notes = list(setup.notes)
    for row in setup.row.members:
        member = _prepare(row, setup.inputs, member=True)
        if isinstance(member, str):
            return f"Member {row.label}: {member}"
        members.append(member)
        notes += [f"Member {row.label}: {note}" for note in member.notes]
    return replace(setup, members=tuple(members), notes=tuple(notes))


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


def _shared_config(
    row: OptRow,
    values: Mapping[str, SettingValue],
    inputs: OptInputs,
    scale: float,
) -> MeanRiskConfig:
    # Only a starting row stands for a run's candidate, so only it takes what the run
    # fits with; another row is fitted with what it shows.
    if row.starting in CANDIDATE_IDS and inputs.constraint_set is not None:
        base = profile_config(inputs.constraint_set, inputs.periods)
    else:
        base = MeanRiskConfig(prior_config=MomentEstimationConfig())
    return with_row_values(base, values, inputs.periods, scale)


def _weights(model: Any, setup: RowSetup) -> dict[str, float]:
    returns = setup.inputs.returns
    if setup.needs_benchmark:
        benchmark = setup.inputs.benchmark
        check_index_alignment(returns, "benchmark", benchmark)
        model.fit(returns, benchmark)
    else:
        model.fit(returns)
    if model.weights_ is None:
        raise ValueError(_NO_WEIGHTS)
    solved = np.asarray(model.weights_, dtype=float)
    if not np.all(np.isfinite(solved)):
        raise ValueError(_NON_FINITE)
    cleaned = clean_weights(solved, _final_bounds(setup))
    return {
        str(name): float(weight)
        for name, weight in zip(returns.columns, cleaned, strict=True)
    }


def _final_bounds(setup: RowSetup) -> MeanRiskConfig:
    """Return the share to invest and the bounds the row's weights must meet."""
    values = setup.values
    floor = cast("float", values.get("floor", 0.0))
    # A floor under a limit on the names holds only the names held.
    if binding_most_names(values, setup.inputs.returns.shape[1]) is not None:
        floor = 0.0
    return replace(
        setup.shared,
        budget=cast("float", values["budget"]),
        min_weights=floor,
        max_weights=cast("float", values.get("cap", np.inf)),
    )


def _stopped_early(model: Any) -> bool:
    """Say whether a solve that counts names ended without proving its answer."""
    fitted = [model, *getattr(model, "estimators_", [])]
    problems = (getattr(estimator, "problem_", None) for estimator in fitted)
    return any(p is not None and p.status != "optimal" for p in problems)
