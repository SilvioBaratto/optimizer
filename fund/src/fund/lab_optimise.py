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
import pandas as pd
from optimizer.moments import MomentEstimationConfig
from optimizer.optimization import MeanRiskConfig
from optimizer.validation._factory import check_index_alignment

from fund.analysis_period import reweight, shared_period
from fund.analysis_types import LIMITER_GRACE_DAYS, WINDOWS, Window
from fund.lab_optimise_kwargs import binding_most_names
from fund.lab_optimise_models import RowSetup, build_estimator, with_row_values
from fund.lab_optimise_reasons import (
    FAILED,
    POOLING_REMEDY,
    failure_reason,
    limits_reason,
    row_notes,
    views_reason,
)
from fund.lab_types import ViewMethod, ViewStart, black_litterman_allows
from fund.lab_view_words import named_views, refusal_words
from fund.lab_views import viewed_prior
from fund.opt_rules import (
    RowContext,
    greyed,
    profile_values,
    refusal,
    row_values,
    settings_of,
)
from fund.opt_types import (
    MIN_STACK_MEMBERS,
    OptBook,
    Optimiser,
    OptRow,
    RowFit,
    SettingValue,
)
from fund.periods import periods_per_year
from fund.schemas.candidates import CANDIDATE_IDS
from fund.tools.optimize import clean_weights, profile_config

if TYPE_CHECKING:
    import datetime as dt

    from fund.analysis_types import Period
    from fund.lab_types import View
    from fund.lab_views import ViewedPrior
    from fund.schemas.constraint_set import ConstraintSet

__all__ = ["OptInputs", "fit_row", "named_weights", "opt_inputs", "prepare_row"]

logger = logging.getLogger(__name__)

_NO_WEIGHTS = "the method produced no weights"
_NON_FINITE = "the method returned non-finite weights"
_TOO_FEW_MEMBERS = "A stack needs two or more member rows."
_NOTHING_MOVES = "No price moved in these days, so your views cannot be used."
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
            without one, or with one that does not cover those days.
        views: The views typed on this source.
        sectors: The sector of each company, by name.
        candidate_method: The estimator the run's candidates recorded, if any.
        prices: Closes of the names over the chosen window, gaps where a name has no
            price; a row needs returns for at least half their median history.
            ``None`` leaves that rule out. ``fit_row`` does not read it.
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
    prices: pd.DataFrame | None = None


def opt_inputs(
    book: OptBook,
    *,
    window: Window | str,
    dropped: frozenset[str],
    views: tuple[View, ...],
) -> tuple[OptInputs, Period]:
    """Cut what was read to one window, ready for the rows to be fitted on.

    Nothing is read. The weight of a name left out passes to the names that stay.

    Args:
        book: What was read about the source.
        window: A ``Window`` or its value, counted back from the period's end.
        dropped: Names to leave out; names the book does not price are ignored.
        views: The views typed on the source.

    Returns:
        The inputs and the period they cover. ``current`` is ``None`` for a list
        and when no name with a weight is kept.

    Raises:
        ValueError: ``window`` is not a known value.
    """
    read = book.book
    returns, period = shared_period(read.prices, window=window, dropped=dropped)
    # Empty weights are not a book of cash: costs and turnover have no start then.
    current = (
        None
        if read.weights is None
        else reweight(read.weights, returns.columns) or None
    )
    inputs = OptInputs(
        returns=returns,
        periods=periods_per_year(returns.index),
        constraint_set=book.constraint_set,
        current=current,
        sector_split=book.sector_split,
        benchmark=_benchmark_returns(book.benchmark_prices, period, returns.index),
        views=views,
        sectors=read.sectors,
        candidate_method=read.candidate_method,
        prices=_window_closes(read.prices.loc[:, returns.columns], window, period.end),
    )
    return inputs, period


def _window_closes(
    closes: pd.DataFrame, window: Window | str, end: dt.date | None
) -> pd.DataFrame:
    """Cut closes to the window, each name from its own first day inside it.

    Cut at the shared start instead, every name would show the same history and the
    rule on half the median history would pass any young name.
    """
    if end is None:
        return closes
    last = pd.Timestamp(end)
    days_back = WINDOWS[Window(window)]
    first = None if days_back is None else last - pd.Timedelta(days=days_back)
    return closes.loc[first:last]


def _benchmark_returns(
    closes: pd.Series | None, period: Period, days: pd.Index
) -> pd.Series | None:
    """Restate the benchmark's returns on the days of the fit.

    A day its market was shut is flat, as a holding's is, and a day only it traded
    counts in the next. ``None`` when it starts after the period or stopped before
    it: a row would be fitted on made-up returns as if they were real.
    """
    if closes is None or period.start is None or days.empty:
        return None
    priced = closes.dropna()
    stopped = days[-1] - pd.Timedelta(days=LIMITER_GRACE_DAYS)
    if priced.empty or priced.index[-1] < stopped:
        return None
    span = days.insert(0, pd.Timestamp(period.start))
    on_days = priced.reindex(span, method="ffill")
    return None if on_days.isna().any() else on_days.pct_change().iloc[1:]


def fit_row(row: OptRow, inputs: OptInputs) -> RowFit:
    """Compute the weights of ``row`` on ``inputs``.

    Args:
        row: The row; a setting the rules grey on this source is not used. A row
            that asks for views the source cannot give computes nothing.
        inputs: The source's returns and what its portfolio's profile sets.

    Returns:
        The weights of every name, with a note on each limit the row shows but could
        not apply in full, or why there are none. Under the views a name that never
        moves has weight 0. Never raises: the cause of a failed solve is logged and
        the reason names the row's limits.
    """
    try:
        left_out = _left_out_by_views(row, inputs)
        moving = [name for name in inputs.returns.columns if name not in left_out]
        if left_out and not moving:
            return RowFit(None, _NOTHING_MOVES)
        fitted = replace(inputs, returns=inputs.returns[moving])
        setup = prepare_row(row, fitted, left_out)
        if isinstance(setup, str):
            return RowFit(None, setup)
        return _over_every_name(_solved(setup), inputs.returns.columns, left_out)
    except Exception:
        # Whatever the library raises, the screen shows one line, never its trace.
        logger.warning("row %r could not be fitted", row.label, exc_info=True)
        return RowFit(None, FAILED)


def _left_out_by_views(row: OptRow, inputs: OptInputs) -> tuple[str, ...]:
    """Name what a row under the views is not fitted on: what never moves."""
    if not _reached_by_views(row, inputs):
        return ()
    return tuple(inputs.returns.columns[inputs.returns.nunique() <= 1])


def _reached_by_views(row: OptRow, inputs: OptInputs) -> bool:
    """Say whether the views reach a row or, however deep, one it combines."""
    # Stacked rows are fitted on the same names, so one that uses the views leaves a
    # name out for all of them.
    _, _, live = _acting(row, inputs)
    members = row.members if row.optimiser is Optimiser.STACKING else ()
    return "views_method" in live or any(
        _reached_by_views(member, inputs) for member in members
    )


def _over_every_name(fit: RowFit, names: pd.Index, left_out: tuple[str, ...]) -> RowFit:
    if not left_out or fit.weights is None:
        return fit
    weights = {str(name): fit.weights.get(str(name), 0.0) for name in names}
    note = f"Never moves, so given no weight: {', '.join(left_out)}."
    return RowFit(weights, notes=(note, *fit.notes))


def _solved(setup: RowSetup) -> RowFit:
    try:
        model = build_estimator(setup)
        weights = _weights(model, setup)
    except Exception:
        logger.warning("row %r could not be solved", setup.row.label, exc_info=True)
        return RowFit(None, failure_reason(setup.values))
    notes = setup.notes + ((_UNPROVEN,) if _stopped_early(model) else ())
    return RowFit(weights, notes=notes)


def _acting(
    row: OptRow, inputs: OptInputs
) -> tuple[dict[str, SettingValue], dict[str, str], dict[str, SettingValue]]:
    """Return the row's values, why some are greyed, and those that reach it."""
    values = row_values(row, profile_values(inputs.constraint_set))
    unused = greyed(row.optimiser, values, _context(inputs))
    # A value for a setting the optimiser does not have must not reach it either.
    has = {*settings_of(row.optimiser), "budget"}
    live = {k: v for k, v in values.items() if k in has and k not in unused}
    return values, unused, live


def prepare_row(
    row: OptRow,
    inputs: OptInputs,
    left_out: tuple[str, ...] = (),
    *,
    member: bool = False,
) -> RowSetup | str:
    """Settle what a row is solved with: its live settings, limits and estimates.

    Args:
        row: The row.
        inputs: The returns it is solved on and what the profile sets.
        left_out: Names of the source not in ``inputs``, because the row uses the
            views and they never move.
        member: Whether a stacking row combines this one.

    Returns:
        The row ready to be built, or in one line why it cannot be computed.
    """
    values, unused, live = _acting(row, inputs)
    context = _context(inputs)
    reason = (
        refusal(row.optimiser, values, context)
        or views_reason(row.optimiser, values, context, inputs.views)
        or limits_reason(row.optimiser, live, inputs, left_out)
    )
    if reason is not None:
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
    if row.optimiser is Optimiser.STACKING:
        return _with_members(setup, left_out)
    return _with_views(setup)


def _with_views(setup: RowSetup) -> RowSetup | str:
    """Give a row that uses the views its estimates, or say why they give none."""
    if "views_method" not in setup.values:
        return setup
    viewed = _viewed(setup.values, setup.inputs)
    if viewed.prior is None:
        return refusal_words(setup.inputs.views, viewed.result, POOLING_REMEDY)
    notes = setup.notes
    if inactive := viewed.result.inactive:
        notes += (f"Not applied to these names: {named_views(inactive)}.",)
    return replace(setup, prior=viewed.prior, notes=notes)


def _viewed(values: Mapping[str, SettingValue], inputs: OptInputs) -> ViewedPrior:
    start = values.get("views_start", ViewStart.CANDIDATES.value)
    return viewed_prior(
        inputs.returns,
        inputs.views,
        method=ViewMethod(values["views_method"]),
        start=ViewStart(start),
        sectors=inputs.sectors,
        weights=inputs.current,
        candidate_method=inputs.candidate_method,
        periods=inputs.periods,
    )


def _with_members(setup: RowSetup, left_out: tuple[str, ...]) -> RowSetup | str:
    if len(setup.row.members) < MIN_STACK_MEMBERS:
        return _TOO_FEW_MEMBERS
    members: list[RowSetup] = []
    notes = list(setup.notes)
    for row in setup.row.members:
        member = prepare_row(row, setup.inputs, left_out, member=True)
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
    return named_weights(solved, setup)


def named_weights(solved: np.ndarray, setup: RowSetup) -> dict[str, float]:
    """Return solved weights by name, without solver noise and within the row's bounds.

    Args:
        solved: One finite weight per name of the row, as its solver left them.
        setup: The row they were solved for.

    Returns:
        The weight of each name, adding to the share the row invests.
    """
    cleaned = clean_weights(solved, _final_bounds(setup))
    return {
        str(name): float(weight)
        for name, weight in zip(setup.inputs.returns.columns, cleaned, strict=True)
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
