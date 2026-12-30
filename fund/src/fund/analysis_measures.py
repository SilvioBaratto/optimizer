"""Risk and behaviour figures of one set of constant weights over one history.

The figures are those of a portfolio held at these weights every day, its uninvested
rest earning nothing, at a zero risk-free rate.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
import pandas as pd
from skfolio import Portfolio, RiskMeasure
from skfolio.measures import cvar, value_at_risk

from fund.analysis_types import (
    MIN_DAYS_99,
    MIN_SHARED_DAYS,
    ROLLING_DAYS,
    BehaviourFigures,
    RiskFigures,
    RiskMeasureName,
    RiskShare,
    RollingFigure,
    TailLoss,
)

# A daily dispersion below this is the float noise of a constant series, and a ratio
# over it would read as enormous instead of undefined.
_FLAT = 1e-12
_PERCENT = 100.0
_GROWTH_BASE = 100.0
_SHORTFALL_LEVEL = 0.95
# Each tail level with the fewest days that can show it.
_TAIL_LEVELS = ((_SHORTFALL_LEVEL, 1), (0.99, MIN_DAYS_99))
_RISK_MEASURES = {
    RiskMeasureName.VOLATILITY: RiskMeasure.STANDARD_DEVIATION,
    RiskMeasureName.SHORTFALL: RiskMeasure.CVAR,
}


class _Comparison(NamedTuple):
    beta: float | None
    tracking_error: float | None
    benchmark_from: dt.date | None
    benchmark_growth: tuple[float | None, ...]


def _portfolio(
    returns: pd.DataFrame, weights: Mapping[str, float], periods: int
) -> Portfolio:
    # Left to its defaults skfolio sums returns into drawdowns rather than compounding
    # them, and counts as downside what falls below the mean rather than below zero.
    return Portfolio(
        returns[list(weights)],
        list(weights.values()),
        risk_free_rate=0.0,
        min_acceptable_return=0.0,
        annualization_factor=periods,
        compounded=True,
        cvar_beta=_SHORTFALL_LEVEL,
    )


def _dates(calendar: pd.Index) -> tuple[dt.date, ...]:
    return tuple(pd.DatetimeIndex(calendar).date)


def _gaps(values: pd.Series) -> tuple[float | None, ...]:
    return tuple(float(value) if math.isfinite(value) else None for value in values)


def _tail_loss(daily: np.ndarray, level: float, fewest_days: int) -> TailLoss:
    if len(daily) < fewest_days:
        return TailLoss(level, None, None)
    # Adding zero turns a -0.0 loss, which would be shown with its sign, into 0.0.
    return TailLoss(
        level,
        float(value_at_risk(daily, beta=level)) + 0.0,
        float(cvar(daily, beta=level)) + 0.0,
    )


def _risk_shares(
    portfolio: Portfolio, weights: Mapping[str, float], measure: RiskMeasureName
) -> tuple[RiskShare, ...]:
    chosen = _RISK_MEASURES[measure]
    shares: list[float | None] = [None] * len(weights)
    if float(getattr(portfolio, chosen.value)) > _FLAT:
        # skfolio estimates contributions by finite differences, so they are divided
        # by their own sum, which keeps the shares adding up to 1.
        parts = np.asarray(portfolio.contribution(measure=chosen))
        shares = list((parts / parts.sum()).tolist())
    rows = [
        RiskShare(ticker, weight, share)
        for (ticker, weight), share in zip(weights.items(), shares, strict=True)
    ]
    return tuple(sorted(rows, key=lambda row: row.share or 0.0, reverse=True))


def risk_figures(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    *,
    measure: RiskMeasureName | str,
    periods: int,
) -> RiskFigures:
    """Compute how much a portfolio held at constant weights could lose.

    Args:
        returns: Daily linear returns without gaps on a ``DatetimeIndex``, at least
            two days of them; ``MIN_SHARED_DAYS`` is the caller's to enforce.
        weights: Weight of each holding, every one a column of ``returns``. What
            they leave of 1 is cash earning nothing.
        measure: A ``RiskMeasureName`` or its value: the risk that is shared out
            between the holdings.
        periods: Trading days in a year.

    Returns:
        The one-day losses, volatility, drawdown and each holding's share of the risk.

    Raises:
        KeyError: A weight has no column in ``returns``.
        ValueError: ``measure`` is not the value of a ``RiskMeasureName``.
    """
    chosen_measure = RiskMeasureName(measure)
    portfolio = _portfolio(returns, weights, periods)
    return RiskFigures(
        tails=tuple(
            _tail_loss(portfolio.returns, level, fewest_days)
            for level, fewest_days in _TAIL_LEVELS
        ),
        volatility=float(portfolio.annualized_standard_deviation),
        max_drawdown=float(portfolio.max_drawdown) + 0.0,
        shares=_risk_shares(portfolio, weights, chosen_measure),
        dates=_dates(returns.index),
        drawdown=tuple((portfolio.drawdowns * _PERCENT).tolist()),
    )


def _on_calendar(benchmark: pd.Series | None, calendar: pd.DatetimeIndex) -> pd.Series:
    """Restate benchmark returns on the portfolio's days, NaN outside its history."""
    own = pd.Series(dtype=float) if benchmark is None else benchmark.dropna()
    if own.empty:
        return pd.Series(np.nan, index=calendar)
    within = own[(own.index >= calendar[0]) & (own.index <= calendar[-1])]
    # A day only the benchmark traded compounds into the next portfolio day.
    next_days = calendar[calendar.searchsorted(within.index)]
    compounded = (1.0 + within).groupby(next_days).prod() - 1.0
    # Inside its history a day without a benchmark return is its market's holiday.
    # Outside it there is nothing to compare, and a zero would invent flat days.
    covered = (calendar >= own.index[0]) & (calendar <= own.index[-1])
    return compounded.reindex(calendar, fill_value=0.0).where(covered)


def _growth(daily: pd.Series) -> pd.Series:
    """Return the growth of 100 invested at the close of the first day."""
    wealth = (1.0 + daily).cumprod()
    return _GROWTH_BASE * wealth / wealth.iloc[0]


def _compare(daily: pd.Series, benchmark: pd.Series, periods: int) -> _Comparison:
    compared = benchmark.dropna()
    if compared.empty:
        return _Comparison(None, None, None, ())
    beta = tracking_error = None
    if len(compared) >= MIN_SHARED_DAYS:
        own = daily[compared.index]
        tracking_error = float((own - compared).std()) * math.sqrt(periods)
        if compared.std() > _FLAT:
            beta = float(own.cov(compared) / compared.var())
    return _Comparison(
        beta,
        tracking_error,
        _dates(compared.index)[0],
        _gaps(_growth(compared).reindex(daily.index)),
    )


def _rolling(
    daily: pd.Series, benchmark: pd.Series, figure: RollingFigure, periods: int
) -> tuple[float | None, ...]:
    if len(daily) <= ROLLING_DAYS:
        return ()
    window = daily.rolling(ROLLING_DAYS)
    if figure is RollingFigure.BETA:
        variance = benchmark.rolling(ROLLING_DAYS).var()
        return _gaps(window.cov(benchmark) / variance.where(variance > _FLAT**2))
    spread = window.std()
    if figure is RollingFigure.VOLATILITY:
        return _gaps(spread * math.sqrt(periods))
    return _gaps(window.mean() / spread.where(spread > _FLAT) * math.sqrt(periods))


def behaviour_figures(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    benchmark: pd.Series | None,
    *,
    rolling: RollingFigure | str,
    periods: int,
) -> BehaviourFigures:
    """Compute how a portfolio held at constant weights would have behaved.

    Args:
        returns: Daily linear returns without gaps on a ``DatetimeIndex``, at least
            two days of them; ``MIN_SHARED_DAYS`` is the caller's to enforce.
        weights: Weight of each holding, every one a column of ``returns``. What
            they leave of 1 is cash earning nothing.
        benchmark: Daily linear returns of the benchmark (not its prices) in the
            same currency, on its own trading days of a ``DatetimeIndex``. Its
            returns are restated on the days of ``returns`` and compared only
            within its own history. NaN entries are ignored; ``None`` compares
            with nothing.
        rolling: A ``RollingFigure`` or its value: the figure followed over the
            trailing ``ROLLING_DAYS``.
        periods: Trading days in a year.

    Returns:
        The yearly figures, the comparison with the benchmark and the series to draw.

    Raises:
        KeyError: A weight has no column in ``returns``.
        ValueError: ``rolling`` is not the value of a ``RollingFigure``.
    """
    followed = RollingFigure(rolling)
    portfolio = _portfolio(returns, weights, periods)
    calendar = pd.DatetimeIndex(returns.index)
    daily = pd.Series(portfolio.returns, index=calendar)
    restated = _on_calendar(benchmark, calendar)
    comparison = _compare(daily, restated, periods)
    varies = portfolio.standard_deviation > _FLAT
    loses = portfolio.semi_deviation > _FLAT
    wealth = portfolio.cumulative_returns[-1]
    return BehaviourFigures(
        annual_return=float(wealth ** (periods / len(daily)) - 1.0),
        volatility=float(portfolio.annualized_standard_deviation),
        sharpe=float(portfolio.annualized_sharpe_ratio) if varies else None,
        sortino=float(portfolio.annualized_sortino_ratio) if loses else None,
        max_drawdown=float(portfolio.max_drawdown) + 0.0,
        best_day=float(daily.max()),
        worst_day=float(daily.min()),
        dates=_dates(calendar),
        growth=tuple(_growth(daily).tolist()),
        rolling=_rolling(daily, restated, followed, periods),
        **comparison._asdict(),
    )
