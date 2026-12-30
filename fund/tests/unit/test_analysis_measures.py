"""Risk and behaviour figures of constant weights, checked against worked values."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from fund.analysis_measures import behaviour_figures, risk_figures
from fund.analysis_types import RiskMeasureName, RollingFigure

_YEAR = 252


def _returns(**daily: Sequence[float]) -> pd.DataFrame:
    frame = pd.DataFrame(daily)
    frame.index = pd.bdate_range("2023-01-02", periods=len(frame))
    return frame


def _noise(days: int, seed: int = 7) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0005, 0.01, days)


def _risk(returns: pd.DataFrame, measure: str = "volatility"):
    weights = dict.fromkeys(returns.columns, 1.0 / len(returns.columns))
    return risk_figures(returns, weights, measure=measure, periods=_YEAR)


def _behaviour(
    returns: pd.DataFrame,
    benchmark: pd.Series | None = None,
    rolling: str = "volatility",
):
    weights = dict.fromkeys(returns.columns, 1.0 / len(returns.columns))
    return behaviour_figures(
        returns, weights, benchmark, rolling=rolling, periods=_YEAR
    )


def test_cash_earns_nothing() -> None:
    returns = _returns(A=_noise(30, seed=1), B=_noise(30, seed=2))
    expected = 0.5 * returns["A"] + 0.3 * returns["B"]

    figures = behaviour_figures(
        returns, {"A": 0.5, "B": 0.3}, None, rolling="volatility", periods=_YEAR
    )

    wealth = (1.0 + expected).cumprod()
    assert figures.growth == pytest.approx((100 * wealth / wealth.iloc[0]).tolist())
    assert figures.best_day == pytest.approx(expected.max())
    assert figures.worst_day == pytest.approx(expected.min())


def test_tail_losses_of_a_known_series() -> None:
    figures = _risk(_returns(A=[0.0] * 90 + [-0.02] * 10))

    at_95 = figures.tails[0]
    assert at_95.level == 0.95
    assert at_95.value_at_risk == pytest.approx(0.02)
    assert at_95.expected_shortfall == pytest.approx(0.02)


def test_one_bad_day_sets_drawdown_and_worst_day() -> None:
    returns = _returns(A=[0.0] * 10 + [-0.10] + [0.0] * 10)

    risk, behaviour = _risk(returns), _behaviour(returns)

    assert risk.max_drawdown == pytest.approx(0.10)
    assert behaviour.max_drawdown == pytest.approx(0.10)
    assert behaviour.worst_day == pytest.approx(-0.10)
    assert min(risk.drawdown) == pytest.approx(-10.0)
    assert max(risk.drawdown) == 0.0
    assert len(risk.drawdown) == len(risk.dates) == 21


def test_drawdown_compounds_the_losses() -> None:
    figures = _risk(_returns(A=[-0.10, -0.10]))

    assert figures.max_drawdown == pytest.approx(0.19)


def test_the_99_figures_need_100_days() -> None:
    short = _risk(_returns(A=_noise(99))).tails[1]
    enough = _risk(_returns(A=_noise(100))).tails[1]

    assert short.level == enough.level == 0.99
    assert (short.value_at_risk, short.expected_shortfall) == (None, None)
    assert enough.value_at_risk is not None
    assert enough.expected_shortfall is not None


@pytest.mark.parametrize("measure", list(RiskMeasureName))
def test_shares_sum_to_one_and_a_hedge_is_negative(measure: RiskMeasureName) -> None:
    held = _noise(250, seed=1)
    returns = _returns(HEDGE=-0.5 * held + 0.1 * _noise(250, seed=2), HELD=held)

    figures = risk_figures(
        returns, {"HEDGE": 0.2, "HELD": 0.7}, measure=measure, periods=_YEAR
    )

    assert [row.ticker for row in figures.shares] == ["HELD", "HEDGE"]
    assert [row.weight for row in figures.shares] == [0.7, 0.2]
    assert sum(row.share for row in figures.shares) == pytest.approx(1.0)
    assert figures.shares[1].share < 0


@pytest.mark.parametrize("measure", list(RiskMeasureName))
def test_a_book_without_risk_has_no_shares(measure: RiskMeasureName) -> None:
    figures = _risk(_returns(A=[0.0001] * 40, B=[0.0001] * 40), measure)

    assert [row.share for row in figures.shares] == [None, None]


def test_the_yearly_return_is_compounded_and_the_ratios_use_no_risk_free_rate() -> None:
    daily = np.array([0.02, -0.01] * 20)

    figures = _behaviour(_returns(A=daily))

    downside = np.sqrt(np.mean(np.minimum(daily, 0.0) ** 2) * 40 / 39)
    assert figures.annual_return == pytest.approx(
        np.prod(1 + daily) ** (_YEAR / 40) - 1
    )
    assert figures.volatility == pytest.approx(daily.std(ddof=1) * np.sqrt(_YEAR))
    assert figures.sharpe == pytest.approx(
        daily.mean() / daily.std(ddof=1) * np.sqrt(_YEAR)
    )
    assert figures.sortino == pytest.approx(daily.mean() / downside * np.sqrt(_YEAR))


def test_the_benchmark_against_itself() -> None:
    returns = _returns(A=_noise(60))

    figures = _behaviour(returns, returns["A"])

    assert figures.beta == pytest.approx(1.0)
    assert figures.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert figures.benchmark_growth == pytest.approx(figures.growth)


def test_a_shorter_benchmark_is_compared_over_the_overlap() -> None:
    returns = _returns(A=_noise(60))

    figures = _behaviour(returns, returns["A"].iloc[30:])

    assert figures.benchmark_from == returns.index[30].date()
    assert figures.beta == pytest.approx(1.0)
    assert figures.tracking_error == pytest.approx(0.0, abs=1e-12)
    assert figures.benchmark_growth[:30] == (None,) * 30
    assert figures.benchmark_growth[30] == pytest.approx(100.0)


def test_a_benchmark_that_stops_early_is_not_carried_forward() -> None:
    returns = _returns(A=_noise(60))

    figures = _behaviour(returns, returns["A"].iloc[:40])

    assert figures.benchmark_growth[40:] == (None,) * 20
    assert figures.tracking_error == pytest.approx(0.0, abs=1e-12)


def test_a_benchmark_holiday_is_a_zero_return_and_loses_nothing() -> None:
    returns = _returns(A=_noise(60))
    own = returns["A"].copy()
    own.iloc[21] = (1 + own.iloc[20]) * (1 + own.iloc[21]) - 1

    figures = _behaviour(returns, own.drop(own.index[20]))

    assert figures.benchmark_growth[20] == figures.benchmark_growth[19]
    assert figures.benchmark_growth[21] == pytest.approx(figures.growth[21])
    assert figures.benchmark_growth[-1] == pytest.approx(figures.growth[-1])


def test_no_overlap_gives_no_beta() -> None:
    returns = _returns(A=_noise(60))
    old = returns["A"].set_axis(pd.bdate_range("2019-01-01", periods=60))

    for benchmark in (old, None):
        figures = _behaviour(returns, benchmark)

        assert (figures.beta, figures.tracking_error) == (None, None)
        assert figures.benchmark_from is None
        assert figures.benchmark_growth == ()


def test_an_overlap_under_20_days_gives_no_beta() -> None:
    returns = _returns(A=_noise(60))

    figures = _behaviour(returns, returns["A"].iloc[-19:])

    assert (figures.beta, figures.tracking_error) == (None, None)
    assert figures.benchmark_from == returns.index[-19].date()


@pytest.mark.parametrize("rolling", list(RollingFigure))
def test_rolling_needs_more_than_126_days(rolling: RollingFigure) -> None:
    short = _returns(A=_noise(126))
    enough = _returns(A=_noise(127))

    assert _behaviour(short, short["A"], rolling).rolling == ()
    figures = _behaviour(enough, enough["A"], rolling)

    assert len(figures.rolling) == len(figures.dates) == 127
    assert figures.rolling[:125] == (None,) * 125
    assert None not in figures.rolling[125:]


def test_each_rolling_figure_covers_the_last_126_days() -> None:
    returns = _returns(A=_noise(130))
    last = returns["A"].iloc[-126:]
    against = pd.Series(_noise(130, seed=3), index=returns.index)

    volatility = _behaviour(returns, against, "volatility").rolling[-1]
    sharpe = _behaviour(returns, against, "sharpe").rolling[-1]
    beta = _behaviour(returns, against, "beta").rolling[-1]

    assert volatility == pytest.approx(last.std() * np.sqrt(_YEAR))
    assert sharpe == pytest.approx(last.mean() / last.std() * np.sqrt(_YEAR))
    assert beta == pytest.approx(
        last.cov(against.iloc[-126:]) / against.iloc[-126:].var()
    )


def test_the_choices_keep_their_values_and_another_is_refused() -> None:
    returns = _returns(A=_noise(30))

    assert [choice.value for choice in RiskMeasureName] == ["volatility", "shortfall"]
    assert [choice.value for choice in RollingFigure] == [
        "volatility",
        "sharpe",
        "beta",
    ]
    with pytest.raises(ValueError, match="variance"):
        _risk(returns, "variance")
    with pytest.raises(ValueError, match="sortino"):
        _behaviour(returns, rolling="sortino")


def test_a_flat_series_has_no_sharpe() -> None:
    money_market = _behaviour(_returns(A=[0.0001] * 130), rolling="sharpe")
    unmoved = _behaviour(_returns(A=[0.0] * 130))

    assert money_market.sharpe is None
    assert money_market.sortino is None
    assert set(money_market.rolling) == {None}
    assert (unmoved.sharpe, unmoved.sortino, unmoved.max_drawdown) == (None, None, 0.0)
