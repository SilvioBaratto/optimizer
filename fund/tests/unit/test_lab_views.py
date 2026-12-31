"""``fund.lab_views``: typed views applied to a history of daily returns.

The hand-worked series are sums of up/down patterns that are orthogonal to each other,
so re-weighting the days by one name leaves the others as they were and every figure
can be worked out on paper. The ladder is one name that loses a tenth of a percent
more on each day, so its worst days can be counted.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import optimizer.views
import pandas as pd
import pytest
from skfolio.exceptions import SolverError
from sklearn.covariance import ledoit_wolf

from fund import lab_view_figures, lab_views
from fund.analysis_types import Window
from fund.lab_types import (
    LabBook,
    LabSource,
    Relation,
    Subject,
    View,
    ViewKind,
    ViewMethod,
    ViewRefusal,
    ViewResult,
    ViewStart,
    YearFigures,
)
from fund.lab_views import apply_views, black_litterman_allows
from fund.lab_views_book import book_views
from fund.periods import periods_per_year

_PERIODS = 252
_ROOT_PERIODS = math.sqrt(_PERIODS)
_TAU = 0.05
# How closely the library's solver lands on a hand-worked figure.
_SOLVER = 5e-4
_TOLERANCES = {
    ViewKind.RETURN: 0.0025,
    ViewKind.VOLATILITY: 0.0025,
    ViewKind.CORRELATION: 0.02,
    ViewKind.SKEW: 0.1,
    ViewKind.KURTOSIS: 0.25,
    ViewKind.VALUE_AT_RISK: 0.0025,
    ViewKind.SHORTFALL: 0.001,
}
_SECTORS = {"A": "Consumer Defensive", "B": "Consumer Defensive", "C": "Energy"}
_DEFENSIVE = Subject("Consumer Defensive", is_sector=True)
_AT_LEAST = Relation.AT_LEAST


def _view(
    kind: ViewKind,
    name: str | Subject,
    value: float,
    *,
    relation: Relation = Relation.IS,
    other: str | Subject | None = None,
    times_current: bool = False,
) -> View:
    subject = Subject(name) if isinstance(name, str) else name
    against = Subject(other) if isinstance(other, str) else other
    return View(kind, subject, relation, value, against, times_current)


def _returns_view(
    name: str | Subject,
    value: float,
    *,
    relation: Relation = Relation.IS,
    other: str | Subject | None = None,
) -> View:
    return _view(ViewKind.RETURN, name, value, relation=relation, other=other)


def _apply(
    returns: pd.DataFrame,
    views: Sequence[View],
    *,
    method: ViewMethod = ViewMethod.ENTROPY_POOLING,
    start: ViewStart = ViewStart.CANDIDATES,
    weights: Mapping[str, float] | None = None,
    candidate_method: str | None = None,
) -> ViewResult:
    return apply_views(
        returns,
        views,
        method=method,
        start=start,
        sectors=_SECTORS,
        weights=weights,
        candidate_method=candidate_method,
        periods=_PERIODS,
    )


def _pattern(number: int, days: int = 40) -> np.ndarray:
    return np.array(
        [-1.0 if bin(day & number).count("1") % 2 else 1.0 for day in range(days)]
    )


def _coins() -> pd.DataFrame:
    """A: +-1% a day. B: 0.1% a day +-2%, independent of A."""
    return pd.DataFrame({"A": 0.01 * _pattern(1), "B": 0.001 + 0.02 * _pattern(2)})


def _noise(names: Sequence[str] = ("A", "B", "C"), days: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    market = rng.standard_t(6, days) * 0.006
    loads = np.linspace(0.4, 1.2, len(names))
    own = rng.standard_t(6, (days, len(names))) * 0.007
    return pd.DataFrame(market[:, None] * loads + own + 0.0004, columns=list(names))


def _loose() -> pd.DataFrame:
    """Four unrelated names, on which the library claims views it did not meet."""
    values = np.random.default_rng(1).standard_t(5, (1000, 4)) * 0.008 + 0.0004
    return pd.DataFrame(values, columns=["A", "B", "C", "D"])


def _ladder() -> pd.DataFrame:
    """Losses of 5.0%, 4.9%, ... on the worst days, one day each, out of 100."""
    return pd.DataFrame({"A": (np.arange(100) - 50) * 0.001})


def _mean(returns: pd.DataFrame, name: str) -> float:
    return float(returns[name].mean()) * _PERIODS


def _deviation(returns: pd.DataFrame, name: str) -> float:
    return float(returns[name].std(ddof=0)) * _ROOT_PERIODS


def _plain_figure(returns: pd.DataFrame, kind: ViewKind) -> float:
    """Work out name A's figure (with B for correlation) without the library."""
    series = returns["A"].to_numpy()
    centred = series - series.mean()
    variance = float(np.mean(centred**2))
    worst = np.sort(series)
    tail = round(0.05 * len(series))
    figures = {
        ViewKind.RETURN: _mean(returns, "A"),
        ViewKind.VOLATILITY: _deviation(returns, "A"),
        ViewKind.CORRELATION: float(np.corrcoef(series, returns.iloc[:, 1])[0, 1]),
        ViewKind.SKEW: float(np.mean(centred**3)) / variance**1.5,
        ViewKind.KURTOSIS: float(np.mean(centred**4)) / variance**2,
        ViewKind.VALUE_AT_RISK: -float(worst[tail]),
        ViewKind.SHORTFALL: -float(worst[:tail].mean()),
    }
    return figures[kind]


def _viewed(result: ViewResult, index: int = 0) -> tuple[float, float]:
    before, after = result.viewed[index]
    assert before is not None
    assert after is not None
    return before, after


def _after(result: ViewResult, name: str) -> YearFigures:
    assert result.refusal is None
    assert result.after is not None
    return result.after[name]


def _assert_refused(
    result: ViewResult, refusal: ViewRefusal, unmet: tuple[int, ...] = ()
) -> None:
    assert result.refusal is refusal
    assert result.unmet == unmet
    assert result.after is None
    assert result.portfolio_after is None
    assert result.effective_days is None
    assert all(after is None for _, after in result.viewed)


def test_a_return_view_holds_under_entropy_pooling() -> None:
    result = _apply(_coins(), [_returns_view("A", 0.005 * _PERIODS)])

    assert result.before["A"].annual_return == pytest.approx(0.0, abs=1e-12)
    assert result.before["A"].volatility == pytest.approx(0.01 * _ROOT_PERIODS)
    # A mean of 0.5% a day on +-1% days takes three up days in four.
    after_a, after_b = _after(result, "A"), _after(result, "B")
    assert after_a.annual_return == pytest.approx(0.005 * _PERIODS, rel=_SOLVER)
    assert after_a.volatility == pytest.approx(
        math.sqrt(0.000075 * _PERIODS), rel=_SOLVER
    )
    assert after_b.annual_return == pytest.approx(0.001 * _PERIODS, rel=_SOLVER)
    assert after_b.volatility == pytest.approx(0.02 * _ROOT_PERIODS, rel=_SOLVER)
    entropy = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert result.effective_days == pytest.approx(20 * math.exp(entropy), rel=_SOLVER)
    assert _viewed(result) == pytest.approx((0.0, 0.005 * _PERIODS), rel=_SOLVER)
    assert result.unmet == ()
    assert result.inactive == ()


def test_the_portfolio_is_the_weighted_names_with_the_rest_as_cash() -> None:
    result = _apply(
        _coins(), [_returns_view("A", 0.005 * _PERIODS)], weights={"A": 0.6, "B": 0.3}
    )

    before, after = result.portfolio_before, result.portfolio_after
    assert before is not None
    assert after is not None
    assert before.annual_return == pytest.approx(0.3 * 0.001 * _PERIODS)
    assert before.volatility == pytest.approx(0.006 * math.sqrt(2 * _PERIODS))
    assert after.annual_return == pytest.approx(0.0033 * _PERIODS, rel=_SOLVER)
    variance = 0.36 * 0.000075 + 0.09 * 0.0004
    assert after.volatility == pytest.approx(
        math.sqrt(variance * _PERIODS), rel=_SOLVER
    )


def test_a_list_has_no_portfolio() -> None:
    result = _apply(_coins(), [])

    assert result.portfolio_before is None
    assert result.portfolio_after is None


def test_a_volatility_view_moves_weight_to_the_large_days() -> None:
    returns = pd.DataFrame(
        {"A": 0.01 * (2 * _pattern(1) + _pattern(2)), "B": 0.02 * _pattern(4)}
    )
    target = math.sqrt(0.0008 * _PERIODS)

    result = _apply(returns, [_view(ViewKind.VOLATILITY, "A", target)])

    assert _viewed(result) == pytest.approx(
        (math.sqrt(0.0005 * _PERIODS), target), rel=_SOLVER
    )
    assert _after(result, "A").annual_return == pytest.approx(0.0, abs=_SOLVER)
    assert _after(result, "B").volatility == pytest.approx(0.02 * _ROOT_PERIODS)
    # Seven eighths of the weight on the 20 days that move 3%.
    entropy = -(0.875 * math.log(0.875) + 0.125 * math.log(0.125))
    assert result.effective_days == pytest.approx(20 * math.exp(entropy), rel=_SOLVER)


def test_a_correlation_view_moves_weight_to_the_days_that_agree() -> None:
    returns = pd.DataFrame({"A": 0.01 * _pattern(1), "B": 0.01 * _pattern(2)})

    result = _apply(returns, [_view(ViewKind.CORRELATION, "A", 0.5, other="B")])

    assert _viewed(result) == pytest.approx((0.0, 0.5), abs=_SOLVER)
    for name in ("A", "B"):
        assert _after(result, name).volatility == pytest.approx(
            0.01 * _ROOT_PERIODS, rel=_SOLVER
        )


@pytest.mark.parametrize("kind", list(ViewKind))
def test_each_kind_of_view_holds(kind: ViewKind) -> None:
    returns = _noise()
    current = _plain_figure(returns, kind)
    target = {
        ViewKind.RETURN: current + 0.1,
        ViewKind.CORRELATION: current + 0.2,
        ViewKind.SKEW: current - 0.2,
    }.get(kind, current * 1.2)
    other = "B" if kind is ViewKind.CORRELATION else None

    result = _apply(returns, [_view(kind, "A", target, other=other)])

    assert result.refusal is None
    assert result.unmet == ()
    before, after = _viewed(result)
    assert before == pytest.approx(current)
    assert after == pytest.approx(target, abs=_TOLERANCES[kind])


@pytest.mark.parametrize("method", list(ViewMethod))
def test_no_views_change_nothing(method: ViewMethod) -> None:
    returns = _noise()
    weights = {"A": 0.5, "B": 0.5}

    result = _apply(returns, [], method=method, weights=weights)

    assert result.refusal is None
    assert result.after == result.before
    assert result.portfolio_after == result.portfolio_before
    assert result.viewed == ()
    pooled = method is ViewMethod.ENTROPY_POOLING
    assert result.effective_days == (pytest.approx(len(returns)) if pooled else None)


def test_a_correlation_of_minus_099_is_reported_unmet() -> None:
    # B is A plus a tenth of its movement, so no weighting can set them against
    # each other.
    base = _loose()["A"]
    twins = pd.DataFrame({"A": base, "B": base + 0.001 * _pattern(1, len(base))})
    view = _view(ViewKind.CORRELATION, "A", -0.99, other="B")

    result = _apply(twins, [view])

    _assert_refused(result, ViewRefusal.CANNOT_HOLD, (0,))


def test_a_view_the_library_only_claims_to_meet_is_unmet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = optimizer.views.build_entropy_pooling
    # A model without views succeeds and leaves every day counting the same.
    monkeypatch.setattr(
        optimizer.views,
        "build_entropy_pooling",
        lambda _: build(optimizer.views.EntropyPoolingConfig()),
    )
    views = [_returns_view("A", 0.3), _returns_view("B", -1.0, relation=_AT_LEAST)]

    result = _apply(_noise(), views)

    _assert_refused(result, ViewRefusal.CANNOT_HOLD, (0,))


def test_a_view_the_first_solver_misses_is_met_by_the_second() -> None:
    view = _view(ViewKind.CORRELATION, "A", -0.99, other="B")

    result = _apply(_loose(), [view])

    assert result.refusal is None
    assert _viewed(result)[1] == pytest.approx(-0.99, abs=0.02)


def test_the_second_solver_is_tried_when_the_first_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build = optimizer.views.build_entropy_pooling
    tried: list[str] = []

    def first_gives_up(config: optimizer.views.EntropyPoolingConfig) -> object:
        tried.append(config.solver)
        if len(tried) == 1:
            config = dataclasses.replace(config, mean_views=("a0 == 1.0",))
        return build(config)

    monkeypatch.setattr(optimizer.views, "build_entropy_pooling", first_gives_up)

    result = _apply(_noise(), [_returns_view("A", 0.3)])

    assert tried == ["TNC", "CLARABEL"]
    assert _after(result, "A").annual_return == pytest.approx(0.3, abs=0.0025)


def test_beyond_history_and_contradiction_give_their_refusals() -> None:
    returns = _noise()
    best_day = float(returns["A"].max()) * _PERIODS

    beyond = _apply(returns, [_returns_view("A", best_day * 1.01)])
    contradiction = _apply(returns, [_returns_view("A", 0.1), _returns_view("A", 0.2)])

    _assert_refused(beyond, ViewRefusal.BEYOND_HISTORY, (0,))
    assert beyond.viewed[0][0] == pytest.approx(_mean(returns, "A"))
    _assert_refused(contradiction, ViewRefusal.CANNOT_HOLD, (0, 1))
    assert contradiction.before["A"].annual_return == pytest.approx(_mean(returns, "A"))


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        (ViewKind.VOLATILITY, -0.2),
        (ViewKind.VOLATILITY, 5.0),
        (ViewKind.CORRELATION, 1.2),
        (ViewKind.KURTOSIS, 0.5),
        (ViewKind.VALUE_AT_RISK, 0.051),
        (ViewKind.SHORTFALL, 0.05),
    ],
)
def test_a_figure_no_weighting_can_give_is_beyond_history(
    kind: ViewKind, value: float
) -> None:
    returns = _ladder().assign(B=_pattern(1, 100) * 0.01)
    other = "B" if kind is ViewKind.CORRELATION else None

    result = _apply(returns, [_view(kind, "A", value, other=other)])

    _assert_refused(result, ViewRefusal.BEYOND_HISTORY, (0,))


@pytest.mark.parametrize(
    ("relation", "value", "expected"),
    [
        (Relation.AT_LEAST, 0.047, 0.047),
        (Relation.AT_MOST, 0.042, 0.041),
        (Relation.IS, 0.047, 0.047),
        (Relation.AT_LEAST, 0.02, 0.045),
        (Relation.AT_MOST, 0.06, 0.045),
    ],
)
def test_value_at_risk_is_read_on_the_day_that_completes_the_tail(
    relation: Relation, value: float, expected: float
) -> None:
    view = _view(ViewKind.VALUE_AT_RISK, "A", value, relation=relation)

    result = _apply(_ladder(), [view])

    assert result.refusal is None
    assert _viewed(result) == pytest.approx((0.045, expected))


def test_a_shortfall_view_holds_on_the_worst_days() -> None:
    result = _apply(_ladder(), [_view(ViewKind.SHORTFALL, "A", 0.049)])

    assert _viewed(result) == pytest.approx((0.048, 0.049), abs=0.001)


def test_shortfall_views_typed_out_of_column_order_land_on_their_names() -> None:
    views = [
        _view(ViewKind.SHORTFALL, "C", 0.045),
        _view(ViewKind.SHORTFALL, "A", 0.025),
        _view(ViewKind.SHORTFALL, "B", 0.035),
    ]

    result = _apply(_noise(), views)

    assert result.unmet == ()
    after = [_viewed(result, index)[1] for index in range(3)]
    assert after == pytest.approx([0.045, 0.025, 0.035], abs=0.001)


def test_two_shortfalls_of_one_name_hold_only_when_they_agree() -> None:
    returns = _noise()
    low = _view(ViewKind.SHORTFALL, "A", 0.022)
    high = _view(ViewKind.SHORTFALL, "A", 0.028)

    agreeing = _apply(returns, [low, low])
    disagreeing = _apply(returns, [low, high])

    assert agreeing.refusal is None
    assert _viewed(agreeing, 1)[1] == pytest.approx(0.022, abs=0.001)
    _assert_refused(disagreeing, ViewRefusal.CANNOT_HOLD, (0, 1))


def test_twice_current_volatility() -> None:
    returns = _noise()
    view = _view(ViewKind.VOLATILITY, "A", 2.0, times_current=True)

    result = _apply(returns, [view])

    before, after = _viewed(result)
    assert before == pytest.approx(_deviation(returns, "A"))
    assert after == pytest.approx(2 * before, abs=0.0025)


def test_a_sector_view_means_the_average_under_both_methods() -> None:
    returns = _noise()
    start = (_mean(returns, "A") + _mean(returns, "B")) / 2
    views = [_returns_view(_DEFENSIVE, 0.3)]

    pooled = _apply(returns, views)
    blended = _apply(returns, views, method=ViewMethod.BLACK_LITTERMAN)

    names = (_after(pooled, "A"), _after(pooled, "B"))
    assert sum(name.annual_return for name in names) / 2 == pytest.approx(0.3, abs=1e-6)
    assert _viewed(pooled) == pytest.approx((start, 0.3), abs=1e-6)
    # One view and the library's confidence in it: half of the way.
    assert _viewed(blended) == pytest.approx((start, (start + 0.3) / 2))


def test_a_sector_compared_with_another_is_average_minus_average() -> None:
    view = _returns_view(
        _DEFENSIVE, 0.05, other=Subject("Energy", True), relation=Relation.AT_LEAST
    )

    result = _apply(_noise(), [view])

    names = (_after(result, "A"), _after(result, "B"))
    defensive = sum(name.annual_return for name in names) / 2
    assert defensive - _after(result, "C").annual_return >= 0.05 - 0.0025


def test_black_litterman_refuses_at_least_and_non_return_views() -> None:
    at_least = _returns_view("A", 0.1, relation=Relation.AT_LEAST)
    volatility = _view(ViewKind.VOLATILITY, "A", 0.2)

    for view in (at_least, volatility):
        result = _apply(_noise(), [view], method=ViewMethod.BLACK_LITTERMAN)

        _assert_refused(result, ViewRefusal.NEEDS_ENTROPY_POOLING)
        assert set(result.before) == {"A", "B", "C"}
        assert not black_litterman_allows([_returns_view("B", 0.1), view])
    assert black_litterman_allows([_returns_view("B", 0.1)])
    assert black_litterman_allows([])


def test_it_moves_part_of_the_way() -> None:
    returns = _noise()
    covariance = ledoit_wolf(returns.to_numpy())[0]
    mean = returns.to_numpy().mean(axis=0)
    picking = np.array([[1.0, -1.0, 0.0]])
    asked = np.array([0.1 / _PERIODS])
    spread = _TAU * covariance @ picking.T
    seen = picking @ spread
    blend = spread @ np.linalg.inv(seen + np.diag(np.diag(seen)))
    posterior_mean = mean + blend @ (asked - picking @ mean)
    posterior = covariance * (1 + _TAU) - blend @ spread.T

    result = _apply(
        returns,
        [_returns_view("A", 0.1, other="B")],
        method=ViewMethod.BLACK_LITTERMAN,
    )

    assert result.effective_days is None
    for column, name in enumerate(("A", "B", "C")):
        assert result.before[name].annual_return == pytest.approx(
            mean[column] * _PERIODS
        )
        assert _after(result, name).annual_return == pytest.approx(
            posterior_mean[column] * _PERIODS
        )
        assert _after(result, name).volatility == pytest.approx(
            math.sqrt(posterior[column, column] * _PERIODS)
        )
    start = (mean[0] - mean[1]) * _PERIODS
    assert _viewed(result) == pytest.approx((start, (start + 0.1) / 2))


@pytest.mark.parametrize(
    ("weights", "shares"),
    [(None, (1 / 3, 1 / 3, 1 / 3)), ({"A": 0.6, "B": 0.3}, (2 / 3, 1 / 3, 0.0))],
)
def test_the_equilibrium_start_is_covariance_times_weights(
    weights: dict[str, float] | None, shares: tuple[float, ...]
) -> None:
    returns = _noise()
    expected = ledoit_wolf(returns.to_numpy())[0] @ np.array(shares) * _PERIODS

    result = _apply(
        returns,
        [],
        method=ViewMethod.BLACK_LITTERMAN,
        start=ViewStart.EQUILIBRIUM,
        weights=weights,
    )

    starts = [result.before[name].annual_return for name in ("A", "B", "C")]
    assert starts == pytest.approx(list(expected))


def test_the_candidates_start_follows_the_run_s_method() -> None:
    returns = _noise()

    result = _apply(
        returns, [], method=ViewMethod.BLACK_LITTERMAN, candidate_method="empirical"
    )

    assert result.before["A"].volatility == pytest.approx(
        float(returns["A"].std(ddof=1)) * _ROOT_PERIODS
    )


def test_tickers_with_dots_and_hyphens_get_their_own_view() -> None:
    names = ("1321.T", "BRK-B", "BRK", "T")
    returns = _noise(names)
    targets = dict(zip(names, (0.25, -0.05, 0.15, 0.05), strict=True))
    views = [_returns_view(name, targets[name]) for name in reversed(names)]

    result = _apply(returns, views)

    for name, target in targets.items():
        assert result.before[name].annual_return == pytest.approx(_mean(returns, name))
        assert _after(result, name).annual_return == pytest.approx(target, abs=1e-6)


@pytest.mark.parametrize(
    "view",
    [
        _returns_view("ZZZ", 0.1),
        _returns_view("A", 0.1, other="ZZZ"),
        _returns_view(Subject("Utilities", True), 0.1),
        _returns_view("FLAT", 0.1),
        _view(ViewKind.VOLATILITY, _DEFENSIVE, 0.2),
        _view(ViewKind.VOLATILITY, "A", 0.2, other="B"),
        _view(ViewKind.CORRELATION, "A", 0.2),
        _view(ViewKind.CORRELATION, "A", 0.2, other="A"),
        _view(ViewKind.CORRELATION, "A", 0.2, other=_DEFENSIVE),
    ],
)
def test_a_view_on_a_missing_name_is_inactive(view: View) -> None:
    returns = _noise().assign(FLAT=0.0)

    result = _apply(returns, [view, _returns_view("A", 0.2)])

    assert result.inactive == (0,)
    assert result.viewed[0] == (None, None)
    assert _after(result, "A").annual_return == pytest.approx(0.2, abs=1e-6)
    assert set(result.before) == {"A", "B", "C"}


def test_names_that_never_move_leave_nothing_to_view() -> None:
    returns = pd.DataFrame({"FLAT": np.zeros(30)})

    result = _apply(returns, [_returns_view("FLAT", 0.1)])

    assert result.refusal is None
    assert result.before == {}
    assert result.inactive == (0,)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_figure_that_is_not_finite_fails(value: float) -> None:
    result = _apply(_noise(), [_returns_view("A", value)])

    _assert_refused(result, ViewRefusal.FAILED)


def test_a_view_the_library_raises_on_fails() -> None:
    # The library cannot solve a shortfall of 0.1% or less.
    result = _apply(_noise(), [_view(ViewKind.SHORTFALL, "A", 0.0005)])

    _assert_refused(result, ViewRefusal.FAILED)
    assert set(result.before) == {"A", "B", "C"}


def test_a_warning_raised_as_an_error_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def warns(*_: object, **__: object) -> None:
        raise RuntimeWarning("library detail")

    monkeypatch.setattr("optimizer.views.build_entropy_pooling", warns)

    result = _apply(_noise(), [_returns_view("A", 0.2)])

    _assert_refused(result, ViewRefusal.FAILED)


def test_a_start_that_cannot_be_estimated_fails_without_figures() -> None:
    # Exponentially weighted estimates give nothing under 40 days.
    result = _apply(
        _noise(days=30),
        [_returns_view("A", 0.2)],
        method=ViewMethod.BLACK_LITTERMAN,
        candidate_method="ew",
    )

    _assert_refused(result, ViewRefusal.FAILED)
    assert result.before == {}
    assert result.portfolio_before is None


def _book(returns: pd.DataFrame, weights: Mapping[str, float] | None) -> LabBook:
    closes = 100.0 * (1.0 + returns).cumprod()
    closes.index = pd.bdate_range("2024-01-01", periods=len(closes))
    return LabBook(
        source=LabSource(list_name="made up"),
        tickers=tuple(returns.columns),
        weights=weights,
        base_currency="EUR",
        run_asof=None,
        candidate_method=None,
        prices=closes,
        left_out=(),
        asof=closes.index[-1].date(),
        names={},
        currencies={},
        sectors=_SECTORS,
    )


def _on_book(book: LabBook, *views: View, dropped: frozenset[str] = frozenset()):
    return book_views(
        book,
        window=Window.MAX,
        dropped=dropped,
        views=views,
        method=ViewMethod.ENTROPY_POOLING,
        start=ViewStart.CANDIDATES,
    )


def test_a_book_is_analysed_over_its_shared_days_with_the_views() -> None:
    returns = _noise()
    returns["FLAT"] = 0.0
    view = _returns_view("A", 0.2)

    analysis = _on_book(_book(returns, None), view)

    assert analysis.period.days == 499
    assert (analysis.names, analysis.flat) == (("A", "B", "C"), ("FLAT",))
    assert (analysis.views, analysis.method, analysis.start) == (
        (view,),
        ViewMethod.ENTROPY_POOLING,
        ViewStart.CANDIDATES,
    )
    assert analysis.result is not None
    assert analysis.result.after is not None
    assert analysis.result.after["A"].annual_return == pytest.approx(0.2, abs=0.0025)


def test_a_name_left_out_passes_its_weight_to_those_that_stay() -> None:
    book = _book(_noise(), {"A": 0.5, "B": 0.25, "C": 0.25})

    analysis = _on_book(book, dropped=frozenset({"A"}))

    assert analysis.result is not None and analysis.result.portfolio_before is not None
    daily = book.prices.pct_change().dropna()[["B", "C"]]
    # Half each, a year being the trading days of the book's own calendar.
    expected = float(daily.mean().mean()) * periods_per_year(daily.index)
    assert analysis.result.portfolio_before.annual_return == pytest.approx(expected)


@pytest.mark.parametrize(
    ("returns", "weights"),
    [
        (_noise(days=15), None),
        (_noise(), {"Z": 1.0}),
    ],
    ids=["too few days", "no weight among the names"],
)
def test_a_book_that_gives_no_figures_has_no_result(returns, weights) -> None:
    analysis = _on_book(_book(returns, weights))

    assert analysis.result is None
    assert analysis.names == ()


class _GivesUp:
    """A model whose solver finds no weighting."""

    def fit(self, _: pd.DataFrame) -> None:
        raise SolverError("made up")


def _on_one_day(days: int) -> SimpleNamespace:
    """A model that "solves" by putting all the weight on the first day."""
    weights = np.zeros(days)
    weights[0] = 1.0
    return SimpleNamespace(
        fit=lambda _: None,
        return_distribution_=SimpleNamespace(sample_weight=weights),
        effective_number_of_scenarios_=1.0,
    )


def _logged(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "fund.lab_views"]


def test_a_solver_that_gives_up_before_another_succeeds_is_logged_as_routine(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    build = optimizer.views.build_entropy_pooling
    monkeypatch.setattr(
        optimizer.views,
        "build_entropy_pooling",
        lambda config: _GivesUp() if config.solver == "TNC" else build(config),
    )
    caplog.set_level(logging.INFO, logger="fund.lab_views")

    result = _apply(_noise(), [_returns_view("A", 0.3)])

    assert result.refusal is None
    [record] = _logged(caplog)
    assert record.levelno == logging.INFO
    assert "TNC" in record.getMessage() and "return" in record.getMessage()
    assert record.exc_info is not None and record.exc_info[0] is SolverError


def test_views_no_solver_can_weight_the_days_for_are_logged_with_the_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(optimizer.views, "build_entropy_pooling", lambda _: _GivesUp())
    caplog.set_level(logging.INFO, logger="fund.lab_views")

    result = _apply(_noise(), [_returns_view("A", 0.3)])

    _assert_refused(result, ViewRefusal.CANNOT_HOLD, (0,))
    first, last = _logged(caplog)
    assert (first.levelno, last.levelno) == (logging.INFO, logging.WARNING)
    assert "CLARABEL" in last.getMessage() and "return" in last.getMessage()
    assert last.exc_info is not None and last.exc_info[0] is SolverError
    assert "0.3" not in first.getMessage() + last.getMessage()


def test_weights_resting_on_too_few_days_are_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    returns = _noise()
    monkeypatch.setattr(
        optimizer.views,
        "build_entropy_pooling",
        lambda _: _on_one_day(len(returns)),
    )
    caplog.set_level(logging.INFO, logger="fund.lab_views")

    result = _apply(returns, [_returns_view("A", 0.3)])

    _assert_refused(result, ViewRefusal.CANNOT_HOLD, (0,))
    first, last = _logged(caplog)
    assert (first.levelno, last.levelno) == (logging.INFO, logging.WARNING)
    assert "CLARABEL" in last.getMessage() and "too few days" in last.getMessage()


def test_views_every_solver_only_claims_to_meet_are_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    build = optimizer.views.build_entropy_pooling
    monkeypatch.setattr(
        optimizer.views,
        "build_entropy_pooling",
        lambda _: build(optimizer.views.EntropyPoolingConfig()),
    )
    caplog.set_level(logging.INFO, logger="fund.lab_views")

    _apply(_noise(), [_returns_view("A", 0.3)])

    first, last = _logged(caplog)
    assert (first.levelno, last.levelno) == (logging.INFO, logging.WARNING)
    assert "TNC missed" in first.getMessage()
    assert "CLARABEL missed" in last.getMessage()


def test_a_view_figure_that_is_not_finite_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _apply(_noise(), [_returns_view("A", float("nan"))])

    [record] = _logged(caplog)
    assert record.levelno == logging.WARNING
    assert "not finite" in record.getMessage() and "return" in record.getMessage()


def test_estimates_that_are_not_finite_are_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        lab_views,
        "_fitted_moments",
        lambda *_: (np.full(3, np.nan), np.eye(3)),
    )

    result = _apply(_noise(), [], method=ViewMethod.BLACK_LITTERMAN)

    assert result.refusal is ViewRefusal.FAILED
    [record] = _logged(caplog)
    assert record.levelno == logging.WARNING
    assert "Black-Litterman" in record.getMessage()
    assert "not finite" in record.getMessage()


def test_one_tail_level_drives_both_the_solver_and_the_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(lab_views, "TAIL_CONFIDENCE", 0.9)
    monkeypatch.setattr(lab_view_figures, "TAIL_CONFIDENCE", 0.9)
    returns = _noise()
    worst = np.sort(returns["A"].to_numpy())
    usual = -float(worst[round(0.1 * len(returns))])

    result = _apply(returns, [_view(ViewKind.VALUE_AT_RISK, "A", usual * 1.3)])

    before, after = _viewed(result)
    assert before == pytest.approx(usual)
    assert after == pytest.approx(usual * 1.3, abs=0.0025)


def test_importing_the_module_loads_no_library() -> None:
    code = (
        "import sys, fund.lab_types, fund.lab_views\n"
        "heavy = {'optimizer', 'skfolio', 'scipy', 'sklearn'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )

    ran = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert ran.stdout.strip() == "[]"
