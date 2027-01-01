"""Tests for the efficient frontier of the ``FRONT`` screen (``fund.lab_frontier``).

The returns are synthetic with exact sample means, so which names gain and which lose
is set by the test and not by chance.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _fund_fakes import make_constraint_set

from fund import lab_frontier
from fund.lab_frontier import curve, history_point
from fund.lab_optimise import OptInputs, fit_row
from fund.opt_types import (
    HELD_FROM,
    Curve,
    CurveKind,
    CurvePoint,
    FrontierChoice,
    Optimiser,
    OptRow,
    SettingValue,
)
from fund.schemas.constraint_set import Bounds, ConstraintSet
from fund.schemas.enums import MomentsEstimator

_DRIFTS = (-0.0015, 0.0002, 0.0005, 0.0008, 0.0011, 0.0015)
_VOLATILITIES = (0.003, 0.006, 0.008, 0.011, 0.013, 0.016)
_DAYS = 300
# A solver reaches a limit or an optimum only to about this precision.
_TOLERANCE = 1e-6


def _returns(
    drifts: Sequence[float] = _DRIFTS,
    volatilities: Sequence[float] = _VOLATILITIES,
    days: int = _DAYS,
) -> pd.DataFrame:
    """Daily linear returns whose sample means are exactly ``drifts``."""
    rng = np.random.default_rng(11)
    noise = rng.standard_normal((days, len(drifts))) * volatilities
    return pd.DataFrame(
        noise - noise.mean(axis=0) + drifts,
        index=pd.bdate_range("2023-01-02", periods=days),
        columns=[f"T{i:02d}" for i in range(len(drifts))],
    )


def _inputs(returns: pd.DataFrame, **changes: Any) -> OptInputs:
    inputs = OptInputs(
        returns=returns,
        periods=252,
        constraint_set=None,
        current=None,
        sector_split={},
        benchmark=None,
    )
    return replace(inputs, **changes)


def _profile(**overrides: Any) -> ConstraintSet:
    return make_constraint_set().model_copy(update=overrides)


def _weights(point: CurvePoint) -> np.ndarray:
    return np.array(list(point.weights.values()))


def _points(
    inputs: OptInputs,
    choice: FrontierChoice | None = None,
    kind: CurveKind = CurveKind.LIMITS,
) -> tuple[CurvePoint, ...]:
    frontier = curve(kind, inputs, choice or FrontierChoice())
    assert frontier.points, frontier.reason
    return frontier.points


def _mean_risk_row(*settings: tuple[str, SettingValue]) -> OptRow:
    return OptRow(Optimiser.MEAN_RISK, "Least risk", settings)


def _row_weights(row: OptRow, inputs: OptInputs) -> Mapping[str, float]:
    fit = fit_row(row, inputs)
    assert fit.weights is not None, fit.reason
    return fit.weights


def test_the_first_point_is_the_least_risk_one_even_when_it_lost() -> None:
    inputs = _inputs(_returns())

    first, *rest = _points(inputs)

    least = _row_weights(_mean_risk_row(), inputs)
    assert dict(first.weights) == pytest.approx(dict(least), abs=_TOLERANCE)
    assert first.annual_return < 0.0
    assert all(first.risk < point.risk for point in rest)


def test_at_most_20_points_in_order_of_their_targets() -> None:
    returns = _returns()

    points = _points(_inputs(returns))

    gains = [point.annual_return for point in points]
    assert len(points) == 20
    assert gains == sorted(gains)
    assert gains[-1] == pytest.approx(returns.mean().max() * 252, rel=1e-4)


def test_a_frontier_of_one_portfolio_has_one_point() -> None:
    returns = _returns((0.001, 0.001), (0.005, 0.005))
    returns["T01"] = returns["T00"]

    assert len(_points(_inputs(returns))) == 1


def test_no_name_expected_to_gain_gives_a_reason() -> None:
    returns = _returns((-0.001, -0.0005, -0.002), (0.004, 0.008, 0.012))

    frontier = curve(CurveKind.LIMITS, _inputs(returns), FrontierChoice())

    assert frontier == Curve(
        CurveKind.LIMITS,
        (),
        "No name is expected to gain, so there is no frontier.",
    )


@pytest.mark.parametrize(("measure", "most"), [("variance", None), ("cvar", 3)])
def test_every_point_keeps_the_limits(measure: str, most: int | None) -> None:
    limits: tuple[tuple[str, SettingValue], ...] = (
        ("floor", 0.05),
        ("cap", 0.4),
        ("sector_caps", (("Tech", 0.5),)),
    )
    if most is not None:
        limits += (("most_names", most),)
    tech = {name: {"Tech": 1.0} for name in ("T04", "T05")}

    points = _points(
        _inputs(_returns(), sector_split=tech), FrontierChoice(measure, limits)
    )

    for point in points:
        held = _weights(point)[_weights(point) >= HELD_FROM]
        assert _weights(point).sum() == pytest.approx(1.0, abs=_TOLERANCE)
        assert held.min() >= 0.05 - _TOLERANCE
        assert held.max() <= 0.4 + _TOLERANCE
        assert point.weights["T04"] + point.weights["T05"] <= 0.5 + _TOLERANCE
        assert len(held) <= (most or 6)
        assert most is not None or len(held) == 6


def test_volatility_is_drawn_a_year() -> None:
    returns = _returns()

    point = _points(_inputs(returns))[0]

    daily = returns @ pd.Series(dict(point.weights))
    assert point.risk == pytest.approx(daily.std() * np.sqrt(252))
    assert point.annual_return == pytest.approx(daily.mean() * 252)


def _drawdown(daily: pd.Series) -> float:
    wealth = (1.0 + daily).cumprod()
    return float((1.0 - wealth / wealth.cummax()).max())


def _semi_deviation(daily: pd.Series) -> float:
    below = np.minimum(daily - daily.mean(), 0.0)
    return float(np.sqrt((below**2).sum() / (len(daily) - 1)))


@pytest.mark.parametrize(
    ("measure", "expected"),
    [
        ("variance", lambda daily: daily.std() * np.sqrt(252)),
        ("standard_deviation", lambda daily: daily.std() * np.sqrt(252)),
        ("semi_variance", lambda daily: _semi_deviation(daily) * np.sqrt(252)),
        ("semi_deviation", lambda daily: _semi_deviation(daily) * np.sqrt(252)),
        ("worst_realization", lambda daily: -daily.min()),
        ("max_drawdown", _drawdown),
    ],
)
def test_each_measure_has_its_own_span(measure: str, expected: Any) -> None:
    returns = _returns()
    weights = {"T00": 0.5, "T05": 0.3}
    daily = returns["T00"] * 0.5 + returns["T05"] * 0.3

    annual_return, risk = history_point(returns, weights, measure, 252)

    assert annual_return == pytest.approx(daily.mean() * 252)
    assert risk == pytest.approx(expected(daily))


def test_an_unknown_measure_is_refused() -> None:
    with pytest.raises(ValueError, match="sharpe"):
        history_point(_returns(), {"T00": 1.0}, "sharpe", 252)


def test_without_limits_ignores_the_profiles_cap() -> None:
    inputs = _inputs(
        _returns(), constraint_set=_profile(bounds=Bounds(max_weights=0.3))
    )

    capped = _points(inputs)
    free = _points(inputs, kind=CurveKind.WITHOUT_LIMITS)

    assert all(_weights(point).max() <= 0.3 + _TOLERANCE for point in capped)
    assert free[-1].weights["T05"] == pytest.approx(1.0, abs=1e-4)


def test_without_limits_ignores_the_typed_limits() -> None:
    choice = FrontierChoice(limits=(("cap", 0.3), ("floor", 0.1)))

    free = _points(_inputs(_returns()), choice, CurveKind.WITHOUT_LIMITS)

    assert free[-1].weights["T05"] == pytest.approx(1.0, abs=1e-4)
    assert _weights(free[-1]).min() < 0.1


@pytest.mark.parametrize(("measure", "most"), [("variance", None), ("cvar", 3)])
def test_the_least_risk_point_is_solved_as_an_opt_row_is(
    measure: str, most: int | None
) -> None:
    profile = _profile(
        bounds=Bounds(min_weights=0.05, max_weights=0.5),
        cardinality=most,
        moments_estimator=MomentsEstimator.EW,
    )
    inputs = _inputs(_returns(), constraint_set=profile)

    first = _points(inputs, FrontierChoice(measure))[0]

    row = _mean_risk_row(
        ("risk_measure", measure), ("returns_method", "ew"), ("risk_method", "ew")
    )
    expected = dict(_row_weights(row, inputs))
    assert dict(first.weights) == pytest.approx(expected, abs=_TOLERANCE)


@pytest.mark.parametrize(
    ("kind", "returns_method", "risk_method"),
    [
        (CurveKind.SAMPLE, "empirical", "empirical"),
        (CurveKind.LEDOIT_WOLF, "empirical", "ledoit_wolf"),
        (CurveKind.EW, "ew", "ew"),
    ],
)
def test_by_estimate_each_curve_uses_its_own(
    kind: CurveKind, returns_method: str, risk_method: str
) -> None:
    # A profile of another estimate must not leak into these curves.
    profile = _profile(moments_estimator=MomentsEstimator.LEDOIT_WOLF)
    inputs = _inputs(_returns(), constraint_set=profile)

    first = _points(inputs, kind=kind)[0]

    row = _mean_risk_row(
        ("returns_method", returns_method), ("risk_method", risk_method)
    )
    expected = dict(_row_weights(row, inputs))
    assert dict(first.weights) == pytest.approx(expected, abs=_TOLERANCE)


def test_held_out_is_fitted_on_three_quarters_and_measured_on_the_last() -> None:
    returns = _returns()
    inputs = _inputs(returns)

    held_out = _points(inputs, kind=CurveKind.HELD_OUT)
    earlier = _points(_inputs(returns.iloc[:225]))

    assert [point.weights for point in held_out] == [p.weights for p in earlier]
    measured = history_point(returns.iloc[-75:], held_out[0].weights, "variance", 252)
    assert (held_out[0].annual_return, held_out[0].risk) == measured


def test_held_out_needs_20_days_to_measure() -> None:
    returns = _returns(days=70)

    held_out = curve(CurveKind.HELD_OUT, _inputs(returns), FrontierChoice())

    assert held_out.points == ()
    assert held_out.reason == "Fewer than 20 days are kept back to measure it on."


def test_a_curve_needs_the_history_a_run_needs() -> None:
    frontier = curve(CurveKind.LIMITS, _inputs(_returns(days=15)), FrontierChoice())

    assert frontier.points == ()
    assert frontier.reason is not None
    assert frontier.reason.startswith("Too little shared history: 15 returns")


def test_a_limit_no_weights_can_meet_is_named() -> None:
    choice = FrontierChoice(limits=(("cap", 0.1),))

    frontier = curve(CurveKind.LIMITS, _inputs(_returns()), choice)

    assert frontier.points == ()
    assert frontier.reason == (
        "With a cap of 10%, 6 names hold at most 60%, not the 100% to invest."
    )


def test_limits_the_solver_cannot_meet_together_are_named() -> None:
    choice = FrontierChoice(limits=(("sector_caps", (("Tech", 0.1),)),))
    everything = {f"T{i:02d}": {"Tech": 1.0} for i in range(6)}
    inputs = _inputs(_returns(), sector_split=everything)

    frontier = curve(CurveKind.LIMITS, inputs, choice)

    assert frontier.points == ()
    assert frontier.reason == (
        "The optimiser could not solve the frontier with its limits: sector caps."
    )


def test_a_library_failure_becomes_the_curves_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise ZeroDivisionError("trace of the library")

    monkeypatch.setattr(lab_frontier, "build_mean_risk", broken)

    with caplog.at_level(logging.WARNING):
        frontier = curve(CurveKind.EW, _inputs(_returns()), FrontierChoice())

    assert frontier == Curve(
        CurveKind.EW, (), "The optimiser could not solve the frontier."
    )
    assert "trace of the library" in caplog.text


def _losing_targets(monkeypatch: pytest.MonkeyPatch, lost: slice | None) -> None:
    """Make the sweep lose the targets in ``lost``; ``None`` loses them all."""
    build = lab_frontier.build_mean_risk

    def build_losing(*args: Any, **kwargs: Any) -> Any:
        model = build(*args, **kwargs)
        if "min_return" not in kwargs:
            return model
        fit = model.fit

        def fit_losing(returns: pd.DataFrame) -> Any:
            fit(returns)
            # skfolio leaves no weights at all when every target fails.
            if lost is None:
                model.weights_ = None
            else:
                model.weights_[lost] = np.nan
            return model

        model.fit = fit_losing
        return model

    monkeypatch.setattr(lab_frontier, "build_mean_risk", build_losing)


@pytest.mark.parametrize(
    ("lost", "count", "points"), [(slice(2, 4), 2, 18), (None, 19, 1)]
)
def test_targets_without_a_portfolio_are_left_out_and_said(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    lost: slice | None,
    count: int,
    points: int,
) -> None:
    _losing_targets(monkeypatch, lost)

    with caplog.at_level(logging.WARNING):
        frontier = curve(CurveKind.LIMITS, _inputs(_returns()), FrontierChoice())

    assert len(frontier.points) == points
    assert frontier.notes == (
        f"The solver found no portfolio for {count} of the 19 target returns.",
    )
    assert f"no portfolio for {count} targets" in caplog.text


def test_a_most_names_limit_the_measure_cannot_take_is_said() -> None:
    inputs = _inputs(_returns(), constraint_set=_profile(cardinality=2))

    frontier = curve(CurveKind.LIMITS, inputs, FrontierChoice())

    assert frontier.points
    assert frontier.notes[0].startswith("The limit of 2 names is not applied.")


def test_a_most_names_curve_says_it_may_not_be_the_best() -> None:
    choice = FrontierChoice("cvar", (("most_names", 2),))

    frontier = curve(CurveKind.LIMITS, _inputs(_returns()), choice)

    assert frontier.notes == (
        "Each most-names solve has a time limit, so a portfolio may not be the best.",
    )
