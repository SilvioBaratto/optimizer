"""Tests for a row's figures, its held-out check and the profile limits it breaks.

Covers ``fund.lab_opt_figures``. The failures these guard against are a held-out
figure whose weights saw the days it is measured on, figures that differ from
``PORT``'s, and a limit mark that disagrees with the profile.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import astuple, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from _fund_fakes import make_constraint_set

from fund import lab_opt_figures
from fund.analysis_measures import behaviour_figures
from fund.analysis_types import AnalysisSource, Book, RollingFigure
from fund.lab_opt_figures import held_out_days, now_result, row_result
from fund.lab_optimise import OptInputs
from fund.observe_analysis import analysis_figures
from fund.opt_types import Figures, Optimiser, OptRow, RowFit, RowResult, starting_rows
from fund.periods import periods_per_year
from fund.schemas.constraint_set import Bounds, ConstraintSet

_PERIODS = 252
_NOBODY: frozenset[str] = frozenset()
_EQUAL = OptRow(Optimiser.EQUAL_WEIGHT, "Equal weight")
_HRP, _MEAN_RISK, _MIN_RISK, _ = starting_rows()
# Four of the six names held, one of them under a 5% floor.
_UNEVEN: Mapping[str, float] = {"T00": 0.5, "T01": 0.3, "T02": 0.17, "T03": 0.03}


def _returns(days: int = 240, seed: int = 5) -> pd.DataFrame:
    """Linear returns of six names that share a market factor."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.008, days)
    own = rng.standard_normal((days, 6)) * np.linspace(0.004, 0.012, 6)
    drift = np.linspace(0.0002, 0.0012, 6)
    values = market[:, None] * np.linspace(0.5, 1.3, 6) + own + drift
    index = pd.bdate_range("2024-01-01", periods=days)
    return pd.DataFrame(values, index=index, columns=[f"T{i:02d}" for i in range(6)])


def _inputs(returns: pd.DataFrame, **changes: Any) -> OptInputs:
    inputs = OptInputs(
        returns=returns,
        periods=_PERIODS,
        constraint_set=None,
        current=None,
        sector_split={},
        benchmark=None,
    )
    return replace(inputs, **changes)


def _profile(
    floor: float = 0.0, cap: float = 1.0, most: int | None = None
) -> ConstraintSet:
    limits = Bounds(min_weights=floor, max_weights=cap)
    return make_constraint_set().model_copy(
        update={"bounds": limits, "cardinality": most}
    )


def _now_breaches(
    weights: Mapping[str, float], profile: ConstraintSet | None
) -> tuple[str, ...]:
    inputs = _inputs(_returns(), constraint_set=profile)
    return now_result(weights, inputs, barred=_NOBODY).breaches


def _priced(returns: pd.DataFrame, histories: list[int]) -> pd.DataFrame:
    """Closes ending with the returns, each name with its own number of them."""
    days = pd.bdate_range(end=returns.index[-1], periods=max(histories))
    prices = pd.DataFrame(100.0, index=days, columns=returns.columns)
    for name, history in zip(returns.columns, histories, strict=True):
        prices.loc[days[:-history], name] = np.nan
    return prices


@pytest.fixture
def fits(monkeypatch: pytest.MonkeyPatch) -> list[tuple[OptInputs, RowFit]]:
    """Record what each fit was given and what it gave."""
    seen: list[tuple[OptInputs, RowFit]] = []
    real = lab_opt_figures.fit_row

    def spy(row: OptRow, inputs: OptInputs) -> RowFit:
        fit = real(row, inputs)
        seen.append((inputs, fit))
        return fit

    monkeypatch.setattr(lab_opt_figures, "fit_row", spy)
    return seen


@pytest.mark.parametrize(
    ("days", "held"), [(0, 0), (3, 1), (76, 19), (80, 20), (1000, 250)]
)
def test_the_held_out_days_are_the_last_quarter(days: int, held: int) -> None:
    assert held_out_days(days) == held


@pytest.mark.parametrize(
    "row",
    [_MEAN_RISK, OptRow(Optimiser.BENCHMARK_TRACKER, "Tracker")],
    ids=["max_ratio", "tracker"],
)
def test_held_out_weights_never_see_the_last_quarter(
    fits: list[tuple[OptInputs, RowFit]], row: OptRow
) -> None:
    returns = _returns()
    quarter = held_out_days(len(returns))
    changed = returns.copy()
    changed.iloc[-quarter:] = returns.iloc[-quarter:, ::-1].to_numpy() * 2.0
    for panel in (returns, changed):
        benchmark = panel[["T02", "T05"]].mean(axis=1)
        row_result(row, _inputs(panel, benchmark=benchmark), barred=_NOBODY)

    (_, whole), (earlier, held), (_, whole_changed), (_, held_changed) = fits

    assert held.weights is not None, held.reason
    assert held.weights == held_changed.weights
    assert whole.weights != whole_changed.weights
    assert earlier.returns.index[-1] < returns.index[-quarter]
    assert earlier.benchmark is not None
    assert earlier.benchmark.index.equals(earlier.returns.index)


@pytest.mark.parametrize(("days", "measured"), [(76, False), (80, True)])
def test_under_20_held_out_days_shows_none(days: int, measured: bool) -> None:
    inputs = _inputs(_returns(days))

    row = row_result(_EQUAL, inputs, barred=_NOBODY)
    now = now_result({"T00": 1.0}, inputs, barred=_NOBODY)

    for result in (row, now):
        assert result.fitted is not None
        assert (result.held_out is not None) is measured
        assert result.notes == ()


def test_a_thin_sample_says_why(fits: list[tuple[OptInputs, RowFit]]) -> None:
    result = row_result(_HRP, _inputs(_returns(15)), barred=_NOBODY)

    assert result.reason == (
        "Too little shared history: 15 returns shared by all 6 names, need at least "
        "20; T00 has only 15 priced days, so leave it out (x) or wait for more history."
    )
    assert (result.weights, result.fitted, result.held_out) == (None, None, None)
    assert fits == []


@pytest.mark.parametrize("figure", ["behaviour_figures", "risk_figures", "_breaches"])
def test_a_figure_that_fails_becomes_the_lines_reason(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, figure: str
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise ZeroDivisionError("trace of the library")

    monkeypatch.setattr(lab_opt_figures, figure, broken)

    row = row_result(_EQUAL, _inputs(_returns()), barred=_NOBODY)
    now = now_result(_UNEVEN, _inputs(_returns()), barred=_NOBODY)

    assert (row.row, now.row) == (_EQUAL, None)
    for result in (row, now):
        assert result.reason == "The figures could not be computed."
        assert (result.weights, result.fitted, result.held_out) == (None, None, None)
    assert "trace of the library" in caplog.text


def test_a_row_needs_half_the_names_median_history() -> None:
    returns = _returns(100)
    prices = _priced(returns, [501, 501, 501, 501, 501, 101])

    result = row_result(_HRP, _inputs(returns, prices=prices), barred=_NOBODY)

    assert result.reason is not None
    assert "T05 has only 101 priced days" in result.reason
    assert row_result(_HRP, _inputs(returns), barred=_NOBODY).reason is None


@pytest.mark.parametrize(("history", "measured"), [(161, True), (199, False)])
def test_the_held_out_fit_is_judged_on_the_history_before_the_last_quarter(
    history: int, measured: bool
) -> None:
    returns = _returns(100)
    inputs = _inputs(returns, prices=_priced(returns, [history] * 6))

    result = row_result(_HRP, inputs, barred=_NOBODY)

    assert result.fitted is not None
    assert (result.held_out is not None) is measured
    said = [note for note in result.notes if note.startswith("No held-out figures: ")]
    assert bool(said) is not measured


def test_a_source_without_prices_says_so() -> None:
    empty = _returns().iloc[0:0, 0:0]

    result = row_result(_HRP, _inputs(empty), barred=_NOBODY)

    assert result.reason == "No shared days of prices to fit on."


def test_a_row_that_cannot_be_solved_gives_its_reason_and_no_figures() -> None:
    row = replace(_HRP, settings=(("cap", 0.05),))

    result = row_result(row, _inputs(_returns()), barred=_NOBODY)

    assert result.reason is not None
    assert "cap of 5%" in result.reason
    assert result == RowResult(
        row=row,
        weights=None,
        fitted=None,
        held_out=None,
        max_drawdown=None,
        cvar_95=None,
        largest=None,
        names=0,
        effective_names=None,
        breaches=(),
        reason=result.reason,
        notes=(),
    )


def test_a_barred_name_is_a_breach() -> None:
    result = row_result(_EQUAL, _inputs(_returns()), barred=frozenset({"T01"}))

    assert result.breaches == ("Barred by the mandate: T01.",)
    assert result.weights is not None
    assert result.weights["T01"] > 0.0


def test_a_barred_name_not_held_is_no_breach() -> None:
    result = now_result({"T00": 1.0}, _inputs(_returns()), barred=frozenset({"T01"}))

    assert result.breaches == ()


def test_the_floor_counts_every_name_without_a_most_names_limit() -> None:
    assert _now_breaches(_UNEVEN, _profile(floor=0.05)) == (
        "Under the profile's floor of 5%: T03, T04, T05.",
    )


def test_the_floor_counts_held_names_under_a_most_names_limit() -> None:
    assert _now_breaches(_UNEVEN, _profile(floor=0.05, most=4)) == (
        "Under the profile's floor of 5%: T03.",
    )


def test_a_cap_and_a_most_names_limit_broken_are_each_named() -> None:
    assert _now_breaches(_UNEVEN, _profile(cap=0.4, most=3)) == (
        "Over the profile's cap of 40%: T00.",
        "Holds 4 names; the profile allows at most 3.",
    )


def test_a_solvers_rounding_breaks_no_limit() -> None:
    weights = {"T00": 0.5 + 1e-9, "T01": 0.5 - 1e-9}

    assert _now_breaches(weights, _profile(floor=0.5, cap=0.5, most=2)) == ()


def test_a_long_list_of_names_is_cut_short() -> None:
    assert _now_breaches({"T00": 1.0}, _profile(floor=0.05)) == (
        "Under the profile's floor of 5%: T01, T02, T03 and 2 more.",
    )


def test_without_a_profile_no_limit_is_broken() -> None:
    assert _now_breaches({"T00": 1.0}, None) == ()


def test_a_most_names_profile_on_a_variance_row_is_labelled_not_unsolved() -> None:
    inputs = _inputs(_returns(), constraint_set=_profile(most=2))

    result = row_result(_MIN_RISK, inputs, barred=_NOBODY)

    assert result.weights is not None, result.reason
    assert result.names > 2
    assert result.breaches == (
        f"Holds {result.names} names; the profile allows at most 2.",
    )
    assert any("is not applied" in note for note in result.notes)


def test_concentration_is_of_the_names_held() -> None:
    weights = {"T00": 0.4, "T01": 0.2, "T02": 0.2, "T03": 0.0}

    result = now_result(weights, _inputs(_returns()), barred=_NOBODY)

    assert result.largest == 0.4
    assert result.names == 3
    # Shares of the 80% invested: cash neither counts as a name nor dilutes one.
    assert result.effective_names == pytest.approx(1 / (0.5**2 + 2 * 0.25**2))


def test_a_trace_weight_is_neither_a_held_name_nor_a_broken_limit() -> None:
    weights = {"T00": 0.999, "T01": 0.0006, "T02": 0.0004}
    inputs = _inputs(_returns(), constraint_set=_profile(most=1))

    result = now_result(weights, inputs, barred=frozenset({"T01", "T02"}))

    assert result.names == 1
    assert result.effective_names == pytest.approx(1.0)
    assert result.breaches == ()


def test_a_name_counts_as_held_from_a_tenth_of_a_percent() -> None:
    weights = {"T00": 0.999, "T01": 0.001}

    result = now_result(weights, _inputs(_returns()), barred=frozenset({"T01"}))

    assert result.names == 2
    assert result.breaches == ("Barred by the mandate: T01.",)


def _book(returns: pd.DataFrame, weights: Mapping[str, float]) -> Book:
    """The book ``PORT`` would have read for these weights over these returns."""
    first = returns.index[0] - pd.offsets.BDay()
    growth = pd.concat(
        [pd.DataFrame(1.0, index=[first], columns=returns.columns), 1.0 + returns]
    ).cumprod()
    return Book(
        source=AnalysisSource.HOLDINGS,
        weights=weights,
        weights_as_bought=False,
        value=None,
        base_currency="EUR",
        run_asof=None,
        prices=100.0 * growth,
        left_out=(),
        asof=None,
        benchmark=None,
        benchmark_prices=None,
        benchmark_note=None,
        facts={},
    )


def test_figures_match_ports_for_the_same_weights() -> None:
    returns = _returns()
    periods = periods_per_year(returns.index)
    weights = {"T00": 0.5, "T02": 0.3, "T05": 0.1}
    port = analysis_figures(_book(returns, weights), window="max", dropped=_NOBODY)
    assert port.behaviour is not None
    assert port.risk is not None

    result = now_result(weights, _inputs(returns, periods=periods), barred=_NOBODY)

    assert result.fitted is not None
    assert astuple(result.fitted) == pytest.approx(
        (
            port.behaviour.annual_return,
            port.behaviour.volatility,
            port.behaviour.sharpe,
        )
    )
    assert result.max_drawdown == pytest.approx(port.behaviour.max_drawdown)
    assert result.cvar_95 == pytest.approx(port.risk.tails[0].expected_shortfall)


@pytest.mark.parametrize("row", [None, _EQUAL], ids=["now", "row"])
def test_held_out_figures_are_those_of_the_last_quarter(row: OptRow | None) -> None:
    returns = _returns()
    weights = dict.fromkeys(returns.columns, 1 / 6)
    inputs = _inputs(returns)

    result = (
        now_result(weights, inputs, barred=_NOBODY)
        if row is None
        else row_result(row, inputs, barred=_NOBODY)
    )

    quarter = behaviour_figures(
        returns.iloc[-held_out_days(len(returns)) :],
        weights,
        None,
        rolling=RollingFigure.VOLATILITY,
        periods=_PERIODS,
    )
    assert result.row == row
    assert result.held_out is not None
    assert astuple(result.held_out) == pytest.approx(
        astuple(Figures(quarter.annual_return, quarter.volatility, quarter.sharpe))
    )


@pytest.mark.parametrize(
    ("weights", "days", "reason"),
    [
        ({"T00": 1.0}, 19, "Fewer than 20 shared days, so no figures."),
        ({}, 240, "Nothing is held in these names."),
        ({"T00": 0.0}, 240, "Nothing is held in these names."),
    ],
)
def test_the_now_line_says_why_it_has_no_figures(
    weights: Mapping[str, float], days: int, reason: str
) -> None:
    inputs = _inputs(_returns(days), constraint_set=_profile(floor=0.05))

    result = now_result(weights, inputs, barred=_NOBODY)

    assert result.reason == reason
    assert (result.row, result.fitted, result.held_out) == (None, None, None)
    assert bool(result.breaches) is (result.names > 0)
