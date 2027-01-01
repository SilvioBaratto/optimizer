"""The typed views as an optimiser row's estimates.

The failure these guard against is a row that says it uses the views and is
fitted on something else.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from fund.lab_optimise import OptInputs, fit_row
from fund.lab_types import Relation, Subject, View, ViewKind, ViewMethod, ViewStart
from fund.lab_views import ViewedPrior, apply_views, viewed_prior
from fund.opt_types import Optimiser, OptRow, RowFit, SettingValue, starting_rows

_PERIODS = 252
_DAYS = 500
_NAMES = ("A", "B", "C", "D")
_POOLING = ViewMethod.ENTROPY_POOLING
_BLENDING = ViewMethod.BLACK_LITTERMAN
_NO_VIEWS = "No views are typed on VIEWS for this source."
# Weights closer than this are the same portfolio.
_MOVED = 1e-6


@cache
def _returns() -> pd.DataFrame:
    """A common factor and fat tails, each name louder and richer than the last."""
    rng = np.random.default_rng(11)
    market = rng.standard_t(6, _DAYS) * 0.006
    own = rng.standard_t(6, (_DAYS, len(_NAMES))) * np.array([4, 6, 8, 10]) * 1e-3
    drift = np.array([2, 3, 4, 5]) * 1e-4
    values = market[:, None] * np.linspace(0.4, 1.2, len(_NAMES)) + own + drift
    days = pd.bdate_range("2023-01-02", periods=_DAYS)
    return pd.DataFrame(values, index=days, columns=list(_NAMES))


def _with_a_flat_name() -> pd.DataFrame:
    """The four names and, among them, one whose price never moves."""
    returns = _returns().copy()
    returns.insert(1, "FLAT", 0.0)
    return returns


def _returns_view(name: str, value: float, *, other: str | None = None) -> View:
    against = None if other is None else Subject(other)
    return View(ViewKind.RETURN, Subject(name), Relation.IS, value, against)


def _volatility_view(name: str, times: float) -> View:
    return View(
        ViewKind.VOLATILITY,
        Subject(name),
        Relation.IS,
        times,
        times_current=True,
    )


_VIEWS: Mapping[ViewMethod, tuple[View, ...]] = {
    _POOLING: (_returns_view("A", 0.25), _volatility_view("B", 1.5)),
    _BLENDING: (_returns_view("A", 0.4), _returns_view("B", -0.1, other="C")),
}


def _viewed(
    returns: pd.DataFrame,
    views: Sequence[View],
    method: ViewMethod,
    **changes: Any,
) -> ViewedPrior:
    fields: dict[str, Any] = {
        "method": method,
        "start": ViewStart.CANDIDATES,
        "sectors": {},
        "weights": None,
        "candidate_method": None,
        "periods": _PERIODS,
    }
    return viewed_prior(returns, views, **(fields | changes))


def _inputs(views: Sequence[View] = (), **changes: Any) -> OptInputs:
    returns = changes.pop("returns", _returns())
    fields: dict[str, Any] = {
        "returns": returns,
        "periods": _PERIODS,
        "constraint_set": None,
        "current": dict.fromkeys(returns.columns, 1 / len(returns.columns)),
        "sector_split": {},
        "benchmark": returns.mean(axis=1),
        "views": tuple(views),
    }
    return OptInputs(**(fields | changes))


def _row(
    optimiser: Optimiser,
    method: ViewMethod | None = _POOLING,
    settings: Mapping[str, SettingValue] | None = None,
    **more: Any,
) -> OptRow:
    typed = dict(settings or {})
    if method is not None:
        typed["views_method"] = method.value
    return OptRow(optimiser, "row", settings=tuple(typed.items()), **more)


def _weights(fit: RowFit) -> Mapping[str, float]:
    assert fit.weights is not None, fit.reason
    return fit.weights


def _assert_same_figures(viewed: ViewedPrior, returns: pd.DataFrame) -> None:
    assert viewed.prior is not None, viewed.result.refusal
    assert viewed.result.after is not None
    fitted = clone(viewed.prior).fit(returns[list(viewed.names)])
    distribution = fitted.return_distribution_
    for at, name in enumerate(viewed.names):
        shown = viewed.result.after[name]
        yearly = distribution.mu[at] * _PERIODS
        spread = math.sqrt(distribution.covariance[at, at] * _PERIODS)
        assert yearly == pytest.approx(shown.annual_return, abs=1e-8), name
        assert spread == pytest.approx(shown.volatility, abs=1e-8), name


@pytest.mark.parametrize("method", list(ViewMethod))
def test_the_prior_has_the_moments_views_shows(method: ViewMethod) -> None:
    viewed = _viewed(_returns(), _VIEWS[method], method)

    shown = apply_views(
        _returns(),
        _VIEWS[method],
        method=method,
        start=ViewStart.CANDIDATES,
        sectors={},
        weights=None,
        candidate_method=None,
        periods=_PERIODS,
    )
    assert viewed.result == shown
    assert viewed.names == _NAMES
    _assert_same_figures(viewed, _returns())


@pytest.mark.parametrize(
    ("method", "views", "names"),
    [
        (_POOLING, (), _NAMES),
        (_BLENDING, (), _NAMES),
        (_POOLING, (_returns_view("A", 0.25),), ("A",)),
        (_BLENDING, (_returns_view("A", 0.25),), ("A",)),
    ],
    ids=["no view to pool", "no view to blend", "one name pooled", "one name blended"],
)
def test_the_prior_has_those_moments_at_the_edges(
    method: ViewMethod, views: tuple[View, ...], names: tuple[str, ...]
) -> None:
    returns = _returns()[list(names)]

    viewed = _viewed(returns, views, method)

    _assert_same_figures(viewed, returns)


def test_black_litterman_starting_at_equilibrium_uses_the_source_s_weights() -> None:
    held = {"A": 0.7, "B": 0.1, "C": 0.1, "D": 0.1}

    viewed = _viewed(
        _returns(),
        _VIEWS[_BLENDING],
        _BLENDING,
        start=ViewStart.EQUILIBRIUM,
        weights=held,
    )

    _assert_same_figures(viewed, _returns())


@pytest.mark.parametrize(
    "columns",
    [["B", "A", "C", "D"], ["A", "B", "C"], ["a0", "a1", "a2", "a3"]],
    ids=["reordered", "one missing", "relabelled"],
)
def test_other_columns_are_refused(columns: list[str]) -> None:
    viewed = _viewed(_returns(), _VIEWS[_POOLING], _POOLING)
    others = _returns().set_axis(["a0", "a1", "a2", "a3"], axis=1)
    frame = others if columns[0] == "a0" else _returns()[columns]

    with pytest.raises(ValueError, match="other names"):
        clone(viewed.prior).fit(frame)


def test_views_that_cannot_hold_give_no_prior() -> None:
    views = (_returns_view("A", 0.1), _returns_view("A", 0.2))

    viewed = _viewed(_returns(), views, _POOLING)

    assert viewed.prior is None
    assert viewed.result.after is None


@pytest.mark.parametrize(
    ("views", "reason"),
    [
        (
            (_returns_view("A", 0.1), _returns_view("A", 0.2)),
            "Views 1 and 2 cannot hold together with this history.",
        ),
        (
            (_returns_view("A", 90.0),),
            "View 1 goes beyond anything in the history, so no weighting of these "
            "days can meet it.",
        ),
    ],
    ids=["contradiction", "beyond history"],
)
def test_a_view_that_cannot_hold_gives_the_reason(
    views: tuple[View, ...], reason: str
) -> None:
    fit = fit_row(_row(Optimiser.MEAN_RISK), _inputs(views))

    assert fit.weights is None
    assert fit.reason == reason


_UNMOVED_BY_VIEWS: tuple[
    tuple[Optimiser, Mapping[str, SettingValue], ViewMethod], ...
] = (
    (Optimiser.BENCHMARK_TRACKER, {}, _POOLING),
    (Optimiser.BENCHMARK_TRACKER, {}, _BLENDING),
    (Optimiser.MEAN_RISK, {"risk_measure": "worst_realization"}, _POOLING),
    (Optimiser.HRP, {"risk_measure": "max_drawdown"}, _POOLING),
    (Optimiser.MEAN_RISK, {"risk_measure": "cvar"}, _BLENDING),
    (Optimiser.ROBUST_CVAR, {}, _BLENDING),
)


@pytest.mark.parametrize(
    ("optimiser", "settings", "method"), _UNMOVED_BY_VIEWS, ids=str
)
def test_a_row_the_views_cannot_move_is_computed_with_none_typed(
    optimiser: Optimiser,
    settings: Mapping[str, SettingValue],
    method: ViewMethod,
) -> None:
    fit = fit_row(_row(optimiser, method, settings), _inputs())

    plain = fit_row(_row(optimiser, None, settings), _inputs())
    assert _weights(fit) == pytest.approx(_weights(plain))


def test_a_stack_member_without_views_stops_the_stack() -> None:
    members = (_row(Optimiser.HRP), _row(Optimiser.HERC, None))
    stack = _row(Optimiser.STACKING, None, members=members)

    fit = fit_row(stack, _inputs())

    assert fit.weights is None
    assert fit.reason == f"Member row: {_NO_VIEWS}"


def test_a_black_litterman_row_the_views_do_not_suit_computes_nothing() -> None:
    views = (_returns_view("A", 0.2), _volatility_view("B", 1.5))

    fit = fit_row(_row(Optimiser.MEAN_RISK, _BLENDING), _inputs(views))

    assert fit.weights is None
    assert fit.reason == (
        'Black-Litterman takes only return views that say "is", not view 2: '
        "use entropy pooling."
    )


_TAKING_VIEWS: tuple[tuple[Optimiser, Mapping[str, SettingValue]], ...] = (
    (Optimiser.MEAN_RISK, {"objective": "maximize_ratio"}),
    (Optimiser.MEAN_RISK, {}),
    (Optimiser.ROBUST_MEAN_RISK, {}),
    (Optimiser.ROBUST_MEAN_RISK, {"objective": "minimize_risk"}),
    (Optimiser.RISK_BUDGETING, {}),
    (Optimiser.MAX_DIVERSIFICATION, {}),
    (Optimiser.ROBUST_CVAR, {}),
    (Optimiser.HRP, {}),
    (Optimiser.HRP, {"risk_measure": "cvar"}),
    (Optimiser.HERC, {}),
    (Optimiser.SCHUR, {}),
    (Optimiser.INVERSE_VOLATILITY, {}),
)


def _moves(optimiser: Optimiser, settings: Mapping[str, SettingValue]) -> list[Any]:
    """Return the methods of applying views that can move such a row."""
    on_tail = optimiser is Optimiser.ROBUST_CVAR or "risk_measure" in settings
    methods = [_POOLING] if on_tail else list(ViewMethod)
    return [(optimiser, settings, method) for method in methods]


@pytest.mark.parametrize(
    ("optimiser", "settings", "method"),
    [case for row in _TAKING_VIEWS for case in _moves(*row)],
    ids=str,
)
def test_every_optimiser_that_takes_views_is_fitted_with_them(
    optimiser: Optimiser,
    settings: Mapping[str, SettingValue],
    method: ViewMethod,
) -> None:
    inputs = _inputs(_VIEWS[method])

    viewed = _weights(fit_row(_row(optimiser, method, settings), inputs))

    plain = _weights(fit_row(_row(optimiser, None, settings), inputs))
    gap = np.abs(np.subtract(list(viewed.values()), list(plain.values()))).max()
    assert gap > _MOVED


@pytest.mark.parametrize(
    ("optimiser", "settings", "method"),
    [case for row in _TAKING_VIEWS for case in _moves(*row)],
    ids=str,
)
def test_a_row_the_views_can_move_computes_nothing_with_none_typed(
    optimiser: Optimiser,
    settings: Mapping[str, SettingValue],
    method: ViewMethod,
) -> None:
    fit = fit_row(_row(optimiser, method, settings), _inputs())

    assert fit.weights is None
    assert fit.reason == _NO_VIEWS


@pytest.mark.parametrize("starting", starting_rows(), ids=lambda row: row.starting)
def test_every_starting_row_is_fitted_with_the_views(starting: OptRow) -> None:
    inputs = _inputs(_VIEWS[_POOLING])
    viewing = replace(starting, settings=(("views_method", _POOLING.value),))

    viewed = _weights(fit_row(viewing, inputs))

    plain = _weights(fit_row(starting, inputs))
    gap = np.abs(np.subtract(list(viewed.values()), list(plain.values()))).max()
    assert gap > _MOVED


def test_the_members_of_a_stack_are_fitted_with_their_views() -> None:
    inputs = _inputs(_VIEWS[_POOLING])
    viewing = (_row(Optimiser.HRP), _row(Optimiser.INVERSE_VOLATILITY))
    plain = (_row(Optimiser.HRP, None), _row(Optimiser.INVERSE_VOLATILITY, None))

    viewed = fit_row(_row(Optimiser.STACKING, None, members=viewing), inputs)

    other = fit_row(_row(Optimiser.STACKING, None, members=plain), inputs)
    gap = np.abs(
        np.subtract(list(_weights(viewed).values()), list(_weights(other).values()))
    ).max()
    assert gap > _MOVED


def test_typed_budgets_survive_the_views_prior() -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_returns()[["A", "B"]])
    budgets = {"budgets": (("A", 0.9), ("B", 0.1))}

    budgeted = fit_row(_row(Optimiser.RISK_BUDGETING, settings=budgets), inputs)

    equal = fit_row(_row(Optimiser.RISK_BUDGETING), inputs)
    assert _weights(budgeted)["A"] > _weights(equal)["A"] + 0.1


@pytest.mark.parametrize(
    "optimiser",
    [Optimiser.MEAN_RISK, Optimiser.HRP, Optimiser.RISK_BUDGETING],
    ids=str,
)
def test_a_flat_name_gets_weight_zero(optimiser: Optimiser) -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_with_a_flat_name())

    fit = fit_row(_row(optimiser), inputs)

    weights = _weights(fit)
    assert list(weights) == ["A", "FLAT", "B", "C", "D"]
    assert weights["FLAT"] == 0.0
    assert sum(weights.values()) == pytest.approx(1.0)
    assert fit.notes == ("Never moves, so given no weight: FLAT.",)


def test_a_typed_budget_for_a_flat_name_computes_nothing() -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_with_a_flat_name())
    row = _row(Optimiser.RISK_BUDGETING, settings={"budgets": (("FLAT", 0.2),)})

    fit = fit_row(row, inputs)

    assert fit.weights is None
    assert fit.reason == (
        "A budget is typed for FLAT, which never moves, so your views leave it out."
    )


def test_a_change_limit_a_flat_name_cannot_keep_computes_nothing() -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_with_a_flat_name())
    row = _row(Optimiser.MEAN_RISK, settings={"turnover": 0.1})

    fit = fit_row(row, inputs)

    assert fit.weights is None
    assert fit.reason == (
        "Your views leave out FLAT, which never moves: selling it all is more than "
        "the most change per name."
    )


def test_a_source_where_nothing_moves_says_so() -> None:
    still = pd.DataFrame(0.0, index=_returns().index, columns=["A", "B"])

    fit = fit_row(_row(Optimiser.MEAN_RISK), _inputs(_VIEWS[_POOLING], returns=still))

    assert fit.weights is None
    assert fit.reason == "No price moved in these days, so your views cannot be used."


def test_a_stack_with_a_viewing_member_leaves_a_flat_name_out() -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_with_a_flat_name())
    members = (_row(Optimiser.HRP), _row(Optimiser.INVERSE_VOLATILITY, None))

    fit = fit_row(_row(Optimiser.STACKING, None, members=members), inputs)

    weights = _weights(fit)
    assert weights["FLAT"] == 0.0
    assert sum(weights.values()) == pytest.approx(1.0)
    assert "Never moves, so given no weight: FLAT." in fit.notes


def test_a_viewing_member_of_an_inner_stack_leaves_a_flat_name_out() -> None:
    inputs = _inputs(_VIEWS[_POOLING], returns=_with_a_flat_name())
    viewing = (_row(Optimiser.HRP), _row(Optimiser.INVERSE_VOLATILITY, None))
    inner = _row(Optimiser.STACKING, None, members=viewing)
    members = (inner, _row(Optimiser.EQUAL_WEIGHT, None))

    fit = fit_row(_row(Optimiser.STACKING, None, members=members), inputs)

    assert _weights(fit)["FLAT"] == 0.0
    assert "Never moves, so given no weight: FLAT." in fit.notes


def test_a_view_that_names_nothing_here_is_noted() -> None:
    views = (_returns_view("A", 0.25), _returns_view("ELSEWHERE", 0.1))

    fit = fit_row(_row(Optimiser.MEAN_RISK), _inputs(views))

    _weights(fit)
    assert fit.notes == ("Not applied to these names: view 2.",)
