"""A view placed on a history's columns, and its figure when the days carry weights."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from fund.lab_types import TAIL_CONFIDENCE, Relation, Subject, View, ViewKind

_Array = npt.NDArray[np.floating[Any]]
# The column and coefficient of each name a view is about.
Loadings = tuple[tuple[int, float], ...]
_Members = Callable[[Subject | None], list[int]]

# A figure further than this from its view, in the view's units, does not hold it.
TOLERANCES: Mapping[ViewKind, float] = MappingProxyType(
    {
        ViewKind.RETURN: 0.0025,
        ViewKind.VOLATILITY: 0.0025,
        ViewKind.CORRELATION: 0.02,
        ViewKind.SKEW: 0.1,
        ViewKind.KURTOSIS: 0.25,
        ViewKind.VALUE_AT_RISK: 0.0025,
        ViewKind.SHORTFALL: 0.001,
    }
)
# The library meets a share of the weight far more closely than this.
_WEIGHT_SLACK = 1e-5


def place(
    views: Sequence[View], names: Sequence[str], sectors: Mapping[str, str]
) -> dict[int, Loadings]:
    """Put each view on the columns it is about.

    A sector stands for the plain average of its names, and takes return views only.

    Args:
        views: The views typed.
        names: Ticker of each column.
        sectors: Sector of each ticker that has one.

    Returns:
        The loadings by the view's position. A view the columns cannot carry is
        absent; one comparing names with themselves has no loadings.
    """
    columns = {name: column for column, name in enumerate(names)}

    def members(subject: Subject | None) -> list[int]:
        if subject is None:
            return []
        if not subject.is_sector:
            return [columns[subject.name]] if subject.name in columns else []
        return [at for name, at in columns.items() if sectors.get(name) == subject.name]

    placed = {index: _loadings(view, members) for index, view in enumerate(views)}
    return {index: loads for index, loads in placed.items() if loads is not None}


def _loadings(view: View, members: _Members) -> Loadings | None:
    subject = members(view.subject)
    if not subject:
        return None
    if view.kind is ViewKind.RETURN:
        return _difference(subject, view.other, members)
    if view.subject.is_sector:
        return None
    if view.kind is ViewKind.CORRELATION:
        return _pair(subject[0], view.other, members)
    return None if view.other is not None else ((subject[0], 1.0),)


def _difference(
    subject: list[int], other: Subject | None, members: _Members
) -> Loadings | None:
    against = members(other)
    if other is not None and not against:
        return None
    loads = dict.fromkeys(subject, 1.0 / len(subject))
    for column in against:
        loads[column] = loads.get(column, 0.0) - 1.0 / len(against)
    return tuple((column, load) for column, load in loads.items() if load)


def _pair(first: int, other: Subject | None, members: _Members) -> Loadings | None:
    second = [] if other is None or other.is_sector else members(other)
    if not second or second[0] == first:
        return None
    return ((first, 1.0), (second[0], 1.0))


def library_frame(returns: _Array) -> pd.DataFrame:
    """Give returns the column names the views are written with.

    No ticker or sector then reaches the library's parser, whatever its spelling.

    Args:
        returns: A row a day and a column a name.

    Returns:
        The same figures in columns ``a0``, ``a1`` and so on.
    """
    return pd.DataFrame(returns, columns=[f"a{at}" for at in range(returns.shape[1])])


def with_a_second_column(returns: _Array) -> _Array:
    """Return ``returns`` in the two columns or more entropy pooling needs.

    The library cannot return the covariance of one column, and refuses one that never
    moves. No view is on the column added, which moves on the first day.

    Args:
        returns: A row a day and a column a name.

    Returns:
        ``returns`` itself, or a single column followed by the one added.
    """
    if returns.shape[1] > 1:
        return returns
    return np.hstack([returns, np.eye(len(returns), 1)])


def miss(relation: Relation, figure: float, target: float) -> float:
    """Say how far a figure is from what a view states.

    Args:
        relation: Whether the view says is, at least or at most.
        figure: The figure found.
        target: The figure the view states.

    Returns:
        The distance, zero when the statement is true.
    """
    if relation is Relation.AT_LEAST:
        return max(target - figure, 0.0)
    if relation is Relation.AT_MOST:
        return max(figure - target, 0.0)
    return abs(figure - target)


def is_beyond(relation: Relation, target: float, reach: tuple[float, float]) -> bool:
    """Say whether no figure within ``reach`` makes the statement true.

    Args:
        relation: Whether the view says is, at least or at most.
        target: The figure the view states.
        reach: Lowest and highest figure that can be had.
    """
    return miss(relation, min(max(target, reach[0]), reach[1]), target) > 0


def is_certain(relation: Relation, target: float, reach: tuple[float, float]) -> bool:
    """Say whether every figure within ``reach`` makes the statement true.

    Args:
        relation: Whether the view says is, at least or at most.
        target: The figure the view states.
        reach: Lowest and highest figure that can be had.
    """
    return all(miss(relation, end, target) == 0 for end in reach)


@dataclass(frozen=True, eq=False)
class History:
    """Daily returns whose days carry probabilities.

    Attributes:
        returns: Linear daily returns, a row a day and a column a name.
        weights: Probability of each day, summing to 1.
        periods: Trading days in a year, by which figures are annualised.
    """

    returns: _Array
    weights: _Array
    periods: int

    def moments(self) -> tuple[_Array, _Array]:
        """Return each name's yearly return and the yearly covariance.

        The weights are taken as the whole distribution, with no small-sample
        correction.
        """
        mean = self.weights @ self.returns
        centred = self.returns - mean
        covariance = (centred * self.weights[:, None]).T @ centred
        return mean * self.periods, covariance * self.periods

    def readings(self, kind: ViewKind, loadings: Loadings) -> tuple[float, ...]:
        """Measure the figure a view is about, in the units of ``View.value``.

        Args:
            kind: The figure.
            loadings: The names it is about.

        Returns:
            The figure. Value at risk has two, a day apart, when whole days make up
            exactly the tail: the usual reading first, then the loss of the day that
            completes the tail.
        """
        if kind is ViewKind.RETURN:
            return (float(self.weights @ self._blend(loadings)) * self.periods,)
        if kind is ViewKind.CORRELATION:
            return (self._correlation(loadings),)
        series = self._blend(loadings)
        if kind is ViewKind.VALUE_AT_RISK:
            return _tail_losses(series, self.weights)
        if kind is ViewKind.SHORTFALL:
            return (self._shortfall(series),)
        return (self._shape(kind, series),)

    def reach(self, kind: ViewKind, loadings: Loadings) -> tuple[float, float]:
        """Bound the figure over every possible weighting of these days.

        Args:
            kind: The figure.
            loadings: The names it is about.

        Returns:
            Lowest and highest, which the views' other constraints may narrow.
        """
        if kind is ViewKind.CORRELATION:
            return -1.0, 1.0
        if kind is ViewKind.SKEW:
            return -math.inf, math.inf
        if kind is ViewKind.KURTOSIS:
            return 1.0, math.inf
        series = self._blend(loadings)
        lowest, highest = float(series.min()), float(series.max())
        if kind is ViewKind.RETURN:
            return lowest * self.periods, highest * self.periods
        if kind is ViewKind.VOLATILITY:
            return 0.0, (highest - lowest) / 2 * math.sqrt(self.periods)
        if kind is ViewKind.VALUE_AT_RISK:
            return -highest, -lowest
        # The library refuses a shortfall as large as the worst day's loss.
        return -highest, math.nextafter(-lowest, -math.inf)

    def _blend(self, loadings: Loadings) -> _Array:
        series = np.zeros(len(self.weights))
        for column, load in loadings:
            series += load * self.returns[:, column]
        return series

    def _correlation(self, loadings: Loadings) -> float:
        pair = self.returns[:, [column for column, _ in loadings]]
        centred = pair - self.weights @ pair
        covariance = (centred * self.weights[:, None]).T @ centred
        spread = math.sqrt(covariance[0, 0] * covariance[1, 1])
        return float(covariance[0, 1]) / spread

    def _shape(self, kind: ViewKind, series: _Array) -> float:
        """Measure volatility a year, or the skew or kurtosis of the days."""
        centred = series - self.weights @ series
        variance = float(self.weights @ centred**2)
        if kind is ViewKind.VOLATILITY:
            return math.sqrt(variance * self.periods)
        power = 3 if kind is ViewKind.SKEW else 4
        return float(self.weights @ centred**power) / variance ** (power / 2)

    def _shortfall(self, series: _Array) -> float:
        # Loads skfolio, which importing this module must not.
        from skfolio.measures import cvar

        return float(cvar(series, beta=TAIL_CONFIDENCE, sample_weight=self.weights))


def _tail_losses(series: _Array, weights: _Array) -> tuple[float, float]:
    """Read value at risk on both sides of a tail that ends exactly between two days.

    The library gives a viewed loss and worse exactly the tail's weight, where the
    usual reading takes the next day and solver noise would decide which.
    """
    order = np.argsort(series, kind="stable")
    tail = 1.0 - TAIL_CONFIDENCE
    days = np.searchsorted(
        np.cumsum(weights[order]), [tail + _WEIGHT_SLACK, tail - _WEIGHT_SLACK]
    )
    usual, completing = -series[order][np.minimum(days, len(series) - 1)]
    return float(usual), float(completing)
