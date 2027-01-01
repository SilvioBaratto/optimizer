"""The prior estimator that carries typed views into an optimiser.

Apart from ``lab_views`` because subclassing the library's prior loads the library,
which importing ``lab_views`` must not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from skfolio.prior import BasePrior, EmpiricalPrior, ReturnDistribution
from sklearn.base import clone

from fund.lab_view_figures import History, library_frame, with_a_second_column

__all__ = ["ViewsPrior"]

# An optimiser takes daily estimates, so the moments are not scaled to a year.
_PER_DAY = 1


class ViewsPrior(BasePrior):
    """Give an optimiser the estimates the typed views were checked on.

    The library sees the columns as ``a0``, ``a1`` and so on, while the optimiser keeps
    the tickers, so that the budgets and bounds it holds by name still apply.

    Args:
        estimator: The library's prior with the views, fitted on those columns;
            ``None`` when every day counts the same.
        names: The tickers it accepts, in the order of the columns.
        from_day_weights: Take the mean and covariance from the weights of the days,
            with no small-sample correction, as VIEWS shows them under entropy
            pooling; otherwise take the estimator's own.
    """

    def __init__(
        self,
        estimator: BasePrior | None,
        names: tuple[str, ...],
        *,
        from_day_weights: bool,
    ) -> None:
        self.estimator = estimator
        self.names = names
        self.from_day_weights = from_day_weights

    def fit(self, X: Any, y: None = None, **fit_params: Any) -> ViewsPrior:  # noqa: N803
        """Set ``return_distribution_`` with the views applied to ``X``.

        Args:
            X: Linear returns in a frame with exactly the columns ``names``.
            y: Not used.
            **fit_params: Not used.

        Returns:
            The estimator itself.

        Raises:
            ValueError: ``X`` has other columns, or the same in another order.
        """
        columns = tuple(X.columns) if isinstance(X, pd.DataFrame) else ()
        if columns != self.names:
            raise ValueError("the views were applied to other names or another order")
        values = X.to_numpy(dtype=float)
        if self.from_day_weights:
            self.return_distribution_ = self._by_day_weights(values)
        else:
            fitted = clone(self.estimator).fit(library_frame(values))
            self.return_distribution_ = fitted.return_distribution_
        return self

    def _by_day_weights(self, values: np.ndarray) -> ReturnDistribution:
        estimator = EmpiricalPrior() if self.estimator is None else self.estimator
        frame = library_frame(with_a_second_column(values))
        fitted = clone(estimator).fit(frame).return_distribution_
        weights = fitted.sample_weight
        counted = np.full(len(values), 1 / len(values)) if weights is None else weights
        mean, covariance = History(values, counted, periods=_PER_DAY).moments()
        return ReturnDistribution(
            mu=mean, covariance=covariance, returns=values, sample_weight=weights
        )
