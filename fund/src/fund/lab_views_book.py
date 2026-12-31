"""The VIEWS screen's figures of one book, over the days its names share."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fund.analysis_types import MIN_SHARED_DAYS, Period, Window
from fund.lab_types import LabBook, View, ViewMethod, ViewResult, ViewStart
from fund.lab_views import apply_views
from fund.periods import periods_per_year

__all__ = ["ViewsAnalysis", "book_views"]


@dataclass(frozen=True)
class ViewsAnalysis:
    """What typed views do to a source, with everything they were applied to.

    Attributes:
        period: The shared period, with what the user left out of it.
        views: The views the figures were computed with; positions in ``result``
            refer to this order.
        method: How they were applied.
        start: What Black-Litterman started from; entropy pooling ignores it.
        result: The figures; ``None`` under ``MIN_SHARED_DAYS`` days, or when the
            names kept carry none of the holdings' or candidate's weight.
        names: Tickers with figures, in the order of the returns; a view can be
            typed on these.
        flat: Tickers whose price never moved, which have no figures.
    """

    period: Period
    views: tuple[View, ...]
    method: ViewMethod
    start: ViewStart
    result: ViewResult | None = None
    names: tuple[str, ...] = ()
    flat: tuple[str, ...] = ()


def book_views(
    book: LabBook,
    *,
    window: Window | str,
    dropped: frozenset[str],
    views: Sequence[View],
    method: ViewMethod,
    start: ViewStart,
) -> ViewsAnalysis:
    """Apply typed views to a book over the days its names all have a price.

    A name left out passes its weight to the names that stay, and the figures are a
    year of the period's own calendar.

    Args:
        book: What was read about the source.
        window: A ``Window`` or its value, counted back from the period's end.
        dropped: Names to leave out; names the book does not price are ignored.
        views: The views typed on the source.
        method: How to apply them.
        start: What Black-Litterman starts from.

    Returns:
        The shared period and, with ``MIN_SHARED_DAYS`` days or more and some weight
        left to a book that has weights, the figures.

    Raises:
        ValueError: ``window`` is not a known value.
    """
    # Loads skfolio, which importing this module must not.
    from fund.analysis_period import reweight, shared_period

    returns, period = shared_period(book.prices, window=window, dropped=dropped)
    nothing = ViewsAnalysis(period, tuple(views), method, start)
    if period.days < MIN_SHARED_DAYS:
        return nothing
    weights = None if book.weights is None else reweight(book.weights, returns.columns)
    if weights == {}:
        return nothing
    result = apply_views(
        returns,
        views,
        method=method,
        start=start,
        sectors=book.sectors,
        weights=weights,
        candidate_method=book.candidate_method,
        periods=periods_per_year(returns.index),
    )
    moving = returns.nunique() > 1
    return ViewsAnalysis(
        period,
        tuple(views),
        method,
        start,
        result,
        names=tuple(str(name) for name in returns.columns[moving]),
        flat=tuple(str(name) for name in returns.columns[~moving]),
    )
