"""The period every analysed holding shares, and the weights kept within it."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import cast

import pandas as pd
from skfolio.preprocessing import prices_to_returns

from fund.analysis_types import LIMITER_GRACE_DAYS, WINDOWS, Period, Window


def _bounds(
    kept: pd.DataFrame, window: Window
) -> tuple[pd.Timestamp, pd.Timestamp, tuple[str, ...]]:
    """Return where the kept holdings' period starts and ends, and who limits it."""
    priced = kept.notna()
    first_days = priced.idxmax()
    # Carrying a lagging holding past its last price would invent flat days.
    end = cast("pd.Timestamp", priced.iloc[::-1].idxmax().min())
    shared_start = cast("pd.Timestamp", first_days.max())
    days_back = WINDOWS[window]
    window_start = cast(
        "pd.Timestamp",
        first_days.min() if days_back is None else end - pd.Timedelta(days=days_back),
    )
    grace_end = window_start + pd.Timedelta(days=LIMITER_GRACE_DAYS)
    cutting = (first_days == shared_start) & (first_days > grace_end)
    limiters = tuple(str(ticker) for ticker in first_days[cutting].index)
    return max(shared_start, window_start), end, limiters


def shared_period(
    prices: pd.DataFrame, *, window: Window | str, dropped: frozenset[str]
) -> tuple[pd.DataFrame, Period]:
    """Turn closes into linear returns over the days the kept holdings share.

    The period starts at the latest first price among the kept holdings, or at the
    window's start when that is later, and ends at their earliest last price. A day
    missing inside that range is a zero return.

    Args:
        prices: Closes in one currency, one column per holding on a sorted
            ``DatetimeIndex``, NaN where a holding has no price. Every column holds
            at least one price.
        window: A ``Window`` or its value, counted back from the period's end.
        dropped: Holdings to leave out; names that are not columns are ignored.

    Returns:
        The returns, one column per kept holding in the order of ``prices``, and the
        period they cover. With fewer than two shared prices the returns are empty.

    Raises:
        ValueError: ``window`` is not the value of a ``Window``.
    """
    chosen_window = Window(window)
    left_out = tuple(ticker for ticker in prices.columns if ticker in dropped)
    # A day that only a left-out holding traded is no kept holding's missing day.
    kept = prices.drop(columns=list(left_out)).dropna(how="all")
    if kept.empty:
        return kept.iloc[0:0], Period(None, None, 0, (), left_out)
    start, end, limiters = _bounds(kept, chosen_window)
    # Filled before cutting, so a holiday on the first day keeps its earlier price.
    span = kept.ffill().loc[start:end]
    returns = (
        cast("pd.DataFrame", prices_to_returns(span))
        if len(span) > 1
        else span.iloc[0:0]
    )
    # A window may open on a day without prices; the period starts at the first one.
    first_used = cast("pd.Timestamp", span.index[0]) if len(span) else start
    period = Period(first_used.date(), end.date(), len(returns), limiters, left_out)
    return returns, period


def reweight(weights: Mapping[str, float], kept: Collection[str]) -> dict[str, float]:
    """Spread the whole invested weight over the holdings that stay.

    Args:
        weights: Weight of each holding as a share of the portfolio. They may sum to
            less than 1, the remainder being cash.
        kept: Holdings that stay; names without a weight are ignored.

    Returns:
        The weights of the kept holdings, in the order of ``weights`` and summing to
        what all of ``weights`` summed to, so the cash share is unchanged. Empty when
        the kept holdings carry no weight.
    """
    remaining = {ticker: share for ticker, share in weights.items() if ticker in kept}
    remaining_total = sum(remaining.values())
    if not remaining_total:
        return {}
    scale = sum(weights.values()) / remaining_total
    return {ticker: share * scale for ticker, share in remaining.items()}
