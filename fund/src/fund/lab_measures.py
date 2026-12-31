"""Figures of each name of a source, computed from its book without reading anything."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace
from typing import cast

import pandas as pd

from fund.analysis_types import MIN_SHARED_DAYS, WINDOWS, Window
from fund.lab_types import LabBook, ListRow


def _window_start(asof: dt.date | None, window: Window) -> pd.Timestamp | None:
    days_back = WINDOWS[window]
    if asof is None or days_back is None:
        return None
    return cast("pd.Timestamp", pd.Timestamp(asof) - pd.Timedelta(days=days_back))


def _with_history(
    row: ListRow, prices: pd.Series, start: pd.Timestamp | None, periods: int
) -> ListRow:
    """Add to ``row`` what the name's own closes from ``start`` on say."""
    observed = prices.loc[start:].dropna()
    # A converted listing has no recent price when its exchange rates stop early.
    if observed.empty:
        return row
    first = cast("pd.Timestamp", observed.index[0])
    last = cast("pd.Timestamp", observed.index[-1])
    row = replace(
        row,
        first=first.date(),
        last=last.date(),
        missing=int(prices.loc[first:last].isna().sum()),
    )
    # Filled before cutting, so a holiday opening the window keeps its earlier price.
    returns = prices.ffill().loc[start:last].dropna().pct_change().iloc[1:]
    if len(returns) < MIN_SHARED_DAYS:
        return row
    return replace(
        row,
        annual_return=float(returns.mean()) * periods,
        volatility=float(returns.std()) * math.sqrt(periods),
    )


def list_rows(
    book: LabBook, *, window: Window | str, periods: int
) -> tuple[ListRow, ...]:
    """Describe each name of a source from its own history, not the shared one.

    A young name therefore shortens no other. A day without a price between a name's
    first and last one counts as a zero return.

    Args:
        book: What was read about the source.
        window: A ``Window`` or its value, counted back from the newest price of any
            name.
        periods: Trading days in a year of the book's calendar.

    Returns:
        One row per name of the book, in its order; a name without prices carries
        only why.

    Raises:
        ValueError: ``window`` is not the value of a ``Window``.
    """
    start = _window_start(book.asof, Window(window))
    reasons = dict(book.left_out)
    rows = (
        ListRow(
            ticker,
            book.names.get(ticker),
            book.currencies.get(ticker),
            reason=reasons.get(ticker),
        )
        for ticker in book.tickers
    )
    return tuple(
        _with_history(row, book.prices[row.ticker], start, periods)
        if row.ticker in book.prices.columns
        else row
        for row in rows
    )


__all__ = ["list_rows"]
