"""Keep the dividends yfinance's price repair takes for double listings.

Its step for bad dividend adjustments also drops one of any two payments of
near-equal size up to 17 days apart. Daily and weekly payers, and funds with a
second December distribution, pay exactly that way, so the bar loses the dividend
and the closes before it are no longer adjusted for it, which reads as a loss.
Skipping the step is no fix: the repair turns pence quotes into pounds and relies
on it to put the dividends in the same unit.

The guard wraps a private ``PriceHistory`` method, so its tests run against the
real library and must pass before an upgrade of yfinance.
"""

from __future__ import annotations

import functools
import math
import threading
from collections.abc import Callable
from typing import Any, cast

import pandas as pd
from yfinance.scrapers.history import PriceHistory

_REPAIR_STEP = "_fix_bad_div_adjust"
_GUARD_MARKER = "_portopt_dividend_guard"
# How far apart the repair pairs two payments, and how alike their sizes have to
# be: it allows 8% of the earlier one, which is under 9% of either.
_PAIRING_GAP = pd.Timedelta(days=17)
_SAME_SIZE_TOLERANCE = 0.09
# A pair this close is one payment listed twice, unless such pairs recur: daily
# and twice-weekly payers have them all around.
_DOUBLE_LISTING_GAP = pd.Timedelta(days=3)
_RECURRING_CLOSE_PAIRS = 2

_install_lock = threading.Lock()

_Method = Callable[..., Any]


def install_dividend_guard() -> None:
    """Patch ``PriceHistory`` once per process so real payments survive repair."""
    with _install_lock:
        if getattr(PriceHistory, _GUARD_MARKER, False):
            return
        original: _Method = getattr(PriceHistory, _REPAIR_STEP)
        guarded = functools.wraps(original)(_keeping_dividends(original))
        setattr(PriceHistory, _REPAIR_STEP, guarded)
        setattr(PriceHistory, _GUARD_MARKER, True)


def _keeping_dividends(repair: _Method) -> _Method:
    def keeping_repair(
        self: PriceHistory, df: pd.DataFrame | None, *args: Any, **kwargs: Any
    ) -> Any:
        if df is None or df.empty:
            return repair(self, df, *args, **kwargs)
        fetched = df.copy()
        return restore_removed_dividends(fetched, repair(self, df, *args, **kwargs))

    return keeping_repair


def restore_removed_dividends(
    fetched: pd.DataFrame, repaired: pd.DataFrame
) -> pd.DataFrame:
    """Put back the payments the repair wrongly removed, with their adjustment.

    Args:
        fetched: Bars as Yahoo sent them, with ``Close``, ``Adj Close`` and
            ``Dividends``.
        repaired: The same bars after the repair step.

    Returns:
        *repaired* itself when nothing has to be put back, else a corrected copy.
    """
    removed = _wrongly_removed(fetched["Dividends"], repaired["Dividends"])
    if not removed:
        return repaired
    restored = repaired.copy()
    # Adj Close over Close is the cumulative adjustment; it steps at each ex-date.
    ratio = (fetched["Adj Close"] / fetched["Close"]).sort_index()
    # Yahoo sends the odd zero or infinite value, which would be multiplied into
    # every earlier bar.
    adjustment = ratio[(ratio > 0) & (ratio < math.inf)]
    for day, amount in removed.items():
        restored.loc[day, "Dividends"] = amount
        _reapply_adjustment(restored, adjustment, day)
    return restored


def _wrongly_removed(
    fetched: pd.Series, repaired: pd.Series
) -> dict[pd.Timestamp, float]:
    """Return what to put back, by ex-date, for payments the repair removed."""
    repaired = repaired.reindex(fetched.index)
    paid = fetched[fetched > 0].sort_index()
    zeroed = [day for day in pd.DatetimeIndex(paid.index) if repaired[day] == 0]
    moved = _moved_away(fetched, repaired, zeroed)
    amounts = {
        day: _amount_to_restore(day, paid, repaired)
        for day in zeroed
        if day not in moved
    }
    return {day: amount for day, amount in amounts.items() if amount is not None}


def _moved_away(
    fetched: pd.Series, repaired: pd.Series, zeroed: list[pd.Timestamp]
) -> list[pd.Timestamp]:
    """Return the zeroed dates whose payment the repair booked on another date."""
    moved: list[pd.Timestamp] = []
    gains = repaired - fetched
    for target, amount in gains[gains > 0].items():
        sources = [
            day
            for day in zeroed
            if day not in moved and math.isclose(cast("float", fetched[day]), amount)
        ]
        if sources:
            moved.append(min(sources, key=lambda day: abs(day - target)))
    return moved


def _amount_to_restore(
    day: pd.Timestamp, paid: pd.Series, repaired: pd.Series
) -> float | None:
    """Return the amount to book on *day* again, or ``None`` to leave it removed.

    A payment of the same size has to sit near it. The amount takes whatever unit
    the repair gave the nearest payment of that size it left in place.
    """
    same_size = cast(
        "pd.Series", paid[(paid / paid[day] - 1).abs() <= _SAME_SIZE_TOLERANCE]
    )
    nearby = cast("pd.Series", same_size[abs(same_size.index - day) <= _PAIRING_GAP])
    survivors = [other for other in same_size.index if repaired[other] > 0]
    if len(nearby) < 2 or not survivors or _is_listed_twice(day, nearby):
        return None
    nearest = min(survivors, key=lambda other: abs(other - day))
    return float(paid[day] * repaired[nearest] / paid[nearest])


def _is_listed_twice(day: pd.Timestamp, nearby: pd.Series) -> bool:
    """Tell one payment listed twice from payments made days apart."""
    dates = pd.DatetimeIndex(nearby.index)
    gaps = dates.to_series().diff()
    close_pairs = int((gaps <= _DOUBLE_LISTING_GAP).sum())
    # The payment itself is one of the dates within reach of it.
    has_twin = int((abs(dates - day) <= _DOUBLE_LISTING_GAP).sum()) > 1
    return has_twin and close_pairs < _RECURRING_CLOSE_PAIRS


def _reapply_adjustment(
    restored: pd.DataFrame, adjustment: pd.Series, day: pd.Timestamp
) -> None:
    before = adjustment[adjustment.index < day]
    after = adjustment[adjustment.index >= day]
    if before.empty or after.empty:
        return
    restored.loc[restored.index < day, "Adj Close"] *= before.iloc[-1] / after.iloc[0]
