"""Limits and result types of the risk and portfolio analysis.

Standard library only, so the screens' text models can read results without loading
pandas or skfolio.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass

MIN_SHARED_DAYS = 20
MIN_DAYS_99 = 100
ROLLING_DAYS = 126
STALE_AFTER_DAYS = 4

# Calendar days each window reaches back from the end of the shared period.
WINDOWS: Mapping[str, int | None] = {"1y": 365, "3y": 1095, "5y": 1826, "max": None}


@dataclass(frozen=True)
class Period:
    """The span of history the figures cover.

    Attributes:
        start: Date of the first price used, from which the returns are measured;
            ``None`` when no holding is kept. Later than ``end`` when the kept
            holdings share no day.
        end: Date of the last price used; ``None`` when no holding is kept.
        days: Number of daily returns in the period.
        limiters: Holdings whose first price sets ``start``, cutting the window
            short.
        dropped: Holdings the user left out.
    """

    start: dt.date | None
    end: dt.date | None
    days: int
    limiters: tuple[str, ...]
    dropped: tuple[str, ...]
