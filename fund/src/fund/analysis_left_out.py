"""Why a listing is missing from a panel built for analysis.

Standard library only, so that a screen can name a reason without importing the
tools.
"""

from __future__ import annotations

from enum import Enum


class LeftOutReason(str, Enum):
    """Why a requested ticker has no column in a price panel.

    Attributes:
        NO_PRICES: No instrument carries the ticker, or it has no stored value.
        DELISTED: The listing was delisted on or before the day of the read.
        STALE: Its newest value lags too far behind the one it is judged against.
        NO_FX: Its closes cannot be expressed in the base currency.
    """

    NO_PRICES = "no_prices"
    DELISTED = "delisted"
    STALE = "stale"
    NO_FX = "no_fx"
