"""The result types and limits of the cockpit's Macro screens.

The ECO and FX screens read the stored economic series and currency rates without writing
anything. :class:`portopt_db.ports.EconomicReader` and
:class:`portopt_db.ports.FxBoardReader` are the readers the cockpit types against and
they return the frozen dataclasses defined here. This module imports only the standard
library, so a view can name the types and a test can fake a reader without importing
SQLAlchemy or a repository.

Values follow the stored columns and nothing is converted:

* A series value is in the series' own unit, which the database does not record.
* A rate is the number of base-currency units for one unit of the quote currency.

A value compared with the latest one is taken from the stored history: the observation
before it, or the newest one on or before the latest date minus ``MONTH_BACK_DAYS`` or
``YEAR_BACK_DAYS`` days, and ``None`` when the history does not reach that far.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

SERIES_LIMIT = 5_000
PAIR_LIMIT = 100
MONTH_BACK_DAYS = 30
YEAR_BACK_DAYS = 365


@dataclass(frozen=True)
class SeriesPoint:
    """One observation of a series or of a currency pair.

    Attributes:
        date: The observation's date.
        value: The stored figure.
    """

    date: dt.date
    value: float


@dataclass(frozen=True)
class SeriesLevel:
    """Where one economic series stands (``fred_observations``).

    Attributes:
        series_id: The series' FRED identifier.
        latest: The newest stored value.
        date: The observation date of :attr:`latest`.
        previous: The value of the observation before it.
        year_ago: The newest value on or before a year before :attr:`date`.
        updated_at: When the latest observation was last fetched.
    """

    series_id: str
    latest: float
    date: dt.date
    previous: float | None
    year_ago: float | None
    updated_at: dt.datetime | None


@dataclass(frozen=True)
class PairLevel:
    """Where one currency pair stands (``fx_rates``).

    Attributes:
        base: ISO-4217 code the rate is expressed in.
        quote: ISO-4217 code of the unit being priced.
        rate: The newest stored rate, base units per one quote unit.
        date: The date of :attr:`rate`.
        day_ago: The rate of the observation before it.
        month_ago: The newest rate on or before a month before :attr:`date`.
        year_ago: The newest rate on or before a year before :attr:`date`.
        updated_at: When the latest rate was last fetched.
    """

    base: str
    quote: str
    rate: float
    date: dt.date
    day_ago: float | None
    month_ago: float | None
    year_ago: float | None
    updated_at: dt.datetime | None


__all__ = [
    "MONTH_BACK_DAYS",
    "PAIR_LIMIT",
    "SERIES_LIMIT",
    "YEAR_BACK_DAYS",
    "PairLevel",
    "SeriesLevel",
    "SeriesPoint",
]
