"""The economic series the ECO screen lists, with their readable names and units.

``fund`` may not import ingestion and the database records neither a name nor a unit, so
both are written here, the units from each series' page on FRED. The series and their
daily flags are ingestion's ``FRED_SERIES`` and ``FRED_DAILY_SERIES``; a test reads both
files and fails when they differ.

This module imports only the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ANNUAL_CHANGE",
    "DOLLAR_INDEX",
    "FLAG",
    "INDEX",
    "PERCENT",
    "POINTS",
    "SERIES",
    "TREND_INDEX",
    "SeriesInfo",
]

_RATES = "Rates"
_CREDIT = "Credit and volatility"
_LEADING = "Leading indicators"
_RECESSION = "Recession"
_GROWTH = "Growth"
_DOLLAR = "Dollar"

PERCENT = "percent"
INDEX = "index"
DOLLAR_INDEX = "index, January 2006 = 100"
TREND_INDEX = "index, 100 = trend"
POINTS = "percentage points"
FLAG = "0 or 1"
ANNUAL_CHANGE = "% change, annual rate"


@dataclass(frozen=True)
class SeriesInfo:
    """What the cockpit knows of one economic series beyond what is stored.

    Attributes:
        series_id: The series' FRED identifier.
        name: A readable name, short enough for an 80-column terminal.
        group: The heading the series is listed under.
        unit: What its figures measure.
        daily: Whether ingestion fetches it daily; the others are fetched monthly.
    """

    series_id: str
    name: str
    group: str
    unit: str
    daily: bool


# In the order shown; the series of one group stand together.
SERIES: tuple[SeriesInfo, ...] = (
    SeriesInfo("DGS3MO", "3-month Treasury yield", _RATES, PERCENT, daily=True),
    SeriesInfo("DGS2", "2-year Treasury yield", _RATES, PERCENT, daily=True),
    SeriesInfo("DGS10", "10-year Treasury yield", _RATES, PERCENT, daily=True),
    SeriesInfo("T10Y2Y", "10-year minus 2-year", _RATES, PERCENT, daily=True),
    SeriesInfo("BAMLH0A0HYM2", "US high-yield spread", _CREDIT, PERCENT, daily=True),
    SeriesInfo("BAMLC0A0CM", "US corporate IG spread", _CREDIT, PERCENT, daily=True),
    SeriesInfo("BAA10Y", "Baa minus 10-year", _CREDIT, PERCENT, daily=True),
    SeriesInfo("VIXCLS", "VIX volatility", _CREDIT, INDEX, daily=True),
    SeriesInfo(
        "USALOLITOAASTSAM", "US leading index", _LEADING, TREND_INDEX, daily=False
    ),
    SeriesInfo(
        "DEULOLITOAASTSAM", "Germany leading index", _LEADING, TREND_INDEX, daily=False
    ),
    SeriesInfo(
        "FRALOLITOAASTSAM", "France leading index", _LEADING, TREND_INDEX, daily=False
    ),
    SeriesInfo(
        "GBRLOLITOAASTSAM", "UK leading index", _LEADING, TREND_INDEX, daily=False
    ),
    SeriesInfo(
        "RECPROUSM156N", "Recession probability", _RECESSION, PERCENT, daily=False
    ),
    SeriesInfo(
        "JHGDPBRINDX", "GDP recession indicator", _RECESSION, POINTS, daily=False
    ),
    SeriesInfo("USREC", "NBER recession, monthly", _RECESSION, FLAG, daily=False),
    SeriesInfo("USRECDM", "NBER recession, daily", _RECESSION, FLAG, daily=False),
    SeriesInfo(
        "A191RL1Q225SBEA", "US real GDP growth", _GROWTH, ANNUAL_CHANGE, daily=False
    ),
    SeriesInfo("DTWEXBGS", "Broad US dollar index", _DOLLAR, DOLLAR_INDEX, daily=True),
)
