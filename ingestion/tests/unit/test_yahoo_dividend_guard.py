"""Guards on the dividends yfinance's price repair keeps, against a fake Yahoo.

The real ``history`` call runs, repairs included, and only Yahoo's chart reply is
replaced, so a library upgrade that changes the repair fails here.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
import yfinance as yf
from yfinance.data import YfData

# Importing this also imports the client package, which installs the guards.
from app.services.market_data.yfinance.infrastructure.dividend_guard import (
    restore_removed_dividends,
)

ZONE = "America/New_York"
SESSIONS = pd.bdate_range("2024-10-01", "2024-12-31", tz=ZONE) + pd.Timedelta("9h30min")
PRICE = 100.0
# What the library reads from a chart reply besides the bars and the currency.
META = {
    "symbol": "TEST",
    "instrumentType": "ETF",
    "exchangeTimezoneName": ZONE,
    "dataGranularity": "1d",
    "validRanges": ["1d", "5d", "1mo", "3mo", "6mo", "1y", "5y", "max"],
}


def _closes(dropped: dict[str, float], price: float) -> list[float]:
    closes, paid = [], 0.0
    for number, session in enumerate(SESSIONS):
        paid += dropped.get(str(session.date()), 0.0)
        closes.append(price + 0.05 * ((number * 7) % 5 - 2) - paid)
    return closes


def _adjusted(closes: list[float], listed: dict[str, float]) -> list[float]:
    adjusted, factor = list(closes), 1.0
    for number in range(len(closes) - 1, 0, -1):
        adjusted[number] = closes[number] * factor
        amount = listed.get(str(SESSIONS[number].date()))
        if amount:
            factor *= 1.0 - amount / closes[number - 1]
    adjusted[0] = closes[0] * factor
    return adjusted


def _chart(
    listed: dict[str, float], dropped: dict[str, float], currency: str, price: float
) -> dict[str, Any]:
    stamps = [int(session.timestamp()) for session in SESSIONS]
    closes = _closes(dropped, price)
    events = {
        str(stamp): {"amount": listed[str(session.date())], "date": stamp}
        for stamp, session in zip(stamps, SESSIONS, strict=True)
        if str(session.date()) in listed
    }
    quote = {
        "open": closes,
        "close": closes,
        "high": [close + 0.1 for close in closes],
        "low": [close - 0.1 for close in closes],
        "volume": [1_000_000] * len(closes),
    }
    result = {
        "meta": {**META, "currency": currency},
        "timestamp": stamps,
        "events": {"dividends": events},
        "indicators": {
            "quote": [quote],
            "adjclose": [{"adjclose": _adjusted(closes, listed)}],
        },
    }
    return {"chart": {"result": [result], "error": None}}


def _history(
    listed: dict[str, float],
    dropped: dict[str, float] | None = None,
    *,
    repair: bool = True,
    currency: str = "USD",
    price: float = PRICE,
) -> pd.DataFrame:
    """Fetch history where Yahoo lists *listed* and the price fell by *dropped*."""
    chart = _chart(listed, listed if dropped is None else dropped, currency, price)
    reply = SimpleNamespace(json=lambda: copy.deepcopy(chart), text="", status_code=200)
    ticker = yf.Ticker("TEST")
    ticker._tz = ZONE
    with (
        patch.object(YfData, "get", return_value=reply),
        patch.object(YfData, "cache_get", return_value=reply),
    ):
        return ticker.history(period="3mo", repair=repair, actions=True)


def _booked(history: pd.DataFrame) -> dict[str, float]:
    paid = history.loc[history["Dividends"] > 0, "Dividends"]
    return {str(day.date()): round(amount, 6) for day, amount in paid.items()}


@pytest.mark.parametrize(
    "paid",
    [
        pytest.param({"2024-12-02": 0.32, "2024-12-19": 0.32}, id="second-december"),
        pytest.param(
            {
                "2024-10-03": 1.0,
                "2024-10-10": 1.0,
                "2024-10-17": 1.0,
                "2024-10-24": 1.0,
            },
            id="weekly",
        ),
        pytest.param(
            {str(s.date()): 0.07 for s in SESSIONS if s.month == 11}, id="daily"
        ),
    ],
)
def test_regular_payments_close_together_are_all_kept(paid: dict[str, float]) -> None:
    repaired = _history(paid)

    assert _booked(repaired) == paid
    unrepaired = _history(paid, repair=False)
    assert list(repaired["Close"]) == pytest.approx(list(unrepaired["Close"]))


def test_payments_of_a_pence_quote_are_all_kept_in_pence() -> None:
    paid = {"2024-10-03": 1.0, "2024-10-10": 1.0, "2024-10-17": 1.0}

    repaired = _history(paid, currency="GBp", price=1000.0)

    assert _booked(repaired) == paid
    unrepaired = _history(paid, repair=False, currency="GBp", price=1000.0)
    assert list(repaired["Close"]) == pytest.approx(list(unrepaired["Close"]))


def test_a_payment_in_the_wrong_currency_unit_is_still_corrected() -> None:
    repaired = _history({"2024-11-05": 32.0}, dropped={"2024-11-05": 0.32})

    assert _booked(repaired) == {"2024-11-05": 0.32}


def test_a_payment_listed_twice_is_booked_once() -> None:
    repaired = _history(
        {"2024-11-05": 0.5, "2024-11-06": 0.5}, dropped={"2024-11-05": 0.5}
    )

    assert _booked(repaired) == {"2024-11-05": 0.5}


def _bars(paid: dict[int, float]) -> pd.DataFrame:
    """Flat bars with a payment at each numbered row of *paid*."""
    days = pd.bdate_range("2024-10-01", periods=30)
    bars = pd.DataFrame(
        {"Close": PRICE, "Adj Close": PRICE, "Dividends": 0.0}, index=days
    )
    for row, amount in paid.items():
        bars.loc[days[row], "Dividends"] = amount
    return bars


@pytest.mark.parametrize(
    ("fetched", "repaired"),
    [
        pytest.param({5: 1.0, 10: 1.0}, {5: 1.0, 12: 1.0}, id="moved-to-another-date"),
        pytest.param({5: 100.0, 10: 1.0}, {10: 1.0}, id="unlike-any-other"),
    ],
)
def test_a_removal_that_was_right_stands(
    fetched: dict[int, float], repaired: dict[int, float]
) -> None:
    after_repair = _bars(repaired)

    result = restore_removed_dividends(_bars(fetched), after_repair)

    pd.testing.assert_frame_equal(result, after_repair)


def test_a_payment_put_back_takes_the_unit_its_neighbours_were_given() -> None:
    result = restore_removed_dividends(_bars({5: 1.0, 10: 1.0}), _bars({10: 0.01}))

    pd.testing.assert_frame_equal(result, _bars({5: 0.01, 10: 0.01}))


def test_close_pairs_that_recur_are_payments_not_double_listings() -> None:
    paid = dict.fromkeys([0, 5, 10, 11, 15, 20, 21], 1.0)
    kept = dict.fromkeys([0, 10, 15, 20], 1.0)

    result = restore_removed_dividends(_bars(paid), _bars(kept))

    pd.testing.assert_frame_equal(result, _bars(paid))


def test_payments_whose_near_neighbours_were_all_removed_are_put_back() -> None:
    paid = {0: 1.0, 5: 1.0, 25: 1.0}

    result = restore_removed_dividends(_bars(paid), _bars({25: 1.0}))

    pd.testing.assert_frame_equal(result, _bars(paid))


@pytest.mark.parametrize("unusable", [0.0, float("inf"), -1.0])
@pytest.mark.parametrize("row", [4, 5], ids=["day-before", "ex-date"])
def test_an_unusable_adjusted_close_is_not_spread_to_earlier_bars(
    unusable: float, row: int
) -> None:
    fetched = _bars({5: 1.0, 10: 1.0})
    fetched.loc[fetched.index[row], "Adj Close"] = unusable

    result = restore_removed_dividends(fetched, _bars({10: 1.0}))

    pd.testing.assert_frame_equal(result, _bars({5: 1.0, 10: 1.0}))


def test_a_payment_on_the_first_bar_is_put_back_without_an_adjustment() -> None:
    fetched = _bars({0: 1.0, 5: 1.0})

    result = restore_removed_dividends(fetched, _bars({5: 1.0}))

    pd.testing.assert_frame_equal(result, fetched)
