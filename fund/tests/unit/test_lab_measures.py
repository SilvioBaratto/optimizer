"""``fund.lab_measures``: the figures of each name, computed from a book alone.

Every book is built by hand on short series, so each figure can be worked out.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from fund.analysis_left_out import LeftOutReason
from fund.lab_measures import list_rows
from fund.lab_types import LabBook, LabSource, ListRow

_PERIODS = 252


def _days(count: int, *, end: str = "2024-12-31") -> list[pd.Timestamp]:
    return list(pd.bdate_range(end=end, periods=count))


def _compounded(returns: Sequence[float]) -> list[float]:
    """Return closes from 100 that move by each of ``returns``."""
    closes = [100.0]
    for move in returns:
        closes.append(closes[-1] * (1.0 + move))
    return closes


def _series(days: Sequence[pd.Timestamp], closes: Sequence[float]) -> pd.Series:
    return pd.Series(list(closes), index=pd.DatetimeIndex(days))


def _book(
    columns: Mapping[str, pd.Series],
    *,
    left_out: tuple[tuple[str, LeftOutReason], ...] = (),
    names: Mapping[str, str] | None = None,
) -> LabBook:
    frame = pd.DataFrame(dict(columns)).sort_index()
    return LabBook(
        source=LabSource(list_name="made up"),
        tickers=(*columns, *(ticker for ticker, _ in left_out)),
        weights=None,
        base_currency="EUR",
        run_asof=None,
        candidate_method=None,
        prices=frame,
        left_out=left_out,
        asof=None if frame.empty else frame.index[-1].date(),
        names=names or {},
        currencies=dict.fromkeys(columns, "EUR"),
        sectors={},
    )


def _rows(book: LabBook, window: str = "max") -> dict[str, ListRow]:
    rows = list_rows(book, window=window, periods=_PERIODS)
    return {row.ticker: row for row in rows}


def test_a_year_is_the_daily_average_times_the_periods() -> None:
    returns = [0.02, -0.01] * 10
    days = _days(21)

    row = _rows(_book({"AAA": _series(days, _compounded(returns))}))["AAA"]

    # Mean 0.005; every return lies 0.015 from it, 20 of them over 19.
    assert row.annual_return == pytest.approx(0.005 * _PERIODS)
    assert row.volatility == pytest.approx(
        0.015 * math.sqrt(20 / 19) * math.sqrt(_PERIODS)
    )
    assert (row.first, row.last) == (days[0].date(), days[-1].date())
    assert (row.missing, row.reason, row.currency) == (0, None, "EUR")


def test_under_20_returns_a_name_has_dates_but_no_figures() -> None:
    days = _days(20)

    row = _rows(_book({"AAA": _series(days, _compounded([0.01] * 19))}))["AAA"]

    assert (row.first, row.last) == (days[0].date(), days[-1].date())
    assert (row.annual_return, row.volatility) == (None, None)


def test_a_young_name_does_not_shorten_the_others() -> None:
    days = _days(60)
    old = _series(days, _compounded([0.01] * 35 + [0.0] * 24))
    young = _series(days[-25:], [50.0] * 25)

    rows = _rows(_book({"OLD": old, "YOUNG": young}))

    assert rows["OLD"].first == days[0].date()
    assert rows["YOUNG"].first == days[-25].date()
    assert rows["OLD"].annual_return == pytest.approx(0.35 / 59 * _PERIODS)
    assert rows["YOUNG"].annual_return == 0.0


def test_missing_days_count_other_markets_holidays() -> None:
    days = _days(30)
    other = _series(days, _compounded([0.0] * 29))
    # Starts 3 days later, ends 1 day earlier and is shut on 2 days in between.
    traded = [day for day in days[3:29] if day not in days[10:12]]
    holidays = _series(traded, _compounded([0.01] * 23))

    rows = _rows(_book({"OTHER": other, "AWAY": holidays}))

    assert (rows["OTHER"].missing, rows["AWAY"].missing) == (0, 2)
    assert (rows["AWAY"].first, rows["AWAY"].last) == (days[3].date(), days[28].date())
    # On the shared calendar each holiday is a day with a zero return.
    assert rows["AWAY"].annual_return == pytest.approx(0.23 / 25 * _PERIODS)


def test_a_window_is_counted_back_from_the_newest_price() -> None:
    days = _days(600)
    opening = days[-1] - pd.Timedelta(days=365)
    closes = [
        100.0 if day >= opening else 50.0 + i * 0.01 for i, day in enumerate(days)
    ]
    book = _book({"AAA": _series(days, closes)})

    one_year = _rows(book, "1y")["AAA"]
    all_of_it = _rows(book, "max")["AAA"]

    assert one_year.first == min(day for day in days if day >= opening).date()
    assert (one_year.annual_return, one_year.volatility) == (0.0, 0.0)
    assert all_of_it.first == days[0].date()
    assert all_of_it.annual_return is not None
    assert all_of_it.annual_return > 0.0


def test_a_holiday_opening_the_window_keeps_the_earlier_price() -> None:
    days = _days(300)
    opening = pd.Timestamp("2024-01-01")
    everyone = _series(days, [10.0] * len(days))
    traded = [day for day in days if day != opening]
    away = _series(traded, [100.0 if day < opening else 110.0 for day in traded])

    row = _rows(_book({"ALL": everyone, "AWAY": away}), "1y")["AWAY"]

    in_window = [day for day in days if day >= opening]
    assert row.first == dt.date(2024, 1, 2)
    assert row.annual_return == pytest.approx(0.1 / (len(in_window) - 1) * _PERIODS)


def test_a_name_without_a_price_in_the_window_has_no_dates() -> None:
    days = _days(400)
    stopped = _series(days[:30], [1.0] * 30)
    running = _series(days, [1.0] * len(days))

    row = _rows(_book({"STOPPED": stopped, "RUNNING": running}), "1y")["STOPPED"]

    assert (row.first, row.last, row.missing) == (None, None, None)
    assert (row.annual_return, row.volatility, row.reason) == (None, None, None)


def test_a_left_out_name_keeps_its_row_with_its_reason_and_no_figures() -> None:
    book = _book(
        {"AAA": _series(_days(30), [1.0] * 30)},
        left_out=(("GONE", LeftOutReason.DELISTED),),
        names={"GONE": "Gone Corp"},
    )

    rows = list_rows(book, window="max", periods=_PERIODS)

    assert [row.ticker for row in rows] == ["AAA", "GONE"]
    assert rows[1] == ListRow("GONE", "Gone Corp", None, reason=LeftOutReason.DELISTED)
