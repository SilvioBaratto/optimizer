"""The period every analysed holding shares, and the weights kept within it."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fund.analysis_period import reweight, shared_period
from fund.analysis_types import WINDOWS, Window


def _prices(**closes: dict[str, float]) -> pd.DataFrame:
    """Build a close panel from ``{iso day: close}`` per ticker, NaN where absent."""
    frame = pd.DataFrame({ticker: pd.Series(own) for ticker, own in closes.items()})
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _every_weekday(start: str, end: str) -> dict[str, float]:
    return {str(day.date()): 10.0 for day in pd.bdate_range(start, end)}


def _a_old_and_b_young() -> pd.DataFrame:
    return _prices(
        A=_every_weekday("2023-01-02", "2024-03-29"),
        B=_every_weekday("2024-03-04", "2024-03-29"),
    )


def test_the_period_starts_with_the_youngest_holding() -> None:
    returns, period = shared_period(
        _a_old_and_b_young(), window="max", dropped=frozenset()
    )

    assert period.start == dt.date(2024, 3, 4)
    assert period.end == dt.date(2024, 3, 29)
    assert period.limiters == ("B",)
    assert period.days == len(returns) == 19
    assert returns.index[0].date() == dt.date(2024, 3, 5)


def test_a_window_all_holdings_cover_names_no_limiter() -> None:
    prices = _prices(
        A=_every_weekday("2021-01-04", "2024-03-29"),
        B=_every_weekday("2022-01-03", "2024-03-29"),
    )

    _, period = shared_period(prices, window="1y", dropped=frozenset())

    assert period.limiters == ()
    assert period.start == dt.date(2023, 3, 30)


def test_two_equally_young_holdings_are_both_named() -> None:
    prices = _prices(
        A=_every_weekday("2023-01-02", "2024-03-29"),
        B=_every_weekday("2024-03-04", "2024-03-29"),
        C=_every_weekday("2024-03-04", "2024-03-29"),
    )

    _, period = shared_period(prices, window="max", dropped=frozenset())

    assert period.limiters == ("B", "C")


def test_leaving_the_youngest_out_extends_the_period() -> None:
    returns, period = shared_period(
        _a_old_and_b_young(), window="max", dropped=frozenset({"B"})
    )

    assert period.start == dt.date(2023, 1, 2)
    assert period.limiters == ()
    assert period.dropped == ("B",)
    assert list(returns.columns) == ["A"]


def test_the_windows_are_four_choices_and_another_is_refused() -> None:
    assert [choice.value for choice in Window] == ["1y", "3y", "5y", "max"]
    assert set(WINDOWS) == set(Window)

    with pytest.raises(ValueError, match="2y"):
        shared_period(_a_old_and_b_young(), window="2y", dropped=frozenset({"A", "B"}))


def test_reweight_keeps_the_invested_total() -> None:
    weights = {"A": 0.5, "B": 0.3}

    assert reweight(weights, ["A"]) == pytest.approx({"A": 0.8})
    assert reweight(weights, []) == {}


def test_a_holiday_gap_is_a_zero_return() -> None:
    prices = _prices(
        A={"2024-01-02": 10.0, "2024-01-03": 11.0, "2024-01-04": 11.0},
        B={"2024-01-02": 20.0, "2024-01-04": 22.0},
    )

    returns, _ = shared_period(prices, window="max", dropped=frozenset())

    assert returns["B"].tolist() == pytest.approx([0.0, 0.1])


def test_a_lagging_last_price_ends_the_period_instead_of_adding_flat_days() -> None:
    prices = _prices(
        A={"2024-01-02": 10.0, "2024-01-03": 11.0, "2024-01-04": 12.0},
        B={"2024-01-02": 20.0, "2024-01-03": 21.0, "2024-01-04": np.nan},
    )

    returns, period = shared_period(prices, window="max", dropped=frozenset())

    assert period.end == dt.date(2024, 1, 3)
    assert period.days == 1
    assert returns["B"].tolist() == pytest.approx([0.05])


def test_a_gap_on_the_first_shared_day_does_not_move_the_start() -> None:
    prices = _prices(
        A={"2024-01-02": 10.0, "2024-01-04": 11.0, "2024-01-05": 11.0},
        B={"2024-01-03": 20.0, "2024-01-04": 20.0, "2024-01-05": 22.0},
    )

    returns, period = shared_period(prices, window="max", dropped=frozenset())

    assert period.start == dt.date(2024, 1, 3)
    assert returns["A"].tolist() == pytest.approx([0.1, 0.0])


def test_a_day_only_a_left_out_holding_traded_is_not_counted() -> None:
    prices = _prices(
        A={"2024-01-02": 10.0, "2024-01-04": 11.0},
        B={"2024-01-02": 20.0, "2024-01-03": 21.0, "2024-01-04": 22.0},
    )

    returns, period = shared_period(prices, window="max", dropped=frozenset({"B"}))

    assert period.days == 1
    assert returns["A"].tolist() == pytest.approx([0.1])


def test_leaving_everything_out_gives_an_empty_period() -> None:
    prices = _prices(A=_every_weekday("2024-01-02", "2024-01-31"))

    returns, period = shared_period(prices, window="max", dropped=frozenset({"A"}))

    assert returns.empty
    assert (period.start, period.end, period.days) == (None, None, 0)
    assert period.dropped == ("A",)


def _every_day(start: dt.date, end: dt.date) -> dict[str, float]:
    return {str(day.date()): 10.0 for day in pd.date_range(start, end)}


@pytest.mark.parametrize(("days_late", "named"), [(1, ()), (7, ()), (8, ("B",))])
def test_only_a_first_price_over_a_week_after_the_earliest_is_a_limiter(
    days_late: int, named: tuple[str, ...]
) -> None:
    first, end = dt.date(2024, 1, 1), dt.date(2024, 3, 29)
    late = first + dt.timedelta(days=days_late)
    prices = _prices(A=_every_day(first, end), B=_every_day(late, end))

    _, period = shared_period(prices, window="max", dropped=frozenset())

    assert period.limiters == named
    assert period.start == late


@pytest.mark.parametrize(("days_late", "named"), [(1, ()), (7, ()), (8, ("B",))])
def test_only_a_first_price_over_a_week_into_the_window_is_a_limiter(
    days_late: int, named: tuple[str, ...]
) -> None:
    end = dt.date(2024, 3, 29)
    late = end - dt.timedelta(days=365) + dt.timedelta(days=days_late)
    prices = _prices(A=_every_day(dt.date(2022, 1, 3), end), B=_every_day(late, end))

    _, period = shared_period(prices, window="1y", dropped=frozenset())

    assert period.limiters == named
    assert period.start == late


def test_holdings_that_share_no_day_still_name_the_youngest() -> None:
    prices = _prices(A={"2024-01-02": 10.0, "2024-01-03": 11.0}, B={"2024-01-12": 2.0})

    returns, period = shared_period(prices, window="max", dropped=frozenset())

    assert period.days == 0
    assert period.limiters == ("B",)
    assert list(returns.columns) == ["A", "B"]
    assert returns.empty
