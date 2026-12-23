"""How old a stored instrument figure is, and when it counts as stale.

Staleness is measured against the wall clock the caller passes in, per domain: the daily
domains are stale after four days, the weekly ones after ten and the monthly ones after
forty. The age is always shown beside the flag, so a figure is never only coloured.
"""

from __future__ import annotations

import datetime as dt

import pytest

from fund.tui._views.instrument_fresh import (
    STALE_AFTER_DAYS,
    Domain,
    Freshness,
    age_text,
    day_start,
    freshness,
)

NOW = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc)


def _ago(days: float) -> dt.datetime:
    return NOW - dt.timedelta(days=days)


def test_the_thresholds_are_four_ten_and_forty_days() -> None:
    assert STALE_AFTER_DAYS == {
        Domain.DAILY: 4,
        Domain.WEEKLY: 10,
        Domain.MONTHLY: 40,
    }


@pytest.mark.parametrize(
    ("domain", "days", "stale"),
    [
        (Domain.DAILY, 0, False),
        (Domain.DAILY, 3.9, False),
        (Domain.DAILY, 4.0, False),
        (Domain.DAILY, 4.1, True),
        (Domain.DAILY, 400, True),
        (Domain.WEEKLY, 9.9, False),
        (Domain.WEEKLY, 10.0, False),
        (Domain.WEEKLY, 10.1, True),
        (Domain.WEEKLY, 4.1, False),
        (Domain.MONTHLY, 40.0, False),
        (Domain.MONTHLY, 40.1, True),
    ],
)
def test_a_stamp_is_stale_only_strictly_above_the_threshold(
    domain: Domain, days: float, stale: bool
) -> None:
    result = freshness(_ago(days), domain, NOW)

    assert result.stale is stale
    assert result.age == dt.timedelta(days=days)


@pytest.mark.parametrize("domain", list(Domain))
def test_no_stamp_is_stale_with_an_unknown_age(domain: Domain) -> None:
    result = freshness(None, domain, NOW)

    assert result == Freshness(age=None, stale=True)
    assert age_text(result.age) == "unknown"


def test_a_stamp_in_the_future_is_fresh_with_no_negative_age() -> None:
    result = freshness(NOW + dt.timedelta(hours=3), Domain.DAILY, NOW)

    assert result == Freshness(age=dt.timedelta(0), stale=False)
    assert age_text(result.age) == "0 h"


def test_a_naive_stamp_is_read_as_utc() -> None:
    naive = dt.datetime(2026, 12, 14, 7, 0)

    result = freshness(naive, Domain.DAILY, NOW)

    assert result.age == dt.timedelta(hours=5)


def test_a_stamp_in_another_zone_is_compared_as_the_same_moment() -> None:
    plus_two = dt.timezone(dt.timedelta(hours=2))
    stamp = dt.datetime(2026, 12, 14, 9, 0, tzinfo=plus_two)

    assert freshness(stamp, Domain.DAILY, NOW).age == dt.timedelta(hours=5)


def test_a_naive_now_is_compared_with_a_naive_stamp() -> None:
    naive_now = dt.datetime(2026, 12, 14, 12, 0)

    result = freshness(dt.datetime(2026, 12, 13, 12, 0), Domain.DAILY, naive_now)

    assert result.age == dt.timedelta(days=1)


def test_a_date_counts_from_the_start_of_its_day_in_utc() -> None:
    start = day_start(dt.date(2026, 12, 11))

    assert start == dt.datetime(2026, 12, 11, tzinfo=dt.timezone.utc)


@pytest.mark.parametrize(
    ("age", "text"),
    [
        (None, "unknown"),
        (dt.timedelta(0), "0 h"),
        (dt.timedelta(minutes=59), "0 h"),
        (dt.timedelta(hours=5), "5 h"),
        (dt.timedelta(hours=5, minutes=59), "5 h"),
        (dt.timedelta(hours=23, minutes=59), "23 h"),
        (dt.timedelta(hours=24), "1.0 d"),
        (dt.timedelta(days=1.4), "1.4 d"),
        (dt.timedelta(days=4.1), "4.1 d"),
        (dt.timedelta(days=30), "30.0 d"),
        (dt.timedelta(hours=-2), "0 h"),
    ],
)
def test_the_age_is_hours_below_a_day_and_days_after(
    age: dt.timedelta | None, text: str
) -> None:
    assert age_text(age) == text
