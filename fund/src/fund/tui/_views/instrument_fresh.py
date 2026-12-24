"""How old a stored instrument figure is, and when it counts as stale.

Staleness is measured against the wall clock, per domain: the daily domains (profile,
analyst ratings, targets, actions) are stale after four days, the weekly ones
(statements, valuation, estimates, revisions, surprises) after ten and the monthly ones
(the slow economic series) after forty. The age is always spelled next to the flag, so a
stale figure is never told by colour alone.

The caller passes the current time in, so nothing here reads a clock and every case is
testable. This module imports only the standard library.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "STALE_AFTER_DAYS",
    "Domain",
    "Freshness",
    "age_text",
    "day_start",
    "freshness",
]

_NO_AGE = "unknown"
_ZERO_AGE = dt.timedelta(0)
_ONE_HOUR = dt.timedelta(hours=1)
_ONE_DAY = dt.timedelta(days=1)


class Domain(str, Enum):
    """How often a group of stored figures is refreshed."""

    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"


# A figure is stale once it is older than this many days, so a weekly sweep that ran a
# few days late still reads as current, and so does a monthly one that ran a week late.
STALE_AFTER_DAYS: dict[Domain, int] = {
    Domain.DAILY: 4,
    Domain.WEEKLY: 10,
    Domain.MONTHLY: 40,
}


@dataclass(frozen=True)
class Freshness:
    """How old a stored figure is and whether that is too old for its domain.

    Attributes:
        age: The time since the figure was stored, never negative; ``None`` when no
            stamp is known.
        stale: ``True`` when the age is above the domain's threshold, and always when
            no stamp is known.
    """

    age: dt.timedelta | None
    stale: bool


def freshness(stamp: dt.datetime | None, domain: Domain, now: dt.datetime) -> Freshness:
    """Measure how old a stamp is against the wall clock.

    Args:
        stamp: When the figure was stored, or ``None`` when it never was. A stamp
            without a time zone is read as UTC, the zone the database clock stamps in.
        domain: The refresh rhythm of the figure, which sets the threshold.
        now: The current time, passed in by the caller. Without a time zone it is also
            read as UTC.

    Returns:
        The age and whether it is strictly above the threshold; a stamp in the future
        (clock skew) is an age of zero. ``None`` gives no age and stale.
    """
    if stamp is None:
        return Freshness(age=None, stale=True)
    age = max(_as_utc(now) - _as_utc(stamp), _ZERO_AGE)
    return Freshness(age=age, stale=age > dt.timedelta(days=STALE_AFTER_DAYS[domain]))


def day_start(day: dt.date) -> dt.datetime:
    """Give a figure that is stored with a date only the time it counts from.

    Args:
        day: The stored date.

    Returns:
        The start of that day in UTC, the zone the database stamps in.
    """
    return dt.datetime.combine(day, dt.time.min, tzinfo=dt.timezone.utc)


def age_text(age: dt.timedelta | None) -> str:
    """Spell an age for the line next to a stale flag.

    Args:
        age: The age from :func:`freshness`, or ``None`` when it is not known.

    Returns:
        ``unknown`` for ``None``, whole hours below a day (``5 h``) and days with one
        decimal from then on (``1.4 d``).
    """
    if age is None:
        return _NO_AGE
    age = max(age, _ZERO_AGE)
    if age < _ONE_DAY:
        return f"{age // _ONE_HOUR} h"
    return f"{age / _ONE_DAY:.1f} d"


def _as_utc(moment: dt.datetime) -> dt.datetime:
    """Give a naive time the UTC zone so it can be compared with an aware one."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=dt.timezone.utc)
    return moment
