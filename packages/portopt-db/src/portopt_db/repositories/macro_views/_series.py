"""What the macro readers share: turning dated rows into the figures a screen compares.

Both readers select a ``date``, a ``value`` and, for the levels, the row's
``updated_at``, newest first, so one set of helpers serves the series and the currency
rates.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.orm import InstrumentedAttribute, Session

from portopt_db.macro_views import SeriesPoint
from portopt_db.repositories.instrument_views._values import to_float

if TYPE_CHECKING:
    from typing import TypeAlias

    # The value column is a float for a series and a numeric for a currency rate.
    DatedSelect: TypeAlias = sa.Select[dt.date, Any, dt.datetime]
    DatedRow: TypeAlias = sa.Row[dt.date, Any, dt.datetime]


def points_of(rows: Sequence[DatedRow]) -> tuple[SeriesPoint, ...]:
    """Keep the rows that carry a finite figure.

    Args:
        rows: Rows with a ``date`` and a ``value``.

    Returns:
        One point per row with a finite value, in the order given.
    """
    converted = ((row.date, to_float(row.value)) for row in rows)
    return tuple(
        SeriesPoint(date, value) for date, value in converted if value is not None
    )


def value_at(points: Sequence[SeriesPoint], position: int) -> float | None:
    """Return the value of one point, if there is one there.

    Args:
        points: The points, newest first.
        position: How many observations back to look, ``0`` for the first point.

    Returns:
        The value, or ``None`` when the points do not reach that far.
    """
    return points[position].value if position < len(points) else None


def value_back(
    session: Session,
    newest_first: DatedSelect,
    dated: InstrumentedAttribute[dt.date],
    latest: dt.date,
    days: int,
) -> float | None:
    """Read the newest value on or before a number of days before the latest one.

    Args:
        session: The session, already made read-only.
        newest_first: The select of one series or pair, ordered newest first.
        dated: The date column of that select.
        latest: The date of the latest observation.
        days: How far back to look.

    Returns:
        The value, or ``None`` when the history does not reach that far.
    """
    earlier = newest_first.where(dated <= latest - dt.timedelta(days=days))
    return value_at(points_of(session.execute(earlier.limit(1)).all()), 0)
