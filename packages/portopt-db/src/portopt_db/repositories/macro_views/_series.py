"""What the macro readers share: which rows count and the figures a screen compares.

Both readers select a ``date``, a ``value`` and, for the levels, the row's
``updated_at``, newest first, so one set of helpers serves the series and the currency
rates. A value that is not finite is excluded by the statement itself, so it never
takes a place under a ``LIMIT``.
"""

from __future__ import annotations

import datetime as dt
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from sqlalchemy.orm import InstrumentedAttribute, Session

from portopt_db.macro_views import SeriesPoint

if TYPE_CHECKING:
    from typing import TypeAlias

    # The value column is a float for a series and a numeric for a currency rate.
    DatedSelect: TypeAlias = sa.Select[dt.date, Any, dt.datetime]
    DatedRow: TypeAlias = sa.Row[dt.date, Any, dt.datetime]

_LATEST_AND_PREVIOUS = 2
_LARGEST_FINITE = sys.float_info.max


@dataclass(frozen=True)
class Standing:
    """The latest observation of a series or pair, compared with the one before it.

    Attributes:
        latest: The newest finite value.
        date: The observation date of :attr:`latest`.
        previous: The finite value before it.
        updated_at: When the row of :attr:`latest` was last fetched.
    """

    latest: float
    date: dt.date
    previous: float | None
    updated_at: dt.datetime | None


def is_finite(value: InstrumentedAttribute[Any]) -> sa.ColumnElement[bool]:
    """Match the rows whose value column holds a finite number.

    Args:
        value: The value column of a series or of a currency pair.

    Returns:
        A condition that fails for ``NULL``, ``NaN`` and both infinities.
    """
    # PostgreSQL sorts NaN above every number, so a closed range drops it as well.
    return value.between(-_LARGEST_FINITE, _LARGEST_FINITE)


def finite_or_null(value: InstrumentedAttribute[Any]) -> sa.Label[Any]:
    """Select a figure that only qualifies a row, reading ``NULL`` when it is not finite.

    A row kept for its name, whose figure may be missing, orders on this column, so an
    infinity or a ``NaN`` never puts it ahead of a row with a real figure under a
    ``LIMIT``.

    Args:
        value: A numeric column.

    Returns:
        The column under its own name, ``NULL`` for ``NULL``, ``NaN`` and both
        infinities.
    """
    return sa.case((is_finite(value), value)).label(value.key)


def points_of(rows: Sequence[DatedRow]) -> tuple[SeriesPoint, ...]:
    """Turn stored rows into observations.

    Args:
        rows: Rows with a ``date`` and a ``value`` that passed :func:`is_finite`.

    Returns:
        One point per row, in the order given.
    """
    return tuple(SeriesPoint(row.date, float(row.value)) for row in rows)


def standing_of(session: Session, newest_first: DatedSelect) -> Standing | None:
    """Read where one series or pair stands.

    Args:
        session: The session, already made read-only.
        newest_first: The select of one series or pair over its finite values, ordered
            newest first.

    Returns:
        The standing, or ``None`` when the select matches nothing.
    """
    rows = session.execute(newest_first.limit(_LATEST_AND_PREVIOUS)).all()
    if not rows:
        return None
    latest, *earlier = points_of(rows)
    return Standing(
        latest=latest.value,
        date=latest.date,
        previous=earlier[0].value if earlier else None,
        updated_at=rows[0].updated_at,
    )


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
        newest_first: The select of one series or pair over its finite values, ordered
            newest first.
        dated: The date column of that select.
        latest: The date of the latest observation.
        days: How far back to look.

    Returns:
        The value, or ``None`` when the history does not reach that far.
    """
    earlier = newest_first.where(dated <= latest - dt.timedelta(days=days))
    points = points_of(session.execute(earlier.limit(1)).all())
    return points[0].value if points else None
