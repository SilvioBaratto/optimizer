"""``fund.observe`` reads for the Macro screens: ECO and FX.

These screens follow no instrument, so each read hands back what the port of
``fund.readers`` returned, an empty tuple standing for nothing stored. The reads never
write and never commit; the repository behind the port makes the session's transaction
read-only and bounds each read in time.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
at module load; ``fund.readers``, and through it every repository, is imported inside
the function bodies, so ``import fund.observe`` stays free of the database layer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from portopt_db.macro_views import PairLevel, SeriesLevel, SeriesPoint


def economic_levels(session: Any, series_ids: Sequence[str]) -> tuple[SeriesLevel, ...]:
    """Read where each of the named economic series stands, for the ECO screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        series_ids: FRED identifiers, matched exactly.

    Returns:
        One level per series that has a value, in the order asked.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included; the reader has rolled the session back.
    """
    from fund.readers import economic_reader

    return economic_reader(session).levels(series_ids)


def economic_history(session: Any, series_id: str) -> tuple[SeriesPoint, ...]:
    """Read one economic series' newest observations, for the ECO chart.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        series_id: The FRED identifier, matched exactly.

    Returns:
        The observations, oldest first, at most ``SERIES_LIMIT``; empty for a series
        with nothing stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import economic_reader

    return economic_reader(session).history(series_id)


def fx_pairs(session: Any) -> tuple[PairLevel, ...]:
    """Read where each stored currency pair stands, for the FX screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.

    Returns:
        The pairs, ordered by base then quote code, at most ``PAIR_LIMIT``.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import fx_board_reader

    return fx_board_reader(session).pairs()


def fx_history(session: Any, base: str, quote: str) -> tuple[SeriesPoint, ...]:
    """Read one currency pair's newest rates, for the FX chart.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        base: ISO-4217 code the rate is expressed in.
        quote: ISO-4217 code of the unit being priced.

    Returns:
        The rates, base units per one quote unit, oldest first, at most
        ``SERIES_LIMIT``; empty for a pair that is not stored.

    Raises:
        sqlalchemy.exc.DBAPIError: As for :func:`economic_levels`.
    """
    from fund.readers import fx_board_reader

    return fx_board_reader(session).history(base, quote)


__all__ = ["economic_history", "economic_levels", "fx_history", "fx_pairs"]
