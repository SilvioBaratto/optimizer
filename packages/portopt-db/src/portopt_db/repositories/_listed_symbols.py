"""Which symbols a screen lists are listings of the instrument universe.

A fund's holdings and a sector's largest companies name companies by Yahoo symbol; a
screen offers to open only those the universe carries, and asks in one query.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.models.universe.universe import Instrument


def listed_symbols(session: Session, symbols: Sequence[str]) -> set[str | None]:
    """Pick the symbols that a listing of the universe carries.

    Args:
        session: The session, already made read-only.
        symbols: Yahoo symbols, matched exactly.

    Returns:
        The symbols of ``symbols`` that are the ``yfinance_ticker`` of a listing,
        delisted ones included.
    """
    return set(
        session.execute(
            sa.select(Instrument.yfinance_ticker)
            .where(Instrument.yfinance_ticker.in_(symbols))
            .distinct()
            .limit(len(symbols))
        ).scalars()
    )
