"""``fund.observe`` reads for the ETF screens: HOLD, MIX and the ETF facts of DES.

Every function resolves one Yahoo symbol to a listing, asks the ETF port of
``fund.readers`` what kind of instrument it is and, only for an ETF, reads one part of
what is stored about the fund. The answer is a
:class:`fund.observe_instrument.InstrumentRead` whose view is an :class:`EtfRead`, so a
screen can tell a share from a fund with nothing stored: both are ``NO_DATA`` and both
keep the view. The reads never write and never commit; the repository behind the port
makes the session's transaction read-only and bounds each read in time.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
and :mod:`fund.observe_instrument` at module load; ``fund.readers``, and through it
every repository, is imported inside the function bodies, so ``import fund.observe``
stays free of the database layer.
"""

from __future__ import annotations

import dataclasses
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from fund.observe_instrument import InstrumentRead, InstrumentStatus, read_instrument

if TYPE_CHECKING:
    from portopt_db.etf_views import EtfFacts, HoldingsView, MixView
    from portopt_db.ports import EtfReader

T = TypeVar("T")

_ETF_TYPE = "ETF"


@dataclass(frozen=True)
class EtfRead(Generic[T]):
    """What an ETF screen read about one listing.

    Attributes:
        instrument_type: The listing's stored type, ``ETF`` for a fund.
        content: What is stored for the fund; ``None`` when the listing is not an ETF,
            in which case nothing was read, or the fund has nothing stored.
        kept_etf: Set by a screen that keeps showing a fund while another listing,
            which is not an ETF, is linked: that fund's symbol. The reads leave it
            ``None``.
    """

    instrument_type: str | None
    content: T | None
    kept_etf: str | None = None


def _read_etf(
    session: Any,
    symbol: str,
    read_content: Callable[[EtfReader, uuid.UUID], T | None],
) -> InstrumentRead[EtfRead[T]]:
    from fund.readers import etf_reader

    def read(instrument_id: uuid.UUID) -> EtfRead[T]:
        reader = etf_reader(session)
        instrument_type = reader.instrument_type(instrument_id)
        is_etf = instrument_type == _ETF_TYPE
        content = read_content(reader, instrument_id) if is_etf else None
        return EtfRead(instrument_type, content)

    answer = read_instrument(session, symbol, read)
    is_blank = answer.view is not None and answer.view.content is None
    # The view stays for a blank read, so ``read_instrument``'s own emptiness test,
    # which drops it, cannot set the status.
    if is_blank and answer.status is InstrumentStatus.OK:
        return dataclasses.replace(answer, status=InstrumentStatus.NO_DATA)
    return answer


def instrument_holdings(
    session: Any, symbol: str
) -> InstrumentRead[EtfRead[HoldingsView]]:
    """Read the newest holdings snapshot of one fund, for the HOLD screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read. Its view is ``None`` only for an unknown symbol; otherwise it carries
        the listing's type and, for an ETF with holdings, the snapshot. The status is
        ``NO_DATA`` for an active listing without content, a share included.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    return _read_etf(
        session,
        symbol,
        lambda reader, instrument_id: reader.holdings(instrument_id),
    )


def instrument_mix(session: Any, symbol: str) -> InstrumentRead[EtfRead[MixView]]:
    """Read what one fund is made of, for the MIX screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read, as for :func:`instrument_holdings`; the content is the mix, whose
        parts carry their own snapshot dates.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    return _read_etf(
        session, symbol, lambda reader, instrument_id: reader.mix(instrument_id)
    )


def instrument_facts(session: Any, symbol: str) -> InstrumentRead[EtfRead[EtfFacts]]:
    """Read one fund's fees, size and identity, for the DES screen.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        symbol: The Yahoo symbol to read, spelled exactly as stored.

    Returns:
        The read, as for :func:`instrument_holdings`; the content is the facts.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read, the statement limit
            included.
    """
    return _read_etf(
        session, symbol, lambda reader, instrument_id: reader.facts(instrument_id)
    )


__all__ = ["EtfRead", "instrument_facts", "instrument_holdings", "instrument_mix"]
