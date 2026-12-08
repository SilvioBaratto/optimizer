"""Tests for the read ports ``fund.readers`` composes over a session."""

from __future__ import annotations

from portopt_db.models.universe.universe import Exchange, Instrument
from portopt_db.ports import InstrumentHit, InstrumentSearchReader
from sqlalchemy.orm import Session

from fund.readers import instrument_search_reader


def test_instrument_search_reader_is_composed_from_the_session(
    db_session: Session,
) -> None:
    """The reader searches the instruments of the session it was composed over."""
    venue = Exchange(name="NASDAQ")
    db_session.add(venue)
    db_session.add(
        Instrument(
            ticker="NVDA",
            short_name="NVIDIA",
            name="NVIDIA Corp",
            instrument_type="STOCK",
            yfinance_ticker="NVDA",
            exchange=venue,
        )
    )
    db_session.flush()

    reader = instrument_search_reader(db_session)

    assert isinstance(reader, InstrumentSearchReader)
    assert reader.search_instruments("nvi", limit=3) == [
        InstrumentHit(
            ticker="NVDA",
            name="NVIDIA Corp",
            exchange="NASDAQ",
            instrument_type="STOCK",
            yfinance_ticker="NVDA",
        )
    ]
