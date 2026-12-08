"""Seeds for the GP price chart tests: listings with a plausible random-walk history."""

from __future__ import annotations

import datetime as dt
import random
import uuid
from dataclasses import dataclass
from decimal import Decimal

from portopt_db.models import Exchange, Instrument, PriceHistory
from sqlalchemy.orm import Session

_PRICE_STEP = Decimal("0.0001")


@dataclass(frozen=True)
class SeedBar:
    """One daily bar of a seeded listing."""

    day: dt.date
    open: float
    high: float
    low: float
    close: float
    volume: int


def weekdays_ending(end: dt.date, count: int) -> list[dt.date]:
    """Return the ``count`` weekdays up to and including ``end``, oldest first."""
    days: list[dt.date] = []
    day = end
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day -= dt.timedelta(days=1)
    return days[::-1]


def random_walk_bars(
    count: int,
    *,
    end: dt.date,
    seed: int,
    start_price: float = 100.0,
    daily_volatility: float = 0.014,
    drift: float = 0.0004,
) -> list[SeedBar]:
    """Build ``count`` consistent daily bars of a geometric random walk.

    The high is never below the open or close and the low never above them, so the
    candles look like a real listing's. The walk is fixed by ``seed``.
    """
    rng = random.Random(seed)  # noqa: S311 - seeded so a failure reproduces
    price = start_price
    bars: list[SeedBar] = []
    for day in weekdays_ending(end, count):
        opening = price * (1.0 + rng.gauss(0.0, daily_volatility / 3))
        closing = opening * (1.0 + rng.gauss(drift, daily_volatility))
        high = max(opening, closing) * (1.0 + abs(rng.gauss(0.0, daily_volatility / 2)))
        low = min(opening, closing) * (1.0 - abs(rng.gauss(0.0, daily_volatility / 2)))
        volume = int(rng.lognormvariate(13.5, 0.35))
        bars.append(SeedBar(day, opening, high, low, closing, volume))
        price = closing
    return bars


def _decimal(value: float) -> Decimal:
    return Decimal(str(round(value, 4))).quantize(_PRICE_STEP)


def add_listing(
    session: Session,
    symbol: str,
    *,
    name: str | None,
    bars: list[SeedBar],
    unit: str | None = "GBp",
    delisted_at: dt.date | None = None,
) -> Instrument:
    """Store an instrument whose Yahoo symbol is ``symbol`` and its daily bars.

    The exchange name is unique per call because the table refuses a repeated name.
    """
    exchange = Exchange(name=f"EX-{symbol}-{uuid.uuid4().hex[:6]}")
    session.add(exchange)
    session.flush()
    instrument = Instrument(
        ticker=symbol,
        short_name=symbol,
        name=name,
        exchange=exchange,
        yfinance_ticker=symbol,
        delisted_at=delisted_at,
    )
    session.add(instrument)
    session.flush()
    session.add_all(
        PriceHistory(
            instrument_id=instrument.id,
            date=bar.day,
            open=_decimal(bar.open),
            high=_decimal(bar.high),
            low=_decimal(bar.low),
            close=_decimal(bar.close),
            volume=bar.volume,
            price_unit=unit,
        )
        for bar in bars
    )
    session.flush()
    return instrument
