"""``get_prices``: the first node of the allocator critical path.

Reads daily price history out of the shared ``portopt_db`` layer through its
``PriceReader`` port and hands the agent a JSON-serialisable shape/coverage
**summary** plus a bounded set of per-ticker statistics (level, horizon changes,
realised volatility, drawdown) — never the raw price matrix. The tool is a pure
function of ``(session, asof, tickers, field)``: same seeded data + same args ⇒
identical output.

Contract (via ``tool_envelope``):

* empty ``tickers`` or an unknown price column ⇒ ``{ok: false, error}``;
* a ticker with no instrument row or no priced days ⇒ **flagged** in
  ``data["missing"]``, never raised;
* every other failure (e.g. a malformed ``asof``) is caught by the envelope and
  returned as ``{ok: false, error}``.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pandas as pd

from fund.analysis_left_out import LeftOutReason
from fund.performance import FxCoverageError, convert_prices_to_base, unit_rescale
from fund.readers import fx_rate_reader, price_reader
from fund.tools._base import (
    ToolResult,
    coerce_date,
    err,
    ok,
    summarize_frame,
    tool_envelope,
)
from fund.tools._stats import level_stats, price_stats

if TYPE_CHECKING:
    from portopt_db.ports import PriceReader
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# OHLCV-and-actions columns that live on ``PriceHistory`` and can be pulled as a
# numeric series. A request for anything else is a caller error, not a crash.
_PRICE_FIELDS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "volume",
        "dividends",
        "stock_splits",
        "capital_gains",
    }
)


# Columns quoted in the listing currency. Only these are FX-converted: volume and
# split ratios are unit-free, and an FX rate would corrupt them.
_PRICE_LEVEL_FIELDS: frozenset[str] = frozenset({"open", "high", "low", "close"})

# A series whose latest bar lags ``asof`` by more than this many calendar days is
# not tradable data: it covers the longest exchange closures (Golden Week, ~8 days)
# but not a halted, delisted or un-ingested name, whose forward-filled tail would
# read as a zero-variance asset to the optimiser.
_MAX_STALE_DAYS = 10


@dataclass(frozen=True)
class AnalysisPanel:
    """Closes in one currency for analysis, and what had to stay out of them.

    Attributes:
        frame: Base-currency closes, one column per usable ticker in requested
            order, on a sorted ``DatetimeIndex``. A day without a price for a
            listing is NaN.
        left_out: ``(ticker, reason)`` for each requested ticker without a column,
            in requested order.
        asof: Date of the newest close in ``frame``; ``None`` when it is empty.
    """

    frame: pd.DataFrame
    left_out: tuple[tuple[str, LeftOutReason], ...]
    asof: dt.date | None


@dataclass(frozen=True)
class _ListingSeries:
    """One listing's stored values of one column, as quoted.

    ``unit`` is the newest bar's, else the instrument's currency; ``value_units``
    holds what each value was stored in, in the order of ``values``.
    """

    values: pd.Series
    last_bar: dt.date
    unit: str | None
    value_units: tuple[str | None, ...]


def _read_listing(
    prices: PriceReader, ticker: str, end_date: dt.date, field: str
) -> _ListingSeries | LeftOutReason:
    """Read one listing up to ``end_date``, or return why it cannot be used."""
    instrument = prices.instrument_for(ticker)
    if instrument is None:
        return LeftOutReason.NO_PRICES
    if instrument.delisted_at is not None and instrument.delisted_at <= end_date:
        return LeftOutReason.DELISTED
    rows = prices.price_bars_for(instrument.id, end_date=end_date)
    priced = [row for row in rows if getattr(row, field) is not None]
    values = {row.date: float(getattr(row, field)) for row in priced}
    if not values:
        return LeftOutReason.NO_PRICES
    # A price level is dense, so its own last value is the freshness test: a
    # recent row whose close is NULL must not hide a weeks-old last close.
    # A sparse column (dividends) is legitimately NULL on most days, so it
    # is judged on the latest bar of any column instead.
    last_bar = (
        max(values) if field in _PRICE_LEVEL_FIELDS else max(row.date for row in rows)
    )
    unit = next((row.price_unit for row in rows if row.price_unit), None)
    return _ListingSeries(
        values=pd.Series(values),
        last_bar=last_bar,
        unit=unit or instrument.currency_code,
        value_units=tuple(row.price_unit for row in priced),
    )


def _read_listings(
    prices: PriceReader, tickers: Sequence[str], end_date: dt.date, field: str
) -> tuple[dict[str, _ListingSeries], dict[str, LeftOutReason]]:
    """Read every ticker; the second mapping holds why a ticker is unusable."""
    listings: dict[str, _ListingSeries] = {}
    unusable: dict[str, LeftOutReason] = {}
    for ticker in tickers:
        found = _read_listing(prices, ticker, end_date, field)
        if isinstance(found, LeftOutReason):
            unusable[ticker] = found
        else:
            listings[ticker] = found
    return listings, unusable


def _in_one_unit(listing: _ListingSeries) -> _ListingSeries:
    """Requote every value in ``listing.unit``, so a unit change is no price jump."""
    factors = [unit_rescale(unit, listing.unit) for unit in listing.value_units]
    return replace(listing, values=listing.values * factors)


def _stale_tickers(
    listings: Mapping[str, _ListingSeries], reference: dt.date
) -> set[str]:
    return {
        ticker
        for ticker, listing in listings.items()
        if (reference - listing.last_bar).days > _MAX_STALE_DAYS
    }


def _wide_frame(listings: Mapping[str, _ListingSeries]) -> pd.DataFrame:
    frame = pd.DataFrame(
        {ticker: listing.values for ticker, listing in listings.items()}
    )
    if frame.empty:
        return frame
    # A DatetimeIndex lets ``summarize_frame`` report the panel's date span.
    frame.index = pd.to_datetime(frame.index)
    return frame.sort_index()


def _quote_units(listings: Mapping[str, _ListingSeries]) -> dict[str, str]:
    return {
        ticker: listing.unit for ticker, listing in listings.items() if listing.unit
    }


def _tickers_without_rate(
    session: Session,
    frame: pd.DataFrame,
    units: Mapping[str, str],
    base_currency: str,
) -> set[str]:
    """Foreign-currency tickers of ``frame`` with no rate to ``base_currency``.

    Raises:
        FxCoverageError: There are foreign listings and the converter does not
            support ``base_currency``.
    """
    from optimizer.fx import BaseCurrency, normalize_currency_code

    base = base_currency.upper()
    majors = {t: normalize_currency_code(unit)[0] for t, unit in units.items()}
    foreign = {t: major for t, major in majors.items() if major != base}
    if not foreign:
        return set()
    if base not in {supported.value for supported in BaseCurrency}:
        raise FxCoverageError(f"prices cannot be converted to {base!r}")
    days = pd.DatetimeIndex(frame.index)
    rates = fx_rate_reader(session).rates_for(
        base, sorted(set(foreign.values())), min(days).date(), max(days).date()
    )
    covered = {rate.quote_currency.upper() for rate in rates}
    return {t for t, major in foreign.items() if major not in covered}


def _only_in_base(
    session: Session,
    frame: pd.DataFrame,
    units: Mapping[str, str],
    base_currency: str,
) -> pd.DataFrame:
    """Convert ``frame``, dropping what cannot be expressed in ``base_currency``.

    Unlike :func:`convert_prices_to_base` alone, no listing is ever left in its own
    currency. Days that only a dropped listing had go with it.

    Raises:
        FxCoverageError: As :func:`_tickers_without_rate` documents.
    """
    dropped = _tickers_without_rate(session, frame, units, base_currency)
    converted = convert_prices_to_base(
        session,
        frame.drop(columns=list(dropped)),
        {t: unit for t, unit in units.items() if t not in dropped},
        base_currency=base_currency,
    )
    # Rates that miss every day of a listing leave its column empty, not absent.
    return converted.dropna(axis=1, how="all").dropna(axis=0, how="all")


def load_analysis_panel(
    session: Session,
    tickers: Sequence[str],
    *,
    base_currency: str,
    today: dt.date,
) -> AnalysisPanel:
    """Build the close panel that analysis computes from, strictly in one currency.

    Freshness is judged between the listings rather than against ``today``, so data
    that is old as a whole is kept and ``asof`` tells how old it is.

    Args:
        session: A sync ``portopt_db`` session; the loader does not own it.
        tickers: yfinance tickers, in the order the panel columns should follow.
        base_currency: ISO-4217 code to express every close in.
        today: Bars after this date are ignored, and a listing delisted on or
            before it is left out.

    Returns:
        The panel. A ticker is left out as ``NO_PRICES`` (no instrument or no
        close), ``DELISTED``, ``STALE`` (newest close more than
        ``_MAX_STALE_DAYS`` days behind the newest among ``tickers``) or ``NO_FX``
        (no rate to ``base_currency``, or no stored currency to convert from).

    Raises:
        FxCoverageError: A listing is in a foreign currency and the converter does
            not support ``base_currency``.
    """
    listings, left_out = _read_listings(price_reader(session), tickers, today, "close")
    newest = max((listing.last_bar for listing in listings.values()), default=today)
    stale = _stale_tickers(listings, newest)
    # A listing of unknown currency would pass through the converter as if in base.
    current = {
        t: _in_one_unit(listing)
        for t, listing in listings.items()
        if t not in stale and listing.unit
    }
    frame = _only_in_base(
        session, _wide_frame(current), _quote_units(current), base_currency
    )
    left_out |= dict.fromkeys(stale, LeftOutReason.STALE)
    unconverted = listings.keys() - stale - set(frame.columns)
    left_out |= dict.fromkeys(unconverted, LeftOutReason.NO_FX)
    return AnalysisPanel(
        frame=frame,
        left_out=tuple(
            (t, left_out[t]) for t in dict.fromkeys(tickers) if t in left_out
        ),
        asof=None if frame.empty else frame.index[-1].date(),
    )


def load_price_frame(
    session: Session,
    asof: dt.date | str,
    tickers: Sequence[str],
    *,
    field: str = "close",
    base_currency: str | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a wide price frame for ``tickers`` as of ``asof``, plus the missing.

    Shared loader behind ``get_prices`` and the moment/optimize tools, so every
    allocator node re-derives the same panel from the same DB state. The
    frame carries one column per *priced* ticker (in requested order) on a sorted
    ``DatetimeIndex``. ``missing`` lists requested tickers with no instrument row
    or no priced days, plus those that are not investable at ``asof``: delisted on
    or before it, or stale (latest value more than ``_MAX_STALE_DAYS`` calendar days
    behind it; for a sparse non-price column, the latest bar of any column). Such a
    name is excluded rather than forward-filled into a flat, zero-variance tail
    that a minimum-variance optimiser would over-weight. The caller validates
    ``field`` and non-empty ``tickers``.

    Args:
        session: A sync ``portopt_db`` session; the loader does not own it.
        asof: Inclusive upper bound; rows strictly after it are excluded.
        tickers: yfinance tickers, in the order the panel columns should follow.
        field: Which ``PriceHistory`` column to pull (default ``"close"``).
        base_currency: ISO-4217 code to express price-level columns in.
            ``price_history`` stores each listing in its own currency
            (``GBp``/``USD``/...), so an allocator that derives returns from the raw
            panel optimises over a different series than the NAV tracker marks;
            passing the mandate's base currency FX-converts (and rescales minor
            units) first. ``None`` leaves the panel in listing currency, which is
            only sound for a single-currency universe.

    Returns:
        ``(frame, missing)`` — the wide price frame and the absent, delisted or
        stale tickers.

    Raises:
        FxCoverageError: ``base_currency`` is set, the panel holds foreign tickers
            and none of their currencies has an FX rate under that base.
    """
    end_date = coerce_date(asof)
    listings, unusable = _read_listings(price_reader(session), tickers, end_date, field)
    stale = _stale_tickers(listings, end_date)
    excluded = [
        t for t in tickers if t in stale or unusable.get(t) is LeftOutReason.DELISTED
    ]
    if excluded:
        logger.warning(
            "price panel as of %s excludes delisted/stale tickers: %s",
            end_date,
            excluded,
        )

    current = {t: listing for t, listing in listings.items() if t not in stale}
    frame = _wide_frame(current)
    if base_currency is not None and field in _PRICE_LEVEL_FIELDS:
        frame = convert_prices_to_base(
            session, frame, _quote_units(current), base_currency=base_currency
        )
    priced = set(frame.columns)
    missing = [ticker for ticker in tickers if ticker not in priced]
    return frame, missing


@tool_envelope
def get_prices(
    session: Session,
    asof: dt.date | str,
    tickers: Sequence[str],
    *,
    field: str = "close",
) -> ToolResult:
    """Return a price-panel summary and per-ticker statistics as of ``asof``.

    Args:
        session: A sync ``portopt_db`` session; the tool does not own it.
        asof: Inclusive upper bound; rows strictly after it are excluded (no
            look-ahead). Accepts a ``date`` or an ISO ``YYYY-MM-DD`` string.
        tickers: yfinance tickers to resolve, in the order the panel columns
            should follow.
        field: Which ``PriceHistory`` column to pull (default ``"close"``).

    Returns:
        ``ok`` with a shape/coverage summary of the wide price frame, plus
        ``asof``, ``field``, ``requested``, ``missing`` (requested tickers absent
        from the panel) and ``stats``: per priced ticker its ``last`` value and
        ``last_date``, ``change_1m``/``change_3m``/``change_12m`` and, for the
        price-level columns, the trailing-year ``realised_vol``, ``drawdown`` and
        ``max_drawdown`` (non-negative fractions below the running peak: ``0.2``
        is 20% down, as for every ``max_drawdown`` in ``fund``). Statistics are in
        each listing's own currency (returns
        are unit-free; levels are not comparable across currencies). Any other
        column reports level differences and a ``zscore`` instead. ``err`` on empty
        ``tickers`` or an unknown ``field``.
    """
    if not tickers:
        return err("no tickers requested")
    if field not in _PRICE_FIELDS:
        return err(f"unknown column {field!r}; expected one of {sorted(_PRICE_FIELDS)}")

    frame, missing = load_price_frame(session, asof, tickers, field=field)

    summary = summarize_frame(frame, name="prices")
    summary["asof"] = coerce_date(asof).isoformat()
    summary["field"] = field
    summary["requested"] = list(tickers)
    summary["missing"] = missing
    summary["stats"] = (
        price_stats(frame) if field in _PRICE_LEVEL_FIELDS else level_stats(frame)
    )
    return ok(summary)


__all__ = ["AnalysisPanel", "get_prices", "load_analysis_panel", "load_price_frame"]
