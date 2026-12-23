"""The text of the FX screen: the stored currency pairs as one table.

:func:`build_fx_text` spells each pair as the base units one unit of the quote currency
is worth (``1 GBP = 1.1545 EUR``), with how far the rate moved since the observation
before, a month and a year earlier, in percent, and the date of the rate. Nothing is
inverted or converted. A small rate keeps four significant digits. A pair whose fetch is
more than four days old says so on a line under its row.

The currency codes come from the database, so they are folded to one short word. This
module imports only the standard library and the pure instrument modules, never Textual.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.board_model import (
    BoardRow,
    BoardText,
    ChartLabels,
    percent_change,
    stale_note,
)
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    stamp_text,
    table_lines,
)

if TYPE_CHECKING:
    from portopt_db.macro_views import PairLevel

__all__ = ["build_fx_text", "pair_key", "split_pair_key"]

_PAIR_SEPARATOR = "/"
_TITLE = "FX  currency pairs"
_FOOTNOTE = "1d 1m 1y: since the previous rate, a month and a year earlier"
_CODE_CHARS = 8
_DECIMALS = 4
_SIGNIFICANT = 4
# Past this a rate is noise, and the column would push the figures off the line.
_MOST_DECIMALS = 12


def build_fx_text(
    pairs: Sequence[PairLevel], now: dt.datetime, width: int = LINE_WIDTH
) -> BoardText:
    """Lay the currency pairs out as the board's header, column names and rows.

    Args:
        pairs: The stored pairs, in the order shown.
        now: The current time the age of each fetch is measured against.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        One row for each pair, keyed ``BASE/QUOTE`` with the codes as stored; no rows
        when there is no pair.
    """
    if not pairs:
        return BoardText(_TITLE, "", ())
    line_width = bounded_width(width)
    lines = table_lines(_columns(pairs), line_width - CURSOR_WIDTH)
    rows = tuple(
        _row(pair, line, now) for pair, line in zip(pairs, lines[1:], strict=True)
    )
    stamps = [pair.updated_at for pair in pairs if pair.updated_at is not None]
    fetched = stamp_text(max(stamps, default=None), Domain.DAILY, now, label="fetched")
    return BoardText(f"{_TITLE}  {fetched}", lines[0], rows, _FOOTNOTE)


def pair_key(base: str, quote: str) -> str:
    """Name a pair's row.

    Args:
        base: ISO-4217 code the rate is expressed in, as stored.
        quote: ISO-4217 code of the unit being priced, as stored.

    Returns:
        The key :func:`split_pair_key` takes apart again.
    """
    return f"{base}{_PAIR_SEPARATOR}{quote}"


def split_pair_key(key: str) -> tuple[str, str]:
    """Give back the codes a row's key was made of.

    Args:
        key: A key of :func:`pair_key`.

    Returns:
        The base and the quote code.
    """
    base, quote = key.split(_PAIR_SEPARATOR, 1)
    return base, quote


def _code(code: str) -> str:
    return one_line(code, _CODE_CHARS)


def _decimals(rate: float) -> int:
    """The decimals that keep four significant digits of a rate, four at the least."""
    if not math.isfinite(rate) or rate == 0:
        return _DECIMALS
    wanted = _SIGNIFICANT - 1 - math.floor(math.log10(abs(rate)))
    return min(max(wanted, _DECIMALS), _MOST_DECIMALS)


def _spell(rate: float) -> str:
    return f"{rate:.{_decimals(rate)}f}" if math.isfinite(rate) else NO_VALUE


def _row(pair: PairLevel, line: str, now: dt.datetime) -> BoardRow:
    return BoardRow(
        pair_key(pair.base, pair.quote),
        line,
        _chart(pair, now),
        note=stale_note(pair.updated_at, Domain.DAILY, now),
    )


def _columns(pairs: Sequence[PairLevel]) -> tuple[Column, ...]:
    named = tuple(
        f"1 {_code(pair.quote)} = {_spell(pair.rate)} {_code(pair.base)}"
        for pair in pairs
    )
    day = tuple(percent_change(pair.rate, pair.day_ago) for pair in pairs)
    month = tuple(percent_change(pair.rate, pair.month_ago) for pair in pairs)
    year = tuple(percent_change(pair.rate, pair.year_ago) for pair in pairs)
    return (
        Column("pair", named),
        Column("1d", day, right=True),
        Column("1m", month, right=True),
        Column("1y", year, right=True),
        Column("date", tuple(pair.date.isoformat() for pair in pairs)),
    )


def _chart(pair: PairLevel, now: dt.datetime) -> ChartLabels:
    base, quote = _code(pair.base), _code(pair.quote)
    name = f"1 {quote} in {base}"
    fetched = stamp_text(pair.updated_at, Domain.DAILY, now, label="fetched")
    return ChartLabels(
        heading=f"{name}, {base} per 1 {quote}\n{fetched}",
        name=name,
        label=name,
        decimals=_decimals(pair.rate),
    )
