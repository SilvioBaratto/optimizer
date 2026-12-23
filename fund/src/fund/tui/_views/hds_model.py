"""The text of the HDS screen: stored holders turned into a header and three blocks.

:func:`build_hds_text` spells every figure of a ``HoldersView`` for its unit and lays
the header, the ownership summary and the two holder tables out as plain text lines that
never outgrow the width asked for. Every rule about units, missing values and widths is
decided here without a terminal; the view only draws the strings.

Ownership shares are stored as fractions (``0.62`` is 62 %) and shown as percent. A
figure above 100 percent is a source artefact Yahoo reports for some listings: it is
shown as stored with a note (a ``*`` and a footnote in the holder tables), never
corrected. A holder's ``value`` is shares times the
price in the unit the listing is quoted in, so it is labelled with that unit (pence for
a ``GBp`` listing) and nothing is converted.

Text that came from the database passes through ``instrument_text.safe`` after its line
breaks are folded to spaces, so a holder name cannot add a row to a table. Rich markup
is left in as literal characters and the widget layer draws the lines with markup
interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING

from portopt_db.stored_views import HOLDER_LIMIT

from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.instrument_text import currency_not_stored, safe
from fund.tui._views.stored_text import (
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    rule,
    table_lines,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.stored_views import HolderRow, HoldersView, MajorHolders

__all__ = ["LABEL_WIDTH", "HdsText", "build_hds_text"]

LABEL_WIDTH = 26

_CODE = "HDS"
# Yahoo refreshes holders every day, so four days (a long weekend) is the point where
# the stored holders are called stale.
_STAMP_DOMAIN = Domain.DAILY
_SYMBOL_CHARS = 16
_WHOLE = Decimal(1)
_OVER_ONE_HUNDRED = "over 100% as stored"
_OVER_MARK = "*"
_NOTE_GAP = "  "
_SUMMARY_TITLE = "Ownership"


@dataclass(frozen=True)
class HdsText:
    """The lines of the HDS screen, one string for each part.

    Attributes:
        header: The pinned header: symbol, name, update stamp with the stale flag and
            the age; the name goes on a second line when it does not fit the first.
        summary: The ownership block: insiders, institutions, institutions' share of
            the float and the institution count, or one sentence when none is stored.
        institutions: The institutional holders table under its rule, or one sentence.
        funds: The mutual fund holders table under its rule, or one sentence.
    """

    header: str
    summary: str
    institutions: str
    funds: str


@dataclass(frozen=True)
class _Block:
    """How one holder list is named in its title and in its empty sentence."""

    title: str
    noun: str


_INSTITUTIONS = _Block("Institutional holders", "institutional holders")
_FUNDS = _Block("Fund holders", "fund holders")


def build_hds_text(
    symbol: str,
    holders: HoldersView,
    currency: str | None,
    now: dt.datetime,
    name: str | None = None,
    width: int = LINE_WIDTH,
) -> HdsText:
    """Lay the header, the summary and the two holder tables out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        holders: The stored holders; a figure that is not stored prints ``-``.
        currency: The listing's quote currency, the unit of every holder's value;
            ``None`` when none is stored, which the table titles say.
        now: The current time the age of the holders is measured against.
        name: The listing's name, or ``None`` when it has none.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The header and the three blocks. No line is longer than the width unless a
        figure alone is; text that does not fit is cut with an ellipsis.
    """
    line_width = bounded_width(width)
    shown = safe(symbol, _SYMBOL_CHARS)
    return HdsText(
        header=header_text(
            _CODE, symbol, name, holders.updated_at, _STAMP_DOMAIN, now, line_width
        ),
        summary=_summary(holders.major, shown, line_width),
        institutions=_holders_block(
            _INSTITUTIONS, holders.institutions, currency, shown, line_width
        ),
        funds=_holders_block(_FUNDS, holders.funds, currency, shown, line_width),
    )


def _summary(major: MajorHolders | None, symbol: str, width: int) -> str:
    title = rule(_SUMMARY_TITLE, width)
    if major is None:
        return f"{title}\nno ownership breakdown stored for {symbol}"
    rows = (
        _row("Insiders", _percent(major.insiders_percent)),
        _row("Institutions", _percent(major.institutions_percent)),
        _row("Institutions (of float)", _percent(major.institutions_float_percent)),
        _row("Institution count", _count(major.institutions_count)),
    )
    return "\n".join([title, *rows])


def _row(label: str, value: str) -> str:
    return f"{label:<{LABEL_WIDTH}}{value}"


def _over_a_whole(fraction: Decimal | None) -> bool:
    return fraction is not None and fraction.is_finite() and fraction > _WHOLE


def _percent(fraction: Decimal | None) -> str:
    text = format_value(fraction, UnitKind.PERCENT)
    if _over_a_whole(fraction):
        return f"{text}{_NOTE_GAP}{_OVER_ONE_HUNDRED}"
    return text


def _count(count: int | None) -> str:
    return NO_VALUE if count is None else f"{count:,}"


def _holders_block(
    block: _Block,
    rows: Sequence[HolderRow],
    currency: str | None,
    symbol: str,
    width: int,
) -> str:
    if not rows:
        return f"{rule(block.title, width)}\nno {block.noun} stored for {symbol}"
    title = rule(f"{block.title} ({_scope(len(rows), currency)})", width)
    lines = [title, *table_lines(_columns(rows, currency), width)]
    if any(_over_a_whole(row.pct_held) for row in rows):
        lines.append(f"{_OVER_MARK} {_OVER_ONE_HUNDRED}")
    return "\n".join(lines)


def _scope(loaded: int, currency: str | None) -> str:
    # The loader stops at its cap, so a list that long may be cut short.
    count = f"largest {loaded} shown" if loaded >= HOLDER_LIMIT else str(loaded)
    if currency_label(currency):
        return count
    # Figures carry no unit when none is stored, so the title is where that is said.
    return f"{count}, {currency_not_stored()}"


def _columns(rows: Sequence[HolderRow], currency: str | None) -> tuple[Column, ...]:
    return (
        Column("holder", tuple(row.name for row in rows), flexible=True),
        Column("reported", tuple(_day(row.date_reported) for row in rows)),
        Column(
            "shares",
            tuple(format_value(row.shares, UnitKind.COUNT) for row in rows),
            right=True,
        ),
        Column(
            "value",
            tuple(format_value(row.value, UnitKind.MONEY, currency) for row in rows),
            right=True,
        ),
        Column("% held", _held_cells(rows), right=True),
    )


def _held_cells(rows: Sequence[HolderRow]) -> tuple[str, ...]:
    marked = any(_over_a_whole(row.pct_held) for row in rows)
    cells = []
    for row in rows:
        cell = format_value(row.pct_held, UnitKind.PERCENT)
        if _over_a_whole(row.pct_held):
            cell += _OVER_MARK
        elif marked:
            # A blank where the marker would be keeps the percent signs in one column.
            cell += " "
        cells.append(cell)
    return tuple(cells)


def _day(day: dt.date | None) -> str:
    return NO_VALUE if day is None else day.isoformat()
