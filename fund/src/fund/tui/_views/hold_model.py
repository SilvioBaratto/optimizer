"""The text of the HOLD screen: a fund's stored holdings as a header and a table.

:func:`build_hold_text` spells the newest holdings snapshot of one fund: the header with
the snapshot's date and age, what the weights add up to and one table line for each
holding. Weights are stored fractions shown as percent; one above 100 percent is shown
as stored with a mark and a footnote, never corrected. A figure that is not stored
prints ``-``.

Text that came from the database is folded to one line and passes through
``instrument_text.safe``; Rich markup stays literal and the widget layer draws the lines
with markup off. This module imports only the standard library and the pure instrument
modules, never Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain, day_start
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    over_footnote,
    share_cells,
    table_lines,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.etf_views import HoldingRow, HoldingsView

__all__ = ["HoldText", "build_hold_text"]

_CODE = "HOLD"
_SYMBOL_CHARS = 16


@dataclass(frozen=True)
class HoldText:
    """The lines of the HOLD screen.

    Attributes:
        header: Code, symbol, name, the snapshot's date, its age and the stale flag; the
            name goes on a second line when it does not fit the first.
        summary: How many holdings are listed and what their weights add up to.
        rows: The table: the heading line, then one line for each holding in the order
            stored, laid out one row cursor narrower than the line.
        footnote: What the mark on a weight means, or empty when no weight carries it.
    """

    header: str
    summary: str
    rows: tuple[str, ...]
    footnote: str


def build_hold_text(
    symbol: str,
    name: str | None,
    holdings: HoldingsView,
    now: dt.datetime,
    width: int = LINE_WIDTH,
) -> HoldText:
    """Lay the header, the summary and the holdings table out as text lines.

    Args:
        symbol: The Yahoo symbol of the fund, as given.
        name: The fund's name, or ``None`` when it has none.
        holdings: The fund's newest holdings snapshot.
        now: The current time the age of the snapshot is measured against.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The lines. No line is longer than the width; text that does not fit is cut with
        an ellipsis.
    """
    line_width = bounded_width(width)
    weights = [row.weight for row in holdings.rows]
    return HoldText(
        header=header_text(
            _CODE,
            symbol,
            name,
            day_start(holdings.as_of),
            Domain.WEEKLY,
            now,
            line_width,
            label="as of",
        ),
        summary=_summary(weights),
        rows=table_lines(_columns(holdings.rows), line_width - CURSOR_WIDTH),
        footnote=over_footnote(weights),
    )


def _summary(weights: Sequence[float | None]) -> str:
    stored = [weight for weight in weights if weight is not None]
    total = format_value(sum(stored), UnitKind.PERCENT) if stored else NO_VALUE
    summary = f"top {len(weights)} holdings, together {total}"
    missing = len(weights) - len(stored)
    # A total that leaves rows out must not pass for the whole of the list.
    if stored and missing:
        return f"{summary}, {missing} without a weight"
    return summary


def _columns(rows: Sequence[HoldingRow]) -> tuple[Column, ...]:
    ranks = tuple(str(rank) for rank in range(1, len(rows) + 1))
    symbols = tuple(one_line(row.symbol, _SYMBOL_CHARS) for row in rows)
    return (
        Column("#", ranks, right=True),
        Column("symbol", symbols),
        Column("name", tuple(row.name for row in rows), flexible=True),
        Column("weight", share_cells([row.weight for row in rows]), right=True),
    )
