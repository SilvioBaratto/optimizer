"""The text of the INS screen: stored insiders turned into a header, blocks and a table.

:func:`build_ins_text` lays the header, the six-month summary and the roster out as
plain text lines, and :func:`transactions_page` one page of the transaction table. Every
rule about units, missing values, which columns a narrow line drops and widths is
decided here without a terminal; the view only draws the strings.

Share counts are spelled as counts. A transaction's ``value`` is in US dollars whatever
currency the listing is quoted in (the source reports it converted), so it is labelled
``USD`` and never with the listing's currency; nothing is converted.

Text that came from the database passes through ``instrument_text.safe`` after its line
breaks are folded to spaces, so an insider's name cannot add a row to a table. Rich
markup is left in as literal characters and the widget layer draws the lines with
markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from portopt_db.stored_views import ROSTER_LIMIT

from fund.tui._views.instrument_format import UnitKind, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.instrument_text import safe
from fund.tui._views.list_paging import (
    clamp_page,
    page_count,
    page_slice,
    page_status,
)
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

    from portopt_db.stored_views import (
        InsiderSummary,
        InsidersView,
        InsiderTransaction,
        RosterRow,
    )

__all__ = [
    "LABEL_WIDTH",
    "OWNERSHIP_WIDTH",
    "POSITION_WIDTH",
    "ROSTER_TEXT_WIDTH",
    "InsText",
    "TransactionsPage",
    "build_ins_text",
    "transactions_page",
]

LABEL_WIDTH = 24
# From these line widths the roster shows the text of the last transaction and the
# transaction table adds the position, then the ownership code. Below them each would
# squeeze the names and types into a few characters, so a narrow line drops the column
# instead of wrapping it.
ROSTER_TEXT_WIDTH = 90
POSITION_WIDTH = 90
OWNERSHIP_WIDTH = 100

_CODE = "INS"
# Yahoo refreshes insider transactions every day, so four days (a long weekend) is the
# point where the stored insiders are called stale.
_STAMP_DOMAIN = Domain.DAILY
_SYMBOL_CHARS = 16
# The unit of every insider transaction value, whatever the listing's currency.
_VALUE_UNIT = "USD"
_SUMMARY_TITLE = "Insider activity, last six months (shares)"
_POSITION_HEADING = "position"
_OWNERSHIP_HEADING = "own"


@dataclass(frozen=True)
class InsText:
    """The pinned header and the two blocks above the transaction table.

    Attributes:
        header: The header: symbol, name, update stamp with the stale flag and the age;
            the name goes on a second line when it does not fit the first.
        summary: The six-month block: bought, sold, net and total held, or one sentence
            when none is stored.
        roster: The roster table under its rule, or one sentence.
    """

    header: str
    summary: str
    roster: str


@dataclass(frozen=True)
class TransactionsPage:
    """One page of the transaction table.

    Attributes:
        title: The rule that opens the block.
        status: ``showing 1-25 (first 200 of 895)``, or empty when none is loaded.
        table: The column names and one row for each transaction of the page, or the
            sentence that none is stored.
        page: The zero-based page this is, after it was pulled inside the loaded rows.
        pages: How many pages the loaded rows make, at least one.
    """

    title: str
    status: str
    table: str
    page: int
    pages: int


def build_ins_text(
    symbol: str,
    insiders: InsidersView,
    now: dt.datetime,
    name: str | None = None,
    width: int = LINE_WIDTH,
) -> InsText:
    """Lay the header, the six-month summary and the roster out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        insiders: The stored insiders; a figure that is not stored prints ``-``.
        now: The current time the age of the insiders is measured against.
        name: The listing's name, or ``None`` when it has none.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The header and the two blocks. No line is longer than the width unless a figure
        alone is; text that does not fit is cut with an ellipsis.
    """
    line_width = bounded_width(width)
    shown = safe(symbol, _SYMBOL_CHARS)
    return InsText(
        header=header_text(
            _CODE, symbol, name, insiders.updated_at, _STAMP_DOMAIN, now, line_width
        ),
        summary=_summary(insiders.summary, shown, line_width),
        roster=_roster(insiders.roster, shown, line_width),
    )


def transactions_page(
    insiders: InsidersView, page: int, width: int, symbol: str
) -> TransactionsPage:
    """Lay one page of the loaded transactions out as a table.

    Args:
        insiders: The stored insiders; its loaded transactions are paged, newest first.
        page: The zero-based page wanted; one outside the loaded rows is pulled to the
            nearest page that exists.
        width: The width of a line, from ``stored_text.layout_width``.
        symbol: The Yahoo symbol, named in the sentence for no transaction.

    Returns:
        The title, the status text, the table and the page that was drawn.
    """
    line_width = bounded_width(width)
    title = rule("Transactions", line_width)
    loaded = insiders.transactions
    if not loaded:
        sentence = f"no insider transactions stored for {safe(symbol, _SYMBOL_CHARS)}"
        return TransactionsPage(title, "", sentence, 0, 1)
    shown_page = clamp_page(page, len(loaded))
    columns = _transaction_columns(page_slice(loaded, shown_page), line_width)
    return TransactionsPage(
        title=title,
        status=page_status(shown_page, len(loaded), insiders.transactions_total),
        table="\n".join(table_lines(columns, line_width)),
        page=shown_page,
        pages=page_count(len(loaded)),
    )


def _summary(summary: InsiderSummary | None, symbol: str, width: int) -> str:
    title = rule(_SUMMARY_TITLE, width)
    if summary is None:
        return f"{title}\nno six-month summary stored for {symbol}"
    rows = (
        _row("Bought", summary.purchase_shares),
        _row("Sold", summary.sale_shares),
        _row("Net", summary.net_shares),
        _row("Held by all insiders", summary.total_insider_shares),
    )
    return "\n".join([title, *rows])


def _row(label: str, shares: int | None) -> str:
    return f"{label:<{LABEL_WIDTH}}{format_value(shares, UnitKind.COUNT)}"


def _roster(rows: Sequence[RosterRow], symbol: str, width: int) -> str:
    if not rows:
        return f"{rule('Roster', width)}\nno insider roster stored for {symbol}"
    # The loader stops at its cap, keeping the most recently active, so a roster that
    # long may hold more people.
    count = f"latest {len(rows)} shown" if len(rows) >= ROSTER_LIMIT else str(len(rows))
    title = rule(f"Roster ({count})", width)
    return "\n".join([title, *table_lines(_roster_columns(rows, width), width)])


def _roster_columns(rows: Sequence[RosterRow], width: int) -> tuple[Column, ...]:
    last_text = Column(
        "last transaction",
        tuple(row.most_recent_transaction for row in rows),
        flexible=True,
    )
    columns = (
        Column("insider", tuple(row.name for row in rows), flexible=True),
        Column("position", tuple(row.position for row in rows), flexible=True),
        last_text,
        Column("date", tuple(_day(row.latest_transaction_date) for row in rows)),
        Column(
            "held directly (shares)",
            tuple(
                format_value(row.shares_owned_directly, UnitKind.COUNT) for row in rows
            ),
            right=True,
        ),
    )
    if width >= ROSTER_TEXT_WIDTH:
        return columns
    return tuple(column for column in columns if column is not last_text)


def _transaction_columns(
    rows: Sequence[InsiderTransaction], width: int
) -> tuple[Column, ...]:
    columns = (
        Column("date", tuple(_day(row.start_date) for row in rows)),
        Column("insider", tuple(row.insider for row in rows), flexible=True),
        Column(_POSITION_HEADING, tuple(row.position for row in rows), flexible=True),
        Column("type", tuple(row.transaction_type for row in rows), flexible=True),
        Column(
            "shares",
            tuple(format_value(row.shares, UnitKind.COUNT) for row in rows),
            right=True,
        ),
        Column(
            "value",
            tuple(format_value(row.value, UnitKind.MONEY, _VALUE_UNIT) for row in rows),
            right=True,
        ),
        Column(_OWNERSHIP_HEADING, tuple(row.ownership for row in rows), flexible=True),
    )
    dropped = _dropped_headings(width)
    return tuple(column for column in columns if column.heading not in dropped)


def _dropped_headings(width: int) -> tuple[str, ...]:
    if width >= OWNERSHIP_WIDTH:
        return ()
    if width >= POSITION_WIDTH:
        return (_OWNERSHIP_HEADING,)
    return (_POSITION_HEADING, _OWNERSHIP_HEADING)


def _day(day: dt.date | None) -> str:
    return NO_VALUE if day is None else day.isoformat()
