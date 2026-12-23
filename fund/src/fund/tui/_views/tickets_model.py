"""The text of the TICKETS screen: a portfolio's paper tickets and one of them in full.

:func:`build_ticket_list` spells the header, which says what currency the money is in,
and one line for each listed ticket. :func:`build_ticket_detail` spells one ticket: its
lines, the note about sold-out names, the drift and narrative of the journal and, for
every scrolled line, the ticker it leads to. Money is in the base currency, grouped with
two decimals; a close and an effective price are in the listing's own unit (``GBp`` is
pence). A figure that is not stored prints ``-``.

A table that is too wide leaves whole columns out, in a fixed order, instead of cutting
a figure. Text that came from the database passes through ``instrument_text.safe`` or
its likes; Rich markup stays literal and the widget layer draws the lines with markup
off.

This module imports only the standard library, ``fund.pricing``,
``fund.observe_tickets`` and the pure instrument modules, never Textual.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.observe_tickets import JournalMatch
from fund.pricing import DUST_WEIGHT
from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_text import safe
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    rule,
    table_lines,
    wrap_text,
)

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from fund.observe_tickets import (
        DriftRow,
        Ticket,
        TicketBook,
        TicketLineRow,
    )

__all__ = [
    "TicketDetailText",
    "TicketListText",
    "build_ticket_detail",
    "build_ticket_list",
    "followed_selection",
]

_SEPARATOR = "  "
_SYMBOL_CHARS = 16
_STATUS_CHARS = 12
_CURRENCY_CHARS = 8
# The bound a long article body is cut at on the news screens.
_NARRATIVE_CHARS = 20_000
_MONEY_DECIMALS = 2
# The columns a narrow line leaves out, the first one first.
_LIST_DROP_ORDER = ("slippage", "commission")
_LINE_DROP_ORDER = ("slippage", "commission", "effective", "shares", "close")
_EXIT_NOTE = "exited names have no stored line; their costs are in the totals"
_NO_LINES_NOTE = "no lines stored for this ticket"
_OTHER_TICKET_NOTE = "the journal for this bar records a different ticket"
_NO_ENTRY_NOTE = "no journal entry for this bar"


@dataclass(frozen=True)
class TicketListText:
    """The lines of the list of tickets.

    Attributes:
        header: How many tickets are listed and the currency of their money.
        rows: The table: the heading line, then one line for each listed ticket in the
            order stored.
    """

    header: str
    rows: tuple[str, ...]


@dataclass(frozen=True)
class TicketDetailText:
    """The lines of one ticket.

    Attributes:
        title: The ticket's place in the list, its bar, fill bar and slippage rate.
        rows: The pinned heading, which is empty, then every scrolled line: the column
            names of the lines table, the ticket's lines, the notes, the drift table and
            the narrative.
        tickers: For each scrolled line, the ticker it leads to, as stored, or ``None``
            for a line that leads nowhere.
    """

    title: str
    rows: tuple[str, ...]
    tickers: tuple[str | None, ...]


def build_ticket_list(book: TicketBook, width: int) -> TicketListText:
    """Lay the header and the table of tickets out as text lines.

    Args:
        book: The portfolio's tickets; it must hold at least one.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The lines. The table is laid out one row cursor narrower than the width.
    """
    table_width = bounded_width(width) - CURSOR_WIDTH
    columns = _list_columns(book.tickets)
    return TicketListText(
        header=_list_header(book),
        rows=_fitted(columns, _LIST_DROP_ORDER, table_width),
    )


def build_ticket_detail(book: TicketBook, at: int, width: int) -> TicketDetailText:
    """Lay one ticket of the list out as text lines.

    Args:
        book: The portfolio's tickets.
        at: The zero-based place of the ticket in ``book.tickets``.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.

    Returns:
        The lines, one row cursor narrower than the width. A drift row whose every
        figure is zero is left out.

    Raises:
        IndexError: ``at`` is not the place of a ticket.
    """
    ticket = book.tickets[at]
    table_width = bounded_width(width) - CURSOR_WIDTH
    heading, *lines = _fitted(_line_columns(ticket.rows), _LINE_DROP_ORDER, table_width)
    body = [
        (heading, None),
        *zip(lines, (row.ticker for row in ticket.rows), strict=True),
        *_line_notes(ticket.rows, table_width),
        *_journal_block(ticket, table_width),
        *_narrative_block(ticket.narrative, table_width),
    ]
    texts, tickers = zip(*body, strict=True)
    # Nothing is pinned: the column names would stay over the drift figures once the
    # drift table's own names had scrolled out.
    return TicketDetailText(_title(book, at), ("", *texts), tickers)


def followed_selection(
    before: TicketBook | None, after: TicketBook, opened: int, place: int
) -> tuple[int, int]:
    """Find the open ticket and the row cursor again in a newer read.

    Args:
        before: The read on screen, or ``None`` for none.
        after: The read that replaces it.
        opened: The place of the open ticket in ``before.tickets``.
        place: The cursor's place: a ticket of the list, or past the list a line of the
            open ticket that leads to a ticker.

    Returns:
        The open ticket and the cursor in ``after``. Someone on the newest ticket stays
        on the newest one; a chosen older ticket stays open, with the cursor on the
        same ticket or line. The newest one when the open ticket is not listed any more.
    """
    if before is None or not before.tickets or (opened == 0 and place == 0):
        return 0, 0
    listed = [_identity(ticket) for ticket in after.tickets]
    open_ticket = _identity(before.tickets[opened])
    if open_ticket not in listed:
        return 0, 0
    moved = listed.index(open_ticket)
    if place >= len(before.tickets):
        return moved, place - len(before.tickets) + len(listed)
    under = _identity(before.tickets[place])
    return moved, listed.index(under) if under in listed else moved


def _identity(ticket: Ticket) -> tuple[dt.date, dt.date, tuple[TicketLineRow, ...]]:
    # The read gives no id. A stored ticket's lines never change, while what the
    # journal says of it can arrive after it.
    return ticket.asof, ticket.fill_date, ticket.rows


def _list_header(book: TicketBook) -> str:
    listed = len(book.tickets)
    if book.total > listed:
        count = f"newest {listed} of {book.total} paper tickets"
    else:
        noun = "ticket" if listed == 1 else "tickets"
        count = f"{listed} paper {noun}, newest first"
    money = "money: currency not stored"
    if book.base_currency is not None:
        label = one_line(currency_label(book.base_currency), _CURRENCY_CHARS)
        money = f"money in {label}"
    return _SEPARATOR.join(("TICKETS", count, money))


def _list_columns(tickets: Sequence[Ticket]) -> tuple[Column, ...]:
    lines = [sum(not row.exited for row in each.rows) for each in tickets]
    return (
        Column("bar", tuple(each.asof.isoformat() for each in tickets)),
        Column("fill date", tuple(each.fill_date.isoformat() for each in tickets)),
        Column(
            "status", tuple(one_line(each.status, _STATUS_CHARS) for each in tickets)
        ),
        Column("lines", tuple(str(count) for count in lines), right=True),
        _amounts("notional", [each.notional for each in tickets]),
        _amounts("commission", [each.commission for each in tickets]),
        _amounts("slippage", [each.slippage_cost for each in tickets]),
    )


def _line_columns(rows: Sequence[TicketLineRow]) -> tuple[Column, ...]:
    weights = tuple(format_value(row.weight, UnitKind.PERCENT) for row in rows)
    closes = tuple(_price(row.close_price, row.currency) for row in rows)
    effectives = tuple(_price(row.effective_price, row.currency) for row in rows)
    return (
        Column("ticker", tuple(one_line(row.ticker, _SYMBOL_CHARS) for row in rows)),
        Column("weight", weights, right=True),
        _amounts("value", [row.position_value for row in rows]),
        Column("trade", tuple(_trade(row) for row in rows), right=True),
        _amounts("shares", [row.shares for row in rows]),
        Column("close", closes, right=True),
        Column("effective", effectives, right=True),
        _amounts("commission", [row.commission for row in rows]),
        _amounts("slippage", [row.slippage_cost for row in rows]),
    )


def _amounts(heading: str, values: Sequence[float | None]) -> Column:
    return Column(heading, tuple(_amount(value) for value in values), right=True)


def _amount(value: float | None) -> str:
    # Not scaled to K or M: a ticket's money is read to the cent.
    if value is None or not math.isfinite(value):
        return NO_VALUE
    return f"{value:,.{_MONEY_DECIMALS}f}"


def _price(value: float | None, currency: str | None) -> str:
    return format_value(value, UnitKind.PER_SHARE, currency_label(currency))


def _trade(row: TicketLineRow) -> str:
    # Rounded first, so a residue of float arithmetic is not called a buy or a sell.
    amount = round(row.traded_amount, _MONEY_DECIMALS)
    if row.exited:
        side = "exited"
    elif amount > 0:
        side = "buy"
    elif amount < 0:
        side = "sell"
    else:
        return f"held {_amount(0.0)}"
    return f"{side} {amount:+,.{_MONEY_DECIMALS}f}"


def _fitted(
    columns: tuple[Column, ...], drop_order: Sequence[str], width: int
) -> tuple[str, ...]:
    lines = table_lines(columns, width)
    for heading in drop_order:
        if max(map(len, lines)) <= width:
            break
        columns = tuple(column for column in columns if column.heading != heading)
        lines = table_lines(columns, width)
    return lines


def _title(book: TicketBook, at: int) -> str:
    ticket = book.tickets[at]
    rate = NO_VALUE if ticket.slippage_bps is None else f"{ticket.slippage_bps:g} bp"
    return _SEPARATOR.join(
        (
            f"ticket {at + 1} of {len(book.tickets)}",
            f"bar {ticket.asof.isoformat()}",
            f"filled {ticket.fill_date.isoformat()}",
            f"slippage rate {rate}",
        )
    )


def _prose(text: str, width: int) -> list[tuple[str, None]]:
    return [(line, None) for line in wrap_text(text, width)]


def _line_notes(rows: Sequence[TicketLineRow], width: int) -> list[tuple[str, None]]:
    if not rows:
        return _prose(_NO_LINES_NOTE, width)
    if any(row.exited for row in rows):
        return _prose(_EXIT_NOTE, width)
    return []


def _journal_block(ticket: Ticket, width: int) -> list[tuple[str, str | None]]:
    if ticket.journal is JournalMatch.OTHER_TICKET:
        return [*_prose(_OTHER_TICKET_NOTE, width)]
    if ticket.journal is JournalMatch.NONE:
        return [*_prose(_NO_ENTRY_NOTE, width)]
    moves = [move for move in ticket.drift if _moves_weight(move)]
    if not moves:
        return []
    heading, *lines = table_lines(_drift_columns(moves), width)
    return [
        (rule("drift", width), None),
        (heading, None),
        *zip(lines, (move.ticker for move in moves), strict=True),
    ]


def _moves_weight(move: DriftRow) -> bool:
    # A zero-weight or dust name is kept in the journal and would be a row of zeros.
    figures = (move.prior, move.target, move.delta)
    return any(abs(figure) > DUST_WEIGHT for figure in figures)


def _drift_columns(moves: Sequence[DriftRow]) -> tuple[Column, ...]:
    tickers = tuple(one_line(move.ticker, _SYMBOL_CHARS) for move in moves)
    priors = tuple(format_value(move.prior, UnitKind.PERCENT) for move in moves)
    targets = tuple(format_value(move.target, UnitKind.PERCENT) for move in moves)
    return (
        Column("ticker", tickers),
        Column("prior", priors, right=True),
        Column("target", targets, right=True),
        Column("change", tuple(f"{move.delta:+.1%}" for move in moves), right=True),
    )


def _narrative_block(narrative: str | None, width: int) -> list[tuple[str, None]]:
    if narrative is None:
        return []
    text = safe(narrative, _NARRATIVE_CHARS)
    return [(rule("narrative", width), None), *_prose(text, width)]
