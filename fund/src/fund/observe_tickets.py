"""``fund.observe`` read for the TICKETS screen: a portfolio's paper tickets.

:func:`ticket_book` reads the stored tickets of one portfolio, newest first, and turns
each into what the screen shows: a row for every name held after the ticket with the
money it traded, a row for every name the ticket sold out, and the drift and narrative
the journal keeps for that bar. A ticket line is stored for the names held only, so a
sold-out name is found by comparing the ticket with the one before it. Everything is in
the portfolio's base currency except the close and effective price of a line, which are
in the listing's quote unit. The read never writes and never commits.

The module is re-exported by :mod:`fund.observe`. It imports only the standard library
and :mod:`fund.pricing` at module load; every repository is imported inside the function
bodies, so ``import fund.observe`` stays free of the database layer.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from fund.pricing import DUST_WEIGHT

if TYPE_CHECKING:
    from portopt_db.models import PaperOrder, PortfolioJournal

TICKET_LIMIT = 100


class JournalMatch(str, Enum):
    """Whether the journal entry of a ticket's bar records that ticket.

    A bar can hold several tickets and keeps one journal entry, so the entry belongs
    to the ticket whose target weights it carries.
    """

    MATCHED = "matched"
    OTHER_TICKET = "other_ticket"
    NONE = "none"


@dataclass(frozen=True)
class TicketLineRow:
    """One name of a ticket: the position after it and what the ticket traded.

    Attributes:
        ticker: The name's Yahoo symbol.
        weight: The fraction of the notional held after the ticket.
        position_value: That weight in money, in the base currency.
        traded_amount: The money traded in the base currency, positive for a buy,
            negative for a sell and zero for a name left as it was.
        shares: Shares held after the ticket; ``None`` for an exit and for a line
            stored without a close in the base currency.
        close_price: The close the line filled at, in ``currency``.
        effective_price: That close with slippage, in ``currency``.
        commission: The commission of the trade, in the base currency.
        slippage_cost: The slippage of the trade, in the base currency.
        currency: The listing's quote unit (``GBp`` is pence); ``None`` when the line
            does not carry it.
        exited: ``True`` for a name of the previous ticket that this one sold out. No
            line is stored for it, so only the traded amount is known; its costs are
            in the ticket's totals.
    """

    ticker: str
    weight: float
    position_value: float
    traded_amount: float
    shares: float | None
    close_price: float | None
    effective_price: float | None
    commission: float | None
    slippage_cost: float | None
    currency: str | None
    exited: bool = False


@dataclass(frozen=True)
class DriftRow:
    """How far one name's weight moved at a rebalance.

    Attributes:
        ticker: The name's Yahoo symbol.
        prior: The fraction held before.
        target: The fraction asked for.
        delta: ``target`` less ``prior``.
    """

    ticker: str
    prior: float
    target: float
    delta: float


@dataclass(frozen=True)
class Ticket:
    """One paper ticket with its lines and what the journal says of it.

    Attributes:
        asof: The decision bar.
        fill_date: The ticket's fill bar.
        status: The ticket's stored status.
        notional: The book the weights were sized against, in the base currency.
        commission: The commission of every trade, exits included.
        slippage_cost: The slippage of every trade, exits included.
        slippage_bps: The slippage rate in basis points; ``None`` when no line
            carries it.
        rows: The lines in stored order, then the sold-out names by ticker.
        journal: Whether the journal entry of the bar records this ticket.
        drift: The entry's drift by ticker; empty unless ``journal`` is ``MATCHED``.
        narrative: The entry's narrative; ``None`` unless ``journal`` is ``MATCHED``
            and the entry has one.
    """

    asof: dt.date
    fill_date: dt.date
    status: str
    notional: float
    commission: float
    slippage_cost: float
    slippage_bps: float | None
    rows: tuple[TicketLineRow, ...]
    journal: JournalMatch
    drift: tuple[DriftRow, ...]
    narrative: str | None


@dataclass(frozen=True)
class TicketBook:
    """The paper tickets of one portfolio.

    Attributes:
        base_currency: The currency of the portfolio's mandate, which the tickets'
            money is in; ``None`` for a portfolio without a mandate.
        tickets: The newest tickets, last stored first, at most ``TICKET_LIMIT``.
        total: How many tickets the portfolio has, listed or not.
    """

    base_currency: str | None
    tickets: tuple[Ticket, ...]
    total: int


def ticket_book(session: Any, portfolio_id: uuid.UUID) -> TicketBook:
    """Read the paper tickets of one portfolio, for the TICKETS screen.

    Each listed ticket is compared with the previous one, which is the newest by
    decision bar, then fill bar, then creation time among those stored before it for
    the same bar or an earlier one. A name the previous ticket held above the dust
    weight and this one has no line for gets an ``exited`` row.

    Args:
        session: An injected sync ``portopt_db`` session; not owned here.
        portfolio_id: The portfolio whose tickets to read.

    Returns:
        The book; empty, with a total of zero, for a portfolio without a ticket.

    Raises:
        sqlalchemy.exc.DBAPIError: The database failed a read.
    """
    from fund.audit.mandate_repository import MandateRepository
    from fund.audit.orders_repository import OrderRepository

    # Every ticket is read: the oldest one listed is compared with one that is not.
    orders = OrderRepository(session).list_for_portfolio(portfolio_id)
    listed = orders[:TICKET_LIMIT]
    entries = _journal_by_bar(session, portfolio_id, listed)
    mandate = MandateRepository(session).get(portfolio_id)
    return TicketBook(
        base_currency=None if mandate is None else mandate.base_currency,
        tickets=tuple(
            _ticket(order, _previous_ticket(order, orders), entries.get(order.asof))
            for order in listed
        ),
        total=len(orders),
    )


def _journal_by_bar(
    session: Any, portfolio_id: uuid.UUID, listed: Sequence[PaperOrder]
) -> dict[dt.date, PortfolioJournal]:
    if not listed:
        return {}
    from portopt_db.repositories.orders.portfolio_journal_repository import (
        PortfolioJournalRepository,
    )

    entries = PortfolioJournalRepository(session).list_for_portfolio(
        portfolio_id, since=min(order.asof for order in listed)
    )
    return {entry.as_of: entry for entry in entries}


def _previous_ticket(
    order: PaperOrder, orders: Sequence[PaperOrder]
) -> PaperOrder | None:
    earlier = (
        each
        for each in orders
        if each.asof <= order.asof and each.created_at < order.created_at
    )
    # The order `OrderRepository.latest_on_or_before` gives pricing, so an exit
    # shown here is one the ticket was charged for.
    return max(
        earlier,
        key=lambda each: (each.asof, each.fill_date, each.created_at),
        default=None,
    )


def _ticket(
    order: PaperOrder,
    previous: PaperOrder | None,
    entry: PortfolioJournal | None,
) -> Ticket:
    match = _journal_match(order, entry)
    matching = entry if match is JournalMatch.MATCHED else None
    return Ticket(
        asof=order.asof,
        fill_date=order.fill_date,
        status=order.status,
        notional=order.notional,
        commission=order.total_commission,
        slippage_cost=order.total_slippage_cost,
        slippage_bps=_slippage_bps(order.lines),
        rows=(*map(_held_row, order.lines), *_exited_rows(order, previous)),
        journal=match,
        drift=() if matching is None else _drift_rows(matching.drift),
        narrative=None if matching is None else matching.narrative or None,
    )


def _journal_match(order: PaperOrder, entry: PortfolioJournal | None) -> JournalMatch:
    if entry is None:
        return JournalMatch.NONE
    if entry.allocation == order.weights:
        return JournalMatch.MATCHED
    return JournalMatch.OTHER_TICKET


def _slippage_bps(lines: Sequence[Mapping[str, Any]]) -> float | None:
    # One rate prices every line of a ticket.
    return next(
        (line["slippage_bps"] for line in lines if "slippage_bps" in line), None
    )


def _held_row(line: Mapping[str, Any]) -> TicketLineRow:
    # A line without a base-currency close divided a base amount by the listing's own
    # quote, so its stored share count is not a number of shares.
    priced_in_base = line.get("fill_price_base") is not None
    return TicketLineRow(
        ticker=line["ticker"],
        weight=line["weight"],
        position_value=line["notional"],
        # A line stored before turnover pricing was charged on its whole value.
        traded_amount=line.get("traded_notional", line["notional"]),
        shares=line.get("shares") if priced_in_base else None,
        close_price=line.get("fill_price"),
        effective_price=line.get("effective_price"),
        commission=line.get("commission"),
        slippage_cost=line.get("slippage_cost"),
        currency=line.get("currency"),
    )


def _exited_rows(order: PaperOrder, previous: PaperOrder | None) -> list[TicketLineRow]:
    if previous is None:
        return []
    held = {line["ticker"] for line in order.lines}
    return [
        _exited_row(ticker, -weight * order.notional)
        for ticker, weight in sorted(previous.weights.items())
        if abs(weight) > DUST_WEIGHT and ticker not in held
    ]


def _exited_row(ticker: str, traded_amount: float) -> TicketLineRow:
    return TicketLineRow(
        ticker=ticker,
        weight=0.0,
        position_value=0.0,
        traded_amount=traded_amount,
        shares=None,
        close_price=None,
        effective_price=None,
        commission=None,
        slippage_cost=None,
        currency=None,
        exited=True,
    )


def _drift_rows(drift: Mapping[str, Any] | None) -> tuple[DriftRow, ...]:
    # The database keeps no key order for a JSON object.
    return tuple(
        DriftRow(ticker, move["prior"], move["target"], move["delta"])
        for ticker, move in sorted((drift or {}).items())
    )


__all__ = [
    "TICKET_LIMIT",
    "DriftRow",
    "JournalMatch",
    "Ticket",
    "TicketBook",
    "TicketLineRow",
    "ticket_book",
]
