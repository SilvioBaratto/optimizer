"""Tests for ``observe.ticket_book``, the read behind the TICKETS screen.

The tickets are priced with ``price_ticket`` and the journal rows written with the
approval path's own writer, so the lines, totals and drift read here have the shape a
real approval stores. Creation times are set by hand, because the order of the tickets
and the choice of each one's predecessor turn on them.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import uuid
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from portopt_db.models import Exchange, Instrument, PaperOrder
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from fund import observe
from fund.agents.graph_journal import _write_portfolio_journal
from fund.audit.mandate_repository import MandateRepository
from fund.audit.orders_repository import weights_hash
from fund.execution import OrderRequest, PaperVenue
from fund.pricing import (
    BPS_PER_UNIT,
    CostModel,
    FillQuote,
    held_weights,
    price_ticket,
)
from fund.schemas.mandate import PortfolioMandate, RunTriggers

# Letter-bearing ids: an all-digit hex id is stored as REAL by the SQLite test engine.
_PID = uuid.UUID("cccc1111-2222-3333-4444-555566667777")
_OTHER = uuid.UUID("dddd1111-2222-3333-4444-555566667777")
_NOTIONAL = 100_000.0
_COSTS = CostModel(slippage_bps=10.0, commission_bps=5.0)
_BAR = date(2026, 12, 1)
_NEXT_BAR = date(2026, 12, 8)
_THIRD_BAR = date(2026, 12, 15)
_FILL_DAY = date(2026, 12, 2)
# A pence listing of a book kept in pounds.
_QUOTE = FillQuote(date=_FILL_DAY, price=200.0, base_price=2.0, unit="GBp")


def _at(day: int, hour: int = 9) -> datetime:
    return datetime(2026, 12, day, hour, tzinfo=UTC)


def _store(
    session: Session,
    weights: dict[str, float],
    lines: list[dict[str, Any]],
    *,
    created_at: datetime,
    asof: date = _BAR,
    portfolio_id: uuid.UUID = _PID,
    commission: float = 0.0,
    slippage_cost: float = 0.0,
    fill_date: date = _FILL_DAY,
) -> PaperOrder:
    order = PaperOrder(
        portfolio_id=portfolio_id,
        asof=asof,
        weights_hash=weights_hash(weights),
        weights=weights,
        fill_date=fill_date,
        lines=lines,
        notional=_NOTIONAL,
        total_commission=commission,
        total_slippage_cost=slippage_cost,
        created_at=created_at,
    )
    session.add(order)
    session.flush()
    return order


def _place(
    session: Session,
    weights: dict[str, float],
    *,
    created_at: datetime,
    prior: dict[str, float] | None = None,
    asof: date = _BAR,
    portfolio_id: uuid.UUID = _PID,
    fill_date: date = _FILL_DAY,
) -> PaperOrder:
    """Store the ticket that pricing gives for a move from ``prior`` to ``weights``."""
    held = held_weights(weights)
    priced = price_ticket(
        held, prior or {}, dict.fromkeys(held, _QUOTE), _NOTIONAL, _COSTS
    )
    return _store(
        session,
        weights,
        [dict(line) for line in priced.lines],
        created_at=created_at,
        asof=asof,
        portfolio_id=portfolio_id,
        commission=priced.total_commission,
        slippage_cost=priced.total_slippage_cost,
        fill_date=fill_date,
    )


def _journal(
    session: Session,
    weights: dict[str, float],
    *,
    prior: dict[str, float],
    asof: date = _BAR,
) -> None:
    _write_portfolio_journal(
        session,
        run_id=uuid.uuid4(),
        portfolio_id=_PID,
        asof=asof,
        weights=weights,
        order_lines=None,
        prior_weights=prior,
    )


def _exited(ticket: observe.Ticket) -> list[str]:
    return [row.ticker for row in ticket.rows if row.exited]


# --- the book ------------------------------------------------------------------------


def test_a_portfolio_without_tickets_has_an_empty_book(db_session: Session) -> None:
    book = observe.ticket_book(db_session, _PID)

    assert book == observe.TicketBook(base_currency=None, tickets=(), total=0)


def test_the_tickets_come_newest_stored_first_with_their_totals(
    db_session: Session,
) -> None:
    _place(db_session, {"AAA": 1.0}, asof=_NEXT_BAR, created_at=_at(8))
    _place(db_session, {"BBB": 1.0}, asof=_BAR, created_at=_at(9))

    book = observe.ticket_book(db_session, _PID)

    assert book.total == 2
    assert [ticket.asof for ticket in book.tickets] == [_BAR, _NEXT_BAR]
    newest = book.tickets[0]
    assert (newest.fill_date, newest.status, newest.notional) == (
        _FILL_DAY,
        "filled",
        _NOTIONAL,
    )
    assert (newest.commission, newest.slippage_cost) == pytest.approx((50.0, 100.0))
    assert newest.slippage_bps == 10.0


def test_a_line_carries_the_position_and_the_trade(db_session: Session) -> None:
    first = {"AAA": 1.0}
    _place(db_session, first, created_at=_at(1))
    _place(
        db_session,
        {"AAA": 0.6, "BBB": 0.4},
        prior=first,
        asof=_NEXT_BAR,
        created_at=_at(8),
    )

    trimmed = observe.ticket_book(db_session, _PID).tickets[0].rows[0]

    assert (trimmed.ticker, trimmed.currency, trimmed.exited) == ("AAA", "GBp", False)
    assert (trimmed.weight, trimmed.position_value) == (0.6, 60_000.0)
    assert trimmed.traded_amount == pytest.approx(-40_000.0)
    assert (trimmed.close_price, trimmed.effective_price) == pytest.approx(
        (200.0, 199.8)
    )
    assert (trimmed.commission, trimmed.slippage_cost) == pytest.approx((20.0, 40.0))
    # 100,000 at the close, less 40,000 sold at 2.00 minus ten basis points.
    assert trimmed.shares == pytest.approx(100_000 / 2.0 - 40_000 / 1.998)


def test_another_portfolios_tickets_are_left_out(db_session: Session) -> None:
    _place(db_session, {"AAA": 1.0}, created_at=_at(1), portfolio_id=_OTHER)

    assert observe.ticket_book(db_session, _PID).total == 0


def test_only_the_newest_tickets_are_listed_and_all_are_counted(
    db_session: Session,
) -> None:
    start = date(2026, 1, 1)
    prior: dict[str, float] = {}
    for number in range(observe.TICKET_LIMIT + 1):
        day = start + timedelta(days=number)
        stored_at = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=number)
        weights = {"OLD": 1.0} if number == 0 else {"AAA": 1.0}
        _place(db_session, weights, prior=prior, asof=day, created_at=stored_at)
        prior = weights

    book = observe.ticket_book(db_session, _PID)

    assert (len(book.tickets), book.total) == (
        observe.TICKET_LIMIT,
        observe.TICKET_LIMIT + 1,
    )
    # The oldest listed ticket is still compared with the one that is cut off.
    assert _exited(book.tickets[-1]) == ["OLD"]


# --- the names sold out --------------------------------------------------------------


def test_a_sold_out_name_gets_an_exited_row(db_session: Session) -> None:
    first = {"AAA": 0.75, "BBB": 0.25}
    _place(db_session, first, created_at=_at(1))
    _place(
        db_session,
        {"AAA": 1.0, "BBB": 0.0},
        prior=first,
        asof=_NEXT_BAR,
        created_at=_at(8),
    )

    ticket = observe.ticket_book(db_session, _PID).tickets[0]

    held, row = ticket.rows
    assert (held.ticker, held.exited) == ("AAA", False)
    assert row.ticker == "BBB"
    assert row.exited and row.traded_amount == -0.25 * _NOTIONAL
    assert (row.weight, row.position_value) == (0.0, 0.0)
    assert (row.shares, row.close_price, row.effective_price) == (None, None, None)
    assert (row.commission, row.slippage_cost, row.currency) == (None, None, None)
    # The rows account for exactly the trades the ticket was charged for.
    traded = sum(abs(each.traded_amount) for each in ticket.rows)
    assert ticket.commission == pytest.approx(
        traded * _COSTS.commission_bps / BPS_PER_UNIT
    )


def test_the_first_ticket_has_no_exits(db_session: Session) -> None:
    _place(db_session, {"AAA": 1.0, "BBB": 0.0}, created_at=_at(1))

    ticket = observe.ticket_book(db_session, _PID).tickets[0]

    assert [(row.ticker, row.exited) for row in ticket.rows] == [("AAA", False)]


def test_a_dust_weight_in_the_previous_ticket_is_no_exit(db_session: Session) -> None:
    first = {"AAA": 1.0, "BBB": 1e-9}
    _place(db_session, first, created_at=_at(1))
    _place(db_session, {"AAA": 1.0}, prior=first, asof=_NEXT_BAR, created_at=_at(8))

    assert _exited(observe.ticket_book(db_session, _PID).tickets[0]) == []


def test_the_previous_ticket_is_of_the_newest_bar_not_the_newest_stored(
    db_session: Session,
) -> None:
    first, second = {"AAA": 1.0}, {"BBB": 1.0}
    _place(db_session, first, asof=_BAR, created_at=_at(2))
    _place(db_session, second, prior=first, asof=_NEXT_BAR, created_at=_at(3))
    _place(db_session, {"CCC": 1.0}, prior=first, asof=_BAR, created_at=_at(4))
    _place(db_session, {"DDD": 1.0}, prior=second, asof=_THIRD_BAR, created_at=_at(5))

    third_bar, rerun, *_ = observe.ticket_book(db_session, _PID).tickets

    assert _exited(third_bar) == ["BBB"]
    # A ticket of a later bar is no predecessor, although it was stored before.
    assert _exited(rerun) == ["AAA"]


def test_on_one_bar_the_previous_ticket_is_the_one_filled_last(
    db_session: Session,
) -> None:
    first = {"AAA": 1.0}
    _place(db_session, first, created_at=_at(2), fill_date=date(2026, 12, 3))
    _place(db_session, {"BBB": 1.0}, prior=first, created_at=_at(3))
    _place(db_session, {"CCC": 1.0}, prior=first, asof=_NEXT_BAR, created_at=_at(4))

    newest, *_ = observe.ticket_book(db_session, _PID).tickets

    # Both predecessors give the same trades, so the order pricing uses decides.
    assert _exited(newest) == ["AAA"]


def test_a_ticket_stored_afterwards_is_no_predecessor(db_session: Session) -> None:
    first = {"AAA": 1.0}
    _place(db_session, first, created_at=_at(1, 9))
    _place(db_session, {"BBB": 1.0}, prior=first, created_at=_at(1, 10))

    later, earlier = observe.ticket_book(db_session, _PID).tickets

    assert (_exited(later), _exited(earlier)) == (["AAA"], [])


def test_a_ticket_approved_again_keeps_the_exits_each_was_charged_for(
    db_session: Session,
) -> None:
    venue = PaperVenue(lambda *_: {"AAA": _QUOTE, "BBB": _QUOTE})
    first = OrderRequest(_PID, _BAR, {"AAA": 1.0}, "GBP", _COSTS, _NOTIONAL)
    second = replace(first, weights={"BBB": 1.0})
    for day, request in enumerate((first, second), start=1):
        venue.place(db_session, request)
        stored = select(PaperOrder).where(
            PaperOrder.weights_hash == weights_hash(request.weights)
        )
        db_session.execute(stored).scalar_one().created_at = datetime(
            2020, 1, day, tzinfo=UTC
        )
        db_session.flush()
    # Approving the first weights again hands back that ticket, stamped newest.
    venue.place(db_session, first)
    db_session.expire_all()

    replayed, other = observe.ticket_book(db_session, _PID).tickets

    assert replayed.rows[0].ticker == "AAA"
    assert (_exited(replayed), _exited(other)) == ([], ["AAA"])


# --- the journal ---------------------------------------------------------------------


def test_two_tickets_on_a_bar_only_the_matching_one_gets_drift(
    db_session: Session,
) -> None:
    chosen = {"BBB": 0.25, "AAA": 0.75}
    _place(db_session, {"AAA": 1.0}, created_at=_at(1, 9))
    _place(db_session, chosen, created_at=_at(1, 10))
    _journal(db_session, chosen, prior={"AAA": 1.0})

    matching, other = observe.ticket_book(db_session, _PID).tickets

    assert matching.journal is observe.JournalMatch.MATCHED
    assert matching.drift == (
        observe.DriftRow("AAA", prior=1.0, target=0.75, delta=-0.25),
        observe.DriftRow("BBB", prior=0.0, target=0.25, delta=0.25),
    )
    assert matching.narrative is not None
    assert matching.narrative.startswith("Rebalance approved for 2026-12-01")
    assert other.journal is observe.JournalMatch.OTHER_TICKET
    assert (other.drift, other.narrative) == ((), None)


def test_a_bar_without_a_journal_entry_has_neither_drift_nor_narrative(
    db_session: Session,
) -> None:
    _place(db_session, {"AAA": 1.0}, created_at=_at(1))
    _journal(db_session, {"AAA": 1.0}, prior={}, asof=_NEXT_BAR)

    ticket = observe.ticket_book(db_session, _PID).tickets[0]

    assert (ticket.journal, ticket.drift, ticket.narrative) == (
        observe.JournalMatch.NONE,
        (),
        None,
    )


# --- lines stored earlier, and the currency ------------------------------------------


def test_a_line_without_base_price_has_no_shares(db_session: Session) -> None:
    line = {
        "ticker": "AAA",
        "weight": 1.0,
        "fill_date": "2026-12-02",
        "fill_price": 2500.0,
        "effective_price": 2502.5,
        "slippage_bps": 10.0,
        "notional": _NOTIONAL,
        "shares": 40.0,
        "commission": 50.0,
        "slippage_cost": 100.0,
    }
    _store(db_session, {"AAA": 1.0}, [line], created_at=_at(1))

    row = observe.ticket_book(db_session, _PID).tickets[0].rows[0]

    assert (row.shares, row.currency) == (None, None)
    # Such a ticket was charged on the whole value of the line.
    assert row.traded_amount == _NOTIONAL
    assert (row.close_price, row.effective_price) == (2500.0, 2502.5)


def test_the_money_is_in_the_mandates_base_currency(db_session: Session) -> None:
    MandateRepository(db_session).upsert(
        PortfolioMandate(
            portfolio_id=str(_PID),
            capital=Decimal("100000"),
            base_currency="GBP",
            drift_l1_threshold=0.1,
            triggers=RunTriggers(cron=True, drift=False),
        )
    )
    _place(db_session, {"AAA": 1.0}, created_at=_at(1))

    assert observe.ticket_book(db_session, _PID).base_currency == "GBP"


def test_no_mandate_means_no_currency(db_session: Session) -> None:
    _place(db_session, {"AAA": 1.0}, created_at=_at(1))

    assert observe.ticket_book(db_session, _PID).base_currency is None


# --- the tickers no listing carries --------------------------------------------------


def _list_instrument(
    session: Session, symbol: str, *, delisted_at: date | None = None
) -> None:
    exchange = Exchange(name=f"EX-{symbol}")
    session.add(
        Instrument(
            ticker=symbol,
            short_name=symbol,
            exchange=exchange,
            yfinance_ticker=symbol,
            delisted_at=delisted_at,
        )
    )
    session.flush()


def test_a_ticker_without_a_listing_is_told_apart(db_session: Session) -> None:
    _list_instrument(db_session, "AAA")
    _list_instrument(db_session, "GONE", delisted_at=date(2026, 6, 30))
    weights = {"AAA": 0.5, "GONE": 0.25, "BBB": 0.25}
    _place(db_session, weights, created_at=_at(1))
    # OLD is on no line, only in the drift the journal keeps for the bar.
    _journal(db_session, weights, prior={"OLD": 1.0})

    book = observe.ticket_book(db_session, _PID)

    assert book.unlisted == {"BBB", "OLD"}


def test_the_universe_is_asked_once_for_every_ticket(db_session: Session) -> None:
    _place(db_session, {"AAA": 1.0}, created_at=_at(1))
    _place(db_session, {"BBB": 1.0}, asof=_NEXT_BAR, created_at=_at(8))
    statements: list[str] = []

    def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
        statements.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        observe.ticket_book(db_session, _PID)
    finally:
        event.remove(bind, "before_cursor_execute", record)

    assert len([each for each in statements if "FROM instruments" in each]) == 1


# --- what the read may do ------------------------------------------------------------


def test_the_read_writes_nothing(db_session: Session) -> None:
    _place(db_session, {"AAA": 1.0}, created_at=_at(1))
    _journal(db_session, {"AAA": 1.0}, prior={})
    statements: list[str] = []

    def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
        statements.append(statement)

    bind = db_session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        observe.ticket_book(db_session, _PID)
    finally:
        event.remove(bind, "before_cursor_execute", record)

    assert statements
    assert {statement.split()[0] for statement in statements} == {"SELECT"}


def test_importing_the_ticket_reads_loads_no_database_layer() -> None:
    code = textwrap.dedent(
        """
        import sys
        import fund.observe_tickets
        print(" ".join(sys.modules))
        """
    )
    # Fixed argv and our own interpreter; nothing external reaches them.
    probe = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    loaded = set(probe.stdout.split())

    assert not {"sqlalchemy", "portopt_db", "fund.audit"} & loaded


def test_the_ticket_names_are_exported() -> None:
    assert {
        "TICKET_LIMIT",
        "DriftRow",
        "JournalMatch",
        "Ticket",
        "TicketBook",
        "TicketLineRow",
        "ticket_book",
    } <= set(observe.__all__)
