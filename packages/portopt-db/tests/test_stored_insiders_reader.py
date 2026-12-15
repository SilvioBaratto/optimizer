"""Tests for ``InsidersReadRepository``, the reader behind the INS insiders screen.

The reader returns the one six-month summary row, the roster newest transaction first,
and the newest insider transactions under a fixed limit together with the uncapped
total. It runs on the in-memory SQLite database of the unit suite; the read-only
transaction is covered by ``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import (
    InsiderPurchaseSummary,
    InsiderRosterHolder,
)
from portopt_db.models.market_data.yfinance_data import (
    InsiderTransaction as StoredTransaction,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import InsidersReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.insiders_reader import (
    InsidersReadRepository,
)
from portopt_db.stored_views import (
    INSIDER_TRANSACTION_LIMIT,
    ROSTER_LIMIT,
    InsiderSummary,
    InsidersView,
    InsiderTransaction,
    RosterRow,
)

_FIRST_DAY = dt.date(2026, 1, 1)
_SEEDED_ROSTER = 150
_SEEDED_TRANSACTIONS = 250


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _read(session: Session, instrument: Instrument) -> InsidersView:
    return InsidersReadRepository(session).insiders(instrument.id)


def _roster_member(
    instrument: Instrument,
    name: str,
    latest: dt.date | None = None,
    updated_at: dt.datetime | None = None,
    **fields: object,
) -> InsiderRosterHolder:
    return InsiderRosterHolder(
        instrument_id=instrument.id,
        insider_name=name,
        latest_transaction_date=latest,
        updated_at=updated_at or _stamp(1),
        **fields,
    )


def _transaction(
    instrument: Instrument,
    day: dt.date,
    name: str = "Jane Doe",
    kind: str = "Sale",
    updated_at: dt.datetime | None = None,
    **fields: object,
) -> StoredTransaction:
    return StoredTransaction(
        instrument_id=instrument.id,
        insider_name=name,
        start_date=day,
        transaction_type=kind,
        updated_at=updated_at or _stamp(1),
        **fields,
    )


def _daily_transactions(instrument: Instrument, count: int) -> list[StoredTransaction]:
    return [
        _transaction(instrument, _FIRST_DAY + dt.timedelta(days=day), f"Insider {day}")
        for day in range(count)
    ]


def _roster_names(view: InsidersView) -> list[str]:
    return [row.name for row in view.roster]


def test_repository_implements_the_insiders_port(db_session: Session) -> None:
    assert isinstance(InsidersReadRepository(db_session), InsidersReader)


def test_an_instrument_with_nothing_stored_gets_empty_tuples_a_zero_total_and_no_stamp(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == InsidersView(None, (), (), 0, None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    view = InsidersReadRepository(db_session).insiders(uuid.uuid4())

    assert view == InsidersView(None, (), (), 0, None)


def test_the_summary_is_read_as_integers_with_a_signed_net(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        InsiderPurchaseSummary(
            instrument_id=instrument.id,
            purchase_shares=1_500,
            sale_shares=40_000,
            net_shares=-38_500,
            total_insider_shares=3_200_000,
            updated_at=_stamp(4),
        ),
    )

    summary = _read(db_session, instrument).summary

    assert summary == InsiderSummary(
        purchase_shares=1_500,
        sale_shares=40_000,
        net_shares=-38_500,
        total_insider_shares=3_200_000,
    )
    assert summary is not None
    assert type(summary.net_shares) is int


def test_a_summary_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        InsiderPurchaseSummary(
            instrument_id=instrument.id, purchase_shares=0, updated_at=_stamp(4)
        ),
    )

    assert _read(db_session, instrument).summary == InsiderSummary(0, None, None, None)


def test_a_roster_row_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _roster_member(
            instrument,
            "Jane Doe",
            dt.date(2026, 11, 2),
            position="Chief Executive Officer",
            most_recent_transaction="Sale at price 190.00 per share.",
            shares_owned_directly=2_000_000,
        ),
    )

    assert _read(db_session, instrument).roster == (
        RosterRow(
            name="Jane Doe",
            position="Chief Executive Officer",
            most_recent_transaction="Sale at price 190.00 per share.",
            latest_transaction_date=dt.date(2026, 11, 2),
            shares_owned_directly=2_000_000,
        ),
    )


def test_a_roster_row_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _roster_member(instrument, "Quiet Insider"))

    assert _read(db_session, instrument).roster == (
        RosterRow("Quiet Insider", None, None, None, None),
    )


def test_the_roster_is_ordered_newest_transaction_first_with_missing_dates_last(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _roster_member(instrument, "Gamma"),
            _roster_member(instrument, "Beta", dt.date(2026, 3, 1)),
            _roster_member(instrument, "Alpha", dt.date(2026, 11, 1)),
            _roster_member(instrument, "Delta"),
        ]
    )
    db_session.flush()

    assert _roster_names(_read(db_session, instrument)) == [
        "Alpha",
        "Beta",
        "Delta",
        "Gamma",
    ]


def test_roster_rows_dated_the_same_day_are_ordered_by_name(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 11, 1)
    db_session.add_all(
        _roster_member(instrument, name, day) for name in ("Zeta", "Alpha", "Mu")
    )
    db_session.flush()

    assert _roster_names(_read(db_session, instrument)) == ["Alpha", "Mu", "Zeta"]


def test_more_roster_rows_than_the_limit_return_the_most_recent(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _roster_member(
            instrument, f"Insider {rank:03d}", _FIRST_DAY + dt.timedelta(days=rank)
        )
        for rank in range(_SEEDED_ROSTER)
    )
    db_session.flush()

    roster = _read(db_session, instrument).roster

    assert len(roster) == ROSTER_LIMIT == 100
    assert roster[0].name == f"Insider {_SEEDED_ROSTER - 1:03d}"
    assert roster[-1].name == f"Insider {_SEEDED_ROSTER - ROSTER_LIMIT:03d}"


def test_transactions_are_returned_newest_first(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _transaction(instrument, dt.date(2026, 10, 1), "Firm A"),
            _transaction(instrument, dt.date(2026, 12, 3), "Firm B"),
            _transaction(instrument, dt.date(2026, 11, 20), "Firm C"),
        ]
    )
    db_session.flush()

    view = _read(db_session, instrument)

    assert [row.start_date for row in view.transactions] == [
        dt.date(2026, 12, 3),
        dt.date(2026, 11, 20),
        dt.date(2026, 10, 1),
    ]
    assert view.transactions_total == 3


def test_transactions_of_one_day_are_ordered_by_name_then_lot(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    db_session.add_all(
        [
            _transaction(instrument, day, "Zeta", shares=3, lot_index=0),
            _transaction(instrument, day, "Alpha", shares=2, lot_index=1),
            _transaction(instrument, day, "Alpha", shares=1, lot_index=0),
        ]
    )
    db_session.flush()

    rows = _read(db_session, instrument).transactions

    assert [(row.insider, row.shares) for row in rows] == [
        ("Alpha", 1),
        ("Alpha", 2),
        ("Zeta", 3),
    ]


def test_lots_of_one_insider_keep_their_lot_order(db_session: Session) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    db_session.add_all(
        [
            _transaction(instrument, day, shares=300, lot_index=2),
            _transaction(instrument, day, shares=100, lot_index=0),
            _transaction(instrument, day, shares=200, lot_index=1),
        ]
    )
    db_session.flush()

    rows = _read(db_session, instrument).transactions

    assert [row.shares for row in rows] == [100, 200, 300]


def test_a_transaction_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _transaction(
            instrument,
            dt.date(2026, 12, 3),
            "Jane Doe",
            "Sale at price 190.00 per share.",
            position="Director",
            shares=12_000,
            value=2_280_000,
            ownership="D",
        ),
    )

    assert _read(db_session, instrument).transactions == (
        InsiderTransaction(
            start_date=dt.date(2026, 12, 3),
            insider="Jane Doe",
            position="Director",
            transaction_type="Sale at price 190.00 per share.",
            shares=12_000,
            value=2_280_000,
            ownership="D",
        ),
    )


def test_a_transaction_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _transaction(instrument, dt.date(2026, 12, 3), kind=""))

    (row,) = _read(db_session, instrument).transactions

    assert (row.transaction_type, row.position, row.shares, row.value) == (
        "",
        None,
        None,
        None,
    )
    assert row.ownership is None


def test_more_transactions_than_the_limit_return_the_newest_and_the_full_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(_daily_transactions(instrument, _SEEDED_TRANSACTIONS))
    db_session.flush()

    view = _read(db_session, instrument)

    assert len(view.transactions) == INSIDER_TRANSACTION_LIMIT == 200
    assert view.transactions_total == _SEEDED_TRANSACTIONS
    assert [row.start_date for row in view.transactions] == [
        _FIRST_DAY + dt.timedelta(days=_SEEDED_TRANSACTIONS - 1 - rank)
        for rank in range(INSIDER_TRANSACTION_LIMIT)
    ]


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(
            INSIDER_TRANSACTION_LIMIT - 1,
            INSIDER_TRANSACTION_LIMIT - 1,
            id="one-below-the-limit",
        ),
        pytest.param(
            INSIDER_TRANSACTION_LIMIT, INSIDER_TRANSACTION_LIMIT, id="at-the-limit"
        ),
        pytest.param(
            INSIDER_TRANSACTION_LIMIT + 1,
            INSIDER_TRANSACTION_LIMIT,
            id="one-above-the-limit",
        ),
    ],
)
def test_the_transaction_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(_daily_transactions(instrument, stored))
    db_session.flush()

    view = _read(db_session, instrument)

    assert (len(view.transactions), view.transactions_total) == (returned, stored)


def test_a_cut_inside_one_day_keeps_the_rows_that_sort_first(
    db_session: Session,
) -> None:
    """Which of the day's rows survive the limit does not depend on insert order."""
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    names = [f"Insider {rank:03d}" for rank in range(INSIDER_TRANSACTION_LIMIT + 1)]
    db_session.add_all(_transaction(instrument, day, name) for name in reversed(names))
    db_session.flush()

    view = _read(db_session, instrument)

    assert [row.insider for row in view.transactions] == names[
        :INSIDER_TRANSACTION_LIMIT
    ]


def test_a_cut_inside_one_lot_keeps_the_same_transaction_type_every_read(
    db_session: Session,
) -> None:
    """The type completes the table's unique key, so the order is total."""
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    db_session.add_all(
        _transaction(instrument, day, kind=kind) for kind in ("Sale", "Gift", "Award")
    )
    db_session.flush()

    kinds = [row.transaction_type for row in _read(db_session, instrument).transactions]

    assert kinds == ["Award", "Gift", "Sale"]


def test_the_stamp_is_the_newest_among_summary_roster_and_transactions(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            InsiderPurchaseSummary(instrument_id=instrument.id, updated_at=_stamp(3)),
            _roster_member(instrument, "A", updated_at=_stamp(5)),
            _transaction(instrument, dt.date(2026, 12, 1), updated_at=_stamp(9)),
        ]
    )
    db_session.flush()

    assert _read(db_session, instrument).updated_at == _stamp(9)


@pytest.mark.parametrize(
    "newest_kind",
    [
        pytest.param("summary", id="summary"),
        pytest.param("roster", id="roster"),
    ],
)
def test_the_summary_or_the_roster_sets_the_stamp_when_it_is_newest(
    db_session: Session, newest_kind: str
) -> None:
    instrument = _instrument(db_session)
    summary_stamp = _stamp(20) if newest_kind == "summary" else _stamp(2)
    roster_stamp = _stamp(20) if newest_kind == "roster" else _stamp(2)
    db_session.add_all(
        [
            InsiderPurchaseSummary(
                instrument_id=instrument.id, updated_at=summary_stamp
            ),
            _roster_member(instrument, "A", updated_at=roster_stamp),
            _transaction(instrument, dt.date(2026, 12, 1), updated_at=_stamp(7)),
        ]
    )
    db_session.flush()

    assert _read(db_session, instrument).updated_at == _stamp(20)


def test_the_transaction_stamp_counts_even_for_a_row_beyond_the_limit(
    db_session: Session,
) -> None:
    """The count and the newest stamp come from one aggregate over every stored row."""
    instrument = _instrument(db_session)
    db_session.add_all(_daily_transactions(instrument, INSIDER_TRANSACTION_LIMIT))
    db_session.add(
        _transaction(
            instrument,
            _FIRST_DAY - dt.timedelta(days=1),
            "Oldest",
            updated_at=_stamp(25),
        )
    )
    db_session.flush()

    view = _read(db_session, instrument)

    assert view.transactions_total == INSIDER_TRANSACTION_LIMIT + 1
    assert view.updated_at == _stamp(25)


def test_text_that_looks_like_markup_or_an_escape_is_not_altered(
    db_session: Session,
) -> None:
    """Stripping and escaping are the screen's job, not the reader's."""
    instrument = _instrument(db_session)
    name = "[red]Jane[/]\x1b[31m"
    db_session.add_all(
        [
            _roster_member(instrument, name, position="[bold]CEO[/]"),
            _transaction(instrument, dt.date(2026, 12, 3), name, "[link=x]Sale[/link]"),
        ]
    )
    db_session.flush()

    view = _read(db_session, instrument)

    assert view.roster[0].name == name
    assert view.roster[0].position == "[bold]CEO[/]"
    assert view.transactions[0].insider == name
    assert view.transactions[0].transaction_type == "[link=x]Sale[/link]"


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            InsiderPurchaseSummary(instrument_id=other.id, updated_at=_stamp(1)),
            _roster_member(other, "Jane Doe", dt.date(2026, 12, 1)),
            _transaction(other, dt.date(2026, 12, 2)),
        ]
    )
    db_session.flush()

    assert _read(db_session, mine) == InsidersView(None, (), (), 0, None)


def test_two_instruments_sharing_the_tables_each_read_their_own_rows(
    db_session: Session,
) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _transaction(first, dt.date(2026, 12, 1), updated_at=_stamp(3)),
            _transaction(second, dt.date(2026, 12, 2), updated_at=_stamp(5)),
            _transaction(second, dt.date(2026, 12, 4), "Other", updated_at=_stamp(6)),
        ]
    )
    db_session.flush()

    one = _read(db_session, first)
    two = _read(db_session, second)

    assert (one.transactions_total, two.transactions_total) == (1, 2)
    assert (one.updated_at, two.updated_at) == (_stamp(3), _stamp(6))


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    InsidersReadRepository(db_session).insiders(uuid.uuid4())

    assert calls == [(db_session, READ_TIMEOUT_MS)]


class _FailingSession:
    """A session whose every statement fails like a lost connection."""

    def __init__(self) -> None:
        self.rollbacks = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        raise OperationalError("SELECT 1", {}, Exception("connection lost"))

    def rollback(self) -> None:
        self.rollbacks += 1


def test_a_database_error_rolls_the_session_back_and_propagates() -> None:
    session = _FailingSession()
    repository = InsidersReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.insiders(uuid.uuid4())

    assert session.rollbacks == 1
