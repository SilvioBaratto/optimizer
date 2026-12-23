"""Tests for ``EventsReadRepository``, the reader behind the EVT events screen.

The reader returns an instrument's earnings dates split around today, its newest
dividends with the uncapped count, its newest splits and the newest stamp of the three
tables. It runs on the in-memory SQLite database of the unit suite; the read-only
transaction is covered by ``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import Dividend as StoredDividend
from portopt_db.models.market_data.yfinance_data import EarningsDate, StockSplit
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import EventsReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.events_reader import (
    EventsReadRepository,
)
from portopt_db.stored_views import (
    DIVIDEND_LIMIT,
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    SPLIT_LIMIT,
    Dividend,
    EarningsEvent,
    EventsView,
    Split,
)

_TODAY = dt.date(2026, 12, 15)
_SEEDED_PAST = 15
_SEEDED_UPCOMING = 10
_SEEDED_DIVIDENDS = 55
_SEEDED_SPLITS = 25
_FAR_FROM_TODAY_DAYS = 400


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _earnings(
    instrument: Instrument, earnings_date: dt.date, **fields: object
) -> EarningsDate:
    return EarningsDate(
        instrument_id=instrument.id, earnings_date=earnings_date, **fields
    )


def _dividend(
    instrument: Instrument, day: dt.date, amount: str = "0.25", **fields: object
) -> StoredDividend:
    return StoredDividend(
        instrument_id=instrument.id, date=day, amount=Decimal(amount), **fields
    )


def _split(
    instrument: Instrument, day: dt.date, ratio: str = "4", **fields: object
) -> StockSplit:
    return StockSplit(
        instrument_id=instrument.id, date=day, ratio=Decimal(ratio), **fields
    )


def _days_from_today(offset: int) -> dt.date:
    return _TODAY + dt.timedelta(days=offset)


def _seed(session: Session, *rows: EarningsDate | StoredDividend | StockSplit) -> None:
    session.add_all(rows)
    session.flush()


def _read(session: Session, instrument: Instrument) -> EventsView:
    return EventsReadRepository(session, today=lambda: _TODAY).events(instrument.id)


def test_repository_implements_the_events_port(db_session: Session) -> None:
    assert isinstance(EventsReadRepository(db_session), EventsReader)


def test_an_instrument_with_nothing_stored_gets_empty_tuples_and_no_stamp(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == EventsView((), (), 0, (), None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    repository = EventsReadRepository(db_session, today=lambda: _TODAY)

    assert repository.events(uuid.uuid4()) == EventsView((), (), 0, (), None)


def test_earnings_are_split_around_today_into_twelve_past_and_eight_upcoming(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *[
            _earnings(instrument, _days_from_today(-1 - offset))
            for offset in range(_SEEDED_PAST)
        ],
        *[
            _earnings(instrument, _days_from_today(1 + offset))
            for offset in range(_SEEDED_UPCOMING)
        ],
    )

    view = _read(db_session, instrument)

    dates = [event.earnings_date for event in view.earnings]
    assert len(dates) == EVENT_EARNINGS_PAST + EVENT_EARNINGS_UPCOMING == 20
    assert dates == sorted(dates)
    assert dates[:EVENT_EARNINGS_PAST] == [
        _days_from_today(-EVENT_EARNINGS_PAST + offset)
        for offset in range(EVENT_EARNINGS_PAST)
    ]
    assert dates[EVENT_EARNINGS_PAST:] == [
        _days_from_today(1 + offset) for offset in range(EVENT_EARNINGS_UPCOMING)
    ]


@pytest.mark.parametrize(
    ("stored_past", "stored_upcoming", "past", "upcoming"),
    [
        pytest.param(11, 7, 11, 7, id="one-below-each-limit"),
        pytest.param(12, 8, 12, 8, id="at-each-limit"),
        pytest.param(13, 9, 12, 8, id="one-above-each-limit"),
        pytest.param(0, 3, 0, 3, id="only-upcoming"),
        pytest.param(5, 0, 5, 0, id="only-past"),
    ],
)
def test_each_side_of_today_is_cut_at_its_own_limit(
    db_session: Session,
    stored_past: int,
    stored_upcoming: int,
    past: int,
    upcoming: int,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *[
            _earnings(instrument, _days_from_today(-1 - offset))
            for offset in range(stored_past)
        ],
        *[
            _earnings(instrument, _days_from_today(1 + offset))
            for offset in range(stored_upcoming)
        ],
    )

    dates = [event.earnings_date for event in _read(db_session, instrument).earnings]

    assert len([date for date in dates if date <= _TODAY]) == past
    assert len([date for date in dates if date > _TODAY]) == upcoming


def test_an_event_dated_today_counts_as_past(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *[
            _earnings(instrument, _days_from_today(1 + offset))
            for offset in range(EVENT_EARNINGS_UPCOMING)
        ],
        _earnings(instrument, _TODAY),
    )

    dates = [event.earnings_date for event in _read(db_session, instrument).earnings]

    assert dates[0] == _TODAY
    assert len(dates) == 1 + EVENT_EARNINGS_UPCOMING


def test_the_earnings_that_survive_the_cut_are_the_nearest_to_today(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _earnings(instrument, _days_from_today(-_FAR_FROM_TODAY_DAYS)),
        _earnings(instrument, _days_from_today(_FAR_FROM_TODAY_DAYS)),
        *[
            _earnings(instrument, _days_from_today(-1 - offset))
            for offset in range(EVENT_EARNINGS_PAST)
        ],
        *[
            _earnings(instrument, _days_from_today(1 + offset))
            for offset in range(EVENT_EARNINGS_UPCOMING)
        ],
    )

    dates = [event.earnings_date for event in _read(db_session, instrument).earnings]

    assert _days_from_today(-_FAR_FROM_TODAY_DAYS) not in dates
    assert _days_from_today(_FAR_FROM_TODAY_DAYS) not in dates


def test_an_earnings_event_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _earnings(
            instrument,
            _days_from_today(-3),
            eps_estimate=Decimal("1.50"),
            eps_actual=Decimal("1.60"),
            surprise_percent=Decimal("6.67"),
        ),
        _earnings(instrument, _days_from_today(60), eps_estimate=Decimal("1.70")),
    )

    past, upcoming = _read(db_session, instrument).earnings

    assert past == EarningsEvent(
        _days_from_today(-3), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
    )
    assert upcoming == EarningsEvent(_days_from_today(60), Decimal("1.7"), None, None)


def test_the_boundary_follows_the_clock_each_time_it_is_read(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    upcoming_only = EVENT_EARNINGS_UPCOMING + 1
    _seed(
        db_session,
        *[
            _earnings(instrument, _days_from_today(1 + offset))
            for offset in range(upcoming_only)
        ],
    )
    current = {"day": _TODAY}
    repository = EventsReadRepository(db_session, today=lambda: current["day"])

    first = repository.events(instrument.id)
    current["day"] = _days_from_today(2)
    second = repository.events(instrument.id)

    assert len(first.earnings) == EVENT_EARNINGS_UPCOMING
    assert len(second.earnings) == upcoming_only


def test_the_default_clock_is_the_real_today(db_session: Session) -> None:
    instrument = _instrument(db_session)
    real_today = dt.date.today()
    # Two days clear of today on each side, so a read that straddles midnight still
    # splits the rows the same way.
    _seed(
        db_session,
        *[
            _earnings(instrument, real_today - dt.timedelta(days=2 + offset))
            for offset in range(EVENT_EARNINGS_PAST + 1)
        ],
        *[
            _earnings(instrument, real_today + dt.timedelta(days=2 + offset))
            for offset in range(EVENT_EARNINGS_UPCOMING + 1)
        ],
    )

    view = EventsReadRepository(db_session).events(instrument.id)

    assert len(view.earnings) == EVENT_EARNINGS_PAST + EVENT_EARNINGS_UPCOMING


def test_more_dividends_than_the_limit_return_the_newest_and_the_full_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    first_day = dt.date(2020, 1, 1)
    _seed(
        db_session,
        *[
            _dividend(instrument, first_day + dt.timedelta(days=offset))
            for offset in range(_SEEDED_DIVIDENDS)
        ],
    )

    view = _read(db_session, instrument)

    assert len(view.dividends) == DIVIDEND_LIMIT == 40
    assert view.dividends_total == _SEEDED_DIVIDENDS
    assert [row.date for row in view.dividends] == [
        first_day + dt.timedelta(days=_SEEDED_DIVIDENDS - 1 - rank)
        for rank in range(DIVIDEND_LIMIT)
    ]


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(DIVIDEND_LIMIT - 1, DIVIDEND_LIMIT - 1, id="one-below-the-limit"),
        pytest.param(DIVIDEND_LIMIT, DIVIDEND_LIMIT, id="at-the-limit"),
        pytest.param(DIVIDEND_LIMIT + 1, DIVIDEND_LIMIT, id="one-above-the-limit"),
    ],
)
def test_the_dividend_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    first_day = dt.date(2020, 1, 1)
    _seed(
        db_session,
        *[
            _dividend(instrument, first_day + dt.timedelta(days=offset))
            for offset in range(stored)
        ],
    )

    view = _read(db_session, instrument)

    assert len(view.dividends) == returned
    assert view.dividends_total == stored


def test_a_dividend_carries_its_amount_as_a_decimal(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _dividend(instrument, dt.date(2026, 11, 7), "0.265"))

    (row,) = _read(db_session, instrument).dividends

    assert row == Dividend(dt.date(2026, 11, 7), Decimal("0.265"))


def test_more_splits_than_the_limit_return_the_newest(db_session: Session) -> None:
    instrument = _instrument(db_session)
    first_day = dt.date(2000, 1, 1)
    _seed(
        db_session,
        *[
            _split(instrument, first_day + dt.timedelta(days=offset))
            for offset in range(_SEEDED_SPLITS)
        ],
    )

    view = _read(db_session, instrument)

    assert len(view.splits) == SPLIT_LIMIT == 20
    assert [row.date for row in view.splits] == [
        first_day + dt.timedelta(days=_SEEDED_SPLITS - 1 - rank)
        for rank in range(SPLIT_LIMIT)
    ]


def test_a_split_carries_its_ratio_as_a_decimal(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _split(instrument, dt.date(2020, 8, 31), "4"),
        _split(instrument, dt.date(2024, 6, 3), "0.5"),
    )

    view = _read(db_session, instrument)

    assert view.splits == (
        Split(dt.date(2024, 6, 3), Decimal("0.5")),
        Split(dt.date(2020, 8, 31), Decimal("4")),
    )


def test_the_stamp_is_the_newest_among_the_three_tables(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _earnings(instrument, _days_from_today(-5), updated_at=_stamp(3)),
        _dividend(instrument, dt.date(2026, 11, 7), updated_at=_stamp(11)),
        _split(instrument, dt.date(2024, 6, 3), updated_at=_stamp(7)),
    )

    assert _read(db_session, instrument).updated_at == _stamp(11)


@pytest.mark.parametrize("table", ["earnings", "dividends", "splits"])
def test_each_table_can_carry_the_newest_stamp(db_session: Session, table: str) -> None:
    instrument = _instrument(db_session)
    rows: dict[str, EarningsDate | StoredDividend | StockSplit] = {
        "earnings": _earnings(instrument, _days_from_today(-5), updated_at=_stamp(1)),
        "dividends": _dividend(instrument, dt.date(2026, 11, 7), updated_at=_stamp(1)),
        "splits": _split(instrument, dt.date(2024, 6, 3), updated_at=_stamp(1)),
    }
    rows[table].updated_at = _stamp(18)
    _seed(db_session, *rows.values())

    assert _read(db_session, instrument).updated_at == _stamp(18)


def test_the_stamp_counts_even_for_a_row_beyond_the_limits(db_session: Session) -> None:
    instrument = _instrument(db_session)
    first_day = dt.date(2020, 1, 1)
    _seed(
        db_session,
        *[
            _dividend(
                instrument, first_day + dt.timedelta(days=offset), updated_at=_stamp(1)
            )
            for offset in range(1, DIVIDEND_LIMIT + 1)
        ],
        _dividend(instrument, first_day, updated_at=_stamp(20)),
    )

    view = _read(db_session, instrument)

    assert all(row.date != first_day for row in view.dividends)
    assert view.updated_at == _stamp(20)


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _earnings(other, _days_from_today(-5), updated_at=_stamp(1)),
        _dividend(other, dt.date(2026, 11, 7), updated_at=_stamp(1)),
        _split(other, dt.date(2024, 6, 3), updated_at=_stamp(1)),
    )

    assert _read(db_session, mine) == EventsView((), (), 0, (), None)


def test_two_instruments_sharing_the_tables_each_read_their_own_rows(
    db_session: Session,
) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _dividend(first, dt.date(2026, 11, 7), updated_at=_stamp(3)),
        _dividend(second, dt.date(2026, 11, 8), updated_at=_stamp(5)),
        _dividend(second, dt.date(2026, 11, 9), updated_at=_stamp(6)),
    )

    one = _read(db_session, first)
    two = _read(db_session, second)

    assert (one.dividends_total, two.dividends_total) == (1, 2)
    assert (one.updated_at, two.updated_at) == (_stamp(3), _stamp(6))


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    EventsReadRepository(db_session, today=lambda: _TODAY).events(uuid.uuid4())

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
    repository = EventsReadRepository(cast(Session, session), today=lambda: _TODAY)

    with pytest.raises(OperationalError):
        repository.events(uuid.uuid4())

    assert session.rollbacks == 1
