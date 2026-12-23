"""Tests for ``CalendarReadRepository``, the reader behind the CAL calendars screen.

The reader returns the rows of one market-wide calendar inside a date window, cut at the
row limit, with the exact count and the newest stamp of the window. It runs on the
in-memory SQLite database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from types import SimpleNamespace
from typing import NoReturn, TypeAlias, cast

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.calendars import (
    EarningsCalendar,
    EconomicEventCalendar,
    IpoCalendar,
    SplitCalendar,
)
from portopt_db.ports import CalendarReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.calendar_reader import (
    CalendarReadRepository,
)
from portopt_db.stored_views import (
    CALENDAR_MAX_DAYS,
    CALENDAR_ROW_LIMIT,
    CalendarKind,
    CalendarView,
    EarningsCalendarRow,
    EconomicCalendarRow,
    IpoCalendarRow,
    SplitCalendarRow,
)

_CalendarModel: TypeAlias = (
    EarningsCalendar | IpoCalendar | SplitCalendar | EconomicEventCalendar
)

_START = dt.date(2026, 12, 1)
_END = dt.date(2026, 12, 7)
_SEEDED_ECONOMIC_ROWS = 2_100
_SEEDED_ROWS_PER_DAY = 70


def _day(offset: int) -> dt.date:
    return _START + dt.timedelta(days=offset)


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _seed(session: Session, *rows: _CalendarModel) -> None:
    session.add_all(rows)
    session.flush()


def _read(
    session: Session,
    kind: CalendarKind,
    start: dt.date = _START,
    end: dt.date = _END,
) -> CalendarView:
    return CalendarReadRepository(session).calendar(kind, start, end)


def test_repository_implements_the_calendar_port(db_session: Session) -> None:
    assert isinstance(CalendarReadRepository(db_session), CalendarReader)


@pytest.mark.parametrize("kind", list(CalendarKind))
def test_an_empty_window_returns_no_rows_no_total_and_no_stamp(
    db_session: Session, kind: CalendarKind
) -> None:
    assert _read(db_session, kind) == CalendarView(kind, _START, _END, (), 0, None)


def test_the_view_echoes_the_kind_and_the_window_as_asked(
    db_session: Session,
) -> None:
    view = _read(db_session, CalendarKind.IPO, _day(2), _day(9))

    assert (view.kind, view.start, view.end) == (CalendarKind.IPO, _day(2), _day(9))


def test_earnings_rows_come_back_by_date_then_ticker_with_every_column(
    db_session: Session,
) -> None:
    _seed(
        db_session,
        EarningsCalendar(
            event_date=_day(3),
            ticker="MSFT",
            company_name="Microsoft",
            eps_estimate=Decimal("2.5"),
            eps_actual=Decimal("2.75"),
            eps_surprise_pct=Decimal("10"),
            updated_at=_stamp(2),
        ),
        EarningsCalendar(event_date=_day(1), ticker="ZZZ", updated_at=_stamp(1)),
        EarningsCalendar(event_date=_day(3), ticker="AAPL", updated_at=_stamp(5)),
        EarningsCalendar(event_date=_day(1), ticker="BBB", updated_at=_stamp(3)),
    )

    view = _read(db_session, CalendarKind.EARNINGS)

    assert view.rows == (
        EarningsCalendarRow(_day(1), "BBB", None, None, None, None),
        EarningsCalendarRow(_day(1), "ZZZ", None, None, None, None),
        EarningsCalendarRow(_day(3), "AAPL", None, None, None, None),
        EarningsCalendarRow(
            _day(3),
            "MSFT",
            "Microsoft",
            Decimal("2.5"),
            Decimal("2.75"),
            Decimal("10"),
        ),
    )
    assert (view.total, view.updated_at) == (4, _stamp(5))


def test_ipo_rows_come_back_by_date_then_ticker_with_every_column(
    db_session: Session,
) -> None:
    _seed(
        db_session,
        IpoCalendar(
            ipo_date=_day(2),
            ticker="NEWB",
            company_name="Newco",
            exchange="NasdaqGS",
            currency="USD",
            updated_at=_stamp(4),
        ),
        IpoCalendar(ipo_date=_day(2), ticker="ALPH", updated_at=_stamp(1)),
        IpoCalendar(ipo_date=_day(1), ticker="ZETA", updated_at=_stamp(2)),
    )

    view = _read(db_session, CalendarKind.IPO)

    assert view.rows == (
        IpoCalendarRow(_day(1), "ZETA", None, None, None),
        IpoCalendarRow(_day(2), "ALPH", None, None, None),
        IpoCalendarRow(_day(2), "NEWB", "Newco", "NasdaqGS", "USD"),
    )
    assert (view.total, view.updated_at) == (3, _stamp(4))


def test_split_rows_come_back_by_date_then_ticker_with_every_column(
    db_session: Session,
) -> None:
    _seed(
        db_session,
        SplitCalendar(
            split_date=_day(5),
            ticker="TSLA",
            company_name="Tesla",
            ratio="3:1",
            updated_at=_stamp(6),
        ),
        SplitCalendar(split_date=_day(5), ticker="NVDA", updated_at=_stamp(2)),
        SplitCalendar(split_date=_day(4), ticker="XYZ", updated_at=_stamp(3)),
    )

    view = _read(db_session, CalendarKind.SPLITS)

    assert view.rows == (
        SplitCalendarRow(_day(4), "XYZ", None, None),
        SplitCalendarRow(_day(5), "NVDA", None, None),
        SplitCalendarRow(_day(5), "TSLA", "Tesla", "3:1"),
    )
    assert (view.total, view.updated_at) == (3, _stamp(6))


def test_economic_rows_come_back_by_date_then_country_then_event(
    db_session: Session,
) -> None:
    _seed(
        db_session,
        EconomicEventCalendar(
            event_date=_day(2),
            country="US",
            event="CPI",
            actual="3.1%",
            prior="3.0%",
            updated_at=_stamp(8),
        ),
        EconomicEventCalendar(
            event_date=_day(2), country="US", event="ADP", updated_at=_stamp(1)
        ),
        EconomicEventCalendar(
            event_date=_day(2), country="DE", event="ZEW", updated_at=_stamp(2)
        ),
        EconomicEventCalendar(
            event_date=_day(1), country="US", event="Payrolls", updated_at=_stamp(3)
        ),
    )

    view = _read(db_session, CalendarKind.ECONOMIC)

    assert view.rows == (
        EconomicCalendarRow(_day(1), "US", "Payrolls", None, None),
        EconomicCalendarRow(_day(2), "DE", "ZEW", None, None),
        EconomicCalendarRow(_day(2), "US", "ADP", None, None),
        EconomicCalendarRow(_day(2), "US", "CPI", "3.1%", "3.0%"),
    )
    assert (view.total, view.updated_at) == (4, _stamp(8))


def test_the_window_is_inclusive_on_both_ends(db_session: Session) -> None:
    _seed(
        db_session,
        EarningsCalendar(event_date=_day(-1), ticker="BEFORE"),
        EarningsCalendar(event_date=_START, ticker="FIRST"),
        EarningsCalendar(event_date=_END, ticker="LAST"),
        EarningsCalendar(event_date=_END + dt.timedelta(days=1), ticker="AFTER"),
    )

    view = _read(db_session, CalendarKind.EARNINGS)

    tickers = [row.ticker for row in view.rows if isinstance(row, EarningsCalendarRow)]
    assert tickers == ["FIRST", "LAST"]
    assert view.total == 2


def test_a_single_day_window_is_allowed(db_session: Session) -> None:
    _seed(db_session, SplitCalendar(split_date=_START, ticker="ONE"))

    view = _read(db_session, CalendarKind.SPLITS, _START, _START)

    assert view.total == 1


def test_the_stamp_and_the_total_ignore_rows_outside_the_window(
    db_session: Session,
) -> None:
    _seed(
        db_session,
        IpoCalendar(ipo_date=_day(2), ticker="IN", updated_at=_stamp(3)),
        IpoCalendar(ipo_date=_day(-40), ticker="OLD", updated_at=_stamp(20)),
        IpoCalendar(ipo_date=_day(90), ticker="FAR", updated_at=_stamp(25)),
    )

    view = _read(db_session, CalendarKind.IPO)

    assert (view.total, view.updated_at) == (1, _stamp(3))


def test_each_calendar_reads_only_its_own_table(db_session: Session) -> None:
    _seed(
        db_session,
        EarningsCalendar(event_date=_day(1), ticker="E"),
        IpoCalendar(ipo_date=_day(1), ticker="I"),
        SplitCalendar(split_date=_day(1), ticker="S"),
        EconomicEventCalendar(event_date=_day(1), country="US", event="X"),
    )

    views = {kind: _read(db_session, kind) for kind in CalendarKind}

    assert {kind: view.total for kind, view in views.items()} == dict.fromkeys(
        CalendarKind, 1
    )
    assert isinstance(views[CalendarKind.IPO].rows[0], IpoCalendarRow)


def test_a_window_above_the_row_limit_is_cut_with_the_exact_total(
    db_session: Session,
) -> None:
    last_index = _SEEDED_ECONOMIC_ROWS - 1
    _seed(
        db_session,
        *[
            EconomicEventCalendar(
                event_date=_day(index // _SEEDED_ROWS_PER_DAY),
                country="US",
                event=f"Release {index:04d}",
                updated_at=_stamp(19) if index == last_index else _stamp(1),
            )
            for index in range(_SEEDED_ECONOMIC_ROWS)
        ],
    )

    view = _read(db_session, CalendarKind.ECONOMIC, _START, _day(CALENDAR_MAX_DAYS))

    assert len(view.rows) == CALENDAR_ROW_LIMIT == 2_000
    assert view.total == _SEEDED_ECONOMIC_ROWS
    # The newest stamp belongs to a row the cap cut off, so it proves the aggregate
    # covers the whole window and not only the rows returned.
    assert view.updated_at == _stamp(19)
    events = [row.event for row in view.rows if isinstance(row, EconomicCalendarRow)]
    assert events == [f"Release {index:04d}" for index in range(CALENDAR_ROW_LIMIT)]


def test_a_window_of_the_maximum_width_is_allowed(db_session: Session) -> None:
    view = _read(
        db_session,
        CalendarKind.EARNINGS,
        _START,
        _START + dt.timedelta(days=CALENDAR_MAX_DAYS),
    )

    assert view.total == 0


def test_a_window_wider_than_the_maximum_is_refused(db_session: Session) -> None:
    with pytest.raises(ValueError, match="30"):
        _read(
            db_session,
            CalendarKind.EARNINGS,
            _START,
            _START + dt.timedelta(days=CALENDAR_MAX_DAYS + 1),
        )


def test_a_window_that_ends_before_it_starts_is_refused(db_session: Session) -> None:
    with pytest.raises(ValueError, match="before"):
        _read(db_session, CalendarKind.SPLITS, _END, _START)


def test_a_refused_window_runs_no_query(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(read_only, "begin_read", lambda _session, ms: calls.append(ms))

    with pytest.raises(ValueError):
        _read(db_session, CalendarKind.IPO, _END, _START)

    assert calls == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    _read(db_session, CalendarKind.EARNINGS)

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
    repository = CalendarReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.calendar(CalendarKind.ECONOMIC, _START, _END)

    assert session.rollbacks == 1
