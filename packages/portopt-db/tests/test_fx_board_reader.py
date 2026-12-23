"""Tests for ``FxBoardReadRepository``, the reader behind the FX screen.

The reader returns every stored currency pair with its latest rate and the ones it is
compared with, and one pair's newest rates for a chart. It runs on the in-memory SQLite
database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import cast

import pytest
import sqlalchemy as sa
from _reader_probes import FailingSession, captured_sql
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.macro_views import PAIR_LIMIT, SERIES_LIMIT, PairLevel, SeriesPoint
from portopt_db.models.market_data.fx_rates import FxRate
from portopt_db.ports import FxBoardReader
from portopt_db.repositories import read_only
from portopt_db.repositories.macro_views.fx_board_reader import FxBoardReadRepository

_LATEST = dt.date(2026, 12, 11)
_FETCHED = dt.datetime(2026, 12, 12, 7, 0)
_LATER_FETCH = dt.datetime(2026, 12, 13, 7, 0)
_INFINITE = (float("inf"), float("-inf"))
_READS = (("pairs", ()), ("history", ("EUR", "GBP")))


def _day(days_back: int) -> dt.date:
    return _LATEST - dt.timedelta(days=days_back)


def _store(
    session: Session,
    quote: str,
    rates: dict[dt.date, float],
    *,
    base: str = "EUR",
    stamp: dt.datetime = _FETCHED,
) -> None:
    session.execute(
        sa.insert(FxRate),
        [
            {
                "id": uuid.uuid4(),
                "base_currency": base,
                "quote_currency": quote,
                "date": date,
                "rate": rate,
                "updated_at": stamp,
            }
            for date, rate in rates.items()
        ],
    )


def _reader(session: Session) -> FxBoardReadRepository:
    return FxBoardReadRepository(session)


def test_repository_implements_the_fx_board_port(db_session: Session) -> None:
    assert isinstance(FxBoardReadRepository(db_session), FxBoardReader)


def test_pairs_read_month_and_year_back(db_session: Session) -> None:
    _store(
        db_session,
        "GBP",
        {
            _day(0): 1.1545,
            _day(3): 1.15,
            _day(29): 9.9,
            _day(30): 1.14,
            _day(364): 9.9,
            _day(368): 1.2,
        },
    )

    assert _reader(db_session).pairs() == (
        PairLevel("EUR", "GBP", 1.1545, _LATEST, 1.15, 1.14, 1.2, _FETCHED),
    )


def test_a_pair_with_one_rate_has_nothing_to_compare_with(db_session: Session) -> None:
    _store(db_session, "USD", {_LATEST: 0.92})

    (pair,) = _reader(db_session).pairs()

    assert (pair.day_ago, pair.month_ago, pair.year_ago) == (None, None, None)


def test_a_pair_with_under_a_year_of_rates_has_no_year_ago(
    db_session: Session,
) -> None:
    _store(db_session, "USD", {_day(0): 0.92, _day(200): 0.9})

    (pair,) = _reader(db_session).pairs()

    assert (pair.day_ago, pair.month_ago, pair.year_ago) == (0.9, 0.9, None)


def test_pairs_are_ordered_by_base_then_quote_each_with_its_own_latest(
    db_session: Session,
) -> None:
    _store(db_session, "USD", {_day(0): 0.92})
    _store(db_session, "CHF", {_day(2): 1.07})
    _store(db_session, "EUR", {_day(1): 0.86}, base="CHF")

    pairs = _reader(db_session).pairs()

    assert [(pair.base, pair.quote, pair.date) for pair in pairs] == [
        ("CHF", "EUR", _day(1)),
        ("EUR", "CHF", _day(2)),
        ("EUR", "USD", _day(0)),
    ]


def test_no_more_pairs_than_the_limit_are_read(db_session: Session) -> None:
    for number in range(PAIR_LIMIT + 1):
        _store(db_session, f"{number:03d}", {_LATEST: 1.0})

    assert len(_reader(db_session).pairs()) == PAIR_LIMIT


@pytest.mark.parametrize("infinite", _INFINITE)
def test_a_non_finite_newest_rate_leaves_rate_and_day_ago(
    db_session: Session, infinite: float
) -> None:
    _store(db_session, "GBP", {_day(0): infinite}, stamp=_LATER_FETCH)
    _store(db_session, "GBP", {_day(1): 1.15, _day(2): 1.14})

    (pair,) = _reader(db_session).pairs()

    assert (pair.date, pair.rate, pair.day_ago) == (_day(1), 1.15, 1.14)
    assert pair.updated_at == _FETCHED


def test_two_non_finite_newest_rates_do_not_drop_the_pair(
    db_session: Session,
) -> None:
    above, below = _INFINITE
    _store(
        db_session,
        "GBP",
        {_day(0): above, _day(1): below, _day(2): 1.15, _day(3): 1.14},
    )

    (pair,) = _reader(db_session).pairs()

    assert (pair.date, pair.rate, pair.day_ago) == (_day(2), 1.15, 1.14)


@pytest.mark.parametrize("infinite", _INFINITE)
def test_a_non_finite_rate_on_a_look_back_date_is_passed_over(
    db_session: Session, infinite: float
) -> None:
    _store(
        db_session,
        "GBP",
        {
            _day(0): 1.16,
            _day(30): infinite,
            _day(31): 1.14,
            _day(365): infinite,
            _day(366): 1.2,
        },
    )

    (pair,) = _reader(db_session).pairs()

    assert (pair.month_ago, pair.year_ago) == (1.14, 1.2)


def test_a_pair_with_no_finite_rate_takes_no_place_under_the_pair_limit(
    db_session: Session,
) -> None:
    _store(db_session, "AAA", {_LATEST: float("inf")})
    for number in range(PAIR_LIMIT):
        _store(db_session, f"{number:03d}", {_LATEST: 1.0}, base="ZZZ")

    assert len(_reader(db_session).pairs()) == PAIR_LIMIT


def test_a_non_finite_rate_takes_no_place_under_the_history_cap(
    db_session: Session,
) -> None:
    finite = {_day(back): 1.0 + back for back in range(1, SERIES_LIMIT + 1)}
    _store(db_session, "GBP", finite | {_day(0): float("inf")})

    assert len(_reader(db_session).history("EUR", "GBP")) == SERIES_LIMIT


def test_nothing_stored_reads_as_no_pairs(db_session: Session) -> None:
    assert _reader(db_session).pairs() == ()


def test_fx_history_is_one_pairs_capped_and_oldest_first(db_session: Session) -> None:
    extra = 3
    _store(
        db_session,
        "GBP",
        {_day(back): 1.0 + back for back in range(SERIES_LIMIT + extra)},
    )
    _store(db_session, "USD", {_LATEST: 0.92})

    points = _reader(db_session).history("EUR", "GBP")

    assert len(points) == SERIES_LIMIT
    assert points[0] == SeriesPoint(_day(SERIES_LIMIT - 1), float(SERIES_LIMIT))
    assert points[-1] == SeriesPoint(_LATEST, 1.0)
    assert [point.date for point in points] == sorted(point.date for point in points)


def test_a_pair_that_is_not_stored_has_no_history(db_session: Session) -> None:
    _store(db_session, "GBP", {_LATEST: 1.15})

    assert _reader(db_session).history("GBP", "EUR") == ()


def test_every_statement_has_a_limit(db_session: Session) -> None:
    _store(db_session, "GBP", {_day(0): 1.15, _day(400): 1.1})

    with captured_sql(db_session) as statements:
        for name, arguments in _READS:
            getattr(_reader(db_session), name)(*arguments)

    assert statements
    assert [sql for sql in statements if "LIMIT" not in sql] == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    for name, arguments in _READS:
        getattr(_reader(db_session), name)(*arguments)

    assert calls == [(db_session, READ_TIMEOUT_MS)] * len(_READS)


@pytest.mark.parametrize(("name", "arguments"), _READS)
def test_a_database_error_rolls_the_session_back_and_propagates(
    name: str, arguments: tuple[object, ...]
) -> None:
    session = FailingSession()
    repository = FxBoardReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, name)(*arguments)

    assert session.rollbacks == 1
