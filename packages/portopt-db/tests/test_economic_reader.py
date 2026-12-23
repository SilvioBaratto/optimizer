"""Tests for ``EconomicReadRepository``, the reader behind the ECO screen.

The reader returns, per FRED series, the latest stored value with the ones it is compared
with, and the series' newest observations for a chart. It runs on the in-memory SQLite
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
from portopt_db.macro_views import SERIES_LIMIT, SeriesLevel, SeriesPoint
from portopt_db.models.macro.macro_regime import FredObservation
from portopt_db.ports import EconomicReader
from portopt_db.repositories import read_only
from portopt_db.repositories.macro_views.economic_reader import (
    EconomicReadRepository,
)

_LATEST = dt.date(2026, 12, 11)
_FETCHED = dt.datetime(2026, 12, 12, 7, 0)
_EARLIER_FETCH = dt.datetime(2026, 11, 1, 7, 0)
_LATER_FETCH = dt.datetime(2026, 12, 13, 7, 0)
_INFINITE = (float("inf"), float("-inf"))
_READS = (("levels", (("DGS10",),)), ("history", ("DGS10",)))


def _day(days_back: int) -> dt.date:
    return _LATEST - dt.timedelta(days=days_back)


def _store(
    session: Session,
    series_id: str,
    values: dict[dt.date, float | None],
    *,
    stamp: dt.datetime = _FETCHED,
) -> None:
    session.execute(
        sa.insert(FredObservation),
        [
            {
                "id": uuid.uuid4(),
                "series_id": series_id,
                "date": date,
                "value": value,
                "updated_at": stamp,
            }
            for date, value in values.items()
        ],
    )


def _reader(session: Session) -> EconomicReadRepository:
    return EconomicReadRepository(session)


def _level(session: Session, series_id: str = "DGS10") -> SeriesLevel:
    (level,) = _reader(session).levels([series_id])
    return level


def test_repository_implements_the_economic_port(db_session: Session) -> None:
    assert isinstance(EconomicReadRepository(db_session), EconomicReader)


def test_levels_take_previous_and_year_ago(db_session: Session) -> None:
    _store(
        db_session,
        "DGS10",
        {
            _day(0): 4.3,
            _day(1): 4.2,
            _day(364): 9.9,
            _day(366): 3.9,
            _day(400): 3.1,
        },
    )

    assert _level(db_session) == SeriesLevel("DGS10", 4.3, _LATEST, 4.2, 3.9, _FETCHED)


def test_the_value_of_the_same_day_a_year_back_counts(db_session: Session) -> None:
    _store(db_session, "DGS10", {_day(0): 4.3, _day(365): 3.7, _day(366): 3.6})

    assert _level(db_session).year_ago == 3.7


def test_a_single_observation_has_no_previous(db_session: Session) -> None:
    _store(db_session, "USREC", {_LATEST: 0.0})

    level = _level(db_session, "USREC")

    assert (level.latest, level.previous, level.year_ago) == (0.0, None, None)


def test_a_missing_value_is_skipped(db_session: Session) -> None:
    _store(
        db_session,
        "DGS10",
        {_day(0): None, _day(1): 4.2, _day(2): None, _day(3): 4.1},
    )

    level = _level(db_session)

    assert (level.date, level.latest, level.previous) == (_day(1), 4.2, 4.1)
    assert _reader(db_session).history("DGS10") == (
        SeriesPoint(_day(3), 4.1),
        SeriesPoint(_day(1), 4.2),
    )


@pytest.mark.parametrize("infinite", _INFINITE)
def test_a_non_finite_newest_value_leaves_latest_and_previous(
    db_session: Session, infinite: float
) -> None:
    _store(db_session, "DGS10", {_day(0): infinite}, stamp=_LATER_FETCH)
    _store(db_session, "DGS10", {_day(1): 4.2, _day(2): 4.1})

    level = _level(db_session)

    assert (level.date, level.latest, level.previous) == (_day(1), 4.2, 4.1)
    assert level.updated_at == _FETCHED


def test_two_non_finite_newest_values_do_not_drop_the_series(
    db_session: Session,
) -> None:
    above, below = _INFINITE
    _store(
        db_session,
        "DGS10",
        {_day(0): above, _day(1): below, _day(2): 4.2, _day(3): 4.1},
    )

    level = _level(db_session)

    assert (level.date, level.latest, level.previous) == (_day(2), 4.2, 4.1)


@pytest.mark.parametrize("infinite", _INFINITE)
def test_a_non_finite_value_on_the_look_back_date_is_passed_over(
    db_session: Session, infinite: float
) -> None:
    _store(db_session, "DGS10", {_day(0): 4.3, _day(365): infinite, _day(366): 3.6})

    assert _level(db_session).year_ago == 3.6


def test_a_non_finite_value_takes_no_place_under_the_history_cap(
    db_session: Session,
) -> None:
    finite = {_day(back): float(back) for back in range(1, SERIES_LIMIT + 1)}
    _store(db_session, "USRECDM", finite | {_day(0): float("inf")})

    assert len(_reader(db_session).history("USRECDM")) == SERIES_LIMIT


def test_the_stamp_is_the_fetch_of_the_latest_value(db_session: Session) -> None:
    _store(db_session, "DGS10", {_day(400): 3.0}, stamp=_EARLIER_FETCH)
    _store(db_session, "DGS10", {_day(0): 4.3})

    assert _level(db_session).updated_at == _FETCHED


def test_levels_follow_the_ids_and_leave_out_a_series_with_no_value(
    db_session: Session,
) -> None:
    _store(db_session, "DGS10", {_LATEST: 4.3})
    _store(db_session, "VIXCLS", {_LATEST: 14.0})
    _store(db_session, "T10Y2Y", {_LATEST: None})

    levels = _reader(db_session).levels(["VIXCLS", "T10Y2Y", "UNKNOWN", "DGS10"])

    assert [level.series_id for level in levels] == ["VIXCLS", "DGS10"]


def test_no_series_asked_reads_nothing(db_session: Session) -> None:
    with captured_sql(db_session) as statements:
        assert _reader(db_session).levels([]) == ()

    assert statements == []


def test_history_is_capped_and_oldest_first(db_session: Session) -> None:
    extra = 3
    _store(
        db_session,
        "USRECDM",
        {_day(back): float(back) for back in range(SERIES_LIMIT + extra)},
    )

    points = _reader(db_session).history("USRECDM")

    assert len(points) == SERIES_LIMIT
    assert points[0] == SeriesPoint(_day(SERIES_LIMIT - 1), float(SERIES_LIMIT - 1))
    assert points[-1] == SeriesPoint(_LATEST, 0.0)
    assert [point.date for point in points] == sorted(point.date for point in points)


def test_a_series_with_nothing_stored_has_no_history(db_session: Session) -> None:
    assert _reader(db_session).history("DGS10") == ()


def test_every_statement_has_a_limit(db_session: Session) -> None:
    _store(db_session, "DGS10", {_day(0): 4.3, _day(400): 3.0})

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
    repository = EconomicReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        getattr(repository, name)(*arguments)

    assert session.rollbacks == 1
