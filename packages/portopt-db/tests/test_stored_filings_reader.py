"""Tests for ``FilingsReadRepository``, the reader behind the FIL filings screen.

The reader returns an instrument's newest SEC filings cut at a fixed limit, the uncapped
total, the count per form type and the newest stamp. It runs on the in-memory SQLite
database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import SecFiling
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import FilingsReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.filings_reader import (
    FilingsReadRepository,
)
from portopt_db.stored_views import FILINGS_LIMIT, Filing, FilingsView, FormCount

_SEEDED_FILINGS = 250
_FIRST_DAY = dt.date(2026, 1, 1)


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _filing(
    instrument: Instrument,
    filing_date: dt.date,
    form_type: str = "8-K",
    title: str = "Current report",
    **fields: object,
) -> SecFiling:
    return SecFiling(
        instrument_id=instrument.id,
        filing_date=filing_date,
        form_type=form_type,
        title=title,
        **fields,
    )


def _daily_filings(instrument: Instrument, count: int) -> list[SecFiling]:
    """Build ``count`` filings, one a day, so a larger date is a newer filing."""
    return [
        _filing(
            instrument,
            _FIRST_DAY + dt.timedelta(days=offset),
            title=f"Filing {offset:03d}",
            updated_at=_stamp(1),
        )
        for offset in range(count)
    ]


def _seed(session: Session, *rows: SecFiling) -> None:
    session.add_all(rows)
    session.flush()


def _read(session: Session, instrument: Instrument) -> FilingsView:
    return FilingsReadRepository(session).filings(instrument.id)


def test_repository_implements_the_filings_port(db_session: Session) -> None:
    assert isinstance(FilingsReadRepository(db_session), FilingsReader)


def test_an_instrument_with_nothing_stored_gets_empty_tuples_a_zero_total_and_no_stamp(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == FilingsView((), 0, (), None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    view = FilingsReadRepository(db_session).filings(uuid.uuid4())

    assert view == FilingsView((), 0, (), None)


def test_more_filings_than_the_limit_return_the_newest_and_the_full_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_daily_filings(instrument, _SEEDED_FILINGS))

    view = _read(db_session, instrument)

    assert len(view.filings) == FILINGS_LIMIT == 200
    assert view.total == _SEEDED_FILINGS
    assert [row.filing_date for row in view.filings] == [
        _FIRST_DAY + dt.timedelta(days=_SEEDED_FILINGS - 1 - rank)
        for rank in range(FILINGS_LIMIT)
    ]


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(FILINGS_LIMIT - 1, FILINGS_LIMIT - 1, id="one-below-the-limit"),
        pytest.param(FILINGS_LIMIT, FILINGS_LIMIT, id="at-the-limit"),
        pytest.param(FILINGS_LIMIT + 1, FILINGS_LIMIT, id="one-above-the-limit"),
    ],
)
def test_the_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, *_daily_filings(instrument, stored))

    view = _read(db_session, instrument)

    assert len(view.filings) == returned
    assert view.total == stored


def test_filings_of_one_day_are_ordered_by_form_then_title(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 11, 3)
    _seed(
        db_session,
        _filing(instrument, day, "8-K", "B report"),
        _filing(instrument, day, "10-Q", "Quarterly"),
        _filing(instrument, day, "8-K", "A report"),
        _filing(instrument, day + dt.timedelta(days=1), "4", "Statement"),
    )

    view = _read(db_session, instrument)

    assert [(row.form_type, row.title) for row in view.filings] == [
        ("4", "Statement"),
        ("10-Q", "Quarterly"),
        ("8-K", "A report"),
        ("8-K", "B report"),
    ]


def test_a_cut_inside_one_day_keeps_the_filings_that_sort_first(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 11, 3)
    _seed(
        db_session,
        *[
            _filing(instrument, day, title=f"Report {index:03d}")
            for index in range(FILINGS_LIMIT + 5)
        ],
    )

    view = _read(db_session, instrument)

    assert [row.title for row in view.filings] == [
        f"Report {index:03d}" for index in range(FILINGS_LIMIT)
    ]


def test_a_filing_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _filing(
            instrument,
            dt.date(2026, 10, 30),
            "10-K",
            "Annual report",
            url="https://example.test/10k",
        ),
    )

    (row,) = _read(db_session, instrument).filings

    assert row == Filing(
        dt.date(2026, 10, 30), "10-K", "Annual report", "https://example.test/10k"
    )


def test_a_filing_without_a_url_passes_none_through(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _filing(instrument, dt.date(2026, 10, 30)))

    (row,) = _read(db_session, instrument).filings

    assert row.url is None


def test_form_counts_run_from_the_most_frequent_then_by_name(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    forms = ["8-K"] * 3 + ["4"] * 2 + ["10-Q"] * 2 + ["10-K"]
    _seed(
        db_session,
        *[
            _filing(
                instrument,
                _FIRST_DAY + dt.timedelta(days=offset),
                form_type,
                f"Filing {offset}",
            )
            for offset, form_type in enumerate(forms)
        ],
    )

    view = _read(db_session, instrument)

    assert view.forms == (
        FormCount("8-K", 3),
        FormCount("10-Q", 2),
        FormCount("4", 2),
        FormCount("10-K", 1),
    )
    assert view.total == len(forms)


def test_form_counts_cover_every_stored_filing_not_only_the_cut(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *_daily_filings(instrument, _SEEDED_FILINGS),
        _filing(instrument, dt.date(2025, 1, 1), "10-K", "Oldest annual report"),
    )

    view = _read(db_session, instrument)

    assert view.forms == (FormCount("8-K", _SEEDED_FILINGS), FormCount("10-K", 1))
    assert view.total == _SEEDED_FILINGS + 1
    assert all(row.form_type == "8-K" for row in view.filings)


def test_the_stamp_is_the_newest_of_every_stored_filing(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _filing(instrument, dt.date(2026, 10, 1), title="A", updated_at=_stamp(2)),
        _filing(instrument, dt.date(2026, 10, 2), title="B", updated_at=_stamp(9)),
        _filing(instrument, dt.date(2026, 10, 3), title="C", updated_at=_stamp(4)),
    )

    assert _read(db_session, instrument).updated_at == _stamp(9)


def test_the_stamp_counts_even_for_a_filing_beyond_the_limit(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *_daily_filings(instrument, FILINGS_LIMIT),
        _filing(instrument, dt.date(2025, 1, 1), title="Oldest", updated_at=_stamp(20)),
    )

    view = _read(db_session, instrument)

    assert all(row.title != "Oldest" for row in view.filings)
    assert view.updated_at == _stamp(20)


def test_text_that_looks_like_markup_or_an_escape_is_not_altered(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    title = "[red]Report[/red]\x1b[31m"
    _seed(
        db_session,
        _filing(
            instrument,
            dt.date(2026, 10, 30),
            "[bold]8-K[/bold]",
            title,
            url="[link=x]https://example.test[/link]",
        ),
    )

    view = _read(db_session, instrument)

    assert view.filings[0] == Filing(
        dt.date(2026, 10, 30),
        "[bold]8-K[/bold]",
        title,
        "[link=x]https://example.test[/link]",
    )
    assert view.forms == (FormCount("[bold]8-K[/bold]", 1),)


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(db_session, _filing(other, dt.date(2026, 10, 30), updated_at=_stamp(1)))

    assert _read(db_session, mine) == FilingsView((), 0, (), None)


def test_two_instruments_sharing_the_table_each_read_their_own_rows(
    db_session: Session,
) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _filing(first, dt.date(2026, 10, 1), "10-K", updated_at=_stamp(3)),
        _filing(second, dt.date(2026, 10, 2), "8-K", updated_at=_stamp(5)),
        _filing(second, dt.date(2026, 10, 4), "8-K", "Other", updated_at=_stamp(6)),
    )

    one = _read(db_session, first)
    two = _read(db_session, second)

    assert (one.total, two.total) == (1, 2)
    assert (one.updated_at, two.updated_at) == (_stamp(3), _stamp(6))
    assert (one.forms, two.forms) == ((FormCount("10-K", 1),), (FormCount("8-K", 2),))


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    FilingsReadRepository(db_session).filings(uuid.uuid4())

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
    repository = FilingsReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.filings(uuid.uuid4())

    assert session.rollbacks == 1
