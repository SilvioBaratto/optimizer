"""Tests for ``HoldersReadRepository``, the reader behind the HDS holders screen.

The reader returns the one ownership-breakdown row and the institutional and fund
holders, largest position first and cut at a fixed limit. It runs on the in-memory
SQLite database of the unit suite; the read-only transaction is covered by
``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from decimal import Decimal
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.yfinance_data import (
    InstitutionalHolder,
    MajorHolders,
    MutualFundHolder,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import HoldersReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.holders_reader import (
    HoldersReadRepository,
)
from portopt_db.stored_views import HOLDER_LIMIT, HolderRow, HoldersView
from portopt_db.stored_views import MajorHolders as MajorHoldersView

_SEEDED_HOLDERS = 150
_BASE_SHARES = 1_000
_REPORTED = dt.date(2026, 9, 30)

HolderBuilder = Callable[..., InstitutionalHolder | MutualFundHolder]


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _read(session: Session, instrument: Instrument) -> HoldersView:
    return HoldersReadRepository(session).holders(instrument.id)


def _institution(
    instrument: Instrument, name: str, shares: int | None, **fields: object
) -> InstitutionalHolder:
    return InstitutionalHolder(
        instrument_id=instrument.id, holder_name=name, shares=shares, **fields
    )


def _fund(
    instrument: Instrument, name: str, shares: int | None, **fields: object
) -> MutualFundHolder:
    return MutualFundHolder(
        instrument_id=instrument.id, holder_name=name, shares=shares, **fields
    )


def _seed_ranked(
    session: Session, instrument: Instrument, build: HolderBuilder, count: int
) -> None:
    """Seed ``count`` holders whose shares grow with their rank, smallest first."""
    session.add_all(
        build(
            instrument,
            f"Holder {rank:03d}",
            _BASE_SHARES + rank,
            updated_at=_stamp(1),
        )
        for rank in range(count)
    )
    session.flush()


def _names(rows: tuple[HolderRow, ...]) -> list[str]:
    return [row.name for row in rows]


def test_repository_implements_the_holders_port(db_session: Session) -> None:
    assert isinstance(HoldersReadRepository(db_session), HoldersReader)


def test_an_instrument_with_nothing_stored_gets_empty_tuples_and_no_stamp(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == HoldersView(None, (), (), None)


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    view = HoldersReadRepository(db_session).holders(uuid.uuid4())

    assert view == HoldersView(None, (), (), None)


def test_the_breakdown_is_read_as_fractions_and_a_count(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        MajorHolders(
            instrument_id=instrument.id,
            insiders_percent_held=0.0212,
            institutions_percent_held=255.87,
            institutions_float_percent_held=0.6,
            institutions_count=5_432,
            updated_at=_stamp(4),
        ),
    )

    assert _read(db_session, instrument).major == MajorHoldersView(
        insiders_percent=Decimal("0.0212"),
        institutions_percent=Decimal("255.87"),
        institutions_float_percent=Decimal("0.6"),
        institutions_count=5_432,
    )


def test_a_breakdown_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        MajorHolders(
            instrument_id=instrument.id, institutions_count=0, updated_at=_stamp(4)
        ),
    )

    assert _read(db_session, instrument).major == MajorHoldersView(
        insiders_percent=None,
        institutions_percent=None,
        institutions_float_percent=None,
        institutions_count=0,
    )


def test_a_holder_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _institution(
            instrument,
            "Vanguard Group Inc",
            1_300_000_000,
            date_reported=_REPORTED,
            value=250_000_000_000,
            pct_held=0.0912,
            updated_at=_stamp(4),
        ),
    )

    (row,) = _read(db_session, instrument).institutions

    assert row == HolderRow(
        name="Vanguard Group Inc",
        date_reported=_REPORTED,
        shares=1_300_000_000,
        value=250_000_000_000,
        pct_held=Decimal("0.0912"),
    )
    assert type(row.shares) is int
    assert type(row.value) is int


def test_a_holder_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session, _institution(instrument, "Quiet Fund", None, updated_at=_stamp(4))
    )

    assert _read(db_session, instrument).institutions == (
        HolderRow("Quiet Fund", None, None, None, None),
    )


def test_holders_are_ordered_by_shares_with_missing_shares_last(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _institution(instrument, "Gamma", None, updated_at=_stamp(1)),
            _institution(instrument, "Beta", 500, updated_at=_stamp(1)),
            _institution(instrument, "Alpha", 900, updated_at=_stamp(1)),
            _institution(instrument, "Delta", None, updated_at=_stamp(1)),
        ]
    )
    db_session.flush()

    assert _names(_read(db_session, instrument).institutions) == [
        "Alpha",
        "Beta",
        "Delta",
        "Gamma",
    ]


def test_holders_with_equal_shares_are_ordered_by_name(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _institution(instrument, name, 100, updated_at=_stamp(1))
        for name in ("Zeta", "Alpha", "Mu")
    )
    db_session.flush()

    assert _names(_read(db_session, instrument).institutions) == [
        "Alpha",
        "Mu",
        "Zeta",
    ]


def test_a_zero_position_is_not_a_missing_one(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _institution(instrument, "Unknown", None, updated_at=_stamp(1)),
            _institution(instrument, "Sold out", 0, updated_at=_stamp(1)),
        ]
    )
    db_session.flush()

    assert _names(_read(db_session, instrument).institutions) == [
        "Sold out",
        "Unknown",
    ]


def test_more_institutions_than_the_limit_return_the_largest(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed_ranked(db_session, instrument, _institution, _SEEDED_HOLDERS)

    rows = _read(db_session, instrument).institutions

    assert len(rows) == HOLDER_LIMIT == 100
    assert _names(rows) == [
        f"Holder {rank:03d}"
        for rank in range(_SEEDED_HOLDERS - 1, _SEEDED_HOLDERS - 1 - HOLDER_LIMIT, -1)
    ]


def test_more_funds_than_the_limit_return_the_largest(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed_ranked(db_session, instrument, _fund, _SEEDED_HOLDERS)

    rows = _read(db_session, instrument).funds

    assert len(rows) == HOLDER_LIMIT
    assert rows[0].shares == _BASE_SHARES + _SEEDED_HOLDERS - 1
    assert rows[-1].shares == _BASE_SHARES + _SEEDED_HOLDERS - HOLDER_LIMIT


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(HOLDER_LIMIT - 1, HOLDER_LIMIT - 1, id="one-below-the-limit"),
        pytest.param(HOLDER_LIMIT, HOLDER_LIMIT, id="at-the-limit"),
        pytest.param(HOLDER_LIMIT + 1, HOLDER_LIMIT, id="one-above-the-limit"),
    ],
)
def test_the_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    _seed_ranked(db_session, instrument, _institution, stored)

    assert len(_read(db_session, instrument).institutions) == returned


def test_a_missing_position_is_cut_before_a_known_one(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed_ranked(db_session, instrument, _institution, HOLDER_LIMIT)
    add_and_flush(
        db_session, _institution(instrument, "No shares", None, updated_at=_stamp(1))
    )

    assert "No shares" not in _names(_read(db_session, instrument).institutions)


def test_institutions_and_funds_are_read_from_their_own_tables(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _institution(instrument, "Big Bank", 10, updated_at=_stamp(1)),
            _fund(instrument, "Index Fund", 20, updated_at=_stamp(1)),
            _fund(instrument, "Growth Fund", 30, updated_at=_stamp(1)),
        ]
    )
    db_session.flush()

    view = _read(db_session, instrument)

    assert _names(view.institutions) == ["Big Bank"]
    assert _names(view.funds) == ["Growth Fund", "Index Fund"]


def test_the_stamp_is_the_newest_among_everything_returned(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            MajorHolders(instrument_id=instrument.id, updated_at=_stamp(3)),
            _institution(instrument, "A", 10, updated_at=_stamp(5)),
            _fund(instrument, "B", 10, updated_at=_stamp(9)),
        ]
    )
    db_session.flush()

    assert _read(db_session, instrument).updated_at == _stamp(9)


def test_the_stamp_of_the_breakdown_counts_when_it_is_the_newest(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            MajorHolders(instrument_id=instrument.id, updated_at=_stamp(11)),
            _institution(instrument, "A", 10, updated_at=_stamp(5)),
        ]
    )
    db_session.flush()

    assert _read(db_session, instrument).updated_at == _stamp(11)


def test_a_holder_cut_by_the_limit_does_not_set_the_stamp(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed_ranked(db_session, instrument, _institution, HOLDER_LIMIT)
    add_and_flush(
        db_session, _institution(instrument, "Tiny", 1, updated_at=_stamp(28))
    )

    assert _read(db_session, instrument).updated_at == _stamp(1)


def test_text_that_looks_like_markup_or_an_escape_is_not_altered(
    db_session: Session,
) -> None:
    """Stripping and escaping are the screen's job, not the reader's."""
    instrument = _instrument(db_session)
    name = "[red]Fund[/]\x1b[31m"
    add_and_flush(db_session, _institution(instrument, name, 1, updated_at=_stamp(1)))

    assert _read(db_session, instrument).institutions[0].name == name


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            MajorHolders(
                instrument_id=other.id, institutions_count=9, updated_at=_stamp(1)
            ),
            _institution(other, "Big Bank", 10, updated_at=_stamp(2)),
            _fund(other, "Index Fund", 20, updated_at=_stamp(3)),
        ]
    )
    db_session.flush()

    assert _read(db_session, mine) == HoldersView(None, (), (), None)


def test_two_instruments_sharing_the_tables_each_read_their_own_rows(
    db_session: Session,
) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _institution(first, "Same Holder", 10, updated_at=_stamp(3)),
            _institution(second, "Same Holder", 99, updated_at=_stamp(5)),
        ]
    )
    db_session.flush()

    one = _read(db_session, first)
    two = _read(db_session, second)

    assert (one.institutions[0].shares, two.institutions[0].shares) == (10, 99)
    assert (one.updated_at, two.updated_at) == (_stamp(3), _stamp(5))


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    HoldersReadRepository(db_session).holders(uuid.uuid4())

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
    repository = HoldersReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.holders(uuid.uuid4())

    assert session.rollbacks == 1
