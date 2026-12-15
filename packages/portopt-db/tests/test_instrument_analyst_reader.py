"""Tests for ``AnalystReadRepository``, the reader behind the ANR analyst panels.

The reader returns every rating snapshot in the order of its month offset, the one
price-target row, and the newest rating changes under a fixed limit together with the
uncapped total. It runs on the in-memory SQLite database of the unit suite; the
read-only transaction is covered by ``test_read_only_helper.py`` and
``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from types import SimpleNamespace
from typing import NoReturn, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    ANALYST_ACTION_LIMIT,
    READ_TIMEOUT_MS,
    AnalystAction,
    AnalystView,
    PriceTarget,
    RecommendationRow,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction as StoredAction,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystPriceTarget,
    AnalystRecommendation,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import AnalystReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.analyst_reader import (
    AnalystReadRepository,
)

_FIRST_DAY = dt.date(2026, 1, 1)


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _rating(
    instrument: Instrument, period: str, updated_at: dt.datetime, **counts: int | None
) -> AnalystRecommendation:
    return AnalystRecommendation(
        instrument_id=instrument.id, period=period, updated_at=updated_at, **counts
    )


def _action(
    instrument: Instrument,
    date: dt.date,
    firm: str = "Firm A",
    to_grade: str = "Buy",
    **fields: str | None,
) -> StoredAction:
    return StoredAction(
        instrument_id=instrument.id,
        action_date=date,
        firm=firm,
        to_grade=to_grade,
        **fields,
    )


def _daily_actions(instrument: Instrument, count: int) -> list[StoredAction]:
    return [
        _action(instrument, _FIRST_DAY + dt.timedelta(days=day), f"Firm {day}")
        for day in range(count)
    ]


def _periods(view: AnalystView) -> list[str]:
    return [row.period for row in view.recommendations]


def _read(session: Session, instrument: Instrument) -> AnalystView:
    return AnalystReadRepository(session).analysts(instrument.id)


def test_repository_implements_the_analyst_port(db_session: Session) -> None:
    assert isinstance(AnalystReadRepository(db_session), AnalystReader)


def test_an_instrument_with_nothing_stored_gets_empty_tuples_and_a_zero_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert _read(db_session, instrument) == AnalystView(
        recommendations=(),
        target=None,
        actions=(),
        actions_total=0,
        recommendations_updated_at=None,
    )


def test_an_unknown_instrument_is_read_as_empty(db_session: Session) -> None:
    view = AnalystReadRepository(db_session).analysts(uuid.uuid4())

    assert view == AnalystView((), None, (), 0, None)


def test_snapshots_are_ordered_by_their_signed_month_offset(
    db_session: Session,
) -> None:
    """``-10m`` is older than ``-2m``, which an alphabetical sort would reverse."""
    instrument = _instrument(db_session)
    db_session.add_all(
        _rating(instrument, period, _stamp(1), buy=1)
        for period in ("-10m", "-2m", "0m", "-3m", "-1m")
    )
    db_session.flush()

    assert _periods(_read(db_session, instrument)) == [
        "0m",
        "-1m",
        "-2m",
        "-3m",
        "-10m",
    ]


def test_a_label_that_is_not_a_month_offset_follows_the_known_ones(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _rating(instrument, period, _stamp(1), buy=1)
        for period in ("zeta", "-1m", "alpha", "0m")
    )
    db_session.flush()

    assert _periods(_read(db_session, instrument)) == ["0m", "-1m", "alpha", "zeta"]


def test_a_snapshot_keeps_its_counts_as_integers(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _rating(
            instrument,
            "0m",
            _stamp(1),
            strong_buy=5,
            buy=20,
            hold=10,
            sell=2,
            strong_sell=1,
        ),
    )

    (row,) = _read(db_session, instrument).recommendations

    assert row == RecommendationRow(
        period="0m", strong_buy=5, buy=20, hold=10, sell=2, strong_sell=1
    )
    assert all(
        type(count) is int
        for count in (row.strong_buy, row.buy, row.hold, row.sell, row.strong_sell)
    )


def test_an_empty_snapshot_is_returned_with_its_counts_missing(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _rating(instrument, "0m", _stamp(1)))

    assert _read(db_session, instrument).recommendations == (
        RecommendationRow("0m", None, None, None, None, None),
    )


def test_a_zero_count_is_not_a_missing_one(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _rating(instrument, "0m", _stamp(1), buy=0, hold=None))

    (row,) = _read(db_session, instrument).recommendations

    assert (row.buy, row.hold) == (0, None)


def test_the_snapshot_stamp_is_the_newest_among_the_rows(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _rating(instrument, "0m", _stamp(9), buy=1),
            _rating(instrument, "-1m", _stamp(12), buy=1),
            _rating(instrument, "-2m", _stamp(8), buy=1),
        ]
    )
    db_session.flush()

    assert _read(db_session, instrument).recommendations_updated_at == _stamp(12)


def test_the_target_stamp_does_not_move_the_snapshot_stamp(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _rating(instrument, "0m", _stamp(2), buy=1))
    add_and_flush(
        db_session,
        AnalystPriceTarget(instrument_id=instrument.id, updated_at=_stamp(9)),
    )

    view = _read(db_session, instrument)

    assert view.recommendations_updated_at == _stamp(2)
    assert view.target is not None
    assert view.target.updated_at == _stamp(9)


def test_the_price_targets_are_read_as_decimals(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        AnalystPriceTarget(
            instrument_id=instrument.id,
            current=195.5,
            low=150.25,
            high=250,
            mean=210.1,
            median=205,
            updated_at=_stamp(4),
        ),
    )

    assert _read(db_session, instrument).target == PriceTarget(
        current=Decimal("195.5"),
        low=Decimal("150.25"),
        high=Decimal("250"),
        mean=Decimal("210.1"),
        median=Decimal("205"),
        updated_at=_stamp(4),
    )


def test_a_target_row_with_missing_values_keeps_the_gaps(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        AnalystPriceTarget(instrument_id=instrument.id, mean=210, updated_at=_stamp(4)),
    )

    assert _read(db_session, instrument).target == PriceTarget(
        current=None,
        low=None,
        high=None,
        mean=Decimal("210"),
        median=None,
        updated_at=_stamp(4),
    )


def test_a_non_finite_target_value_is_read_as_missing(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        AnalystPriceTarget(
            instrument_id=instrument.id, mean=float("nan"), updated_at=_stamp(4)
        ),
    )

    target = _read(db_session, instrument).target

    assert target is not None
    assert target.mean is None


def test_actions_are_returned_newest_first(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _action(instrument, dt.date(2026, 10, 1), "Firm A"),
            _action(instrument, dt.date(2026, 12, 3), "Firm B"),
            _action(instrument, dt.date(2026, 11, 20), "Firm C"),
        ]
    )
    db_session.flush()

    view = _read(db_session, instrument)

    assert [a.action_date for a in view.actions] == [
        dt.date(2026, 12, 3),
        dt.date(2026, 11, 20),
        dt.date(2026, 10, 1),
    ]
    assert view.actions_total == 3


def test_actions_of_one_day_are_ordered_by_firm_then_grade(db_session: Session) -> None:
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    db_session.add_all(
        [
            _action(instrument, day, "Zeta Bank", "Buy"),
            _action(instrument, day, "Alpha Bank", "Sell"),
            _action(instrument, day, "Alpha Bank", "Buy"),
        ]
    )
    db_session.flush()

    actions = _read(db_session, instrument).actions

    assert [(a.firm, a.to_grade) for a in actions] == [
        ("Alpha Bank", "Buy"),
        ("Alpha Bank", "Sell"),
        ("Zeta Bank", "Buy"),
    ]


def test_an_action_carries_its_stored_fields(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _action(
            instrument,
            dt.date(2026, 12, 3),
            "Morgan",
            "Overweight",
            from_grade="Neutral",
            action="up",
        ),
    )

    assert _read(db_session, instrument).actions == (
        AnalystAction(
            action_date=dt.date(2026, 12, 3),
            firm="Morgan",
            from_grade="Neutral",
            to_grade="Overweight",
            action="up",
        ),
    )


def test_empty_and_missing_text_passes_through_unchanged(db_session: Session) -> None:
    """An empty ``firm`` or ``to_grade`` means Yahoo gave none; NULL stays NULL."""
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _action(instrument, dt.date(2026, 12, 3), "", "", from_grade=""),
            _action(instrument, dt.date(2026, 12, 2), "Firm A", "Buy"),
        ]
    )
    db_session.flush()

    blank, unset = _read(db_session, instrument).actions

    assert (blank.firm, blank.from_grade, blank.to_grade, blank.action) == (
        "",
        "",
        "",
        None,
    )
    assert (unset.from_grade, unset.action) == (None, None)


def test_text_that_looks_like_markup_or_an_escape_is_not_altered(
    db_session: Session,
) -> None:
    """Stripping and escaping are the screen's job, not the reader's."""
    instrument = _instrument(db_session)
    firm = "[red]Firm[/]\x1b[31m"
    add_and_flush(db_session, _action(instrument, dt.date(2026, 12, 3), firm))

    assert _read(db_session, instrument).actions[0].firm == firm


def test_more_actions_than_the_limit_return_the_newest_and_the_full_total(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    total = 250
    db_session.add_all(_daily_actions(instrument, total))
    db_session.flush()

    view = _read(db_session, instrument)

    assert len(view.actions) == ANALYST_ACTION_LIMIT == 200
    assert view.actions_total == total
    assert [a.action_date for a in view.actions] == [
        _FIRST_DAY + dt.timedelta(days=total - 1 - rank) for rank in range(200)
    ]


@pytest.mark.parametrize(
    ("stored", "returned"),
    [
        pytest.param(199, 199, id="one-below-the-limit"),
        pytest.param(200, 200, id="at-the-limit"),
        pytest.param(201, 200, id="one-above-the-limit"),
    ],
)
def test_the_limit_boundary_is_exact(
    db_session: Session, stored: int, returned: int
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(_daily_actions(instrument, stored))
    db_session.flush()

    view = _read(db_session, instrument)

    assert (len(view.actions), view.actions_total) == (returned, stored)


def test_a_cut_inside_one_day_keeps_the_firms_that_sort_first(
    db_session: Session,
) -> None:
    """Which of the day's actions survive the limit does not depend on insert order."""
    instrument = _instrument(db_session)
    day = dt.date(2026, 12, 3)
    firms = [f"Firm {rank:03d}" for rank in range(ANALYST_ACTION_LIMIT + 1)]
    db_session.add_all(_action(instrument, day, firm) for firm in reversed(firms))
    db_session.flush()

    view = _read(db_session, instrument)

    assert [a.firm for a in view.actions] == firms[:ANALYST_ACTION_LIMIT]
    assert view.actions_total == ANALYST_ACTION_LIMIT + 1


def test_other_instruments_are_ignored(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _action(other, dt.date(2026, 12, 10), "Firm A"),
            _rating(other, "0m", _stamp(10), buy=7),
            AnalystPriceTarget(instrument_id=other.id, mean=1, updated_at=_stamp(1)),
        ]
    )
    db_session.flush()

    assert _read(db_session, mine) == AnalystView((), None, (), 0, None)


def test_two_instruments_sharing_the_tables_each_read_their_own_rows(
    db_session: Session,
) -> None:
    first = _instrument(db_session)
    second = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _rating(first, "0m", _stamp(3), buy=1),
            _rating(first, "-1m", _stamp(3), buy=2),
            _rating(second, "0m", _stamp(5), buy=9),
            _action(first, dt.date(2026, 12, 1), "Firm A"),
            _action(second, dt.date(2026, 12, 2), "Firm A"),
            _action(second, dt.date(2026, 12, 4), "Firm B"),
            AnalystPriceTarget(instrument_id=first.id, mean=10, updated_at=_stamp(3)),
            AnalystPriceTarget(instrument_id=second.id, mean=20, updated_at=_stamp(5)),
        ]
    )
    db_session.flush()

    one = _read(db_session, first)
    two = _read(db_session, second)

    assert (_periods(one), _periods(two)) == (["0m", "-1m"], ["0m"])
    assert (one.actions_total, two.actions_total) == (1, 2)
    assert (one.recommendations_updated_at, two.recommendations_updated_at) == (
        _stamp(3),
        _stamp(5),
    )
    assert one.target is not None
    assert two.target is not None
    assert (one.target.mean, two.target.mean) == (Decimal("10"), Decimal("20"))


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    AnalystReadRepository(db_session).analysts(uuid.uuid4())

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
    repository = AnalystReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.analysts(uuid.uuid4())

    assert session.rollbacks == 1
