"""Tests for ``SecuritySummaryReadRepository``, the reader behind the SEC hub screen.

The summary reads stamps and counts only. It runs on the in-memory SQLite database of
the unit suite, so these tests pin the aggregation (counts, newest dates and stamps, the
rating-snapshot sum, the statement groups) and the empty case; the read-only transaction
is covered by ``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    READ_TIMEOUT_MS,
    PeriodKind,
    SecuritySummary,
    StatementKind,
    StatementSummary,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction,
    AnalystPriceTarget,
    AnalystRecommendation,
    EarningsEstimate,
    EpsRevisions,
    EpsTrend,
    FinancialStatement,
    GrowthEstimate,
    RevenueEstimate,
    TickerProfile,
)
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import SecuritySummaryReader
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views._statement_groups import (
    statement_groups,
)
from portopt_db.repositories.instrument_views.summary_reader import (
    SecuritySummaryReadRepository,
)


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _statement(
    instrument: Instrument,
    kind: str,
    period: str,
    period_date: dt.date,
    *,
    line_item: str = "Total Revenue",
    updated_at: dt.datetime = _stamp(1),
) -> FinancialStatement:
    return FinancialStatement(
        instrument_id=instrument.id,
        statement_type=kind,
        period_type=period,
        period_date=period_date,
        line_item=line_item,
        value=1.0,
        currency_code="USD",
        updated_at=updated_at,
    )


def _action(instrument: Instrument, date: dt.date, firm: str) -> AnalystAction:
    return AnalystAction(
        instrument_id=instrument.id,
        action_date=date,
        firm=firm,
        to_grade="Buy",
    )


def _rating(
    instrument: Instrument, period: str, updated_at: dt.datetime, **counts: int | None
) -> AnalystRecommendation:
    return AnalystRecommendation(
        instrument_id=instrument.id, period=period, updated_at=updated_at, **counts
    )


def _empty_summary(**overrides: Any) -> SecuritySummary:
    fields: dict[str, Any] = {
        "profile_updated_at": None,
        "statements": (),
        "estimates_updated_at": None,
        "analyst_count": None,
        "recommendations_updated_at": None,
        "actions_total": 0,
        "last_action": None,
        "target_updated_at": None,
    }
    fields.update(overrides)
    return SecuritySummary(**fields)


def test_repository_implements_the_summary_port(db_session: Session) -> None:
    assert isinstance(SecuritySummaryReadRepository(db_session), SecuritySummaryReader)


def test_an_instrument_with_nothing_stored_gets_zero_counts_and_no_dates(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary == _empty_summary()


def test_an_unknown_instrument_is_summarised_as_empty(db_session: Session) -> None:
    assert SecuritySummaryReadRepository(db_session).summary(uuid.uuid4()) == (
        _empty_summary()
    )


def test_the_profile_target_and_rating_stamps_are_reported(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session, TickerProfile(instrument_id=instrument.id, updated_at=_stamp(11))
    )
    add_and_flush(
        db_session,
        AnalystPriceTarget(instrument_id=instrument.id, updated_at=_stamp(10)),
    )
    db_session.add_all(
        [
            _rating(instrument, "0m", _stamp(9), buy=1),
            _rating(instrument, "-1m", _stamp(12), buy=1),
            _rating(instrument, "-2m", _stamp(8), buy=1),
        ]
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.profile_updated_at == _stamp(11)
    assert summary.target_updated_at == _stamp(10)
    assert summary.recommendations_updated_at == _stamp(12)


def test_the_estimates_stamp_is_the_newest_of_the_five_tables(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    uid = instrument.id
    db_session.add_all(
        [
            EarningsEstimate(instrument_id=uid, period="0q", updated_at=_stamp(2)),
            RevenueEstimate(instrument_id=uid, period="0q", updated_at=_stamp(3)),
            GrowthEstimate(instrument_id=uid, period="0q", updated_at=_stamp(4)),
            EpsTrend(instrument_id=uid, period="0q", updated_at=_stamp(5)),
            EpsRevisions(instrument_id=uid, period="0q", updated_at=_stamp(9)),
            EpsRevisions(instrument_id=uid, period="0y", updated_at=_stamp(6)),
        ]
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.estimates_updated_at == _stamp(9)


@pytest.mark.parametrize(
    "table",
    [EarningsEstimate, RevenueEstimate, GrowthEstimate, EpsTrend, EpsRevisions],
)
def test_each_estimate_table_alone_provides_the_stamp(
    db_session: Session, table: type
) -> None:
    instrument = _instrument(db_session)
    db_session.add(
        table(instrument_id=instrument.id, period="0y", updated_at=_stamp(7))
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.estimates_updated_at == _stamp(7)


def test_actions_are_counted_with_the_newest_date(db_session: Session) -> None:
    instrument = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _action(instrument, dt.date(2026, 10, 1), "Firm A"),
            _action(instrument, dt.date(2026, 12, 3), "Firm B"),
            _action(instrument, dt.date(2026, 11, 20), "Firm C"),
            _action(other, dt.date(2026, 12, 10), "Firm A"),
        ]
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.actions_total == 3
    assert summary.last_action == dt.date(2026, 12, 3)


def test_the_analyst_count_sums_the_five_counts_of_the_current_snapshot(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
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
            # An older snapshot is not part of the current count.
            _rating(instrument, "-1m", _stamp(1), strong_buy=50, buy=50),
        ]
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.analyst_count == 38


def test_a_snapshot_with_some_missing_counts_sums_the_ones_it_has(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    add_and_flush(db_session, _rating(instrument, "0m", _stamp(1), buy=4, hold=None))

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.analyst_count == 4


def test_a_current_snapshot_of_zeros_counts_zero_analysts(db_session: Session) -> None:
    instrument = _instrument(db_session)
    add_and_flush(
        db_session,
        _rating(
            instrument,
            "0m",
            _stamp(1),
            strong_buy=0,
            buy=0,
            hold=0,
            sell=0,
            strong_sell=0,
        ),
    )

    assert SecuritySummaryReadRepository(db_session).summary(instrument.id) == (
        _empty_summary(analyst_count=0, recommendations_updated_at=_stamp(1))
    )


@pytest.mark.parametrize(
    "ratings",
    [
        pytest.param([], id="no-snapshot"),
        pytest.param([("-1m", {"buy": 3})], id="only-an-older-snapshot"),
        pytest.param([("0m", {})], id="a-current-snapshot-with-every-count-empty"),
    ],
)
def test_the_analyst_count_is_none_without_a_usable_current_snapshot(
    db_session: Session, ratings: list[tuple[str, dict[str, int]]]
) -> None:
    instrument = _instrument(db_session)
    for period, counts in ratings:
        db_session.add(_rating(instrument, period, _stamp(1), **counts))
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.analyst_count is None


def test_the_summary_lists_the_stored_statement_groups(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _statement(instrument, "income_statement", "annual", dt.date(2025, 9, 27)),
        ]
    )
    db_session.flush()

    summary = SecuritySummaryReadRepository(db_session).summary(instrument.id)

    assert summary.statements == (
        StatementSummary(
            kind=StatementKind.INCOME,
            period_kind=PeriodKind.ANNUAL,
            periods=1,
            newest=dt.date(2025, 9, 27),
            fetched_at=_stamp(1),
        ),
    )


def test_statement_groups_count_distinct_period_dates_and_find_the_newest(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            # Several line items of one period count as one period.
            _statement(
                instrument,
                "income_statement",
                "annual",
                dt.date(2025, 9, 27),
                line_item="Total Revenue",
                updated_at=_stamp(3),
            ),
            _statement(
                instrument,
                "income_statement",
                "annual",
                dt.date(2025, 9, 27),
                line_item="Net Income",
                updated_at=_stamp(5),
            ),
            _statement(
                instrument,
                "income_statement",
                "annual",
                dt.date(2024, 9, 28),
                line_item="Total Revenue",
                updated_at=_stamp(4),
            ),
        ]
    )
    db_session.flush()

    assert statement_groups(db_session, instrument.id) == [
        StatementSummary(
            kind=StatementKind.INCOME,
            period_kind=PeriodKind.ANNUAL,
            periods=2,
            newest=dt.date(2025, 9, 27),
            fetched_at=_stamp(5),
        )
    ]


def test_statement_groups_are_listed_in_screen_order(db_session: Session) -> None:
    """Income, balance sheet, cash flow, valuation; annual before quarterly."""
    instrument = _instrument(db_session)
    stored = [
        ("valuation_measures", "point_in_time"),
        ("cashflow", "quarterly"),
        ("income_statement", "quarterly"),
        ("balance_sheet", "annual"),
        ("income_statement", "annual"),
        ("cashflow", "annual"),
    ]
    db_session.add_all(
        _statement(instrument, kind, period, dt.date(2025, 6, 30))
        for kind, period in stored
    )
    db_session.flush()

    groups = statement_groups(db_session, instrument.id)

    assert [(g.kind.value, g.period_kind.value) for g in groups] == [
        ("income_statement", "annual"),
        ("income_statement", "quarterly"),
        ("balance_sheet", "annual"),
        ("cashflow", "annual"),
        ("cashflow", "quarterly"),
        ("valuation_measures", "point_in_time"),
    ]


def test_statement_groups_skip_stored_types_the_screens_do_not_know(
    db_session: Session,
) -> None:
    """``earnings`` appears in the model's comment but no code writes it."""
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _statement(instrument, "earnings", "annual", dt.date(2025, 6, 30)),
            _statement(
                instrument, "income_statement", "semiannual", dt.date(2025, 6, 30)
            ),
        ]
    )
    db_session.flush()

    assert statement_groups(db_session, instrument.id) == []


def test_statement_groups_ignore_other_instruments(db_session: Session) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    add_and_flush(
        db_session,
        _statement(other, "income_statement", "annual", dt.date(2025, 6, 30)),
    )

    assert statement_groups(db_session, mine.id) == []


def test_statement_groups_of_an_instrument_with_none_is_an_empty_list(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert statement_groups(db_session, instrument.id) == []


def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    SecuritySummaryReadRepository(db_session).summary(uuid.uuid4())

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
    repository = SecuritySummaryReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        repository.summary(uuid.uuid4())

    assert session.rollbacks == 1
