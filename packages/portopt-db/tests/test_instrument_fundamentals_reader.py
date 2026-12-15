"""Tests for the statement reads of ``FundamentalsReadRepository``, for the FA screen.

The repository runs on the in-memory SQLite database of the unit suite. What only a
server can show (the read-only transaction, the statement limit) is covered by
``test_read_only_helper.py`` for the helper and by ``tests/integration`` for the real
database; here the row selection (newest periods, the valuation panel plus calendar
quarter-ends), the pivot into one value per period and the group keys are pinned.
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

from portopt_db.instrument_views import (
    ANNUAL_PERIODS,
    QUARTERLY_PERIODS,
    READ_TIMEOUT_MS,
    VALUATION_QUARTER_ENDS,
    PeriodKind,
    StatementKind,
    StatementRow,
    StatementSummary,
    StatementTable,
)
from portopt_db.models.market_data.yfinance_data import FinancialStatement
from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories import read_only
from portopt_db.repositories.instrument_views.fundamentals_reader import (
    FundamentalsReadRepository,
)

_QUARTER_END_DAYS = ((3, 31), (6, 30), (9, 30), (12, 31))
_WEEKLY_PANELS = tuple(dt.date(2026, 12, 12) - dt.timedelta(weeks=n) for n in range(7))
_VALUATION = (StatementKind.VALUATION, PeriodKind.POINT_IN_TIME)


def _stamp(day: int) -> dt.datetime:
    return dt.datetime(2026, 12, day, 7, 0)


def _instrument(session: Session, ticker: str = "AAPL") -> Instrument:
    return seed_universe(session, ticker=ticker).instrument


def _quarter_end(index: int) -> dt.date:
    """The ``index``-th calendar quarter-end counted from 31 March 2020."""
    month, day = _QUARTER_END_DAYS[index % 4]
    return dt.date(2020 + index // 4, month, day)


def _row(
    instrument: Instrument,
    kind: StatementKind,
    period: PeriodKind,
    period_date: dt.date,
    *,
    line_item: str = "Total Revenue",
    value: float | None = 1.0,
    currency: str | None = "USD",
    updated_at: dt.datetime = _stamp(1),
) -> FinancialStatement:
    return FinancialStatement(
        instrument_id=instrument.id,
        statement_type=kind.value,
        period_type=period.value,
        period_date=period_date,
        line_item=line_item,
        value=value,
        currency_code=currency,
        updated_at=updated_at,
    )


def _seed_periods(
    session: Session,
    instrument: Instrument,
    group: tuple[StatementKind, PeriodKind],
    dates: list[dt.date],
) -> None:
    kind, period = group
    session.add_all(_row(instrument, kind, period, date) for date in dates)
    session.flush()


def _table(
    session: Session,
    instrument: Instrument,
    group: tuple[StatementKind, PeriodKind] = (
        StatementKind.INCOME,
        PeriodKind.ANNUAL,
    ),
) -> StatementTable | None:
    kind, period = group
    return FundamentalsReadRepository(session).statement_table(
        instrument.id, kind, period
    )


def _periods(table: StatementTable | None) -> tuple[dt.date, ...]:
    assert table is not None
    return table.periods


def test_annual_periods_are_capped_to_the_newest_eight(db_session: Session) -> None:
    instrument = _instrument(db_session)
    dates = [dt.date(2015 + n, 12, 31) for n in range(10)]
    _seed_periods(
        db_session, instrument, (StatementKind.INCOME, PeriodKind.ANNUAL), dates
    )

    table = _table(db_session, instrument)

    assert ANNUAL_PERIODS == 8
    assert _periods(table) == tuple(sorted(dates, reverse=True)[:8])


def test_a_group_with_exactly_the_cap_returns_every_period(db_session: Session) -> None:
    instrument = _instrument(db_session)
    dates = [dt.date(2018 + n, 12, 31) for n in range(ANNUAL_PERIODS)]
    group = (StatementKind.BALANCE, PeriodKind.ANNUAL)
    _seed_periods(db_session, instrument, group, dates)

    assert _periods(_table(db_session, instrument, group)) == tuple(
        sorted(dates, reverse=True)
    )


def test_quarterly_periods_are_capped_to_the_newest_twelve(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    dates = [_quarter_end(n) for n in range(14)]
    group = (StatementKind.CASH_FLOW, PeriodKind.QUARTERLY)
    _seed_periods(db_session, instrument, group, dates)

    table = _table(db_session, instrument, group)

    assert QUARTERLY_PERIODS == 12
    assert _periods(table) == tuple(sorted(dates, reverse=True)[:12])


def test_several_line_items_of_one_period_count_as_one_period(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _row(
            instrument,
            StatementKind.INCOME,
            PeriodKind.ANNUAL,
            dt.date(2015 + n, 12, 31),
            line_item=item,
        )
        for n in range(9)
        for item in ("Total Revenue", "Net Income", "Gross Profit")
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert len(table.periods) == ANNUAL_PERIODS
    assert [row.line_item for row in table.rows] == [
        "Gross Profit",
        "Net Income",
        "Total Revenue",
    ]


def test_the_table_carries_its_group_and_no_current_date_for_a_statement(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    group = (StatementKind.BALANCE, PeriodKind.QUARTERLY)
    _seed_periods(db_session, instrument, group, [dt.date(2026, 9, 30)])

    table = _table(db_session, instrument, group)

    assert table is not None
    assert table.kind is StatementKind.BALANCE
    assert table.period_kind is PeriodKind.QUARTERLY
    assert table.current_date is None


def test_the_groups_of_one_instrument_never_mix(db_session: Session) -> None:
    """Annual and quarterly rows of one statement and date, or two statements, differ."""
    instrument = _instrument(db_session)
    same_date = dt.date(2025, 12, 31)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                same_date,
                value=100.0,
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.QUARTERLY,
                same_date,
                value=25.0,
            ),
            _row(
                instrument,
                StatementKind.BALANCE,
                PeriodKind.ANNUAL,
                same_date,
                value=900.0,
            ),
        ]
    )
    db_session.flush()

    annual = _table(db_session, instrument)
    quarterly = _table(
        db_session, instrument, (StatementKind.INCOME, PeriodKind.QUARTERLY)
    )

    assert annual is not None
    assert annual.rows == (StatementRow("Total Revenue", (Decimal("100"),)),)
    assert quarterly is not None
    assert quarterly.rows == (StatementRow("Total Revenue", (Decimal("25"),)),)


def test_a_line_item_present_in_one_period_is_none_in_the_others(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    newest, older = dt.date(2025, 12, 31), dt.date(2024, 12, 31)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                newest,
                line_item="Total Revenue",
                value=300.0,
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                older,
                line_item="Total Revenue",
                value=200.0,
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                older,
                line_item="Special Income",
                value=7.0,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.periods == (newest, older)
    assert table.rows == (
        StatementRow("Special Income", (None, Decimal("7"))),
        StatementRow("Total Revenue", (Decimal("300"), Decimal("200"))),
    )


def test_a_stored_null_value_is_none_and_keeps_its_line_item(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                line_item="Net Income",
                value=None,
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                line_item="Total Revenue",
                value=5.0,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.rows == (
        StatementRow("Net Income", (None,)),
        StatementRow("Total Revenue", (Decimal("5"),)),
    )


def test_values_are_decimals_with_their_stored_precision(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                line_item="Basic EPS",
                value=6.123456,
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                line_item="Total Revenue",
                value=1e14,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.rows == (
        StatementRow("Basic EPS", (Decimal("6.123456"),)),
        StatementRow("Total Revenue", (Decimal("100000000000000"),)),
    )


def test_rows_are_ordered_by_line_item(db_session: Session) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        _row(
            instrument,
            StatementKind.INCOME,
            PeriodKind.ANNUAL,
            dt.date(2025, 12, 31),
            line_item=item,
        )
        for item in ("Total Revenue", "EBITDA", "Net Income", "Basic EPS")
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert [row.line_item for row in table.rows] == [
        "Basic EPS",
        "EBITDA",
        "Net Income",
        "Total Revenue",
    ]


def test_mixed_currency_codes_report_the_newest_rows_currency(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2024, 12, 31),
                currency="EUR",
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                currency="USD",
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.currency == "USD"


def test_the_currency_is_none_when_the_newest_rows_never_had_one(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    db_session.add_all(
        [
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2024, 12, 31),
                currency="USD",
            ),
            _row(
                instrument,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                currency=None,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.currency is None


def test_fetched_at_is_the_newest_stamp_of_the_rows_read(db_session: Session) -> None:
    instrument = _instrument(db_session)
    # The oldest period falls outside the cap, so its fresher stamp is not read.
    db_session.add_all(
        _row(
            instrument,
            StatementKind.INCOME,
            PeriodKind.ANNUAL,
            dt.date(2015 + n, 12, 31),
            updated_at=_stamp(20) if n == 0 else _stamp(2 + n),
        )
        for n in range(10)
    )
    db_session.flush()

    table = _table(db_session, instrument)

    assert table is not None
    assert table.fetched_at == _stamp(11)


def test_the_valuation_panel_lists_the_newest_panel_then_the_quarter_ends(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    # 30 June 2025 to 30 September 2026: all older than the newest weekly panel.
    quarter_ends = [_quarter_end(n) for n in range(21, 27)]
    _seed_periods(db_session, instrument, _VALUATION, [*_WEEKLY_PANELS, *quarter_ends])

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.current_date == _WEEKLY_PANELS[0]
    assert table.periods == (_WEEKLY_PANELS[0], *sorted(quarter_ends, reverse=True))
    assert not set(_WEEKLY_PANELS[1:]) & set(table.periods)


def test_the_valuation_panel_keeps_at_most_eight_quarter_ends(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    quarter_ends = [_quarter_end(n) for n in range(10)]
    _seed_periods(
        db_session, instrument, _VALUATION, [_WEEKLY_PANELS[0], *quarter_ends]
    )

    table = _table(db_session, instrument, _VALUATION)

    assert VALUATION_QUARTER_ENDS == 8
    assert table is not None
    assert table.periods == (
        _WEEKLY_PANELS[0],
        *sorted(quarter_ends, reverse=True)[:VALUATION_QUARTER_ENDS],
    )


def test_a_newest_panel_on_a_quarter_end_is_listed_once(db_session: Session) -> None:
    instrument = _instrument(db_session)
    newest = dt.date(2026, 12, 31)
    _seed_periods(
        db_session,
        instrument,
        _VALUATION,
        [newest, dt.date(2026, 12, 26), dt.date(2026, 9, 30), dt.date(2026, 6, 30)],
    )

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.current_date == newest
    assert table.periods == (newest, dt.date(2026, 9, 30), dt.date(2026, 6, 30))


def test_a_newest_panel_on_a_quarter_end_still_gets_eight_other_quarter_ends(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    quarter_ends = [_quarter_end(n) for n in range(12)]
    _seed_periods(db_session, instrument, _VALUATION, quarter_ends)

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.periods == tuple(sorted(quarter_ends, reverse=True)[:9])
    assert table.current_date == quarter_ends[-1]


@pytest.mark.parametrize(
    "panel",
    [
        pytest.param(dt.date(2026, 6, 29), id="day-before-a-quarter-end"),
        pytest.param(dt.date(2026, 3, 30), id="march-30"),
        pytest.param(dt.date(2026, 2, 28), id="february-end"),
        pytest.param(dt.date(2026, 12, 30), id="day-before-year-end"),
    ],
)
def test_a_panel_off_the_calendar_quarter_ends_is_dropped(
    db_session: Session, panel: dt.date
) -> None:
    instrument = _instrument(db_session)
    newest = dt.date(2027, 1, 12)
    _seed_periods(db_session, instrument, _VALUATION, [newest, panel])

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.periods == (newest,)


def test_a_valuation_set_with_only_weekly_panels_has_one_column(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed_periods(db_session, instrument, _VALUATION, list(_WEEKLY_PANELS))

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.periods == (_WEEKLY_PANELS[0],)
    assert table.current_date == _WEEKLY_PANELS[0]


def test_valuation_values_follow_the_panel_dates(db_session: Session) -> None:
    instrument = _instrument(db_session)
    current, quarter_end = dt.date(2026, 12, 12), dt.date(2026, 9, 30)
    db_session.add_all(
        [
            _row(
                instrument,
                *_VALUATION,
                current,
                line_item="Trailing P/E",
                value=31.5,
            ),
            _row(
                instrument,
                *_VALUATION,
                quarter_end,
                line_item="Trailing P/E",
                value=29.25,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, instrument, _VALUATION)

    assert table is not None
    assert table.rows == (
        StatementRow("Trailing P/E", (Decimal("31.5"), Decimal("29.25"))),
    )


@pytest.mark.parametrize(
    ("kind", "period"),
    [
        pytest.param(StatementKind.VALUATION, PeriodKind.ANNUAL, id="valuation-annual"),
        pytest.param(
            StatementKind.VALUATION, PeriodKind.QUARTERLY, id="valuation-quarterly"
        ),
        pytest.param(
            StatementKind.INCOME, PeriodKind.POINT_IN_TIME, id="income-point-in-time"
        ),
        pytest.param(
            StatementKind.BALANCE, PeriodKind.POINT_IN_TIME, id="balance-point-in-time"
        ),
        pytest.param(
            StatementKind.CASH_FLOW,
            PeriodKind.POINT_IN_TIME,
            id="cash-flow-point-in-time",
        ),
    ],
)
def test_a_pair_that_does_not_belong_together_returns_none(
    db_session: Session, kind: StatementKind, period: PeriodKind
) -> None:
    instrument = _instrument(db_session)
    # Rows stored under the impossible pair must not be served either.
    add_and_flush(db_session, _row(instrument, kind, period, dt.date(2025, 12, 31)))

    assert _table(db_session, instrument, (kind, period)) is None


@pytest.mark.parametrize(
    "group",
    [
        (StatementKind.INCOME, PeriodKind.ANNUAL),
        (StatementKind.BALANCE, PeriodKind.QUARTERLY),
        (StatementKind.CASH_FLOW, PeriodKind.ANNUAL),
        _VALUATION,
    ],
)
def test_a_group_with_no_stored_row_returns_none(
    db_session: Session, group: tuple[StatementKind, PeriodKind]
) -> None:
    instrument = _instrument(db_session)

    assert _table(db_session, instrument, group) is None


def test_an_unknown_instrument_has_no_table(db_session: Session) -> None:
    repository = FundamentalsReadRepository(db_session)

    table = repository.statement_table(
        uuid.uuid4(), StatementKind.INCOME, PeriodKind.ANNUAL
    )

    assert table is None


def test_another_instruments_rows_never_appear_in_a_table(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _row(
                mine,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                value=1.0,
                currency="USD",
                updated_at=_stamp(1),
            ),
            _row(
                other,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2026, 12, 31),
                value=2.0,
                currency="EUR",
                updated_at=_stamp(9),
            ),
            _row(
                other,
                StatementKind.INCOME,
                PeriodKind.ANNUAL,
                dt.date(2025, 12, 31),
                line_item="Net Income",
                value=3.0,
            ),
        ]
    )
    db_session.flush()

    table = _table(db_session, mine)

    assert table == StatementTable(
        kind=StatementKind.INCOME,
        period_kind=PeriodKind.ANNUAL,
        periods=(dt.date(2025, 12, 31),),
        currency="USD",
        fetched_at=_stamp(1),
        rows=(StatementRow("Total Revenue", (Decimal("1"),)),),
        current_date=None,
    )


def test_another_instruments_valuation_panels_never_appear(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _row(mine, *_VALUATION, dt.date(2026, 11, 28)),
            _row(other, *_VALUATION, dt.date(2026, 12, 12)),
        ]
    )
    db_session.flush()

    table = _table(db_session, mine, _VALUATION)

    assert table is not None
    assert table.periods == (dt.date(2026, 11, 28),)
    assert table.current_date == dt.date(2026, 11, 28)


def test_statement_summaries_list_the_groups_of_the_instrument_only(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    db_session.add_all(
        [
            _row(mine, StatementKind.INCOME, PeriodKind.ANNUAL, dt.date(2025, 6, 30)),
            _row(mine, StatementKind.INCOME, PeriodKind.ANNUAL, dt.date(2024, 6, 30)),
            _row(
                other, StatementKind.CASH_FLOW, PeriodKind.ANNUAL, dt.date(2026, 6, 30)
            ),
        ]
    )
    db_session.flush()

    summaries = FundamentalsReadRepository(db_session).statement_summaries(mine.id)

    assert summaries == [
        StatementSummary(
            kind=StatementKind.INCOME,
            period_kind=PeriodKind.ANNUAL,
            periods=2,
            newest=dt.date(2025, 6, 30),
            fetched_at=_stamp(1),
        )
    ]


def test_statement_summaries_of_an_instrument_with_none_is_an_empty_list(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)

    assert (
        FundamentalsReadRepository(db_session).statement_summaries(instrument.id) == []
    )


_Read = Callable[[FundamentalsReadRepository], object]


def _read_summaries(repository: FundamentalsReadRepository) -> object:
    return repository.statement_summaries(uuid.uuid4())


def _read_table(repository: FundamentalsReadRepository) -> object:
    return repository.statement_table(
        uuid.uuid4(), StatementKind.INCOME, PeriodKind.ANNUAL
    )


def _read_estimates(repository: FundamentalsReadRepository) -> object:
    return repository.estimates(uuid.uuid4())


def _read_surprises(repository: FundamentalsReadRepository) -> object:
    return repository.surprises(uuid.uuid4())


_PUBLIC_READS = [
    pytest.param(_read_summaries, id="statement_summaries"),
    pytest.param(_read_table, id="statement_table"),
    pytest.param(_read_estimates, id="estimates"),
    pytest.param(_read_surprises, id="surprises"),
]


@pytest.mark.parametrize("read", _PUBLIC_READS)
def test_every_read_begins_with_the_read_only_helper(
    db_session: Session, monkeypatch: pytest.MonkeyPatch, read: _Read
) -> None:
    calls: list[tuple[Session, int]] = []
    monkeypatch.setattr(
        read_only, "begin_read", lambda session, ms: calls.append((session, ms))
    )

    read(FundamentalsReadRepository(db_session))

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


@pytest.mark.parametrize("read", _PUBLIC_READS)
def test_a_database_error_rolls_the_session_back_and_propagates(read: _Read) -> None:
    session = _FailingSession()
    repository = FundamentalsReadRepository(cast(Session, session))

    with pytest.raises(OperationalError):
        read(repository)

    assert session.rollbacks == 1
