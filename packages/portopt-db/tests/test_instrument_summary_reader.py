"""Tests for ``SecuritySummaryReadRepository``, the reader behind the SEC hub screen.

The summary reads stamps and counts only. It runs on the in-memory SQLite database of
the unit suite, so these tests pin the aggregation (counts, newest dates and stamps, the
rating-snapshot sum, the statement groups) and the empty case; the read-only transaction
is covered by ``test_read_only_helper.py`` and ``tests/integration``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, NoReturn, TypeAlias, cast

import pytest
from _fixtures import add_and_flush, seed_universe
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import (
    READ_TIMEOUT_MS,
    PeriodKind,
    SecuritySummary,
    StatementKind,
    StatementSummary,
)
from portopt_db.models.market_data.etf_metadata import (
    ETFAssetClass,
    ETFBondHoldings,
    ETFBondRating,
    ETFEquityHoldings,
    ETFFundOperations,
    ETFHolding,
    ETFSectorWeight,
)
from portopt_db.models.market_data.yfinance_data import (
    AnalystAction,
    AnalystPriceTarget,
    AnalystRecommendation,
    EarningsDate,
    EarningsEstimate,
    EpsRevisions,
    EpsTrend,
    FinancialStatement,
    GrowthEstimate,
    InsiderPurchaseSummary,
    InsiderRosterHolder,
    InstitutionalHolder,
    MajorHolders,
    MutualFundHolder,
    OptionContract,
    RevenueEstimate,
    SecFiling,
    StockSplit,
    TickerNews,
    TickerProfile,
)
from portopt_db.models.market_data.yfinance_data import Dividend as StoredDividend
from portopt_db.models.market_data.yfinance_data import (
    InsiderTransaction as StoredTransaction,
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


_TODAY = dt.date(2026, 12, 15)
_NEWEST_STAMP = _stamp(18)
_InsiderRow: TypeAlias = (
    InsiderPurchaseSummary | InsiderRosterHolder | StoredTransaction
)
_EventRow: TypeAlias = EarningsDate | StoredDividend | StockSplit


def _day(offset: int) -> dt.date:
    return _TODAY + dt.timedelta(days=offset)


def _summarise(session: Session, instrument: Instrument) -> SecuritySummary:
    return SecuritySummaryReadRepository(session, today=lambda: _TODAY).summary(
        instrument.id
    )


def _seed(session: Session, *rows: object) -> None:
    session.add_all(rows)
    session.flush()


def _major(instrument: Instrument, updated_at: dt.datetime) -> MajorHolders:
    return MajorHolders(instrument_id=instrument.id, updated_at=updated_at)


def _institution(
    instrument: Instrument, updated_at: dt.datetime, name: str = "Big Bank"
) -> InstitutionalHolder:
    return InstitutionalHolder(
        instrument_id=instrument.id, holder_name=name, updated_at=updated_at
    )


def _fund(
    instrument: Instrument, updated_at: dt.datetime, name: str = "Index Fund"
) -> MutualFundHolder:
    return MutualFundHolder(
        instrument_id=instrument.id, holder_name=name, updated_at=updated_at
    )


def _purchases(
    instrument: Instrument, updated_at: dt.datetime
) -> InsiderPurchaseSummary:
    return InsiderPurchaseSummary(instrument_id=instrument.id, updated_at=updated_at)


def _roster_member(
    instrument: Instrument, updated_at: dt.datetime, name: str = "Jane Doe"
) -> InsiderRosterHolder:
    return InsiderRosterHolder(
        instrument_id=instrument.id, insider_name=name, updated_at=updated_at
    )


def _transaction(
    instrument: Instrument, day: dt.date, updated_at: dt.datetime
) -> StoredTransaction:
    return StoredTransaction(
        instrument_id=instrument.id,
        insider_name="Jane Doe",
        start_date=day,
        transaction_type="Sale",
        updated_at=updated_at,
    )


def _contract(
    instrument: Instrument, as_of: dt.date, expiry: dt.date, option_type: str = "call"
) -> OptionContract:
    return OptionContract(
        instrument_id=instrument.id,
        as_of=as_of,
        expiry=expiry,
        option_type=option_type,
        strike=Decimal(100),
        contract_symbol=f"{expiry:%y%m%d}-{option_type}-{as_of:%y%m%d}",
    )


def _filing(instrument: Instrument, day: dt.date, title: str = "Report") -> SecFiling:
    return SecFiling(
        instrument_id=instrument.id, filing_date=day, form_type="8-K", title=title
    )


def _article(
    instrument: Instrument,
    news_uuid: str,
    publish_time: dt.datetime | None,
    updated_at: dt.datetime,
    **fields: object,
) -> TickerNews:
    return TickerNews(
        instrument_id=instrument.id,
        news_uuid=news_uuid,
        publish_time=publish_time,
        updated_at=updated_at,
        **fields,
    )


def _earnings(
    instrument: Instrument, day: dt.date, updated_at: dt.datetime
) -> EarningsDate:
    return EarningsDate(
        instrument_id=instrument.id, earnings_date=day, updated_at=updated_at
    )


def _dividend(
    instrument: Instrument, day: dt.date, updated_at: dt.datetime
) -> StoredDividend:
    return StoredDividend(
        instrument_id=instrument.id,
        date=day,
        amount=Decimal("0.25"),
        updated_at=updated_at,
    )


def _split(instrument: Instrument, day: dt.date, updated_at: dt.datetime) -> StockSplit:
    return StockSplit(
        instrument_id=instrument.id, date=day, ratio=Decimal(4), updated_at=updated_at
    )


@contextmanager
def _recorded_statements(session: Session) -> Iterator[list[str]]:
    statements: list[str] = []

    def record(_conn: object, _cursor: object, statement: str, *_rest: object) -> None:
        statements.append(statement)

    bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", record)
    try:
        yield statements
    finally:
        event.remove(bind, "before_cursor_execute", record)


@pytest.mark.parametrize("table", ["major", "institution", "fund"])
def test_each_holder_table_can_carry_the_holders_stamp(
    db_session: Session, table: str
) -> None:
    instrument = _instrument(db_session)
    rows: dict[str, MajorHolders | InstitutionalHolder | MutualFundHolder] = {
        "major": _major(instrument, _stamp(1)),
        "institution": _institution(instrument, _stamp(2)),
        "fund": _fund(instrument, _stamp(3)),
    }
    rows[table].updated_at = _NEWEST_STAMP
    _seed(db_session, *rows.values())

    assert _summarise(db_session, instrument).holders_updated_at == _NEWEST_STAMP


@pytest.mark.parametrize("table", ["purchases", "roster", "transactions"])
def test_each_insider_table_can_carry_the_insiders_stamp(
    db_session: Session, table: str
) -> None:
    instrument = _instrument(db_session)
    rows: dict[str, _InsiderRow] = {
        "purchases": _purchases(instrument, _stamp(1)),
        "roster": _roster_member(instrument, _stamp(2)),
        "transactions": _transaction(instrument, _day(-3), _stamp(3)),
    }
    rows[table].updated_at = _NEWEST_STAMP
    _seed(db_session, *rows.values())

    assert _summarise(db_session, instrument).insiders_updated_at == _NEWEST_STAMP


def test_insider_transactions_are_counted_without_listing_them(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        *[_transaction(instrument, _day(-offset), _stamp(1)) for offset in range(1, 6)],
    )

    assert _summarise(db_session, instrument).insider_transactions == 5


def test_options_report_the_newest_snapshot_and_its_distinct_expiries(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    newest, older = _day(-1), _day(-8)
    _seed(
        db_session,
        _contract(instrument, newest, _day(5), "call"),
        _contract(instrument, newest, _day(5), "put"),
        _contract(instrument, newest, _day(35)),
        *[_contract(instrument, older, _day(offset)) for offset in (3, 33, 63, 93)],
    )

    summary = _summarise(db_session, instrument)

    assert summary.options_as_of == newest
    assert summary.options_expiries == 2


def test_an_instrument_without_options_has_no_snapshot_and_no_expiries(
    db_session: Session,
) -> None:
    summary = _summarise(db_session, _instrument(db_session))

    assert (summary.options_as_of, summary.options_expiries) == (None, 0)


def test_filings_are_counted_with_the_newest_filing_date(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _filing(instrument, _day(-40), "Old"),
        _filing(instrument, _day(-2), "New"),
        _filing(instrument, _day(-2), "Same day"),
    )

    summary = _summarise(db_session, instrument)

    assert (summary.filings_total, summary.filings_newest) == (3, _day(-2))


def test_news_reports_the_count_the_fetch_stamp_and_the_newest_article(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    published = dt.datetime(2026, 12, 14, 9, 30)
    _seed(
        db_session,
        _article(instrument, "a", published, _stamp(2)),
        _article(instrument, "b", published - dt.timedelta(days=3), _stamp(9)),
        _article(instrument, "c", None, _stamp(4)),
    )

    summary = _summarise(db_session, instrument)

    assert summary.news_total == 3
    assert summary.news_fetched_at == _stamp(9)
    assert summary.news_newest == published


def test_news_never_reads_an_article_body(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _article(instrument, "a", None, _stamp(2), full_content="body " * 1_000),
    )

    with _recorded_statements(db_session) as statements:
        _summarise(db_session, instrument)

    assert not any("full_content" in statement for statement in statements)


def test_events_report_the_stamp_the_dividend_count_and_the_next_earnings(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _earnings(instrument, _day(-90), _stamp(1)),
        _earnings(instrument, _day(40), _stamp(2)),
        _earnings(instrument, _day(10), _stamp(3)),
        _dividend(instrument, _day(-30), _stamp(4)),
        _dividend(instrument, _day(-120), _stamp(5)),
        _split(instrument, _day(-400), _stamp(6)),
    )

    summary = _summarise(db_session, instrument)

    assert summary.next_earnings == _day(10)
    assert summary.dividends_total == 2
    assert summary.events_updated_at == _stamp(6)


@pytest.mark.parametrize("table", ["earnings", "dividends", "splits"])
def test_each_events_table_can_carry_the_events_stamp(
    db_session: Session, table: str
) -> None:
    instrument = _instrument(db_session)
    rows: dict[str, _EventRow] = {
        "earnings": _earnings(instrument, _day(-5), _stamp(1)),
        "dividends": _dividend(instrument, _day(-30), _stamp(1)),
        "splits": _split(instrument, _day(-400), _stamp(1)),
    }
    rows[table].updated_at = _NEWEST_STAMP
    _seed(db_session, *rows.values())

    assert _summarise(db_session, instrument).events_updated_at == _NEWEST_STAMP


def test_earnings_dated_today_or_earlier_are_not_the_next_earnings(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    _seed(
        db_session,
        _earnings(instrument, _TODAY, _stamp(1)),
        _earnings(instrument, _day(-30), _stamp(1)),
    )

    assert _summarise(db_session, instrument).next_earnings is None


def test_the_clock_is_read_on_every_summary(db_session: Session) -> None:
    instrument = _instrument(db_session)
    _seed(db_session, _earnings(instrument, _day(1), _stamp(1)))
    clock = [_TODAY]
    repository = SecuritySummaryReadRepository(db_session, today=lambda: clock[0])

    before = repository.summary(instrument.id)
    clock[0] = _day(1)
    after = repository.summary(instrument.id)

    assert (before.next_earnings, after.next_earnings) == (_day(1), None)


def test_other_instruments_rows_are_ignored_by_every_new_field(
    db_session: Session,
) -> None:
    mine = _instrument(db_session)
    other = _instrument(db_session, "MSFT")
    _seed(
        db_session,
        _major(other, _stamp(1)),
        _institution(other, _stamp(1)),
        _purchases(other, _stamp(1)),
        _transaction(other, _day(-3), _stamp(1)),
        _contract(other, _day(-1), _day(5)),
        _filing(other, _day(-2)),
        _article(other, "a", dt.datetime(2026, 12, 14), _stamp(1)),
        _earnings(other, _day(10), _stamp(1)),
        _dividend(other, _day(-30), _stamp(1)),
    )

    assert _summarise(db_session, mine) == _empty_summary()


def test_every_domain_is_filled_beside_the_existing_fields(
    db_session: Session,
) -> None:
    instrument = _instrument(db_session)
    published = dt.datetime(2026, 12, 14, 9, 30)
    add_and_flush(
        db_session, TickerProfile(instrument_id=instrument.id, updated_at=_stamp(11))
    )
    _seed(
        db_session,
        _major(instrument, _stamp(2)),
        _fund(instrument, _stamp(3)),
        _roster_member(instrument, _stamp(4)),
        _transaction(instrument, _day(-3), _stamp(5)),
        _transaction(instrument, _day(-4), _stamp(5)),
        _contract(instrument, _day(-1), _day(5)),
        _filing(instrument, _day(-2)),
        _article(instrument, "a", published, _stamp(6)),
        _earnings(instrument, _day(10), _stamp(7)),
        _dividend(instrument, _day(-30), _stamp(8)),
    )

    assert _summarise(db_session, instrument) == _empty_summary(
        profile_updated_at=_stamp(11),
        holders_updated_at=_stamp(3),
        insiders_updated_at=_stamp(5),
        insider_transactions=2,
        options_as_of=_day(-1),
        options_expiries=1,
        filings_total=1,
        filings_newest=_day(-2),
        news_total=1,
        news_fetched_at=_stamp(6),
        news_newest=published,
        events_updated_at=_stamp(8),
        dividends_total=1,
        next_earnings=_day(10),
    )


# --- what a fund stores --------------------------------------------------------------


_MixRow: TypeAlias = (
    ETFAssetClass
    | ETFSectorWeight
    | ETFEquityHoldings
    | ETFBondHoldings
    | ETFBondRating
)
_MIX_TABLES = ("assets", "sectors", "valuation", "bonds", "ratings")


def _listing_of_type(
    session: Session, instrument_type: str, ticker: str = "VWRL"
) -> Instrument:
    instrument = _instrument(session, ticker)
    instrument.instrument_type = instrument_type
    session.flush()
    return instrument


def _constituent(
    instrument: Instrument, symbol: str, as_of: dt.date, updated_at: dt.datetime
) -> ETFHolding:
    return ETFHolding(
        instrument_id=instrument.id,
        as_of=as_of,
        holding_symbol=symbol,
        updated_at=updated_at,
    )


def _mix_rows(instrument: Instrument) -> dict[str, _MixRow]:
    """One row for each table the MIX screen reads, all fetched on the same day."""
    key: dict[str, Any] = {
        "instrument_id": instrument.id,
        "as_of": _day(-2),
        "updated_at": _stamp(1),
    }
    return {
        "assets": ETFAssetClass(**key),
        "sectors": ETFSectorWeight(**key, sector="energy"),
        "valuation": ETFEquityHoldings(**key),
        "bonds": ETFBondHoldings(**key),
        "ratings": ETFBondRating(**key, rating="aaa"),
    }


@pytest.mark.parametrize("instrument_type", ["STOCK", "ETF"])
def test_the_instrument_type_is_reported_as_stored(
    db_session: Session, instrument_type: str
) -> None:
    instrument = _listing_of_type(db_session, instrument_type)

    assert _summarise(db_session, instrument).instrument_type == instrument_type


def test_a_fund_counts_and_dates_the_holdings_of_its_newest_snapshot(
    db_session: Session,
) -> None:
    fund = _listing_of_type(db_session, "ETF")
    _seed(
        db_session,
        _constituent(fund, "AAA", _day(-9), _stamp(9)),
        _constituent(fund, "BBB", _day(-9), _stamp(9)),
        _constituent(fund, "CCC", _day(-9), _stamp(9)),
        _constituent(fund, "AAA", _day(-2), _stamp(4)),
        _constituent(fund, "BBB", _day(-2), _stamp(5)),
    )

    summary = _summarise(db_session, fund)

    assert (summary.holdings_count, summary.holdings_updated_at) == (2, _stamp(5))
    assert summary.mix_updated_at is None


@pytest.mark.parametrize("table", _MIX_TABLES)
def test_each_mix_table_can_carry_the_mix_stamp(
    db_session: Session, table: str
) -> None:
    fund = _listing_of_type(db_session, "ETF")
    rows = _mix_rows(fund)
    rows[table].updated_at = _NEWEST_STAMP
    _seed(db_session, *rows.values())

    summary = _summarise(db_session, fund)

    assert summary.mix_updated_at == _NEWEST_STAMP
    assert (summary.holdings_count, summary.holdings_updated_at) == (0, None)


def test_the_fund_operations_are_no_part_of_the_mix(db_session: Session) -> None:
    fund = _listing_of_type(db_session, "ETF")
    operations = ETFFundOperations(
        instrument_id=fund.id, as_of=_day(-2), updated_at=_stamp(9)
    )
    _seed(db_session, operations)

    assert _summarise(db_session, fund).mix_updated_at is None


def test_a_share_reads_no_fund_table(db_session: Session) -> None:
    share = _listing_of_type(db_session, "STOCK")
    _seed(
        db_session,
        _constituent(share, "AAA", _day(-2), _stamp(4)),
        *_mix_rows(share).values(),
    )

    with _recorded_statements(db_session) as statements:
        summary = _summarise(db_session, share)

    assert (summary.holdings_count, summary.holdings_updated_at) == (0, None)
    assert summary.mix_updated_at is None
    assert not any("etf_" in statement for statement in statements)


def test_another_funds_rows_are_not_counted(db_session: Session) -> None:
    mine = _listing_of_type(db_session, "ETF")
    other = _listing_of_type(db_session, "ETF", "CSPX")
    _seed(
        db_session,
        _constituent(other, "AAA", _day(-2), _stamp(4)),
        *_mix_rows(other).values(),
    )

    assert _summarise(db_session, mine) == _empty_summary(instrument_type="ETF")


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
