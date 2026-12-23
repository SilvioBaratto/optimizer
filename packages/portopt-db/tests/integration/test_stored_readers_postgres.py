"""The stored-data readers against a real PostgreSQL server.

What matters here cannot be faked: the read-only transaction and the statement limit are
server settings, and whether a read walks an index or scans a table is the planner's
answer on the real schema. One stock, three instruments that share one of its articles
and the four market-wide calendars are seeded in the test's rolled-back transaction
before any reader runs, because the first reader call makes that transaction read-only.
The statement limit the readers use is fixed at ``READ_TIMEOUT_MS`` (five seconds), so
the cancel path is proved on the shared ``reading`` helper with a limit of one
millisecond rather than by waiting five seconds on a reader, and each reader is shown to
have applied that limit.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from psycopg2 import errors as pg_errors
from sqlalchemy import event, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.orm import Session

from portopt_db.instrument_views import READ_TIMEOUT_MS
from portopt_db.models.market_data.calendars import (
    EarningsCalendar,
    EconomicEventCalendar,
    IpoCalendar,
    SplitCalendar,
)
from portopt_db.models.market_data.yfinance_data import (
    Dividend,
    EarningsDate,
    InsiderPurchaseSummary,
    InsiderRosterHolder,
    InsiderTransaction,
    InstitutionalHolder,
    MajorHolders,
    MutualFundHolder,
    OptionContract,
    SecFiling,
    StockSplit,
    TickerNews,
)
from portopt_db.models.universe.universe import Exchange, Instrument
from portopt_db.repositories.instrument_views.calendar_reader import (
    CalendarReadRepository,
)
from portopt_db.repositories.instrument_views.events_reader import EventsReadRepository
from portopt_db.repositories.instrument_views.filings_reader import (
    FilingsReadRepository,
)
from portopt_db.repositories.instrument_views.holders_reader import (
    HoldersReadRepository,
)
from portopt_db.repositories.instrument_views.insiders_reader import (
    InsidersReadRepository,
)
from portopt_db.repositories.instrument_views.news_reader import NewsReadRepository
from portopt_db.repositories.instrument_views.options_reader import (
    OptionsReadRepository,
)
from portopt_db.repositories.instrument_views.summary_reader import (
    SecuritySummaryReadRepository,
)
from portopt_db.repositories.read_only import reading
from portopt_db.stored_views import (
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    INSIDER_TRANSACTION_LIMIT,
    NEWS_LIMIT,
    CalendarKind,
    CalendarRow,
    EconomicCalendarRow,
    Sibling,
)

pytestmark = pytest.mark.integration

_SYMBOL = "ZZSD.TEST"
_TODAY = dt.date(2026, 12, 14)
# The stamps are timestamptz columns, which PostgreSQL returns with a UTC offset.
_STAMP = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)
_READ_ONLY_SQLSTATE = "25006"
_STATEMENT_LIMIT = f"{READ_TIMEOUT_MS // 1000}s"

_ARTICLES_STORED = 120
_SHARED_ARTICLE = "shared-article"
_NEWEST_ARTICLE = dt.datetime(2026, 12, 11, 12, 0, tzinfo=dt.timezone.utc)
_SIBLING_SYMBOLS = {"ZZSIB1.TEST": "Sibling One", "ZZSIB2.TEST": "Sibling Two"}
_SIBLING_OFFSETS = (dt.timedelta(minutes=10), -dt.timedelta(minutes=30))
_FAR_SYMBOL = "ZZFAR.TEST"
_FAR_OFFSET = -dt.timedelta(hours=3)

_TRANSACTIONS_STORED = 205
_NEWEST_TRANSACTION = dt.date(2026, 12, 10)

_AS_OF = dt.date(2026, 12, 11)
_SNAPSHOTS = (dt.date(2026, 12, 9), dt.date(2026, 12, 10), _AS_OF)
_EXPIRED = dt.date(2026, 12, 4)
_NEAREST_EXPIRY = dt.date(2026, 12, 18)
_LAST_EXPIRY = dt.date(2027, 1, 15)
_EXPIRIES = (_EXPIRED, _NEAREST_EXPIRY, _LAST_EXPIRY)
_STRIKES = (("call", Decimal("200")), ("put", Decimal("200")), ("call", Decimal("210")))

_EARNINGS_PAST_STORED = 14
_EARNINGS_UPCOMING_STORED = 10
_DIVIDENDS_STORED = 3
_WINDOW_START = dt.date(2026, 12, 14)
_WINDOW_END = dt.date(2026, 12, 20)
_OUTSIDE_WINDOW = dt.date(2026, 12, 1)

# The tables that grow with every fetch or are read for every instrument; a scan of one
# of them is what the limits, the windows and the indexes exist to prevent.
_CHECKED_TABLES = (
    "ticker_news",
    "options_chain",
    "insider_transactions",
    "sec_filings",
    "earnings_calendar",
    "ipo_calendar",
    "split_calendar",
    "economic_event_calendar",
)


def _row(model: type[Any], **fields: Any) -> Any:
    return model(updated_at=_STAMP, **fields)


def _instrument(session: Session, symbol: str, name: str) -> Instrument:
    exchange = get_or_create_exchange(session, "ZZ stored data")
    ticker = symbol.split(".")[0]
    return add_and_flush(
        session,
        Instrument(
            ticker=ticker,
            short_name=ticker,
            name=name,
            exchange=exchange,
            yfinance_ticker=symbol,
            instrument_type="STOCK",
            currency_code="USD",
        ),
    )


def _holder_kwargs(
    instrument: Instrument, name: str, shares: int | None
) -> dict[str, Any]:
    return {
        "instrument_id": instrument.id,
        "holder_name": name,
        "date_reported": dt.date(2026, 9, 30),
        "shares": shares,
        "value": None if shares is None else shares * 200,
        "pct_held": None if shares is None else shares / 1_000_000,
    }


def _holder_rows(instrument: Instrument) -> list[Any]:
    return [
        _row(
            MajorHolders,
            instrument_id=instrument.id,
            insiders_percent_held=0.0007,
            institutions_percent_held=2.5587,
            institutions_float_percent_held=0.63,
            institutions_count=6000,
        ),
        _row(InstitutionalHolder, **_holder_kwargs(instrument, "Vanguard", 300_000)),
        _row(InstitutionalHolder, **_holder_kwargs(instrument, "BlackRock", 200_000)),
        _row(InstitutionalHolder, **_holder_kwargs(instrument, "No Shares", None)),
        _row(MutualFundHolder, **_holder_kwargs(instrument, "Index Fund A", 90_000)),
        _row(MutualFundHolder, **_holder_kwargs(instrument, "Index Fund B", 80_000)),
    ]


def _insider_rows(instrument: Instrument) -> list[Any]:
    summary = _row(
        InsiderPurchaseSummary,
        instrument_id=instrument.id,
        purchase_shares=1000,
        sale_shares=5000,
        net_shares=-4000,
        total_insider_shares=3_000_000,
    )
    roster = [
        _row(
            InsiderRosterHolder,
            instrument_id=instrument.id,
            insider_name=name,
            position="Officer",
            latest_transaction_date=latest,
            shares_owned_directly=1000,
        )
        for name, latest in (
            ("Roster Old", dt.date(2025, 1, 1)),
            ("Roster New", _TODAY),
        )
    ]
    transactions = [
        _row(
            InsiderTransaction,
            instrument_id=instrument.id,
            insider_name=f"Insider {day}",
            transaction_type="Sale",
            shares=100,
            value=day * 1000,
            start_date=_NEWEST_TRANSACTION - dt.timedelta(days=day),
        )
        for day in range(_TRANSACTIONS_STORED)
    ]
    return [summary, *roster, *transactions]


def _option_rows(instrument: Instrument) -> list[Any]:
    return [
        _row(
            OptionContract,
            instrument_id=instrument.id,
            as_of=as_of,
            expiry=expiry,
            option_type=option_type,
            strike=strike,
            contract_symbol=f"ZZSD{as_of:%y%m%d}{expiry:%y%m%d}{option_type[0]}{strike}",
            bid=Decimal("2.5"),
            ask=Decimal("2.6"),
            implied_volatility=Decimal("0.3"),
        )
        for as_of in _SNAPSHOTS
        for expiry in _EXPIRIES
        for option_type, strike in _STRIKES
    ]


def _filing_rows(instrument: Instrument) -> list[Any]:
    return [
        _row(
            SecFiling,
            instrument_id=instrument.id,
            filing_date=filing_date,
            form_type=form_type,
            title=f"{form_type} of {filing_date}",
            url=None,
        )
        for form_type, filing_date in (
            ("10-K", dt.date(2026, 2, 1)),
            ("8-K", dt.date(2026, 11, 1)),
            ("8-K", dt.date(2026, 12, 1)),
        )
    ]


def _article(instrument: Instrument, news_uuid: str, published: dt.datetime) -> Any:
    return _row(
        TickerNews,
        instrument_id=instrument.id,
        news_uuid=news_uuid,
        title=f"Headline {news_uuid}",
        publisher="Wire",
        link=f"https://example.com/{news_uuid}",
        publish_time=published,
        full_content="Body text" if published.hour % 2 == 0 else None,
    )


def _news_rows(instrument: Instrument, siblings: dict[str, Instrument]) -> list[Any]:
    own = [
        _article(
            instrument,
            _SHARED_ARTICLE if hours == 0 else f"article-{hours:03d}",
            _NEWEST_ARTICLE - dt.timedelta(hours=hours),
        )
        for hours in range(_ARTICLES_STORED)
    ]
    offsets = dict(zip(_SIBLING_SYMBOLS, _SIBLING_OFFSETS, strict=True))
    offsets[_FAR_SYMBOL] = _FAR_OFFSET
    shared = [
        _article(sibling, _SHARED_ARTICLE, _NEWEST_ARTICLE + offsets[symbol])
        for symbol, sibling in siblings.items()
    ]
    return [*own, *shared]


def _event_rows(instrument: Instrument) -> list[Any]:
    earnings = [
        _row(
            EarningsDate,
            instrument_id=instrument.id,
            earnings_date=_TODAY + dt.timedelta(days=offset),
            eps_estimate=Decimal("1.5"),
            eps_actual=Decimal("1.6") if offset <= 0 else None,
        )
        for offset in range(1 - _EARNINGS_PAST_STORED, _EARNINGS_UPCOMING_STORED + 1)
    ]
    dividends = [
        _row(
            Dividend,
            instrument_id=instrument.id,
            date=dt.date(2026, 11, 1) - dt.timedelta(days=90 * quarter),
            amount=Decimal("0.25"),
        )
        for quarter in range(_DIVIDENDS_STORED)
    ]
    split = _row(
        StockSplit,
        instrument_id=instrument.id,
        date=dt.date(2020, 8, 31),
        ratio=Decimal("4"),
    )
    return [*earnings, *dividends, split]


def _calendar_rows() -> list[Any]:
    inside = _WINDOW_START + dt.timedelta(days=1)
    return [
        _row(EarningsCalendar, ticker="AAA", event_date=inside, company_name="A Co"),
        _row(EarningsCalendar, ticker="BBB", event_date=_WINDOW_START),
        _row(EarningsCalendar, ticker="OLD", event_date=_OUTSIDE_WINDOW),
        _row(IpoCalendar, ticker="NEWCO", ipo_date=inside, exchange="NASDAQ"),
        _row(IpoCalendar, ticker="OLDIPO", ipo_date=_OUTSIDE_WINDOW),
        _row(SplitCalendar, ticker="SPL", split_date=inside, ratio="4:1"),
        _row(SplitCalendar, ticker="OLDSPL", split_date=_OUTSIDE_WINDOW),
        _row(EconomicEventCalendar, event="CPI", country="US", event_date=inside),
        _row(EconomicEventCalendar, event="GDP", country="DE", event_date=inside),
        _row(
            EconomicEventCalendar, event="OLD", country="US", event_date=_OUTSIDE_WINDOW
        ),
    ]


def _seed_stock(session: Session) -> Instrument:
    stock = _instrument(session, _SYMBOL, "Zeta Stored Data")
    siblings = {
        symbol: _instrument(session, symbol, name)
        for symbol, name in {**_SIBLING_SYMBOLS, _FAR_SYMBOL: "Far Away"}.items()
    }
    session.add_all(
        [
            *_holder_rows(stock),
            *_insider_rows(stock),
            *_option_rows(stock),
            *_filing_rows(stock),
            *_news_rows(stock, siblings),
            *_event_rows(stock),
            *_calendar_rows(),
        ]
    )
    session.flush()
    return stock


@pytest.fixture
def stock(pg_session: Session) -> Instrument:
    """The seeded stock; the transaction is still writable until a reader runs."""
    return _seed_stock(pg_session)


def _events(session: Session) -> EventsReadRepository:
    return EventsReadRepository(session, today=lambda: _TODAY)


def _row_key(row: CalendarRow) -> str:
    # Three calendars name a row by its ticker; the economic one has no ticker.
    return row.event if isinstance(row, EconomicCalendarRow) else row.ticker


def test_the_holders_reader_returns_the_seeded_holders(
    pg_session: Session, stock: Instrument
) -> None:
    view = HoldersReadRepository(pg_session).holders(stock.id)

    assert view.major is not None
    assert view.major.institutions_percent == Decimal("2.5587")
    assert view.major.institutions_count == 6000
    assert [row.name for row in view.institutions] == [
        "Vanguard",
        "BlackRock",
        "No Shares",
    ]
    assert view.institutions[0].value == 300_000 * 200
    assert view.institutions[2].shares is None
    assert [row.name for row in view.funds] == ["Index Fund A", "Index Fund B"]
    assert view.updated_at == _STAMP


def test_the_insiders_reader_caps_the_transactions_and_counts_all_of_them(
    pg_session: Session, stock: Instrument
) -> None:
    view = InsidersReadRepository(pg_session).insiders(stock.id)

    assert view.summary is not None
    assert view.summary.net_shares == -4000
    assert [row.name for row in view.roster] == ["Roster New", "Roster Old"]
    assert len(view.transactions) == INSIDER_TRANSACTION_LIMIT
    assert view.transactions_total == _TRANSACTIONS_STORED
    assert view.transactions[0].start_date == _NEWEST_TRANSACTION
    assert view.updated_at == _STAMP


def test_the_options_reader_lists_the_expiries_of_the_newest_snapshot(
    pg_session: Session, stock: Instrument
) -> None:
    reader = OptionsReadRepository(pg_session)

    view = reader.options(stock.id)

    assert view.as_of == _AS_OF
    assert [(row.expiry, row.contracts) for row in view.expiries] == [
        (expiry, len(_STRIKES)) for expiry in _EXPIRIES
    ]
    assert view.first is not None
    assert view.first.expiry == _NEAREST_EXPIRY
    assert [(row.option_type, row.strike) for row in view.first.contracts] == [
        ("call", Decimal("200")),
        ("put", Decimal("200")),
        ("call", Decimal("210")),
    ]


def test_the_options_reader_reads_one_expiry_of_one_snapshot_at_a_time(
    pg_session: Session, stock: Instrument
) -> None:
    reader = OptionsReadRepository(pg_session)

    newest = reader.expiry(stock.id, _AS_OF, _LAST_EXPIRY)
    older = reader.expiry(stock.id, _SNAPSHOTS[0], _LAST_EXPIRY)
    missing = reader.expiry(stock.id, _AS_OF, dt.date(2030, 1, 1))

    assert len(newest.contracts) == len(_STRIKES)
    assert all(
        row.contract_symbol.startswith(f"ZZSD{_AS_OF:%y%m%d}")
        for row in newest.contracts
    )
    assert len(older.contracts) == len(_STRIKES)
    assert all(
        row.contract_symbol.startswith(f"ZZSD{_SNAPSHOTS[0]:%y%m%d}")
        for row in older.contracts
    )
    assert older.as_of == _SNAPSHOTS[0]
    assert missing.contracts == ()


def test_the_filings_reader_counts_every_form(
    pg_session: Session, stock: Instrument
) -> None:
    view = FilingsReadRepository(pg_session).filings(stock.id)

    assert [filing.filing_date for filing in view.filings] == [
        dt.date(2026, 12, 1),
        dt.date(2026, 11, 1),
        dt.date(2026, 2, 1),
    ]
    assert view.total == 3
    assert [(form.form_type, form.filings) for form in view.forms] == [
        ("8-K", 2),
        ("10-K", 1),
    ]
    assert view.updated_at == _STAMP


def test_the_news_reader_caps_the_feed_and_counts_all_of_it(
    pg_session: Session, stock: Instrument
) -> None:
    feed = NewsReadRepository(pg_session).news(stock.id)

    assert len(feed.articles) == NEWS_LIMIT
    assert feed.total == _ARTICLES_STORED
    assert feed.articles[0].news_uuid == _SHARED_ARTICLE
    assert feed.articles[0].publish_time == _NEWEST_ARTICLE
    assert feed.fetched_at == _STAMP
    assert feed.newest_article == _NEWEST_ARTICLE
    assert feed.articles[0].has_body is True
    assert feed.articles[1].has_body is False


def test_the_news_reader_finds_the_other_instruments_that_carry_an_article(
    pg_session: Session, stock: Instrument
) -> None:
    reader = NewsReadRepository(pg_session)

    shared = reader.article(stock.id, _SHARED_ARTICLE)
    unshared = reader.article(stock.id, "article-005")
    unknown = reader.article(stock.id, "no-such-article")

    assert shared is not None
    assert shared.body == "Body text"
    assert shared.siblings == tuple(
        Sibling(symbol, name) for symbol, name in _SIBLING_SYMBOLS.items()
    )
    assert shared.siblings_total == len(_SIBLING_SYMBOLS)
    assert unshared is not None
    assert unshared.siblings == ()
    assert unknown is None


def test_the_events_reader_splits_the_earnings_around_today(
    pg_session: Session, stock: Instrument
) -> None:
    view = _events(pg_session).events(stock.id)

    dates = [row.earnings_date for row in view.earnings if row.earnings_date]
    assert len(dates) == len(view.earnings)
    assert dates == sorted(dates)
    assert sum(1 for date in dates if date <= _TODAY) == EVENT_EARNINGS_PAST
    assert sum(1 for date in dates if date > _TODAY) == EVENT_EARNINGS_UPCOMING
    assert len(view.dividends) == _DIVIDENDS_STORED
    assert view.dividends_total == _DIVIDENDS_STORED
    assert [row.ratio for row in view.splits] == [Decimal("4")]
    assert view.updated_at == _STAMP


@pytest.mark.parametrize(
    ("kind", "keys"),
    [
        (CalendarKind.EARNINGS, ["BBB", "AAA"]),
        (CalendarKind.IPO, ["NEWCO"]),
        (CalendarKind.SPLITS, ["SPL"]),
        (CalendarKind.ECONOMIC, ["GDP", "CPI"]),
    ],
    ids=[kind.value for kind in CalendarKind],
)
def test_the_calendar_reader_returns_only_the_rows_inside_the_window(
    pg_session: Session, stock: Instrument, kind: CalendarKind, keys: list[str]
) -> None:
    view = CalendarReadRepository(pg_session).calendar(kind, _WINDOW_START, _WINDOW_END)

    assert [_row_key(row) for row in view.rows] == keys
    assert view.total == len(keys)
    assert view.updated_at == _STAMP
    assert (view.kind, view.start, view.end) == (kind, _WINDOW_START, _WINDOW_END)


def test_the_summary_reader_counts_the_stored_domains(
    pg_session: Session, stock: Instrument
) -> None:
    summary = SecuritySummaryReadRepository(pg_session, today=lambda: _TODAY).summary(
        stock.id
    )

    assert summary.holders_updated_at == _STAMP
    assert summary.insiders_updated_at == _STAMP
    assert summary.insider_transactions == _TRANSACTIONS_STORED
    assert summary.options_as_of == _AS_OF
    assert summary.options_expiries == len(_EXPIRIES)
    assert summary.filings_total == 3
    assert summary.filings_newest == dt.date(2026, 12, 1)
    assert summary.news_total == _ARTICLES_STORED
    assert summary.news_fetched_at == _STAMP
    assert summary.news_newest == _NEWEST_ARTICLE
    assert summary.events_updated_at == _STAMP
    assert summary.dividends_total == _DIVIDENDS_STORED
    assert summary.next_earnings == _TODAY + dt.timedelta(days=1)


_READS: dict[str, Callable[[Session, uuid.UUID], object]] = {
    "holders": lambda session, id_: HoldersReadRepository(session).holders(id_),
    "insiders": lambda session, id_: InsidersReadRepository(session).insiders(id_),
    "options": lambda session, id_: OptionsReadRepository(session).options(id_),
    "expiry": lambda session, id_: OptionsReadRepository(session).expiry(
        id_, _AS_OF, _NEAREST_EXPIRY
    ),
    "filings": lambda session, id_: FilingsReadRepository(session).filings(id_),
    "news": lambda session, id_: NewsReadRepository(session).news(id_),
    "article": lambda session, id_: NewsReadRepository(session).article(
        id_, _SHARED_ARTICLE
    ),
    "events": lambda session, id_: _events(session).events(id_),
    **{
        f"calendar_{kind.value}": (
            lambda session, _id, kind=kind: CalendarReadRepository(session).calendar(
                kind, _WINDOW_START, _WINDOW_END
            )
        )
        for kind in CalendarKind
    },
    "summary": lambda session, id_: SecuritySummaryReadRepository(
        session, today=lambda: _TODAY
    ).summary(id_),
}


@pytest.mark.parametrize("read", _READS.values(), ids=list(_READS))
def test_after_any_read_the_server_refuses_a_write_in_the_same_session(
    pg_session: Session, stock: Instrument, read: Callable[..., object]
) -> None:
    """The server answers a write with SQLSTATE 25006 whatever the role may do."""
    read(pg_session, stock.id)

    limit = pg_session.execute(text("SHOW statement_timeout")).scalar_one()
    pg_session.add(Exchange(name="zz written after a read"))
    with pytest.raises(DBAPIError) as refused:
        pg_session.flush()

    assert limit == _STATEMENT_LIMIT
    assert isinstance(refused.value.orig, pg_errors.ReadOnlySqlTransaction)
    assert getattr(refused.value.orig, "pgcode", None) == _READ_ONLY_SQLSTATE


def test_the_statement_limit_cancels_a_slow_statement(pg_session: Session) -> None:
    """The readers fix their limit at ``READ_TIMEOUT_MS``, so the cancel path is proved
    on the shared ``reading`` helper with a one-millisecond limit: the server cancels
    the sleep (SQLSTATE 57014), the helper rolls the session back and re-raises, and
    the session can be used for the next read."""
    with pytest.raises(OperationalError) as cancelled:
        with reading(pg_session, 1):
            pg_session.execute(text("SELECT pg_sleep(1)"))

    assert isinstance(cancelled.value.orig, pg_errors.QueryCanceled)
    assert pg_session.execute(text("SELECT 1")).scalar_one() == 1


@contextmanager
def _captured_statements(connection: Connection) -> Iterator[list[tuple[str, Any]]]:
    """Collect every statement sent over ``connection`` with its parameters."""
    seen: list[tuple[str, Any]] = []

    def record(
        _connection: Connection,
        _cursor: object,
        statement: str,
        parameters: Any,
        _context: object,
        _executemany: bool,
    ) -> None:
        seen.append((statement, parameters))

    event.listen(connection, "before_cursor_execute", record)
    try:
        yield seen
    finally:
        event.remove(connection, "before_cursor_execute", record)


def test_no_read_scans_a_growing_table(
    pg_session: Session, pg_connection: Connection, stock: Instrument
) -> None:
    """With sequential scans switched off a plan only shows ``Seq Scan`` for a table no
    index can serve, which a few hundred seeded rows would otherwise hide from the
    planner; every statement that touches a checked table must then use an index."""
    with _captured_statements(pg_connection) as statements:
        for read in _READS.values():
            read(pg_session, stock.id)
    touching = [
        (statement, parameters)
        for statement, parameters in statements
        if any(table in statement for table in _CHECKED_TABLES)
    ]
    pg_connection.exec_driver_sql("SET LOCAL enable_seqscan = off")

    plans = {
        statement: "\n".join(
            row[0]
            for row in pg_connection.exec_driver_sql(f"EXPLAIN {statement}", parameters)
        )
        for statement, parameters in touching
    }

    scanned = {
        table
        for table in _CHECKED_TABLES
        if any(re.search(rf"\bon {table}\b", plan) for plan in plans.values())
    }
    assert scanned == set(_CHECKED_TABLES)
    sequential = {
        statement: plan
        for statement, plan in plans.items()
        if any(f"Seq Scan on {table}" in plan for table in _CHECKED_TABLES)
    }
    assert not sequential, sequential
    assert all("Index" in plan for plan in plans.values()), plans
