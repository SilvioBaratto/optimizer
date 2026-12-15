"""Tests for the ``observe`` reads of the HDS, INS, OMON, FIL, N, EVT and CAL screens.

Each instrument read resolves a Yahoo symbol through the ``fund.readers`` price port,
reads one view through the matching reader port and wraps the answer with a status, so
the tests replace the ``fund.readers`` factories with the in-memory fakes of
``_stored_fakes`` and check the four statuses of every function. The calendar read names
no instrument and is checked on its own. A last group runs the real readers on the
SQLite test database to prove the composition.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pytest
from _instrument_fakes import make_summary
from _stored_fakes import (
    FAR_EXPIRY,
    NEAR_EXPIRY,
    NEWS_UUID,
    OPTIONS_AS_OF,
    FakeCalendarReader,
    FakeEventsReader,
    FakeFilingsReader,
    FakeHoldersReader,
    FakeInsidersReader,
    FakeNewsReader,
    FakeOptionsReader,
    FakeStoredWorld,
    make_calendar,
    make_empty_events,
    make_empty_filings,
    make_empty_holders,
    make_empty_insiders,
    make_empty_news_feed,
    make_empty_options,
    make_events,
    make_filings,
    make_holders,
    make_insiders,
    make_news_article,
    make_news_feed,
    make_options,
    make_options_expiry,
)
from portopt_db.models import Exchange, Instrument
from portopt_db.models.market_data.calendars import EarningsCalendar
from portopt_db.models.market_data.yfinance_data import SecFiling
from portopt_db.ports import (
    CalendarReader,
    EventsReader,
    FilingsReader,
    HoldersReader,
    InsidersReader,
    NewsReader,
    OptionsReader,
)
from portopt_db.stored_views import (
    CalendarKind,
    Dividend,
    EarningsEvent,
    InsiderSummary,
    NewsItem,
    RosterRow,
    Split,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fund import observe, observe_stored, readers

_SESSION = object()
_DELISTED_ON = dt.date(2025, 3, 1)
_LOOKUP = "instrument_for"
_WINDOW_START = dt.date(2026, 12, 14)
_WINDOW_END = dt.date(2026, 12, 20)


@dataclass(frozen=True)
class Subject:
    """One instrument read and how to give it stored data.

    Attributes:
        name: The function's name, for the test id.
        call: Calls the function for a symbol with ``_SESSION``.
        store: Puts a non-empty answer for the instrument into the world and returns
            what ``InstrumentRead.view`` must then hold.
        reader_method: The reader method the function reads through.
    """

    name: str
    call: Callable[[str], observe.InstrumentRead[Any]]
    store: Callable[[FakeStoredWorld, uuid.UUID], object]
    reader_method: str


def _store_holders(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.holders[instrument_id] = view = make_holders()
    return view


def _store_insiders(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.insiders[instrument_id] = view = make_insiders()
    return view


def _store_options(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.options[instrument_id] = view = make_options()
    return view


def _store_expiry(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    key = (instrument_id, OPTIONS_AS_OF, NEAR_EXPIRY)
    world.option_expiries[key] = view = make_options_expiry()
    return view


def _store_filings(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.filings[instrument_id] = view = make_filings()
    return view


def _store_news(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.news[instrument_id] = view = make_news_feed()
    return view


def _store_article(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.articles[(instrument_id, NEWS_UUID)] = view = make_news_article()
    return view


def _store_events(world: FakeStoredWorld, instrument_id: uuid.UUID) -> object:
    world.events[instrument_id] = view = make_events()
    return view


_SUBJECTS = (
    Subject(
        "instrument_holders",
        lambda symbol: observe.instrument_holders(_SESSION, symbol),
        _store_holders,
        "holders",
    ),
    Subject(
        "instrument_insiders",
        lambda symbol: observe.instrument_insiders(_SESSION, symbol),
        _store_insiders,
        "insiders",
    ),
    Subject(
        "instrument_options",
        lambda symbol: observe.instrument_options(_SESSION, symbol),
        _store_options,
        "options",
    ),
    Subject(
        "options_expiry",
        lambda symbol: observe.options_expiry(
            _SESSION, symbol, OPTIONS_AS_OF, NEAR_EXPIRY
        ),
        _store_expiry,
        "expiry",
    ),
    Subject(
        "instrument_filings",
        lambda symbol: observe.instrument_filings(_SESSION, symbol),
        _store_filings,
        "filings",
    ),
    Subject(
        "instrument_news",
        lambda symbol: observe.instrument_news(_SESSION, symbol),
        _store_news,
        "news",
    ),
    Subject(
        "news_article",
        lambda symbol: observe.news_article(_SESSION, symbol, NEWS_UUID),
        _store_article,
        "article",
    ),
    Subject(
        "instrument_events",
        lambda symbol: observe.instrument_events(_SESSION, symbol),
        _store_events,
        "events",
    ),
)

every_function = pytest.mark.parametrize(
    "subject", _SUBJECTS, ids=[subject.name for subject in _SUBJECTS]
)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeStoredWorld:
    """A world whose fakes stand in for the ``fund.readers`` factories."""
    fake_world = FakeStoredWorld()
    fake_world.install(monkeypatch)
    return fake_world


@every_function
def test_stored_data_is_ok_with_the_name_and_quote_currency(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL", name="Apple", currency="USD")
    expected = subject.store(world, instrument.id)

    answer = subject.call("AAPL")

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.symbol == "AAPL"
    assert answer.name == "Apple"
    assert answer.quote_currency == "USD"
    assert answer.delisted_at is None
    assert answer.view == expected


@every_function
def test_an_unknown_symbol_is_no_instrument_and_reads_nothing_else(
    world: FakeStoredWorld, subject: Subject
) -> None:
    answer = subject.call("NOPE")

    assert answer == observe.InstrumentRead(
        symbol="NOPE",
        status=observe.InstrumentStatus.NO_INSTRUMENT,
        name=None,
        quote_currency=None,
        delisted_at=None,
        view=None,
    )
    assert world.calls == [_LOOKUP]


@every_function
def test_a_lower_case_symbol_is_unknown_and_never_reaches_the_readers(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    answer = subject.call("aapl")

    assert answer.status is observe.InstrumentStatus.NO_INSTRUMENT
    assert answer.view is None
    assert answer.symbol == "aapl"
    assert world.calls == [_LOOKUP]


@every_function
def test_a_listing_with_nothing_stored_is_no_data_with_its_name_and_currency(
    world: FakeStoredWorld, subject: Subject
) -> None:
    world.add_instrument("AAPL", name="Apple", currency="GBp")

    answer = subject.call("AAPL")

    assert answer.status is observe.InstrumentStatus.NO_DATA
    assert answer.view is None
    assert answer.name == "Apple"
    assert answer.quote_currency == "GBp"


@every_function
def test_a_delisted_listing_still_returns_what_is_stored(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("OLD", delisted_at=_DELISTED_ON)
    expected = subject.store(world, instrument.id)

    answer = subject.call("OLD")

    assert answer.status is observe.InstrumentStatus.DELISTED
    assert answer.delisted_at == _DELISTED_ON
    assert answer.view == expected
    assert answer.quote_currency == "USD"


@every_function
def test_a_delisted_listing_with_nothing_stored_is_delisted_without_data(
    world: FakeStoredWorld, subject: Subject
) -> None:
    world.add_instrument("OLD", delisted_at=_DELISTED_ON)

    answer = subject.call("OLD")

    assert answer.status is observe.InstrumentStatus.DELISTED
    assert answer.view is None
    assert answer.delisted_at == _DELISTED_ON


@every_function
def test_a_missing_profile_currency_is_none_not_a_failure(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("FUND", currency=None)
    subject.store(world, instrument.id)

    answer = subject.call("FUND")

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.quote_currency is None


@every_function
def test_a_read_error_propagates_unchanged(
    world: FakeStoredWorld, subject: Subject
) -> None:
    world.add_instrument("AAPL")
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[subject.reader_method] = failure

    with pytest.raises(OperationalError) as caught:
        subject.call("AAPL")

    assert caught.value is failure


@every_function
def test_a_failing_symbol_lookup_propagates_unchanged(
    world: FakeStoredWorld, subject: Subject
) -> None:
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[_LOOKUP] = failure

    with pytest.raises(OperationalError) as caught:
        subject.call("AAPL")

    assert caught.value is failure


@every_function
def test_every_reader_is_built_over_the_callers_session(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    subject.call("AAPL")

    assert world.sessions
    assert all(session is _SESSION for session in world.sessions)


@every_function
def test_every_function_reads_through_its_own_reader_method(
    world: FakeStoredWorld, subject: Subject
) -> None:
    instrument = world.add_instrument("AAPL")
    subject.store(world, instrument.id)

    subject.call("AAPL")

    assert world.calls == [_LOOKUP, subject.reader_method, "quote_currency"]


@dataclass(frozen=True)
class OnePart:
    """A view with exactly one of its parts stored, which must still be shown.

    Attributes:
        name: The case's name, for the test id.
        call: Calls the function for a symbol with ``_SESSION``.
        attribute: The world dictionary, keyed by instrument id, that holds the view.
        view: The view with one part stored.
    """

    name: str
    call: Callable[[str], observe.InstrumentRead[Any]]
    attribute: str
    view: object


_ONE_PART = (
    OnePart(
        "holders_major_only",
        lambda symbol: observe.instrument_holders(_SESSION, symbol),
        "holders",
        dataclasses.replace(make_empty_holders(), major=make_holders().major),
    ),
    OnePart(
        "holders_institutions_only",
        lambda symbol: observe.instrument_holders(_SESSION, symbol),
        "holders",
        dataclasses.replace(
            make_empty_holders(), institutions=make_holders().institutions
        ),
    ),
    OnePart(
        "holders_funds_only",
        lambda symbol: observe.instrument_holders(_SESSION, symbol),
        "holders",
        dataclasses.replace(make_empty_holders(), funds=make_holders().funds),
    ),
    OnePart(
        "insiders_summary_only",
        lambda symbol: observe.instrument_insiders(_SESSION, symbol),
        "insiders",
        dataclasses.replace(
            make_empty_insiders(), summary=InsiderSummary(None, None, None, None)
        ),
    ),
    OnePart(
        "insiders_roster_only",
        lambda symbol: observe.instrument_insiders(_SESSION, symbol),
        "insiders",
        dataclasses.replace(
            make_empty_insiders(), roster=(RosterRow("A", None, None, None, None),)
        ),
    ),
    OnePart(
        "insiders_transactions_only",
        lambda symbol: observe.instrument_insiders(_SESSION, symbol),
        "insiders",
        dataclasses.replace(
            make_empty_insiders(),
            transactions=make_insiders().transactions,
            transactions_total=1,
        ),
    ),
    OnePart(
        "options_snapshot_date_only",
        lambda symbol: observe.instrument_options(_SESSION, symbol),
        "options",
        dataclasses.replace(make_empty_options(), as_of=OPTIONS_AS_OF),
    ),
    OnePart(
        "filings_only",
        lambda symbol: observe.instrument_filings(_SESSION, symbol),
        "filings",
        dataclasses.replace(
            make_empty_filings(), filings=make_filings().filings, total=1
        ),
    ),
    OnePart(
        "news_only",
        lambda symbol: observe.instrument_news(_SESSION, symbol),
        "news",
        dataclasses.replace(
            make_empty_news_feed(), articles=make_news_feed().articles, total=1
        ),
    ),
    OnePart(
        "events_earnings_only",
        lambda symbol: observe.instrument_events(_SESSION, symbol),
        "events",
        dataclasses.replace(
            make_empty_events(),
            earnings=(EarningsEvent(_WINDOW_START, None, None, None),),
        ),
    ),
    OnePart(
        "events_dividends_only",
        lambda symbol: observe.instrument_events(_SESSION, symbol),
        "events",
        dataclasses.replace(
            make_empty_events(),
            dividends=(Dividend(_WINDOW_START, Decimal("0.25")),),
            dividends_total=1,
        ),
    ),
    OnePart(
        "events_splits_only",
        lambda symbol: observe.instrument_events(_SESSION, symbol),
        "events",
        dataclasses.replace(
            make_empty_events(), splits=(Split(_WINDOW_START, Decimal("2")),)
        ),
    ),
)


@pytest.mark.parametrize("part", _ONE_PART, ids=[part.name for part in _ONE_PART])
def test_a_view_with_any_one_part_stored_is_ok(
    world: FakeStoredWorld, part: OnePart
) -> None:
    instrument = world.add_instrument("AAPL")
    getattr(world, part.attribute)[instrument.id] = part.view

    answer = part.call("AAPL")

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.view == part.view


_EMPTY_VIEWS = (
    ("holders", observe.instrument_holders, make_empty_holders()),
    ("insiders", observe.instrument_insiders, make_empty_insiders()),
    ("options", observe.instrument_options, make_empty_options()),
    ("filings", observe.instrument_filings, make_empty_filings()),
    ("news", observe.instrument_news, make_empty_news_feed()),
    ("events", observe.instrument_events, make_empty_events()),
)


@pytest.mark.parametrize(
    ("attribute", "read", "empty_view"),
    _EMPTY_VIEWS,
    ids=[case[0] for case in _EMPTY_VIEWS],
)
def test_an_empty_view_from_the_reader_is_no_data(
    world: FakeStoredWorld,
    attribute: str,
    read: Callable[..., observe.InstrumentRead[Any]],
    empty_view: object,
) -> None:
    instrument = world.add_instrument("AAPL")
    getattr(world, attribute)[instrument.id] = empty_view

    answer = read(_SESSION, "AAPL")

    assert answer.status is observe.InstrumentStatus.NO_DATA
    assert answer.view is None


def test_an_expiry_is_read_for_exactly_the_snapshot_and_expiry_asked(
    world: FakeStoredWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    _store_expiry(world, instrument.id)

    far = observe.options_expiry(_SESSION, "AAPL", OPTIONS_AS_OF, FAR_EXPIRY)
    older = observe.options_expiry(
        _SESSION, "AAPL", OPTIONS_AS_OF - dt.timedelta(days=1), NEAR_EXPIRY
    )
    near = observe.options_expiry(_SESSION, "AAPL", OPTIONS_AS_OF, NEAR_EXPIRY)

    assert far.status is observe.InstrumentStatus.NO_DATA
    assert older.status is observe.InstrumentStatus.NO_DATA
    assert near.status is observe.InstrumentStatus.OK


def test_an_article_is_read_by_its_yahoo_id(world: FakeStoredWorld) -> None:
    instrument = world.add_instrument("AAPL")
    _store_article(world, instrument.id)

    other = observe.news_article(_SESSION, "AAPL", "another-article")

    assert other.status is observe.InstrumentStatus.NO_DATA
    assert other.view is None


def test_an_article_without_a_body_is_still_ok_because_the_row_exists(
    world: FakeStoredWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    bare = make_news_article(body=None, siblings=(), siblings_total=0)
    world.articles[(instrument.id, NEWS_UUID)] = bare

    answer = observe.news_article(_SESSION, "AAPL", NEWS_UUID)

    assert answer.status is observe.InstrumentStatus.OK
    assert answer.view == bare


def test_the_news_feed_keeps_the_items_the_reader_returned(
    world: FakeStoredWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    feed = make_news_feed(
        articles=(NewsItem("u1", None, None, None, None, False),), total=1
    )
    world.news[instrument.id] = feed

    assert observe.instrument_news(_SESSION, "AAPL").view == feed


def test_calendar_rows_passes_the_kind_and_the_window_through(
    world: FakeStoredWorld,
) -> None:
    stored = make_calendar(CalendarKind.IPO, rows=(), total=0)
    world.calendars[(CalendarKind.IPO, _WINDOW_START, _WINDOW_END)] = stored

    view = observe.calendar_rows(_SESSION, CalendarKind.IPO, _WINDOW_START, _WINDOW_END)

    assert view is stored
    assert world.calendar_requests == [(CalendarKind.IPO, _WINDOW_START, _WINDOW_END)]
    assert world.calls == ["calendar"]


@pytest.mark.parametrize(
    "kind", list(CalendarKind), ids=[kind.value for kind in CalendarKind]
)
def test_an_unstored_window_is_an_empty_view_of_the_kind_and_dates_asked(
    world: FakeStoredWorld, kind: CalendarKind
) -> None:
    view = observe.calendar_rows(_SESSION, kind, _WINDOW_START, _WINDOW_END)

    assert (view.kind, view.start, view.end) == (kind, _WINDOW_START, _WINDOW_END)
    assert view.rows == ()
    assert view.total == 0
    assert view.updated_at is None


def test_calendar_rows_builds_its_reader_over_the_callers_session(
    world: FakeStoredWorld,
) -> None:
    observe.calendar_rows(_SESSION, CalendarKind.ECONOMIC, _WINDOW_START, _WINDOW_END)

    assert world.sessions == [_SESSION]


def test_a_calendar_read_error_propagates_unchanged(world: FakeStoredWorld) -> None:
    failure = ValueError("the window is wider than the limit")
    world.errors["calendar"] = failure

    with pytest.raises(ValueError) as caught:
        observe.calendar_rows(
            _SESSION, CalendarKind.EARNINGS, _WINDOW_START, _WINDOW_END
        )

    assert caught.value is failure


def test_a_calendar_read_is_a_frozen_wrapper_of_its_view() -> None:
    view = make_calendar()
    answer = observe.CalendarRead(view=view)

    assert answer.view is view
    with pytest.raises(dataclasses.FrozenInstanceError):
        answer.view = make_calendar()  # type: ignore[misc]


def test_a_stored_symbol_is_a_known_calendar_ticker(world: FakeStoredWorld) -> None:
    world.add_instrument("AAPL")

    assert observe.calendar_ticker_known(_SESSION, "AAPL") is True
    assert world.calls == [_LOOKUP]


def test_a_delisted_listing_is_still_a_known_calendar_ticker(
    world: FakeStoredWorld,
) -> None:
    world.add_instrument("OLD", delisted_at=_DELISTED_ON)

    assert observe.calendar_ticker_known(_SESSION, "OLD") is True


@pytest.mark.parametrize("symbol", ["NOPE", "aapl", ""])
def test_an_unknown_or_differently_spelled_symbol_is_not_a_known_ticker(
    world: FakeStoredWorld, symbol: str
) -> None:
    world.add_instrument("AAPL")

    assert observe.calendar_ticker_known(_SESSION, symbol) is False


def test_a_failing_ticker_lookup_propagates_unchanged(world: FakeStoredWorld) -> None:
    failure = OperationalError("SELECT 1", {}, Exception("database is down"))
    world.errors[_LOOKUP] = failure

    with pytest.raises(OperationalError) as caught:
        observe.calendar_ticker_known(_SESSION, "AAPL")

    assert caught.value is failure


def test_the_fakes_implement_the_reader_ports(world: FakeStoredWorld) -> None:
    assert isinstance(FakeHoldersReader(world), HoldersReader)
    assert isinstance(FakeInsidersReader(world), InsidersReader)
    assert isinstance(FakeOptionsReader(world), OptionsReader)
    assert isinstance(FakeFilingsReader(world), FilingsReader)
    assert isinstance(FakeNewsReader(world), NewsReader)
    assert isinstance(FakeEventsReader(world), EventsReader)
    assert isinstance(FakeCalendarReader(world), CalendarReader)


def test_the_stored_world_keeps_the_instrument_fakes_installed(
    world: FakeStoredWorld,
) -> None:
    instrument = world.add_instrument("AAPL")
    world.summaries[instrument.id] = make_summary()

    assert observe.security_summary(_SESSION, "AAPL").status is (
        observe.InstrumentStatus.OK
    )


_NEW_FUNCTIONS = (
    "CalendarRead",
    "calendar_rows",
    "calendar_ticker_known",
    "instrument_events",
    "instrument_filings",
    "instrument_holders",
    "instrument_insiders",
    "instrument_news",
    "instrument_options",
    "news_article",
    "options_expiry",
)
_NEW_FACTORIES = (
    "calendar_reader",
    "events_reader",
    "filings_reader",
    "holders_reader",
    "insiders_reader",
    "news_reader",
    "options_reader",
)


@pytest.mark.parametrize("name", _NEW_FUNCTIONS)
def test_the_new_names_are_exported_from_observe_and_defined_in_observe_stored(
    name: str,
) -> None:
    assert name in observe.__all__
    assert name in observe_stored.__all__
    assert getattr(observe, name) is getattr(observe_stored, name)


@pytest.mark.parametrize("name", _NEW_FACTORIES)
def test_the_new_factories_are_exported_from_readers(name: str) -> None:
    assert name in readers.__all__


def _loaded_modules_after(statement: str) -> set[str]:
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        print("\\n".join(sorted(sys.modules)))
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(result.stdout.split())


@pytest.mark.parametrize(
    "statement",
    [
        "import fund.observe_stored",
        "import fund.observe; [getattr(fund.observe, n) for n in fund.observe.__all__]",
        "import fund.readers",
    ],
    ids=["observe_stored", "observe", "readers"],
)
def test_importing_loads_no_repository_and_no_reader_module(statement: str) -> None:
    loaded = _loaded_modules_after(statement)

    assert not any(
        name.startswith("portopt_db.repositories.instrument_views") for name in loaded
    )


@pytest.mark.parametrize(
    ("factory", "module"),
    [
        ("holders_reader", "holders_reader"),
        ("insiders_reader", "insiders_reader"),
        ("options_reader", "options_reader"),
        ("filings_reader", "filings_reader"),
        ("news_reader", "news_reader"),
        ("events_reader", "events_reader"),
        ("calendar_reader", "calendar_reader"),
    ],
)
def test_calling_a_factory_loads_only_the_repository_it_needs(
    factory: str, module: str
) -> None:
    loaded = _loaded_modules_after(f"import fund.readers; fund.readers.{factory}(None)")

    reader_modules = {
        name
        for name in loaded
        if name.startswith("portopt_db.repositories.instrument_views.")
        and name.endswith("_reader")
    }
    assert reader_modules == {f"portopt_db.repositories.instrument_views.{module}"}


def test_the_factories_return_the_read_only_repositories(db_session: Session) -> None:
    from portopt_db.repositories.instrument_views.calendar_reader import (
        CalendarReadRepository,
    )
    from portopt_db.repositories.instrument_views.events_reader import (
        EventsReadRepository,
    )
    from portopt_db.repositories.instrument_views.filings_reader import (
        FilingsReadRepository,
    )
    from portopt_db.repositories.instrument_views.holders_reader import (
        HoldersReadRepository,
    )
    from portopt_db.repositories.instrument_views.insiders_reader import (
        InsidersReadRepository,
    )
    from portopt_db.repositories.instrument_views.news_reader import (
        NewsReadRepository,
    )
    from portopt_db.repositories.instrument_views.options_reader import (
        OptionsReadRepository,
    )

    assert isinstance(readers.holders_reader(db_session), HoldersReadRepository)
    assert isinstance(readers.insiders_reader(db_session), InsidersReadRepository)
    assert isinstance(readers.options_reader(db_session), OptionsReadRepository)
    assert isinstance(readers.filings_reader(db_session), FilingsReadRepository)
    assert isinstance(readers.news_reader(db_session), NewsReadRepository)
    assert isinstance(readers.events_reader(db_session), EventsReadRepository)
    assert isinstance(readers.calendar_reader(db_session), CalendarReadRepository)


def _listing(db_session: Session, symbol: str, *, name: str) -> Instrument:
    exchange = Exchange(name=f"EX-{symbol}-{uuid.uuid4().hex[:6]}")
    db_session.add(exchange)
    db_session.flush()
    instrument = Instrument(
        ticker=symbol,
        short_name=symbol,
        name=name,
        exchange=exchange,
        yfinance_ticker=symbol,
    )
    db_session.add(instrument)
    db_session.flush()
    return instrument


def test_the_real_readers_compose_for_a_listing_with_one_filing(
    db_session: Session,
) -> None:
    instrument = _listing(db_session, "ZZSTORED", name="Stored Data Inc.")
    db_session.add(
        SecFiling(
            instrument_id=instrument.id,
            filing_date=dt.date(2026, 11, 3),
            form_type="10-Q",
            title="Quarterly report",
        )
    )
    db_session.flush()

    filings = observe.instrument_filings(db_session, "ZZSTORED")
    holders = observe.instrument_holders(db_session, "ZZSTORED")
    news = observe.instrument_news(db_session, "ZZSTORED")
    events = observe.instrument_events(db_session, "ZZSTORED")
    options = observe.instrument_options(db_session, "ZZSTORED")
    insiders = observe.instrument_insiders(db_session, "ZZSTORED")
    unknown = observe.instrument_filings(db_session, "zzstored")

    assert filings.status is observe.InstrumentStatus.OK
    assert filings.view is not None
    assert [filing.form_type for filing in filings.view.filings] == ["10-Q"]
    assert filings.view.total == 1
    for empty in (holders, news, events, options, insiders):
        assert empty.status is observe.InstrumentStatus.NO_DATA
        assert empty.view is None
    assert unknown.status is observe.InstrumentStatus.NO_INSTRUMENT


def test_the_real_calendar_reader_composes_and_the_ticker_lookup_is_exact(
    db_session: Session,
) -> None:
    _listing(db_session, "ZZSTORED", name="Stored Data Inc.")
    db_session.add(
        EarningsCalendar(
            ticker="ZZSTORED",
            event_date=_WINDOW_START,
            company_name="Stored Data Inc.",
            eps_estimate=1.5,
        )
    )
    db_session.flush()

    view = observe.calendar_rows(
        db_session, CalendarKind.EARNINGS, _WINDOW_START, _WINDOW_END
    )
    empty = observe.calendar_rows(
        db_session, CalendarKind.IPO, _WINDOW_START, _WINDOW_END
    )

    assert view.total == 1
    assert [row.ticker for row in view.rows] == ["ZZSTORED"]  # type: ignore[union-attr]
    assert empty.rows == ()
    assert observe.calendar_ticker_known(db_session, "ZZSTORED") is True
    assert observe.calendar_ticker_known(db_session, "zzstored") is False
