"""Contract tests for ``portopt_db.ports`` and the repositories that implement them.

A ``runtime_checkable`` ``isinstance`` check only proves the method names exist, so
the conformance test also compares each port method's parameters and resolved type
hints with the repository's. The DTO tests check that what crosses a port carries
the stored values and no ORM entity.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import inspect
import types
import typing
import uuid
from collections.abc import Callable, Iterator
from decimal import Decimal

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from sqlalchemy.orm import Session

from portopt_db.base import Base
from portopt_db.etf_views import EtfFacts, HoldingsView, MixView
from portopt_db.instrument_views import (
    AnalystView,
    EstimatesView,
    PeriodKind,
    ProfileView,
    SecuritySummary,
    StatementKind,
    StatementSummary,
    StatementTable,
    SurprisesView,
)
from portopt_db.models.market_data.fx_rates import FxRate
from portopt_db.models.market_data.yfinance_data import PriceHistory, TickerProfile
from portopt_db.models.universe.universe import Instrument
from portopt_db.ports import (
    AnalystReader,
    CalendarReader,
    EconomicReader,
    EtfReader,
    EventsReader,
    FilingsReader,
    FundamentalsReader,
    FxBoardReader,
    FxRatePoint,
    FxRateReader,
    HoldersReader,
    InsidersReader,
    InstrumentClass,
    InstrumentSearchReader,
    InstrumentSummary,
    MacroNewsReader,
    MarketBoardReader,
    NewsReader,
    OptionsReader,
    PriceBar,
    PriceReader,
    ProfileReader,
    ProfileSummary,
    SecuritySummaryReader,
    UniverseReader,
)
from portopt_db.repositories.instrument_views.analyst_reader import (
    AnalystReadRepository,
)
from portopt_db.repositories.instrument_views.etf_reader import EtfReadRepository
from portopt_db.repositories.instrument_views.fundamentals_reader import (
    FundamentalsReadRepository,
)
from portopt_db.repositories.instrument_views.profile_reader import (
    ProfileReadRepository,
)
from portopt_db.repositories.instrument_views.summary_reader import (
    SecuritySummaryReadRepository,
)
from portopt_db.repositories.macro_views.economic_reader import (
    EconomicReadRepository,
)
from portopt_db.repositories.macro_views.fx_board_reader import FxBoardReadRepository
from portopt_db.repositories.macro_views.macro_news_reader import (
    MacroNewsReadRepository,
)
from portopt_db.repositories.macro_views.market_board_reader import (
    MarketBoardReadRepository,
)
from portopt_db.repositories.market_data.fx_rates_repository import FxRatesRepository
from portopt_db.repositories.market_data.yfinance_repository import YFinanceRepository
from portopt_db.repositories.universe.universe_repository import UniverseRepository
from portopt_db.stored_views import (
    CalendarKind,
    CalendarView,
    EventsView,
    FilingsView,
    HoldersView,
    InsidersView,
    NewsArticle,
    NewsFeed,
    OptionsExpiryView,
    OptionsView,
)

_PORT_ADAPTERS: list[tuple[type, type]] = [
    (PriceReader, YFinanceRepository),
    (FxRateReader, FxRatesRepository),
    (UniverseReader, UniverseRepository),
    (InstrumentSearchReader, UniverseRepository),
    (ProfileReader, ProfileReadRepository),
    (FundamentalsReader, FundamentalsReadRepository),
    (AnalystReader, AnalystReadRepository),
    (SecuritySummaryReader, SecuritySummaryReadRepository),
    (EtfReader, EtfReadRepository),
    (EconomicReader, EconomicReadRepository),
    (FxBoardReader, FxBoardReadRepository),
    (MarketBoardReader, MarketBoardReadRepository),
    (MacroNewsReader, MacroNewsReadRepository),
]

# Leaf types a port may return besides frozen dataclasses.
_VALUE_TYPES: frozenset[object] = frozenset(
    {str, int, float, bool, type(None), dt.date, dt.datetime, uuid.UUID, Decimal}
)
_CONTAINER_ORIGINS: frozenset[object] = frozenset(
    {list, tuple, dict, set, frozenset, types.UnionType, typing.Union}
)


def _port_methods(port: type) -> list[str]:
    return sorted(
        name
        for name, member in vars(port).items()
        if inspect.isfunction(member) and not name.startswith("_")
    )


def _parameters(method: Callable[..., object]) -> list[tuple[str, object, object]]:
    return [
        (param.name, param.kind, param.default)
        for param in inspect.signature(method).parameters.values()
    ]


def _reachable_types(hint: object) -> Iterator[object]:
    """Yield ``hint``, its type arguments and the field types of any dataclass."""
    yield hint
    for argument in typing.get_args(hint):
        yield from _reachable_types(argument)
    if isinstance(hint, type) and dataclasses.is_dataclass(hint):
        for field_hint in typing.get_type_hints(hint).values():
            yield from _reachable_types(field_hint)


def _port_hints() -> Iterator[tuple[str, str, object]]:
    for port, _ in _PORT_ADAPTERS:
        for name in _port_methods(port):
            for role, hint in typing.get_type_hints(getattr(port, name)).items():
                yield f"{port.__name__}.{name}", role, hint


def _is_plain_class(candidate: object) -> bool:
    return isinstance(candidate, type) and typing.get_origin(candidate) is None


def _is_frozen_dataclass(candidate: object) -> bool:
    return (
        isinstance(candidate, type)
        and dataclasses.is_dataclass(candidate)
        and candidate.__dataclass_params__.frozen
    )


@pytest.mark.parametrize(("port", "repository"), _PORT_ADAPTERS)
def test_concrete_repositories_satisfy_ports(
    port: type, repository: type, db_session: Session
) -> None:
    """Each repository is its port's instance, with matching signatures and hints."""
    assert isinstance(repository(db_session), port)
    assert _port_methods(port), f"{port.__name__} declares no method"
    for name in _port_methods(port):
        port_method = getattr(port, name)
        concrete = getattr(repository, name)
        assert _parameters(concrete) == _parameters(port_method), name
        assert typing.get_type_hints(concrete) == typing.get_type_hints(port_method), (
            name
        )


def test_ports_return_no_orm_entities() -> None:
    """No port method names an ORM model in its parameters or return type."""
    orm_hits = [
        (method, role, candidate)
        for method, role, hint in _port_hints()
        for candidate in _reachable_types(hint)
        if _is_plain_class(candidate) and issubclass(candidate, Base)
    ]

    assert orm_hits == []


def test_the_hint_walk_visits_every_port_method_and_the_dto_fields() -> None:
    """The walk the two hint tests share is not empty, so their checks are not vacuous.

    It yields every port method and reaches ``PriceBar`` and the types of its fields.
    """
    walked = list(_port_hints())
    reached = {
        candidate for _, _, hint in walked for candidate in _reachable_types(hint)
    }

    assert {method for method, _, _ in walked} == {
        f"{port.__name__}.{name}"
        for port, _ in _PORT_ADAPTERS
        for name in _port_methods(port)
    }
    assert {PriceBar, dt.date, float, int, str} <= reached


def _is_enum(candidate: object) -> bool:
    return isinstance(candidate, type) and issubclass(candidate, enum.Enum)


def _is_allowed_leaf(candidate: object) -> bool:
    # ``Ellipsis`` is the second argument of a variable-length ``tuple[X, ...]``.
    return (
        candidate in _VALUE_TYPES
        or candidate is Ellipsis
        or _is_enum(candidate)
        or _is_frozen_dataclass(candidate)
    )


def test_ports_return_only_builtins_and_frozen_dataclasses() -> None:
    """A port returns builtins, stdlib value types, enums and frozen dataclasses."""
    offenders = []
    for method, role, hint in _port_hints():
        if role != "return":
            continue
        for candidate in _reachable_types(hint):
            origin = typing.get_origin(candidate)
            allowed = (
                origin in _CONTAINER_ORIGINS
                if origin is not None
                else _is_allowed_leaf(candidate)
            )
            if not allowed:
                offenders.append((method, candidate))

    assert offenders == []


class _ProfileReaderStub:
    def profile(self, instrument_id: uuid.UUID) -> ProfileView | None:
        return None

    def quote_currency(self, instrument_id: uuid.UUID) -> str | None:
        return None


class _FundamentalsReaderStub:
    def statement_summaries(self, instrument_id: uuid.UUID) -> list[StatementSummary]:
        return []

    def statement_table(
        self,
        instrument_id: uuid.UUID,
        kind: StatementKind,
        period_kind: PeriodKind,
    ) -> StatementTable | None:
        return None

    def estimates(self, instrument_id: uuid.UUID) -> EstimatesView:
        raise NotImplementedError

    def surprises(self, instrument_id: uuid.UUID) -> SurprisesView:
        raise NotImplementedError


class _AnalystReaderStub:
    def analysts(self, instrument_id: uuid.UUID) -> AnalystView:
        raise NotImplementedError


class _SecuritySummaryReaderStub:
    def summary(self, instrument_id: uuid.UUID) -> SecuritySummary:
        raise NotImplementedError


class _HoldersReaderStub:
    def holders(self, instrument_id: uuid.UUID) -> HoldersView:
        raise NotImplementedError


class _InsidersReaderStub:
    def insiders(self, instrument_id: uuid.UUID) -> InsidersView:
        raise NotImplementedError


class _OptionsReaderStub:
    def options(self, instrument_id: uuid.UUID) -> OptionsView:
        raise NotImplementedError

    def expiry(
        self, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
    ) -> OptionsExpiryView:
        raise NotImplementedError


class _FilingsReaderStub:
    def filings(self, instrument_id: uuid.UUID) -> FilingsView:
        raise NotImplementedError


class _NewsReaderStub:
    def news(self, instrument_id: uuid.UUID) -> NewsFeed:
        raise NotImplementedError

    def article(self, instrument_id: uuid.UUID, news_uuid: str) -> NewsArticle | None:
        return None


class _EventsReaderStub:
    def events(self, instrument_id: uuid.UUID) -> EventsView:
        raise NotImplementedError


class _CalendarReaderStub:
    def calendar(
        self, kind: CalendarKind, start: dt.date, end: dt.date
    ) -> CalendarView:
        raise NotImplementedError


class _EtfReaderStub:
    def instrument_type(self, instrument_id: uuid.UUID) -> str | None:
        return None

    def holdings(self, instrument_id: uuid.UUID) -> HoldingsView | None:
        return None

    def mix(self, instrument_id: uuid.UUID) -> MixView | None:
        return None

    def facts(self, instrument_id: uuid.UUID) -> EtfFacts | None:
        return None


_INSTRUMENT_SCREEN_PORTS: list[tuple[type, object, list[str]]] = [
    (ProfileReader, _ProfileReaderStub(), ["profile", "quote_currency"]),
    (
        FundamentalsReader,
        _FundamentalsReaderStub(),
        ["estimates", "statement_summaries", "statement_table", "surprises"],
    ),
    (AnalystReader, _AnalystReaderStub(), ["analysts"]),
    (SecuritySummaryReader, _SecuritySummaryReaderStub(), ["summary"]),
    (HoldersReader, _HoldersReaderStub(), ["holders"]),
    (InsidersReader, _InsidersReaderStub(), ["insiders"]),
    (OptionsReader, _OptionsReaderStub(), ["expiry", "options"]),
    (FilingsReader, _FilingsReaderStub(), ["filings"]),
    (NewsReader, _NewsReaderStub(), ["article", "news"]),
    (EventsReader, _EventsReaderStub(), ["events"]),
    (EtfReader, _EtfReaderStub(), ["facts", "holdings", "instrument_type", "mix"]),
]

# The calendars are market-wide, so their port is not keyed by an instrument.
_SCREEN_PORTS: list[tuple[type, object, list[str]]] = [
    *_INSTRUMENT_SCREEN_PORTS,
    (CalendarReader, _CalendarReaderStub(), ["calendar"]),
]


@pytest.mark.parametrize(("port", "stub", "methods"), _SCREEN_PORTS)
def test_instrument_screen_ports_are_satisfied_by_the_exact_method_names(
    port: type, stub: object, methods: list[str]
) -> None:
    """Each instrument-screen port is a runtime-checkable protocol that a class with
    its method names satisfies without inheriting; an unrelated object does not."""
    assert _port_methods(port) == methods
    assert isinstance(stub, port)
    assert not isinstance(object(), port)


@pytest.mark.parametrize(
    "port", [case[0] for case in _INSTRUMENT_SCREEN_PORTS], ids=lambda p: p.__name__
)
def test_instrument_screen_ports_are_keyed_by_instrument_id(port: type) -> None:
    """Every read of an instrument-keyed port takes the instrument's primary key as
    its first parameter, so one resolved id serves all of its readers."""
    for name in _port_methods(port):
        method = getattr(port, name)
        parameters = list(inspect.signature(method).parameters)
        assert parameters[:2] == ["self", "instrument_id"], name
        assert typing.get_type_hints(method)["instrument_id"] is uuid.UUID, name


def test_the_selection_reads_take_the_selected_snapshot_or_article() -> None:
    """The two reads that follow a selection inside a screen are keyed by it: the
    contracts of one expiry of one snapshot, and one article by its id. The article
    read answers ``None`` for an id the instrument does not carry."""
    expiry_hints = typing.get_type_hints(OptionsReader.expiry)
    article_hints = typing.get_type_hints(NewsReader.article)

    assert list(inspect.signature(OptionsReader.expiry).parameters) == [
        "self",
        "instrument_id",
        "as_of",
        "expiry",
    ]
    assert expiry_hints["as_of"] is dt.date
    assert expiry_hints["expiry"] is dt.date
    assert expiry_hints["return"] is OptionsExpiryView
    assert list(inspect.signature(NewsReader.article).parameters) == [
        "self",
        "instrument_id",
        "news_uuid",
    ]
    assert article_hints["news_uuid"] is str
    assert article_hints["return"] == NewsArticle | None


def test_the_calendar_port_is_keyed_by_kind_and_window_not_by_instrument() -> None:
    """CalendarReader reads a market-wide table: it takes the calendar kind and a date
    window and no instrument."""
    hints = typing.get_type_hints(CalendarReader.calendar)

    assert list(inspect.signature(CalendarReader.calendar).parameters) == [
        "self",
        "kind",
        "start",
        "end",
    ]
    assert hints["kind"] is CalendarKind
    assert hints["start"] is dt.date
    assert hints["end"] is dt.date
    assert hints["return"] is CalendarView


def test_instrument_screen_ports_return_no_orm_entities() -> None:
    """No screen port names an ORM model, and every dataclass it can return is
    frozen."""
    offenders = [
        (f"{port.__name__}.{name}", candidate)
        for port, _, _ in _SCREEN_PORTS
        for name in _port_methods(port)
        for hint in typing.get_type_hints(getattr(port, name)).values()
        for candidate in _reachable_types(hint)
        if (_is_plain_class(candidate) and issubclass(candidate, Base))
        or (
            isinstance(candidate, type)
            and dataclasses.is_dataclass(candidate)
            and not _is_frozen_dataclass(candidate)
        )
    ]

    assert offenders == []


def _instrument(
    session: Session,
    ticker: str,
    *,
    yfinance_ticker: str | None = None,
    delisted_at: dt.date | None = None,
) -> Instrument:
    return add_and_flush(
        session,
        Instrument(
            ticker=ticker,
            short_name=ticker,
            name=f"{ticker} Fund",
            instrument_type="ETF",
            currency_code="GBp",
            yfinance_ticker=yfinance_ticker or ticker,
            delisted_at=delisted_at,
            exchange=get_or_create_exchange(session, "Test Exchange"),
        ),
    )


def test_instrument_for_returns_the_listing_the_symbol_lookup_picks(
    db_session: Session,
) -> None:
    """The summary describes the row ``get_instrument_by_yfinance_ticker`` picks."""
    _instrument(
        db_session, "OLD", yfinance_ticker="VUSA.L", delisted_at=dt.date(2025, 1, 2)
    )
    active = _instrument(db_session, "VUSA", yfinance_ticker="VUSA.L")
    repository = YFinanceRepository(db_session)

    summary = repository.instrument_for("VUSA.L")

    assert summary == InstrumentSummary(
        id=active.id,
        name="VUSA Fund",
        instrument_type="ETF",
        currency_code="GBp",
        delisted_at=None,
    )
    picked = repository.get_instrument_by_yfinance_ticker("VUSA.L")
    assert picked is not None
    assert summary.id == picked.id


def test_instrument_for_an_unknown_symbol_is_none(db_session: Session) -> None:
    """A symbol no instrument carries has no summary."""
    assert YFinanceRepository(db_session).instrument_for("NOPE") is None


def test_profile_for_copies_sector_and_long_name(db_session: Session) -> None:
    """The profile summary copies the stored sector and long name."""
    instrument = _instrument(db_session, "AAA")
    add_and_flush(
        db_session,
        TickerProfile(
            instrument_id=instrument.id,
            symbol="AAA",
            sector="Technology",
            long_name="AAA Holdings plc",
        ),
    )
    repository = YFinanceRepository(db_session)

    assert repository.profile_for(instrument.id) == ProfileSummary(
        sector="Technology", long_name="AAA Holdings plc"
    )
    assert repository.profile_for(uuid.uuid4()) is None


def _seed_bars(session: Session, instrument: Instrument, days: int) -> None:
    for offset in range(days):
        add_and_flush(
            session,
            PriceHistory(
                instrument_id=instrument.id,
                date=dt.date(2026, 1, 1) + dt.timedelta(days=offset),
                open=Decimal("10.5"),
                high=Decimal("11.25"),
                low=Decimal("9.75"),
                close=Decimal(10 + offset),
                volume=1_000 + offset,
                dividends=None,
                stock_splits=Decimal(0),
                capital_gains=None,
                price_unit="GBp",
            ),
        )


def test_price_bars_for_carries_every_column_as_floats(db_session: Session) -> None:
    """Every stored column reaches the bar; the decimal columns arrive as ``float``."""
    instrument = _instrument(db_session, "AAA")
    _seed_bars(db_session, instrument, 1)

    (bar,) = YFinanceRepository(db_session).price_bars_for(instrument.id)

    assert bar == PriceBar(
        date=dt.date(2026, 1, 1),
        open=10.5,
        high=11.25,
        low=9.75,
        close=10.0,
        volume=1_000,
        dividends=None,
        stock_splits=0.0,
        capital_gains=None,
        price_unit="GBp",
    )
    assert all(
        isinstance(value, float)
        for value in (bar.open, bar.high, bar.low, bar.close, bar.stock_splits)
    )


@pytest.mark.parametrize(
    "window",
    [
        {},
        {"ascending": True},
        {"limit": 2},
        {"limit": 2, "ascending": True},
        {"start_date": dt.date(2026, 1, 2), "end_date": dt.date(2026, 1, 3)},
    ],
)
def test_price_bars_for_reads_the_same_bars_as_get_price_history(
    db_session: Session, window: dict[str, typing.Any]
) -> None:
    """The bars follow ``get_price_history``'s window, order and limit.

    The newest seeded bar has a NULL close, so a window that holds it compares it too.
    """
    instrument = _instrument(db_session, "AAA")
    _seed_bars(db_session, instrument, 4)
    _add_close(db_session, instrument, dt.date(2026, 1, 5), None)
    repository = YFinanceRepository(db_session)

    bars = repository.price_bars_for(instrument.id, **window)

    rows = repository.get_price_history(instrument.id, **window)
    assert rows
    assert [(bar.date, bar.close) for bar in bars] == [
        (row.date, None if row.close is None else float(row.close)) for row in rows
    ]


def _add_close(
    session: Session, instrument: Instrument, day: dt.date, close: str | None
) -> None:
    add_and_flush(
        session,
        PriceHistory(
            instrument_id=instrument.id,
            date=day,
            close=None if close is None else Decimal(close),
        ),
    )


def test_price_bars_for_keeps_a_bar_whose_close_is_null(db_session: Session) -> None:
    """A stored bar without a close comes back with ``close`` ``None``."""
    instrument = _instrument(db_session, "AAA")
    _seed_bars(db_session, instrument, 1)
    _add_close(db_session, instrument, dt.date(2026, 1, 2), None)

    bars = YFinanceRepository(db_session).price_bars_for(instrument.id, ascending=True)

    assert [(bar.date, bar.close) for bar in bars] == [
        (dt.date(2026, 1, 1), 10.0),
        (dt.date(2026, 1, 2), None),
    ]


def test_newest_close_dates_reads_each_instrument_newest_closed_bar(
    db_session: Session,
) -> None:
    """Test ``YFinanceRepository.newest_close_dates``: one date per instrument with a
    close in the window; a NULL close is skipped."""
    early, late, blank, stale = (
        _instrument(db_session, ticker) for ticker in ("EARLY", "LATE", "BLANK", "OLD")
    )
    _add_close(db_session, early, dt.date(2026, 3, 2), "1")
    _add_close(db_session, early, dt.date(2026, 3, 4), "1")
    _add_close(db_session, late, dt.date(2026, 3, 5), "1")
    _add_close(db_session, late, dt.date(2026, 3, 9), "1")
    _add_close(db_session, blank, dt.date(2026, 3, 3), "1")
    _add_close(db_session, blank, dt.date(2026, 3, 5), None)
    _add_close(db_session, stale, dt.date(2026, 2, 27), "1")
    repository = YFinanceRepository(db_session)

    dates = repository.newest_close_dates(dt.date(2026, 3, 1), dt.date(2026, 3, 6))

    assert sorted(dates) == [
        dt.date(2026, 3, 3),
        dt.date(2026, 3, 4),
        dt.date(2026, 3, 5),
    ]
    assert (
        repository.newest_close_dates(dt.date(2026, 4, 1), dt.date(2026, 4, 30)) == []
    )


def test_instrument_classes_for_lists_every_row_live_listing_first(
    db_session: Session,
) -> None:
    """Test ``UniverseRepository.instrument_classes_for``: each row carrying a symbol is
    listed, live before delisted, newest delisting first; other symbols are left
    out."""
    newer_delisting = _instrument(
        db_session, "VUSA1", yfinance_ticker="VUSA.L", delisted_at=dt.date(2025, 6, 1)
    )
    live = _instrument(db_session, "VUSA2", yfinance_ticker="VUSA.L")
    older_delisting = _instrument(
        db_session, "VUSA3", yfinance_ticker="VUSA.L", delisted_at=dt.date(2024, 1, 2)
    )
    live.asset_class = "equity"
    live.fi_subclass = None
    other = _instrument(db_session, "IGLT", yfinance_ticker="IGLT.L")
    other.asset_class = "fixed_income"
    other.fi_subclass = "government"
    _instrument(db_session, "SKIP", yfinance_ticker="SKIP.L")
    db_session.flush()
    repository = UniverseRepository(db_session)

    classes = repository.instrument_classes_for(["VUSA.L", "IGLT.L", "NONE.L"])

    assert [
        (c.yfinance_ticker, c.id) for c in classes if c.yfinance_ticker == "VUSA.L"
    ] == [
        ("VUSA.L", live.id),
        ("VUSA.L", newer_delisting.id),
        ("VUSA.L", older_delisting.id),
    ]
    assert (
        InstrumentClass(
            yfinance_ticker="IGLT.L",
            id=other.id,
            instrument_type="ETF",
            asset_class="fixed_income",
            fi_subclass="government",
        )
        in classes
    )
    assert len(classes) == 4
    assert repository.instrument_classes_for([]) == []


def _add_rate(session: Session, base: str, quote: str, day: dt.date, rate: str) -> None:
    add_and_flush(
        session,
        FxRate(base_currency=base, quote_currency=quote, date=day, rate=Decimal(rate)),
    )


def test_rates_for_returns_float_rates_in_the_get_rates_order(
    db_session: Session,
) -> None:
    """Rates keep ``get_rates``' filters and order, as ``float``."""
    _add_rate(db_session, "EUR", "USD", dt.date(2026, 10, 2), "0.92")
    _add_rate(db_session, "EUR", "GBP", dt.date(2026, 10, 1), "1.17")
    _add_rate(db_session, "EUR", "USD", dt.date(2026, 10, 1), "0.91")
    _add_rate(db_session, "USD", "EUR", dt.date(2026, 10, 1), "1.08")
    repository = FxRatesRepository(db_session)

    points = repository.rates_for("EUR", ["USD", "GBP"], end=dt.date(2026, 10, 2))

    assert points == [
        FxRatePoint(quote_currency="GBP", date=dt.date(2026, 10, 1), rate=1.17),
        FxRatePoint(quote_currency="USD", date=dt.date(2026, 10, 1), rate=0.91),
        FxRatePoint(quote_currency="USD", date=dt.date(2026, 10, 2), rate=0.92),
    ]
    assert all(isinstance(point.rate, float) for point in points)
    assert repository.rates_for("EUR", start=dt.date(2026, 10, 2)) == [points[-1]]
