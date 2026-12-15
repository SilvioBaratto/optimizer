"""In-memory stored-data readers for the observe and cockpit tests.

:class:`FakeStoredWorld` extends :class:`_instrument_fakes.FakeInstrumentWorld` with a
fake of each of the seven stored-data reader ports (``HoldersReader``,
``InsidersReader``, ``OptionsReader``, ``FilingsReader``, ``NewsReader``,
``EventsReader`` and ``CalendarReader``), so a test needs no database. A reader answers
as the real one does when nothing is stored: an empty view, never ``None``, except for
an article, which is ``None`` when the instrument has none under that id.
:meth:`FakeStoredWorld.install` swaps the ``fund.readers`` factories for the fakes.

What it does not model: the read-only transaction, the statement limit, the row caps and
the calendar window check of the real readers; it serves whatever it was given.
"""

from __future__ import annotations

import datetime as dt
import uuid
from decimal import Decimal
from typing import Any

import pytest
from _instrument_fakes import FakeInstrumentWorld
from portopt_db.stored_views import (
    CalendarKind,
    CalendarRow,
    CalendarView,
    Dividend,
    EarningsCalendarRow,
    EarningsEvent,
    EconomicCalendarRow,
    EventsView,
    ExpiryCount,
    Filing,
    FilingsView,
    FormCount,
    HolderRow,
    HoldersView,
    InsiderSummary,
    InsidersView,
    InsiderTransaction,
    IpoCalendarRow,
    MajorHolders,
    NewsArticle,
    NewsFeed,
    NewsItem,
    OptionContract,
    OptionsExpiryView,
    OptionsView,
    RosterRow,
    Sibling,
    Split,
    SplitCalendarRow,
)

from fund import readers

_STAMP = dt.datetime(2026, 12, 12, 7, 0)
_PUBLISHED = dt.datetime(2026, 12, 11, 9, 30)
_DAY = dt.date(2026, 12, 11)
_WINDOW_START = dt.date(2026, 12, 14)
_WINDOW_END = dt.date(2026, 12, 20)

NEWS_UUID = "a1b2c3d4-0000-4000-8000-000000000001"
OPTIONS_AS_OF = _DAY
NEAR_EXPIRY = dt.date(2026, 12, 18)
FAR_EXPIRY = dt.date(2027, 1, 15)


def make_major_holders(**overrides: Any) -> MajorHolders:
    """Build an ownership breakdown; ``overrides`` replace single fields.

    Args:
        **overrides: ``MajorHolders`` field values that differ from the defaults.

    Returns:
        The breakdown.
    """
    fields: dict[str, Any] = {
        "insiders_percent": Decimal("0.0007"),
        "institutions_percent": Decimal("0.62"),
        "institutions_float_percent": Decimal("0.63"),
        "institutions_count": 6000,
    }
    return MajorHolders(**{**fields, **overrides})


def make_holder_row(**overrides: Any) -> HolderRow:
    """Build one holder; ``overrides`` replace single fields.

    Args:
        **overrides: ``HolderRow`` field values that differ from the defaults.

    Returns:
        The holder.
    """
    fields: dict[str, Any] = {
        "name": "Vanguard Group Inc",
        "date_reported": _DAY,
        "shares": 1_300_000_000,
        "value": 250_000_000_000,
        "pct_held": Decimal("0.0886"),
    }
    return HolderRow(**{**fields, **overrides})


def make_holders(**overrides: Any) -> HoldersView:
    """Build holders with a breakdown, one institution and one fund.

    Args:
        **overrides: ``HoldersView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "major": make_major_holders(),
        "institutions": (make_holder_row(),),
        "funds": (make_holder_row(name="Vanguard Total Stock Market Index Fund"),),
        "updated_at": _STAMP,
    }
    return HoldersView(**{**fields, **overrides})


def make_empty_holders() -> HoldersView:
    """Build the view the real reader gives an instrument with no holders."""
    return HoldersView(major=None, institutions=(), funds=(), updated_at=None)


def make_insiders(**overrides: Any) -> InsidersView:
    """Build insiders with a summary, one roster row and one transaction.

    Args:
        **overrides: ``InsidersView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    sale = InsiderTransaction(_DAY, "Cook Timothy D", "CEO", "Sale", 5000, 990_000, "D")
    fields: dict[str, Any] = {
        "summary": InsiderSummary(1000, 5000, -4000, 3_000_000),
        "roster": (RosterRow("Cook Timothy D", "CEO", "Sale", _DAY, 3_000_000),),
        "transactions": (sale,),
        "transactions_total": 1,
        "updated_at": _STAMP,
    }
    return InsidersView(**{**fields, **overrides})


def make_empty_insiders() -> InsidersView:
    """Build the view the real reader gives an instrument with no insiders."""
    return InsidersView(
        summary=None, roster=(), transactions=(), transactions_total=0, updated_at=None
    )


def make_option_contract(**overrides: Any) -> OptionContract:
    """Build one call contract; ``overrides`` replace single fields.

    Args:
        **overrides: ``OptionContract`` field values that differ from the defaults.

    Returns:
        The contract.
    """
    fields: dict[str, Any] = {
        "strike": Decimal("200"),
        "option_type": "call",
        "bid": Decimal("2.5"),
        "ask": Decimal("2.6"),
        "last_price": Decimal("2.55"),
        "volume": 120,
        "open_interest": 4500,
        "implied_volatility": Decimal("0.3"),
        "in_the_money": False,
        "contract_symbol": "AAPL261218C00200000",
    }
    return OptionContract(**{**fields, **overrides})


def make_options_expiry(**overrides: Any) -> OptionsExpiryView:
    """Build the nearest expiry of the default snapshot, a call and a put.

    Args:
        **overrides: ``OptionsExpiryView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    put = make_option_contract(option_type="put", contract_symbol="AAPL261218P00200000")
    fields: dict[str, Any] = {
        "as_of": OPTIONS_AS_OF,
        "expiry": NEAR_EXPIRY,
        "contracts": (make_option_contract(), put),
    }
    return OptionsExpiryView(**{**fields, **overrides})


def make_options(**overrides: Any) -> OptionsView:
    """Build a snapshot with two expiries and the nearest one's contracts.

    Args:
        **overrides: ``OptionsView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "as_of": OPTIONS_AS_OF,
        "expiries": (ExpiryCount(NEAR_EXPIRY, 2), ExpiryCount(FAR_EXPIRY, 2)),
        "first": make_options_expiry(),
    }
    return OptionsView(**{**fields, **overrides})


def make_empty_options() -> OptionsView:
    """Build the view the real reader gives an instrument with no options."""
    return OptionsView(as_of=None, expiries=(), first=None)


def make_filings(**overrides: Any) -> FilingsView:
    """Build filings with one annual report.

    Args:
        **overrides: ``FilingsView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    annual_report = Filing(_DAY, "10-K", "Annual report", "https://example.com/10-k")
    fields: dict[str, Any] = {
        "filings": (annual_report,),
        "total": 1,
        "forms": (FormCount("10-K", 1),),
        "updated_at": _STAMP,
    }
    return FilingsView(**{**fields, **overrides})


def make_empty_filings() -> FilingsView:
    """Build the view the real reader gives an instrument with no filings."""
    return FilingsView(filings=(), total=0, forms=(), updated_at=None)


def make_news_feed(**overrides: Any) -> NewsFeed:
    """Build a feed with one article that has a body.

    Args:
        **overrides: ``NewsFeed`` field values that differ from the defaults.

    Returns:
        The feed.
    """
    headline = NewsItem(
        NEWS_UUID,
        _PUBLISHED,
        "Reuters",
        "Apple ships a phone",
        "https://example.com/news/1",
        True,
    )
    fields: dict[str, Any] = {
        "articles": (headline,),
        "total": 1,
        "fetched_at": _STAMP,
        "newest_article": _PUBLISHED,
    }
    return NewsFeed(**{**fields, **overrides})


def make_empty_news_feed() -> NewsFeed:
    """Build the feed the real reader gives an instrument with no articles."""
    return NewsFeed(articles=(), total=0, fetched_at=None, newest_article=None)


def make_news_article(**overrides: Any) -> NewsArticle:
    """Build an article body that one other instrument also carries.

    Args:
        **overrides: ``NewsArticle`` field values that differ from the defaults.

    Returns:
        The article.
    """
    fields: dict[str, Any] = {
        "news_uuid": NEWS_UUID,
        "body": "Apple shipped a phone.",
        "siblings": (Sibling("MSFT", "Microsoft"),),
        "siblings_total": 1,
    }
    return NewsArticle(**{**fields, **overrides})


def make_events(**overrides: Any) -> EventsView:
    """Build events with one earnings date, one dividend and one split.

    Args:
        **overrides: ``EventsView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    reported = EarningsEvent(
        dt.date(2026, 10, 30), Decimal("1.5"), Decimal("1.6"), Decimal("6.67")
    )
    fields: dict[str, Any] = {
        "earnings": (reported,),
        "dividends": (Dividend(_DAY, Decimal("0.25")),),
        "dividends_total": 1,
        "splits": (Split(dt.date(2020, 8, 31), Decimal("4")),),
        "updated_at": _STAMP,
    }
    return EventsView(**{**fields, **overrides})


def make_empty_events() -> EventsView:
    """Build the view the real reader gives an instrument with no events."""
    return EventsView(
        earnings=(), dividends=(), dividends_total=0, splits=(), updated_at=None
    )


def _calendar_row(kind: CalendarKind) -> CalendarRow:
    if kind is CalendarKind.EARNINGS:
        return EarningsCalendarRow(
            _WINDOW_START, "AAPL", "Apple Inc.", Decimal("1.5"), None, None
        )
    if kind is CalendarKind.IPO:
        return IpoCalendarRow(_WINDOW_START, "NEWCO", "NewCo", "NASDAQ", "USD")
    if kind is CalendarKind.SPLITS:
        return SplitCalendarRow(_WINDOW_START, "AAPL", "Apple Inc.", "4:1")
    return EconomicCalendarRow(_WINDOW_START, "US", "CPI", None, "3.1%")


def make_calendar(
    kind: CalendarKind = CalendarKind.EARNINGS, **overrides: Any
) -> CalendarView:
    """Build a one-row window of the calendar ``kind``.

    Args:
        kind: Which calendar the view concerns; the row has the matching type.
        **overrides: ``CalendarView`` field values that differ from the defaults.

    Returns:
        The view.
    """
    fields: dict[str, Any] = {
        "kind": kind,
        "start": _WINDOW_START,
        "end": _WINDOW_END,
        "rows": (_calendar_row(kind),),
        "total": 1,
        "updated_at": _STAMP,
    }
    return CalendarView(**{**fields, **overrides})


def make_empty_calendar(
    kind: CalendarKind, start: dt.date, end: dt.date
) -> CalendarView:
    """Build the view the real reader gives an empty window.

    Args:
        kind: Which calendar was read.
        start: The first day of the window.
        end: The last day of the window.

    Returns:
        The view with no rows, a zero total and no stamp.
    """
    return CalendarView(
        kind=kind, start=start, end=end, rows=(), total=0, updated_at=None
    )


class FakeStoredWorld(FakeInstrumentWorld):
    """Listings and what is stored for them, plus a fake of each stored-data port.

    Fill the dictionaries keyed by the ``id`` that :meth:`add_instrument` returns; an
    instrument without an entry reads as empty.

    Attributes:
        holders: The holders by instrument id.
        insiders: The insiders by instrument id.
        options: The newest options snapshot by instrument id.
        option_expiries: The contracts of one expiry by instrument id, snapshot date
            and expiry date.
        filings: The filings by instrument id.
        news: The news feed by instrument id.
        articles: One article by instrument id and Yahoo article id.
        events: The events by instrument id.
        calendars: A calendar window by kind, first day and last day.
        calendar_requests: The ``(kind, start, end)`` of every calendar read, in order.
    """

    def __init__(self) -> None:
        """Start with no listings and nothing stored."""
        super().__init__()
        self.holders: dict[uuid.UUID, HoldersView] = {}
        self.insiders: dict[uuid.UUID, InsidersView] = {}
        self.options: dict[uuid.UUID, OptionsView] = {}
        self.option_expiries: dict[
            tuple[uuid.UUID, dt.date, dt.date], OptionsExpiryView
        ] = {}
        self.filings: dict[uuid.UUID, FilingsView] = {}
        self.news: dict[uuid.UUID, NewsFeed] = {}
        self.articles: dict[tuple[uuid.UUID, str], NewsArticle] = {}
        self.events: dict[uuid.UUID, EventsView] = {}
        self.calendars: dict[tuple[CalendarKind, dt.date, dt.date], CalendarView] = {}
        self.calendar_requests: list[tuple[CalendarKind, dt.date, dt.date]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Make the ``fund.readers`` factories hand out this world's fakes.

        Args:
            monkeypatch: The test's patcher, which restores the factories afterwards.
        """
        super().install(monkeypatch)
        for name, fake in (
            ("holders_reader", FakeHoldersReader),
            ("insiders_reader", FakeInsidersReader),
            ("options_reader", FakeOptionsReader),
            ("filings_reader", FakeFilingsReader),
            ("news_reader", FakeNewsReader),
            ("events_reader", FakeEventsReader),
            ("calendar_reader", FakeCalendarReader),
        ):
            monkeypatch.setattr(readers, name, self._factory(fake))


class FakeHoldersReader:
    """A ``HoldersReader`` over the world's holders."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def holders(self, instrument_id: uuid.UUID) -> HoldersView:
        """Return the stored holders; the empty view when none."""
        self._world.record("holders")
        return self._world.holders.get(instrument_id, make_empty_holders())


class FakeInsidersReader:
    """An ``InsidersReader`` over the world's insiders."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def insiders(self, instrument_id: uuid.UUID) -> InsidersView:
        """Return the stored insiders; the empty view when none."""
        self._world.record("insiders")
        return self._world.insiders.get(instrument_id, make_empty_insiders())


class FakeOptionsReader:
    """An ``OptionsReader`` over the world's snapshots and expiries."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def options(self, instrument_id: uuid.UUID) -> OptionsView:
        """Return the stored snapshot; the empty view when none."""
        self._world.record("options")
        return self._world.options.get(instrument_id, make_empty_options())

    def expiry(
        self, instrument_id: uuid.UUID, as_of: dt.date, expiry: dt.date
    ) -> OptionsExpiryView:
        """Return the contracts of exactly this snapshot and expiry, none if absent."""
        self._world.record("expiry")
        return self._world.option_expiries.get(
            (instrument_id, as_of, expiry), OptionsExpiryView(as_of, expiry, ())
        )


class FakeFilingsReader:
    """A ``FilingsReader`` over the world's filings."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def filings(self, instrument_id: uuid.UUID) -> FilingsView:
        """Return the stored filings; the empty view when none."""
        self._world.record("filings")
        return self._world.filings.get(instrument_id, make_empty_filings())


class FakeNewsReader:
    """A ``NewsReader`` over the world's feeds and articles."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def news(self, instrument_id: uuid.UUID) -> NewsFeed:
        """Return the stored feed; the empty feed when none."""
        self._world.record("news")
        return self._world.news.get(instrument_id, make_empty_news_feed())

    def article(self, instrument_id: uuid.UUID, news_uuid: str) -> NewsArticle | None:
        """Return the article stored under exactly this id, or ``None``."""
        self._world.record("article")
        return self._world.articles.get((instrument_id, news_uuid))


class FakeEventsReader:
    """An ``EventsReader`` over the world's events."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def events(self, instrument_id: uuid.UUID) -> EventsView:
        """Return the stored events; the empty view when none."""
        self._world.record("events")
        return self._world.events.get(instrument_id, make_empty_events())


class FakeCalendarReader:
    """A ``CalendarReader`` over the world's calendar windows."""

    def __init__(self, world: FakeStoredWorld) -> None:
        """Read from ``world``."""
        self._world = world

    def calendar(
        self, kind: CalendarKind, start: dt.date, end: dt.date
    ) -> CalendarView:
        """Return the window stored for exactly this kind and dates; empty when none."""
        self._world.record("calendar")
        self._world.calendar_requests.append((kind, start, end))
        return self._world.calendars.get(
            (kind, start, end), make_empty_calendar(kind, start, end)
        )
