"""Tests for ``portopt_db.stored_views``, the stored-data screens' result types.

The module is the contract the seven readers, ``fund.observe`` and the HDS, INS, OMON,
FIL, N, EVT and CAL views share, so the tests pin what they rely on: the read limits,
the strings the calendar kinds stand for, the field order every reader builds its rows
in, that every value type is immutable, and that the port imports nothing outside the
standard library.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import types
import typing
from decimal import Decimal

import pytest

from portopt_db import stored_views
from portopt_db.stored_views import (
    CALENDAR_MAX_DAYS,
    CALENDAR_ROW_LIMIT,
    DIVIDEND_LIMIT,
    EVENT_EARNINGS_PAST,
    EVENT_EARNINGS_UPCOMING,
    FILINGS_LIMIT,
    HOLDER_LIMIT,
    INSIDER_TRANSACTION_LIMIT,
    NEWS_LIMIT,
    OPTIONS_EXPIRY_LIMIT,
    ROSTER_LIMIT,
    SIBLING_LIMIT,
    SIBLING_WINDOW_HOURS,
    SPLIT_LIMIT,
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

_STAMP = dt.datetime(2026, 12, 15, 7, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 15)
_DECIMAL_OR_NONE = Decimal | None
_INT_OR_NONE = int | None


def _one_of_each_value_type() -> tuple[object, ...]:
    holder = HolderRow("Vanguard Group Inc", _DAY, 10, 2_000, Decimal("0.09"))
    roster = RosterRow("Cook Timothy", "CEO", "Sale", _DAY, 3_300_000)
    transaction = InsiderTransaction(_DAY, "Cook Timothy", "CEO", "Sale", 1, 200, "D")
    contract = OptionContract(
        Decimal(100),
        "call",
        Decimal(1),
        Decimal(2),
        Decimal(1),
        10,
        20,
        Decimal("0.3"),
        True,
        "AAPL261218C00100000",
    )
    expiry_view = OptionsExpiryView(_DAY, _DAY, (contract,))
    filing = Filing(_DAY, "10-K", "Annual report", "https://example.test/10k")
    headline = NewsItem("uuid-1", _STAMP, "Reuters", "Headline", None, False)
    earnings_row = EarningsCalendarRow(
        _DAY, "AAPL", "Apple", Decimal(1), None, Decimal("2.5")
    )
    return (
        MajorHolders(Decimal("0.1"), Decimal("0.6"), Decimal("0.7"), 5_000),
        holder,
        HoldersView(None, (holder,), (), _STAMP),
        InsiderSummary(1, 2, -1, 3),
        roster,
        transaction,
        InsidersView(None, (roster,), (transaction,), 1, _STAMP),
        ExpiryCount(_DAY, 12),
        contract,
        expiry_view,
        OptionsView(_DAY, (ExpiryCount(_DAY, 12),), expiry_view),
        filing,
        FormCount("10-K", 3),
        FilingsView((filing,), 1, (FormCount("10-K", 1),), _STAMP),
        headline,
        NewsFeed((headline,), 1, _STAMP, _STAMP),
        Sibling("MSFT", None),
        NewsArticle("uuid-1", None, (Sibling("MSFT", "Microsoft"),), 1),
        EarningsEvent(_DAY, None, None, None),
        Dividend(_DAY, Decimal("0.25")),
        Split(_DAY, Decimal(4)),
        EventsView((), (Dividend(_DAY, Decimal("0.25")),), 1, (), _STAMP),
        earnings_row,
        IpoCalendarRow(_DAY, "NEW", "New Co", "NMS", "USD"),
        SplitCalendarRow(_DAY, "AAPL", "Apple", "4:1"),
        EconomicCalendarRow(_DAY, "US", "CPI", None, "3.1%"),
        CalendarView(CalendarKind.EARNINGS, _DAY, _DAY, (earnings_row,), 1, _STAMP),
    )


def test_the_limits_have_the_agreed_values() -> None:
    """Validates the constants: the readers, the cockpit and the integration tests
    agree on one set of read bounds, the sibling window and the calendar span."""
    assert HOLDER_LIMIT == 100
    assert ROSTER_LIMIT == 100
    assert INSIDER_TRANSACTION_LIMIT == 200
    assert OPTIONS_EXPIRY_LIMIT == 1_000
    assert FILINGS_LIMIT == 200
    assert NEWS_LIMIT == 100
    assert SIBLING_LIMIT == 25
    assert SIBLING_WINDOW_HOURS == 1
    assert EVENT_EARNINGS_PAST == 12
    assert EVENT_EARNINGS_UPCOMING == 8
    assert DIVIDEND_LIMIT == 40
    assert SPLIT_LIMIT == 20
    assert CALENDAR_ROW_LIMIT == 2_000
    assert CALENDAR_MAX_DAYS == 30


def test_calendar_kinds_equal_the_stored_keys() -> None:
    """Validates CalendarKind: each value is the key the cockpit and the reader use for
    one of the four calendar tables, so a reader picks its table from ``kind.value``."""
    assert {kind.name: kind.value for kind in CalendarKind} == {
        "EARNINGS": "earnings",
        "IPO": "ipo",
        "SPLITS": "splits",
        "ECONOMIC": "economic",
    }


def test_the_calendar_kinds_compare_equal_to_their_keys() -> None:
    """Validates the ``str, Enum`` base: a key read from a command or a chip equals its
    member, so it needs no conversion before it is compared."""
    assert CalendarKind.ECONOMIC == "economic"
    assert CalendarKind("ipo") is CalendarKind.IPO


@pytest.mark.parametrize(
    "value", _one_of_each_value_type(), ids=lambda value: type(value).__name__
)
def test_the_value_types_are_frozen(value: object) -> None:
    """Validates every result type: it crosses threads between the reader and the
    cockpit, so none of them can be changed after it is built."""
    assert dataclasses.is_dataclass(value)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, "zz_new_field", 1)  # noqa: B010


def test_every_result_type_is_covered_by_the_frozen_check() -> None:
    """Validates the list above: a dataclass added to the module without an entry in
    it fails here instead of going unchecked."""
    defined = {
        member
        for member in vars(stored_views).values()
        if dataclasses.is_dataclass(member)
        and getattr(member, "__module__", None) == stored_views.__name__
    }

    assert {type(value) for value in _one_of_each_value_type()} == defined


def test_no_field_is_a_float_or_a_mutable_container() -> None:
    """Validates the field types: figures are ``Decimal`` (never ``float``, which
    would round a ``numeric`` column) and sequences are tuples, so a value can be
    shared between threads and hashed."""
    offenders = [
        (type(value).__name__, name)
        for value in _one_of_each_value_type()
        for name, hint in typing.get_type_hints(type(value)).items()
        if {hint, typing.get_origin(hint), *typing.get_args(hint)} & {float, list}
    ]

    assert offenders == []


_FIELD_ORDER: dict[type, tuple[str, ...]] = {
    MajorHolders: (
        "insiders_percent",
        "institutions_percent",
        "institutions_float_percent",
        "institutions_count",
    ),
    HolderRow: ("name", "date_reported", "shares", "value", "pct_held"),
    HoldersView: ("major", "institutions", "funds", "updated_at"),
    InsiderSummary: (
        "purchase_shares",
        "sale_shares",
        "net_shares",
        "total_insider_shares",
    ),
    RosterRow: (
        "name",
        "position",
        "most_recent_transaction",
        "latest_transaction_date",
        "shares_owned_directly",
    ),
    InsiderTransaction: (
        "start_date",
        "insider",
        "position",
        "transaction_type",
        "shares",
        "value",
        "ownership",
    ),
    InsidersView: (
        "summary",
        "roster",
        "transactions",
        "transactions_total",
        "updated_at",
    ),
    ExpiryCount: ("expiry", "contracts"),
    OptionContract: (
        "strike",
        "option_type",
        "bid",
        "ask",
        "last_price",
        "volume",
        "open_interest",
        "implied_volatility",
        "in_the_money",
        "contract_symbol",
    ),
    OptionsExpiryView: ("as_of", "expiry", "contracts"),
    OptionsView: ("as_of", "expiries", "first"),
    Filing: ("filing_date", "form_type", "title", "url"),
    FormCount: ("form_type", "filings"),
    FilingsView: ("filings", "total", "forms", "updated_at"),
    NewsItem: ("news_uuid", "publish_time", "publisher", "title", "link", "has_body"),
    NewsFeed: ("articles", "total", "fetched_at", "newest_article"),
    Sibling: ("symbol", "name"),
    NewsArticle: ("news_uuid", "body", "siblings", "siblings_total"),
    EarningsEvent: ("earnings_date", "eps_estimate", "eps_actual", "surprise_percent"),
    Dividend: ("date", "amount"),
    Split: ("date", "ratio"),
    EventsView: ("earnings", "dividends", "dividends_total", "splits", "updated_at"),
    EarningsCalendarRow: (
        "event_date",
        "ticker",
        "company",
        "eps_estimate",
        "eps_actual",
        "surprise_percent",
    ),
    IpoCalendarRow: ("ipo_date", "ticker", "company", "exchange", "currency"),
    SplitCalendarRow: ("split_date", "ticker", "company", "ratio"),
    EconomicCalendarRow: ("event_date", "country", "event", "actual", "prior"),
    CalendarView: ("kind", "start", "end", "rows", "total", "updated_at"),
}


@pytest.mark.parametrize(
    ("result_type", "names"),
    list(_FIELD_ORDER.items()),
    ids=[result_type.__name__ for result_type in _FIELD_ORDER],
)
def test_the_result_types_carry_the_fields_the_readers_build(
    result_type: type, names: tuple[str, ...]
) -> None:
    """Validates each result type: the field names and their order are the ones the
    plan fixes, because the readers and the fakes construct the rows positionally."""
    assert tuple(field.name for field in dataclasses.fields(result_type)) == names


def test_every_result_type_has_a_field_order_entry() -> None:
    """Validates the table above: a result type added without an entry fails here."""
    assert set(_FIELD_ORDER) == {type(value) for value in _one_of_each_value_type()}


def test_counts_are_plain_integers_and_a_total_is_never_missing() -> None:
    """Validates the totals: each says how many rows are stored beyond the cap, so a
    screen can state "showing the first N of M"; none is optional."""
    totals = {
        InsidersView: "transactions_total",
        FilingsView: "total",
        NewsFeed: "total",
        NewsArticle: "siblings_total",
        EventsView: "dividends_total",
        CalendarView: "total",
        ExpiryCount: "contracts",
        FormCount: "filings",
    }

    for result_type, name in totals.items():
        assert typing.get_type_hints(result_type)[name] is int, (result_type, name)


def test_figures_are_decimals_and_counts_are_integers() -> None:
    """Validates the figure types: percents, ratios and prices are ``Decimal | None``
    (the two surprise fields are percent points and still ``Decimal``), counts and
    whole-currency values are ``int | None``, and a calendar split ratio is the text
    Yahoo gives, so a view picks the unit from the field name and never the type."""
    expected = {
        (MajorHolders, "insiders_percent"): _DECIMAL_OR_NONE,
        (HolderRow, "pct_held"): _DECIMAL_OR_NONE,
        (HolderRow, "value"): _INT_OR_NONE,
        (InsiderTransaction, "value"): _INT_OR_NONE,
        (OptionContract, "implied_volatility"): _DECIMAL_OR_NONE,
        (OptionContract, "volume"): _INT_OR_NONE,
        (EarningsEvent, "surprise_percent"): _DECIMAL_OR_NONE,
        (EarningsCalendarRow, "surprise_percent"): _DECIMAL_OR_NONE,
        (Dividend, "amount"): _DECIMAL_OR_NONE,
        (Split, "ratio"): _DECIMAL_OR_NONE,
        (SplitCalendarRow, "ratio"): str | None,
    }

    for (result_type, name), hint in expected.items():
        assert typing.get_type_hints(result_type)[name] == hint, (result_type, name)


def test_calendar_row_is_the_union_of_the_four_row_types() -> None:
    """Validates ``CalendarRow``: ``CalendarView.rows`` holds exactly the four calendar
    row types, whatever the kind, so a view narrows by ``isinstance``."""
    assert isinstance(CalendarRow, types.UnionType)
    assert set(typing.get_args(CalendarRow)) == {
        EarningsCalendarRow,
        IpoCalendarRow,
        SplitCalendarRow,
        EconomicCalendarRow,
    }
    assert typing.get_type_hints(CalendarView)["rows"] == tuple[CalendarRow, ...]


def test_the_port_module_imports_only_the_standard_library() -> None:
    """Validates portopt_db.stored_views: importing it loads no module outside the
    standard library and ``portopt_db`` itself, so the cockpit can type against the
    result types without SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.stored_views\n"
        "loaded = {name.split('.')[0] for name in set(sys.modules) - before}\n"
        "print(sorted(loaded - set(sys.stdlib_module_names) - {'portopt_db'}))\n"
    )

    # The interpreter and the probe text are fixed; nothing external reaches argv.
    probe_run = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert probe_run.stdout.strip() == "[]"


def test_exports_are_listed() -> None:
    """Validates portopt_db.stored_views.__all__: every public name the module defines
    is exported, in sorted order, and nothing else is."""
    defined_here = {
        name
        for name, member in vars(stored_views).items()
        if not name.startswith("_")
        and (
            (name.isupper() and isinstance(member, int | str))
            or getattr(member, "__module__", None) == stored_views.__name__
            or isinstance(member, types.UnionType)
        )
    }

    # The order ruff's RUF022 enforces: constants first, then classes.
    assert stored_views.__all__ == sorted(
        defined_here, key=lambda name: (not name.isupper(), name)
    )
