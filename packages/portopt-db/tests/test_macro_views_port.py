"""Tests for ``portopt_db.macro_views``, the result types of the macro screens.

The module is the contract the macro readers, ``fund.observe`` and the Macro menu's
views share, so the tests pin what they rely on: the read limits and look-back spans, the
field order every reader and fake builds in, that every value type is immutable, and that
the port imports nothing outside the standard library.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import uuid

import pytest

from portopt_db import macro_views
from portopt_db.macro_views import (
    COMPANY_LIMIT,
    INDUSTRY_LIMIT,
    MACRO_NEWS_LIMIT,
    MARKET_ORDER,
    MONTH_BACK_DAYS,
    PAIR_LIMIT,
    QUOTE_LIMIT,
    SECTOR_LIMIT,
    SERIES_LIMIT,
    THEME_LIMIT,
    YEAR_BACK_DAYS,
    CompanyRow,
    MacroHeadline,
    MacroNewsFeed,
    PairLevel,
    QuoteBoard,
    QuoteRow,
    SectorBoard,
    SectorDetail,
    SectorRow,
    SeriesLevel,
    SeriesPoint,
)

_DAY = dt.date(2026, 12, 11)
_ID = uuid.UUID(int=1)
_STAMP = dt.datetime(2026, 12, 12, 7, 0, tzinfo=dt.timezone.utc)

_FIELD_ORDER: dict[type, tuple[str, ...]] = {
    SeriesPoint: ("date", "value"),
    SeriesLevel: (
        "series_id",
        "latest",
        "date",
        "previous",
        "year_ago",
        "updated_at",
    ),
    PairLevel: (
        "base",
        "quote",
        "rate",
        "date",
        "day_ago",
        "month_ago",
        "year_ago",
        "updated_at",
    ),
    QuoteRow: (
        "market",
        "symbol",
        "name",
        "price",
        "change",
        "change_percent",
        "state",
        "as_of",
        "updated_at",
    ),
    QuoteBoard: ("rows", "as_of", "updated_at"),
    SectorRow: (
        "sector_key",
        "name",
        "market_weight",
        "companies_count",
        "as_of",
        "updated_at",
    ),
    SectorBoard: ("region", "rows", "as_of", "updated_at"),
    CompanyRow: ("symbol", "name", "weight", "rating", "known"),
    SectorDetail: ("sector_key", "region", "industries", "companies", "as_of"),
    MacroHeadline: (
        "news_id",
        "publish_time",
        "publisher",
        "title",
        "link",
        "themes",
    ),
    MacroNewsFeed: ("articles", "total", "fetched_at", "newest_article"),
}


def _one_of_each_value_type() -> tuple[object, ...]:
    return (
        SeriesPoint(_DAY, 4.25),
        SeriesLevel("DGS10", 4.25, _DAY, 4.2, 3.9, _STAMP),
        PairLevel("EUR", "GBP", 1.1545, _DAY, 1.15, 1.14, 1.2, _STAMP),
        QuoteRow("US", "^GSPC", "S&P 500", 1.0, 0.1, 1.25, "CLOSED", _DAY, _STAMP),
        QuoteBoard((), _DAY, _STAMP),
        SectorRow("energy", "Energy", 0.04, 250, _DAY, _STAMP),
        SectorBoard("US", (), _DAY, _STAMP),
        CompanyRow("XOM", "Exxon", 0.2, "Buy", True),
        SectorDetail("energy", "US", (), (), _DAY),
        MacroHeadline(_ID, _STAMP, "Reuters", "Title", "https://example.test", ()),
        MacroNewsFeed((), 0, _STAMP, _STAMP),
    )


def test_the_limits_and_look_back_spans_have_the_agreed_values() -> None:
    assert (SERIES_LIMIT, PAIR_LIMIT) == (5_000, 100)
    assert (MONTH_BACK_DAYS, YEAR_BACK_DAYS) == (30, 365)
    assert (QUOTE_LIMIT, SECTOR_LIMIT) == (500, 50)
    assert (INDUSTRY_LIMIT, COMPANY_LIMIT) == (100, 100)
    assert (MACRO_NEWS_LIMIT, THEME_LIMIT) == (200, 20)
    assert MARKET_ORDER == (
        "US",
        "GB",
        "ASIA",
        "EUROPE",
        "RATES",
        "COMMODITIES",
        "CURRENCIES",
        "CRYPTOCURRENCIES",
    )


@pytest.mark.parametrize(
    "value", _one_of_each_value_type(), ids=lambda value: type(value).__name__
)
def test_the_value_types_are_frozen(value: object) -> None:
    """Every result crosses threads between the reader and the cockpit."""
    assert dataclasses.is_dataclass(value)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, "zz_new_field", 1)  # noqa: B010


def test_every_result_type_is_covered_by_the_frozen_check() -> None:
    """A dataclass added to the module without an entry here fails."""
    defined = {
        member
        for member in vars(macro_views).values()
        if dataclasses.is_dataclass(member)
        and getattr(member, "__module__", None) == macro_views.__name__
    }

    assert {type(value) for value in _one_of_each_value_type()} == defined
    assert set(_FIELD_ORDER) == defined


@pytest.mark.parametrize(
    ("result_type", "names"),
    list(_FIELD_ORDER.items()),
    ids=[result_type.__name__ for result_type in _FIELD_ORDER],
)
def test_the_result_types_carry_the_fields_the_reader_builds(
    result_type: type, names: tuple[str, ...]
) -> None:
    """The readers and the fakes construct the rows positionally."""
    assert tuple(field.name for field in dataclasses.fields(result_type)) == names


def test_the_port_module_imports_only_the_standard_library() -> None:
    """The cockpit types against the results without loading SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.macro_views\n"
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
    """Every public name the module defines is exported, constants first."""
    defined_here = {
        name
        for name, member in vars(macro_views).items()
        if not name.startswith("_")
        and (
            (name.isupper() and isinstance(member, int | tuple))
            or getattr(member, "__module__", None) == macro_views.__name__
        )
    }

    assert macro_views.__all__ == sorted(
        defined_here, key=lambda name: (not name.isupper(), name)
    )
