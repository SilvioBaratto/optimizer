"""Tests for ``portopt_db.instrument_views``, the instrument screens' result types.

The module is the contract the four readers, ``fund.observe`` and the DES, FA, ANR and
SEC views share, so the tests pin what they rely on: the read limits, the stored
strings the two enums stand for, that every value type is immutable, and that the port
imports nothing outside the standard library.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import typing
from decimal import Decimal

import pytest

from portopt_db import instrument_views
from portopt_db.instrument_views import (
    ANALYST_ACTION_LIMIT,
    ANNUAL_PERIODS,
    EARNINGS_DATES_PER_SIDE,
    EARNINGS_HISTORY_QUARTERS,
    QUARTERLY_PERIODS,
    READ_TIMEOUT_MS,
    VALUATION_QUARTER_ENDS,
    AnalystAction,
    AnalystView,
    EarningsDateRow,
    EpsRevisionRow,
    EpsTrendRow,
    EstimatesView,
    ForwardRow,
    GrowthRow,
    PeriodKind,
    PriceTarget,
    ProfileView,
    RecommendationRow,
    SecuritySummary,
    StatementKind,
    StatementRow,
    StatementSummary,
    StatementTable,
    SurpriseRow,
    SurprisesView,
)

_STAMP = dt.datetime(2026, 12, 14, 7, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 14)


def _profile_view() -> ProfileView:
    blank: dict[str, typing.Any] = {
        field.name: None for field in dataclasses.fields(ProfileView)
    }
    return ProfileView(**blank)


def _one_of_each_value_type() -> tuple[object, ...]:
    forward = ForwardRow("0q", 3, Decimal(1), Decimal(1), Decimal(2), None, None, "USD")
    return (
        _profile_view(),
        StatementSummary(StatementKind.INCOME, PeriodKind.ANNUAL, 8, _DAY, _STAMP),
        StatementRow("Total Revenue", (Decimal(1), None)),
        StatementTable(
            StatementKind.INCOME,
            PeriodKind.ANNUAL,
            (_DAY,),
            "USD",
            _STAMP,
            (StatementRow("Total Revenue", (Decimal(1),)),),
            None,
        ),
        forward,
        GrowthRow("0y", Decimal("0.1"), None),
        EpsTrendRow("0y", None, None, None, None, None, "USD"),
        EpsRevisionRow("0y", 1, 2, 0, 1),
        EstimatesView((forward,), (), (), (), (), None),
        SurpriseRow(_DAY, None, None, None, None),
        EarningsDateRow(_DAY, None, None, None),
        SurprisesView((), (), None),
        RecommendationRow("0m", 1, 2, 3, 4, 5),
        PriceTarget(None, None, None, None, None, None),
        AnalystAction(_DAY, "Firm", None, "Buy", "init"),
        AnalystView((), None, (), 0, None),
        SecuritySummary(None, (), None, None, None, 0, None, None),
    )


def test_the_limits_have_the_agreed_values() -> None:
    """Validates the constants: the readers, the cockpit and the integration tests
    agree on one set of read bounds and one time limit."""
    assert READ_TIMEOUT_MS == 5_000
    assert ANNUAL_PERIODS == 8
    assert QUARTERLY_PERIODS == 12
    assert VALUATION_QUARTER_ENDS == 8
    assert EARNINGS_HISTORY_QUARTERS == 12
    assert EARNINGS_DATES_PER_SIDE == 8
    assert ANALYST_ACTION_LIMIT == 200


def test_statement_kinds_equal_the_stored_strings() -> None:
    """Validates StatementKind: each value is the ``statement_type`` the ingestion
    writes, so a reader can filter on ``kind.value`` with no mapping table."""
    assert {kind.name: kind.value for kind in StatementKind} == {
        "INCOME": "income_statement",
        "BALANCE": "balance_sheet",
        "CASH_FLOW": "cashflow",
        "VALUATION": "valuation_measures",
    }


def test_period_kinds_equal_the_stored_strings() -> None:
    """Validates PeriodKind: each value is the ``period_type`` the ingestion writes."""
    assert {kind.name: kind.value for kind in PeriodKind} == {
        "ANNUAL": "annual",
        "QUARTERLY": "quarterly",
        "POINT_IN_TIME": "point_in_time",
    }


def test_the_enums_compare_equal_to_their_stored_strings() -> None:
    """Validates the ``str, Enum`` base: a stored string equals its member, so a value
    read from a row needs no conversion before it is compared."""
    assert StatementKind.CASH_FLOW == "cashflow"
    assert PeriodKind.POINT_IN_TIME == "point_in_time"
    assert StatementKind("balance_sheet") is StatementKind.BALANCE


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
        for member in vars(instrument_views).values()
        if dataclasses.is_dataclass(member)
        and getattr(member, "__module__", None) == instrument_views.__name__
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


def test_profile_view_carries_the_fields_the_screens_read() -> None:
    """Validates ProfileView: the identity, quote, ownership and risk fields the DES
    screen shows exist under the names the plan fixes, the fiscal year end included."""
    assert {field.name for field in dataclasses.fields(ProfileView)} == {
        "name",
        "symbol",
        "isin",
        "instrument_type",
        "exchange",
        "country",
        "sector",
        "industry",
        "employees",
        "website",
        "currency",
        "summary",
        "market_cap",
        "enterprise_value",
        "price",
        "week52_low",
        "week52_high",
        "trailing_pe",
        "forward_pe",
        "price_to_book",
        "beta",
        "dividend_yield",
        "ex_dividend_date",
        "gross_margin",
        "operating_margin",
        "profit_margin",
        "shares",
        "shares_date",
        "shares_year_ago",
        "last_fiscal_year_end",
        "short_shares",
        "short_ratio",
        "insider_percent",
        "institution_percent",
        "overall_risk",
        "audit_risk",
        "board_risk",
        "compensation_risk",
        "shareholder_rights_risk",
        "updated_at",
    }


def test_security_summary_stored_data_fields_default_to_none_or_zero() -> None:
    """Validates SecuritySummary: the fields the stored-data and fund rows of the SEC
    hub read exist beside the eight of 3b and default to ``None`` or ``0``, so a
    construction that names only the 3b fields still works."""
    stored_data_defaults: dict[str, object] = {
        "holders_updated_at": None,
        "insiders_updated_at": None,
        "insider_transactions": 0,
        "options_as_of": None,
        "options_expiries": 0,
        "filings_total": 0,
        "filings_newest": None,
        "news_total": 0,
        "news_fetched_at": None,
        "news_newest": None,
        "events_updated_at": None,
        "dividends_total": 0,
        "next_earnings": None,
        "instrument_type": None,
        "holdings_count": 0,
        "holdings_updated_at": None,
        "mix_updated_at": None,
    }

    summary = SecuritySummary(None, (), None, None, None, 0, None, None)

    assert {name: getattr(summary, name) for name in stored_data_defaults} == (
        stored_data_defaults
    )
    assert {field.name for field in dataclasses.fields(SecuritySummary)} == {
        "profile_updated_at",
        "statements",
        "estimates_updated_at",
        "analyst_count",
        "recommendations_updated_at",
        "actions_total",
        "last_action",
        "target_updated_at",
        *stored_data_defaults,
    }


def test_the_port_module_imports_only_the_standard_library() -> None:
    """Validates portopt_db.instrument_views: importing it loads no module outside the
    standard library and ``portopt_db`` itself, so the cockpit can type against the
    result types without SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.instrument_views\n"
        "loaded = {name.split('.')[0] for name in set(sys.modules) - before}\n"
        "print(sorted(loaded - set(sys.stdlib_module_names) - {'portopt_db'}))\n"
    )

    # The interpreter and the probe text are fixed; nothing external reaches argv.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )

    assert result.stdout.strip() == "[]"


def test_exports_are_listed() -> None:
    """Validates portopt_db.instrument_views.__all__: every public name the module
    defines is exported, in sorted order, and nothing else is."""
    defined_here = {
        name
        for name, member in vars(instrument_views).items()
        if not name.startswith("_")
        and (
            (name.isupper() and isinstance(member, int | str))
            or getattr(member, "__module__", None) == instrument_views.__name__
        )
    }

    # The order ruff's RUF022 enforces: constants first, then classes.
    assert instrument_views.__all__ == sorted(
        defined_here, key=lambda name: (not name.isupper(), name)
    )
