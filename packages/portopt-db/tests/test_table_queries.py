"""Tests for the table browser's statement builders and value coercion.

The statements are compiled for PostgreSQL without a database: what matters here is
that names come only from the described table, every value is a bound parameter, and
the key-paged forms are the ones an index can bound. The ``::TYPE`` casts SQLAlchemy
adds to bound parameters are stripped so the assertions read as plain SQL.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from decimal import Decimal
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from portopt_db.repositories.catalog.table_queries import (
    BadValue,
    check_request,
    coerce_value,
    next_cursor,
    page_statement,
)
from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    PAGE_SIZE,
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TableInfo,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
)

PRICE_REF = TableRef("public", "price_history")
STORE_REF = TableRef("langgraph", "store")
HOSTILE = "'; DROP TABLE x; --"

_CAST = re.compile(
    r"::(?:UUID|DATE|NUMERIC|TEXT|VARCHAR|INTEGER|BOOLEAN"
    r"|TIMESTAMP(?: WITH(?:OUT)? TIME ZONE)?)"
)


def _column(
    name: str,
    kind: ColumnKind,
    *,
    nullable: bool = False,
    indexed: bool = False,
    in_primary_key: bool = False,
    hidden: bool = False,
) -> ColumnInfo:
    return ColumnInfo(
        name=name,
        type_name=kind.value,
        kind=kind,
        nullable=nullable,
        indexed=indexed,
        in_primary_key=in_primary_key,
        hidden=hidden,
    )


def _info(
    ref: TableRef, *, browsable: bool = True, reason: str | None = None
) -> TableInfo:
    return TableInfo(
        ref=ref,
        group="Market data",
        description="a table",
        estimated_rows=10,
        size_bytes=1,
        mapped=True,
        browsable=browsable,
        reason=reason,
    )


def _price_detail(*, browsable: bool = True, reason: str | None = None) -> TableDetail:
    return TableDetail(
        info=_info(PRICE_REF, browsable=browsable, reason=reason),
        columns=(
            _column("id", ColumnKind.UUID, indexed=True, in_primary_key=True),
            _column("instrument_id", ColumnKind.UUID, indexed=True),
            _column("date", ColumnKind.DATE, indexed=True),
            _column("ticker", ColumnKind.TEXT, indexed=True),
            _column("note", ColumnKind.TEXT, nullable=True),
            _column("close", ColumnKind.NUMBER, nullable=True),
            _column("volume", ColumnKind.NUMBER),
            _column("adjusted", ColumnKind.BOOLEAN),
            _column("seen_at", ColumnKind.TIMESTAMP),
            _column("payload", ColumnKind.JSON, hidden=True),
        ),
        primary_key=("id",),
        unique_keys=(("id",),),
        date_column="date",
        instrument_column="instrument_id",
    )


def _store_detail() -> TableDetail:
    return TableDetail(
        info=_info(STORE_REF),
        columns=(
            _column("prefix", ColumnKind.TEXT, indexed=True, in_primary_key=True),
            _column("key", ColumnKind.TEXT, in_primary_key=True),
            _column("value", ColumnKind.JSON, hidden=True),
        ),
        primary_key=("prefix", "key"),
        unique_keys=(("prefix", "key"),),
        date_column=None,
        instrument_column=None,
    )


def _compiled(statement: Any) -> Any:
    return statement.compile(dialect=postgresql.dialect(paramstyle="named"))


def _sql(statement: Any) -> str:
    return " ".join(_CAST.sub("", str(_compiled(statement))).split())


def _request(**overrides: Any) -> PageRequest:
    fields: dict[str, Any] = {"table": PRICE_REF, "columns": ("id", "date")}
    fields.update(overrides)
    return PageRequest(**fields)


def _refusal(
    request: PageRequest, *, large: bool = False, detail: TableDetail | None = None
) -> tuple[Refusal, str] | None:
    return check_request(detail or _price_detail(), request, large=large)


def test_default_order_pages_by_the_primary_key() -> None:
    detail = _price_detail()
    first = page_statement(detail, _request(columns=("id", "close")))
    assert _sql(first) == (
        "SELECT id, close FROM public.price_history ORDER BY id LIMIT :param_1"
    )
    assert _compiled(first).params["param_1"] == PAGE_SIZE

    cursor = uuid.UUID(int=7)
    later = page_statement(detail, _request(columns=("id", "close"), after=(cursor,)))
    assert _sql(later) == (
        "SELECT id, close FROM public.price_history WHERE (id) > (:id_1) "
        "ORDER BY id LIMIT :param_1"
    )
    assert _compiled(later).params["id_1"] == cursor


def test_composite_key_cursor_compares_the_whole_key() -> None:
    request = PageRequest(
        table=STORE_REF, columns=("prefix", "key"), after=("a", "b"), limit=10
    )
    statement = page_statement(_store_detail(), request)
    assert _sql(statement) == (
        "SELECT prefix, key FROM langgraph.store WHERE (prefix, key) > "
        "(:prefix_1, :key_1) ORDER BY prefix, key LIMIT :param_1"
    )
    params = _compiled(statement).params
    assert (params["prefix_1"], params["key_1"]) == ("a", "b")


def test_sort_with_ties_uses_the_bounded_keyset_form() -> None:
    day, row_id = dt.date(2026, 12, 11), uuid.UUID(int=9)
    request = _request(sort="date", direction=SortDirection.DESC, after=(day, row_id))
    statement = page_statement(_price_detail(), request)
    assert _sql(statement) == (
        "SELECT id, date FROM public.price_history WHERE date <= :date_1 AND "
        "(date < :date_1 OR (id) < (:id_1)) ORDER BY date DESC, id DESC "
        "LIMIT :param_1"
    )
    params = _compiled(statement).params
    assert (params["date_1"], params["id_1"]) == (day, row_id)


def test_ascending_sort_bounds_the_scan_from_below() -> None:
    request = _request(sort="date", after=(dt.date(2026, 1, 2), uuid.UUID(int=1)))
    statement = _sql(page_statement(_price_detail(), request))
    assert "WHERE date >= :date_1 AND (date > :date_1 OR (id) > (:id_1))" in statement
    assert statement.endswith("ORDER BY date, id LIMIT :param_1")


def test_a_sort_on_a_key_column_still_follows_the_whole_key() -> None:
    request = PageRequest(
        table=STORE_REF,
        columns=("prefix", "key"),
        sort="prefix",
        direction=SortDirection.DESC,
        after=("p", "p", "k"),
    )
    statement = _sql(page_statement(_store_detail(), request))
    assert "(prefix, key) < (:prefix_2, :key_1)" in statement


def test_filters_are_bound_parameters() -> None:
    request = _request(filters=(ColumnFilter("ticker", FilterOp.EQUALS, HOSTILE),))
    statement = page_statement(_price_detail(), request)
    compiled = _compiled(statement)
    assert HOSTILE in compiled.params.values()
    assert HOSTILE not in str(compiled)
    assert "WHERE ticker = :ticker_1" in _sql(statement)


def test_every_comparison_and_is_null_builds_its_condition() -> None:
    detail = _price_detail()
    cases = {
        ColumnFilter("volume", FilterOp.LESS, "5"): "volume < :volume_1",
        ColumnFilter("volume", FilterOp.LESS_EQUAL, "5"): "volume <= :volume_1",
        ColumnFilter("volume", FilterOp.GREATER, "5"): "volume > :volume_1",
        ColumnFilter("volume", FilterOp.GREATER_EQUAL, "5"): "volume >= :volume_1",
        ColumnFilter("close", FilterOp.IS_NULL, None): "close IS NULL",
    }
    for condition, expected in cases.items():
        statement = page_statement(detail, _request(filters=(condition,)))
        assert f"WHERE {expected} ORDER BY id" in _sql(statement)


def test_filter_values_arrive_coerced_to_the_column_kind() -> None:
    request = _request(
        filters=(
            ColumnFilter("volume", FilterOp.GREATER, "12.5"),
            ColumnFilter("date", FilterOp.EQUALS, "2026-12-11"),
            ColumnFilter("instrument_id", FilterOp.EQUALS, str(uuid.UUID(int=3))),
            ColumnFilter("adjusted", FilterOp.EQUALS, "true"),
        ),
    )
    values = _compiled(page_statement(_price_detail(), request)).params.values()
    expected = {Decimal("12.5"), dt.date(2026, 12, 11), uuid.UUID(int=3), True}
    assert expected <= set(values)


def test_a_timestamp_is_bound_with_the_time_zone_it_carries() -> None:
    naive = ColumnFilter("seen_at", FilterOp.GREATER, "2026-12-11 14:30")
    aware = ColumnFilter("seen_at", FilterOp.GREATER, "2026-12-11 14:30+01:00")
    detail = _price_detail()
    naive_sql = str(_compiled(page_statement(detail, _request(filters=(naive,)))))
    aware_sql = str(_compiled(page_statement(detail, _request(filters=(aware,)))))
    assert "seen_at > :seen_at_1::TIMESTAMP WITHOUT TIME ZONE" in naive_sql
    assert "seen_at > :seen_at_1::TIMESTAMP WITH TIME ZONE" in aware_sql


def test_contains_and_prefix_escape_like_wildcards() -> None:
    request = _request(
        filters=(
            ColumnFilter("ticker", FilterOp.CONTAINS, "50%"),
            ColumnFilter("ticker", FilterOp.PREFIX, "a_b"),
        ),
    )
    statement = page_statement(_price_detail(), request)
    values = list(_compiled(statement).params.values())
    assert "50/%" in values
    assert "a/_b" in values
    assert "ESCAPE '/'" in _sql(statement)


def test_unknown_column_is_refused_by_name() -> None:
    detail = _price_detail()
    hostile_filter = ColumnFilter("id; drop", FilterOp.EQUALS, "1")
    for request in (
        _request(filters=(hostile_filter,)),
        _request(columns=("id", "missing")),
        _request(sort="missing"),
    ):
        with pytest.raises(UnknownColumnError):
            check_request(detail, request, large=False)
        with pytest.raises(UnknownColumnError):
            page_statement(detail, request)


def test_unknown_table_name_never_reaches_the_statement() -> None:
    hostile = TableRef("public", 'price_history"; DROP TABLE x; --')
    request = _request(table=hostile)
    with pytest.raises(UnknownTableError):
        check_request(_price_detail(), request, large=False)
    with pytest.raises(UnknownTableError):
        page_statement(_price_detail(), request)


@pytest.mark.parametrize("limit", [0, -1, CHART_ROW_LIMIT + 1])
def test_a_limit_outside_the_allowed_range_is_a_caller_error(limit: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        check_request(_price_detail(), _request(limit=limit), large=False)
    with pytest.raises(ValueError, match="limit"):
        page_statement(_price_detail(), _request(limit=limit))


def test_the_chart_row_limit_is_allowed() -> None:
    request = _request(limit=CHART_ROW_LIMIT)
    assert _refusal(request) is None
    statement = page_statement(_price_detail(), request)
    assert _compiled(statement).params["param_1"] == CHART_ROW_LIMIT


def test_a_request_without_columns_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match="column"):
        check_request(_price_detail(), _request(columns=()), large=False)


def test_a_cursor_that_does_not_fit_the_order_is_a_caller_error() -> None:
    with pytest.raises(ValueError, match="cursor"):
        check_request(_price_detail(), _request(after=(1, 2)), large=False)
    with pytest.raises(ValueError, match="cursor"):
        page_statement(_price_detail(), _request(sort="date", after=(1,)))


def test_a_clean_request_passes_on_a_small_and_a_large_table() -> None:
    request = _request(
        filters=(ColumnFilter("ticker", FilterOp.EQUALS, "SPY"),), sort="date"
    )
    assert _refusal(request) is None
    assert _refusal(request, large=True) is None


def test_an_is_null_filter_needs_no_value_and_an_index_serves_it() -> None:
    on_indexed = _request(filters=(ColumnFilter("date", FilterOp.IS_NULL, None),))
    assert _refusal(on_indexed, large=False) is None
    assert _refusal(on_indexed, large=True) is None


def test_large_table_refuses_an_unindexed_filter_and_a_contains() -> None:
    unindexed = _request(filters=(ColumnFilter("volume", FilterOp.EQUALS, "5"),))
    refusal = _refusal(unindexed, large=True)
    assert refusal is not None
    assert refusal[0] is Refusal.COLUMN_NOT_INDEXED
    assert "volume" in refusal[1]
    assert _refusal(unindexed, large=False) is None

    contains = _request(filters=(ColumnFilter("ticker", FilterOp.CONTAINS, "SP"),))
    refusal = _refusal(contains, large=True)
    assert refusal is not None
    assert refusal[0] is Refusal.COLUMN_NOT_INDEXED
    assert "contains" in refusal[1]
    assert _refusal(contains, large=False) is None


def test_large_table_refuses_an_unindexed_sort_but_a_small_one_allows_it() -> None:
    request = _request(sort="volume")
    refusal = _refusal(request, large=True)
    assert refusal is not None
    assert refusal[0] is Refusal.COLUMN_NOT_INDEXED
    assert _refusal(request, large=False) is None


def test_nullable_sort_column_is_refused() -> None:
    refusal = _refusal(_request(sort="close"))
    assert refusal is not None
    assert refusal[0] is Refusal.NOT_SORTABLE
    assert "empty" in refusal[1]


def test_a_column_that_cannot_be_ordered_is_not_sortable() -> None:
    refusal = _refusal(_request(sort="payload"))
    assert refusal is not None
    assert refusal[0] is Refusal.NOT_SORTABLE


def test_an_operator_that_does_not_fit_the_kind_is_refused_as_a_bad_value() -> None:
    request = _request(filters=(ColumnFilter("volume", FilterOp.CONTAINS, "5"),))
    refusal = _refusal(request)
    assert refusal is not None
    assert refusal[0] is Refusal.BAD_VALUE
    assert "contains" in refusal[1]


@pytest.mark.parametrize(
    ("column", "text"),
    [("volume", "abc"), ("date", "2026-13-40"), ("instrument_id", "nope")],
)
def test_bad_values_are_refused_not_raised(column: str, text: str) -> None:
    request = _request(filters=(ColumnFilter(column, FilterOp.EQUALS, text),))
    refusal = _refusal(request)
    assert refusal is not None
    assert refusal[0] is Refusal.BAD_VALUE
    assert column in refusal[1]
    assert text not in refusal[1]


def test_a_comparison_without_a_value_is_a_bad_value() -> None:
    request = _request(filters=(ColumnFilter("volume", FilterOp.EQUALS, None),))
    refusal = _refusal(request)
    assert refusal is not None
    assert refusal[0] is Refusal.BAD_VALUE


def test_a_table_that_is_not_browsable_is_refused_with_its_reason() -> None:
    detail = _price_detail(browsable=False, reason="it holds no rows to page")
    refusal = _refusal(_request(), detail=detail)
    assert refusal is not None
    assert refusal[0] is Refusal.NOT_BROWSABLE
    assert "it holds no rows to page" in refusal[1]


def test_a_table_without_a_primary_key_is_not_browsable() -> None:
    keyless = TableDetail(
        info=_info(PRICE_REF),
        columns=_price_detail().columns,
        primary_key=(),
        unique_keys=(),
        date_column=None,
        instrument_column=None,
    )
    refusal = _refusal(_request(), detail=keyless)
    assert refusal is not None
    assert refusal[0] is Refusal.NOT_BROWSABLE
    with pytest.raises(ValueError, match="primary key"):
        page_statement(keyless, _request())


def test_coerce_value_accepts_each_kind() -> None:
    row_id = uuid.UUID(int=42)
    assert coerce_value(ColumnKind.NUMBER, "12.5") == Decimal("12.5")
    assert coerce_value(ColumnKind.DATE, "2026-12-11") == dt.date(2026, 12, 11)
    assert coerce_value(ColumnKind.TIMESTAMP, "2026-12-11 14:30") == dt.datetime(
        2026, 12, 11, 14, 30
    )
    assert coerce_value(ColumnKind.UUID, str(row_id)) == row_id
    assert coerce_value(ColumnKind.BOOLEAN, "true") is True
    assert coerce_value(ColumnKind.BOOLEAN, "false") is False
    assert coerce_value(ColumnKind.TEXT, " as typed ") == " as typed "


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        (ColumnKind.NUMBER, "abc"),
        (ColumnKind.NUMBER, "NaN"),
        (ColumnKind.NUMBER, "Infinity"),
        (ColumnKind.NUMBER, "1e999"),
        (ColumnKind.DATE, "2026-13-40"),
        (ColumnKind.DATE, "2026-12-11T10:00"),
        (ColumnKind.TIMESTAMP, "yesterday"),
        (ColumnKind.UUID, "nope"),
        (ColumnKind.BOOLEAN, "yes"),
        (ColumnKind.TEXT, "nul\x00byte"),
        (ColumnKind.JSON, "{}"),
        (ColumnKind.BINARY, "00"),
        (ColumnKind.OTHER, "x"),
    ],
)
def test_coerce_value_rejects_what_does_not_fit(kind: ColumnKind, text: str) -> None:
    with pytest.raises(BadValue):
        coerce_value(kind, text)


def test_bad_value_is_a_value_error() -> None:
    assert issubclass(BadValue, ValueError)


def test_next_cursor_is_none_on_a_short_page() -> None:
    detail = _price_detail()
    first, second = uuid.UUID(int=1), uuid.UUID(int=2)
    day = dt.date(2026, 12, 11)

    plain = _request(columns=("id", "close"), limit=2)
    assert next_cursor(detail, plain, [(first, 1)]) is None
    assert next_cursor(detail, plain, []) is None
    assert next_cursor(detail, plain, [(first, 1), (second, 2)]) == (second,)

    sorted_request = _request(columns=("id", "date"), sort="date", limit=2)
    rows = [(first, day), (second, day)]
    assert next_cursor(detail, sorted_request, rows) == (day, second)


def test_next_cursor_follows_the_composite_key_in_key_order() -> None:
    request = PageRequest(table=STORE_REF, columns=("key", "prefix"), limit=1)
    assert next_cursor(_store_detail(), request, [("k", "p")]) == ("p", "k")


def test_next_cursor_needs_the_key_columns_to_be_selected() -> None:
    request = _request(columns=("date",), limit=1)
    with pytest.raises(ValueError, match="id"):
        next_cursor(_price_detail(), request, [(dt.date(2026, 12, 11),)])
