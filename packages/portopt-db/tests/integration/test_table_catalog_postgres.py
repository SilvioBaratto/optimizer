"""The catalog reader against a real PostgreSQL server.

``table_catalog`` reads ``pg_class``, ``pg_attribute`` and ``pg_index``; none of that can
be faked faithfully, and the cases that matter most (a leading index column, a partial
index, a table never analysed) are properties of what the server stores. Tables the
migrations do not create are built inside the test's rolled-back transaction under a
``zz_`` name, so the scratch database is left as it was found.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from portopt_db.repositories.catalog.table_catalog import (
    describe_catalog,
    list_catalog,
)
from portopt_db.table_browser import (
    ColumnInfo,
    ColumnKind,
    TableDetail,
    TableInfo,
    TableRef,
    UnknownTableError,
)
from portopt_db.table_notes import TABLE_GROUPS

pytestmark = pytest.mark.integration


def _create(session: Session, *statements: str) -> None:
    for statement in statements:
        session.execute(text(statement))


def _columns(detail: TableDetail) -> dict[str, ColumnInfo]:
    return {column.name: column for column in detail.columns}


def _entry(session: Session, schema: str, name: str) -> TableInfo:
    ref = TableRef(schema, name)
    return next(info for info in list_catalog(session) if info.ref == ref)


def test_lists_every_table_of_the_scratch_database_described(
    pg_session: Session,
) -> None:
    """Every ordinary table the migrations created is listed, and each one has a curated
    note, so a model added without one fails here before it shows up as unmapped."""
    listed = list_catalog(pg_session)
    actual = {
        row[0]
        for row in pg_session.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            )
        )
    }

    assert {info.ref.name for info in listed if info.ref.schema == "public"} == actual
    assert {info.ref.schema for info in listed} <= {"public", "langgraph"}
    assert [info.ref.qualified for info in listed if not info.mapped] == []
    assert TableRef("public", "alembic_version") in {info.ref for info in listed}


def test_the_list_is_ordered_by_group_then_name(pg_session: Session) -> None:
    """The cockpit prints the list as it comes: groups in the domain order of
    ``TABLE_GROUPS``, names ascending inside a group."""
    listed = list_catalog(pg_session)

    keys = [(TABLE_GROUPS.index(info.group), info.ref.name) for info in listed]
    assert keys == sorted(keys)
    assert listed[0].group == TABLE_GROUPS[0]


def test_a_listed_table_carries_its_note_and_size(pg_session: Session) -> None:
    """A mapped table gets the group and description of its note, and the size comes
    from the server (indexes included), so it is never zero for a real table."""
    info = _entry(pg_session, "public", "price_history")

    assert info.group == "Prices and FX"
    assert info.mapped
    assert info.browsable
    assert info.reason is None
    assert info.description.startswith("Daily OHLCV bar")
    assert info.size_bytes > 0


def test_price_history_columns_are_described(pg_session: Session) -> None:
    """The columns a filter dialog needs: kind, nullability, key membership and which
    columns an index leads, taken from the real table."""
    detail = describe_catalog(pg_session, TableRef("public", "price_history"))
    columns = _columns(detail)

    assert [column.name for column in detail.columns][:3] == [
        "instrument_id",
        "date",
        "open",
    ]
    assert columns["date"].indexed
    assert columns["date"].kind is ColumnKind.DATE
    assert columns["id"].in_primary_key
    assert not columns["date"].in_primary_key
    assert columns["instrument_id"].indexed
    assert columns["instrument_id"].kind is ColumnKind.UUID
    assert detail.primary_key == ("id",)
    assert ("id",) in detail.unique_keys
    assert detail.date_column == "date"
    assert detail.instrument_column == "instrument_id"


def test_describe_sets_daily_from_the_notes(pg_session: Session) -> None:
    """A table that gains a row every trading day is marked daily, so the cockpit can
    call its latest date stale; a period-dated table is not."""
    prices = describe_catalog(pg_session, TableRef("public", "price_history"))
    statements = describe_catalog(
        pg_session, TableRef("public", "financial_statements")
    )

    assert prices.daily is True
    assert statements.daily is False


def test_shares_outstanding_date_is_not_a_leading_index_column(
    pg_session: Session,
) -> None:
    """``date`` only follows ``instrument_id`` in this table's unique index, so a filter
    on it alone would scan; the catalog must say it is not indexed."""
    detail = describe_catalog(pg_session, TableRef("public", "shares_outstanding"))
    columns = _columns(detail)

    assert not columns["date"].indexed
    assert columns["instrument_id"].indexed


def test_payload_columns_are_hidden(pg_session: Session) -> None:
    """JSON payloads and the free-text columns the notes name are hidden by default;
    an ordinary column of the same table is not."""
    audit = _columns(
        describe_catalog(pg_session, TableRef("public", "human_audit_log"))
    )
    decisions = _columns(
        describe_catalog(pg_session, TableRef("public", "agent_decisions"))
    )

    assert audit["new_value"].kind is ColumnKind.JSON
    assert audit["new_value"].hidden
    assert not audit["portfolio_id"].hidden
    assert not audit["rationale"].hidden
    assert decisions["llm_prompt"].hidden


def test_nullability_comes_from_the_not_null_flag(pg_session: Session) -> None:
    """A column is nullable unless the table declares it NOT NULL; a dropped column and
    the system columns are not listed."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_nulls(a int PRIMARY KEY, b int NOT NULL, c int, d int)",
        "ALTER TABLE public.zz_nulls DROP COLUMN d",
    )

    detail = describe_catalog(pg_session, TableRef("public", "zz_nulls"))

    assert [(c.name, c.nullable) for c in detail.columns] == [
        ("a", False),
        ("b", False),
        ("c", True),
    ]


def test_a_never_analysed_table_has_an_unknown_estimate(pg_session: Session) -> None:
    """PostgreSQL stores ``-1`` for a table nobody analysed; the listing says unknown
    instead, and a tiny such table is not large by accident."""
    _create(pg_session, "CREATE TABLE public.zz_fresh(id int PRIMARY KEY)")

    info = _entry(pg_session, "public", "zz_fresh")

    assert info.estimated_rows is None
    assert not info.is_large


def test_an_analysed_table_reports_its_estimate(pg_session: Session) -> None:
    """After ANALYZE the planner's row count is the estimate shown."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_counted(id int PRIMARY KEY)",
        "INSERT INTO public.zz_counted SELECT g FROM generate_series(1, 25) g",
        "ANALYZE public.zz_counted",
    )

    assert _entry(pg_session, "public", "zz_counted").estimated_rows == 25


def test_a_table_without_a_unique_key_is_not_browsable(pg_session: Session) -> None:
    """Pages are keyed, so a table with nothing unique to key on is listed with the
    reason instead of getting an offset path; it has no note either."""
    _create(pg_session, "CREATE TABLE public.zz_keyless(a int)")

    info = _entry(pg_session, "public", "zz_keyless")
    detail = describe_catalog(pg_session, TableRef("public", "zz_keyless"))

    assert not info.browsable
    assert info.reason is not None
    assert "key" in info.reason
    assert not info.mapped
    assert info.group == "Unmapped"
    assert detail.primary_key == ()
    assert detail.unique_keys == ()


def test_a_table_with_only_a_unique_index_is_not_browsable(pg_session: Session) -> None:
    """The statement builders page by the primary key, so a table whose only key is a
    unique index is listed as not browsable with that reason, while its unique key is
    still reported."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_unique_only(a int NOT NULL, b int)",
        "CREATE UNIQUE INDEX zz_unique_only_a ON public.zz_unique_only(a)",
    )

    info = _entry(pg_session, "public", "zz_unique_only")
    detail = describe_catalog(pg_session, TableRef("public", "zz_unique_only"))

    assert not info.browsable
    assert info.reason == "it has no primary key to page by"
    assert detail.primary_key == ()
    assert detail.unique_keys == (("a",),)


def test_a_partial_unique_index_does_not_count_as_a_key(pg_session: Session) -> None:
    """A unique index with a WHERE clause is unique only over some rows, so it can
    neither key a page nor serve a filter on its column."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_partial(a int, b int)",
        "CREATE UNIQUE INDEX zz_partial_a ON public.zz_partial(a) WHERE b > 0",
    )

    info = _entry(pg_session, "public", "zz_partial")
    detail = describe_catalog(pg_session, TableRef("public", "zz_partial"))

    assert not info.browsable
    assert detail.unique_keys == ()
    assert not _columns(detail)["a"].indexed


def test_a_composite_key_keeps_its_column_order(pg_session: Session) -> None:
    """The key order is the index's, not the table's, because a page's cursor compares
    the key columns in that order; the first key column is the one indexed."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_composite(a int, b int, c int, PRIMARY KEY (b, a))",
    )

    detail = describe_catalog(pg_session, TableRef("public", "zz_composite"))
    columns = _columns(detail)

    assert detail.primary_key == ("b", "a")
    assert detail.unique_keys == (("b", "a"),)
    assert columns["a"].in_primary_key
    assert columns["b"].in_primary_key
    assert not columns["c"].in_primary_key
    assert columns["b"].indexed
    assert not columns["a"].indexed


def test_only_a_leading_plain_btree_column_is_indexed(pg_session: Session) -> None:
    """``indexed`` is the promise that a filter on the column does not scan: only the
    first column of a valid, non-partial, plain btree index keeps it."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_leads(id int PRIMARY KEY, a int, b int, c text,"
        " d int, e int, f int)",
        "CREATE INDEX zz_leads_ab ON public.zz_leads(a, b)",
        "CREATE INDEX zz_leads_expr ON public.zz_leads(lower(c))",
        "CREATE INDEX zz_leads_hash ON public.zz_leads USING hash (d)",
        "CREATE INDEX zz_leads_part ON public.zz_leads(e) WHERE e > 0",
        "CREATE UNIQUE INDEX zz_leads_f ON public.zz_leads(id) INCLUDE (f)",
    )

    columns = _columns(describe_catalog(pg_session, TableRef("public", "zz_leads")))

    assert {name for name, column in columns.items() if column.indexed} == {"id", "a"}


def test_an_invalid_index_does_not_count(pg_session: Session) -> None:
    """A failed ``CREATE INDEX CONCURRENTLY`` leaves an invalid index behind that the
    planner ignores, so neither a filter nor a key may rely on it."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_invalid(a int, b int)",
        "CREATE UNIQUE INDEX zz_invalid_a ON public.zz_invalid(a)",
        "CREATE INDEX zz_invalid_b ON public.zz_invalid(b)",
        "UPDATE pg_index SET indisvalid = false"
        " WHERE indexrelid IN ('public.zz_invalid_a'::regclass,"
        " 'public.zz_invalid_b'::regclass)",
    )

    info = _entry(pg_session, "public", "zz_invalid")
    columns = _columns(describe_catalog(pg_session, TableRef("public", "zz_invalid")))

    assert not info.browsable
    assert not columns["a"].indexed
    assert not columns["b"].indexed


def test_an_included_column_is_not_part_of_the_unique_key(pg_session: Session) -> None:
    """``INCLUDE`` columns ride along in a unique index without being unique with it."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_included(a int, b int)",
        "CREATE UNIQUE INDEX zz_included_a ON public.zz_included(a) INCLUDE (b)",
    )

    detail = describe_catalog(pg_session, TableRef("public", "zz_included"))

    assert detail.unique_keys == (("a",),)


def test_the_langgraph_schema_is_listed_with_its_composite_key(
    pg_session: Session,
) -> None:
    """LangGraph creates its tables itself, so the scratch database has none; one built
    here shows the schema is read and a composite primary key is reported in order."""
    _create(
        pg_session,
        "CREATE SCHEMA IF NOT EXISTS langgraph",
        "CREATE TABLE IF NOT EXISTS langgraph.store("
        "prefix text NOT NULL, key text NOT NULL, PRIMARY KEY (prefix, key))",
    )

    info = _entry(pg_session, "langgraph", "store")
    detail = describe_catalog(pg_session, TableRef("langgraph", "store"))

    assert info.mapped
    assert info.group == "Internal"
    assert detail.primary_key[:2] == ("prefix", "key")


def test_other_schemas_are_not_listed(pg_session: Session) -> None:
    """Only ``public`` and ``langgraph`` are browsable: a table in another schema, and
    the system catalog itself, stay out of the list and cannot be described."""
    _create(
        pg_session,
        "CREATE SCHEMA zz_other",
        "CREATE TABLE zz_other.zz_hidden(id int PRIMARY KEY)",
    )

    listed = {info.ref for info in list_catalog(pg_session)}

    assert TableRef("zz_other", "zz_hidden") not in listed
    assert TableRef("pg_catalog", "pg_class") not in listed
    with pytest.raises(UnknownTableError):
        describe_catalog(pg_session, TableRef("zz_other", "zz_hidden"))


@pytest.mark.parametrize(
    "ref",
    [
        TableRef("public", "no_such_table"),
        TableRef("nowhere", "price_history"),
        TableRef("public", 'price_history"; DROP TABLE price_history; --'),
        TableRef("public", "price_history'; DROP TABLE price_history; --"),
        TableRef('public"; DROP TABLE price_history; --', "price_history"),
        TableRef("public", "Price_History"),
        TableRef("public", ""),
    ],
)
def test_describe_rejects_an_unknown_table(pg_session: Session, ref: TableRef) -> None:
    """A reference that is not in the listing is refused before any column query runs,
    and a hostile name reaches no SQL text: the real table is still there."""
    with pytest.raises(UnknownTableError):
        describe_catalog(pg_session, ref)

    survivors = pg_session.execute(
        text("SELECT count(*) FROM information_schema.tables WHERE table_name = :name"),
        {"name": "price_history"},
    ).scalar_one()
    assert survivors == 1
