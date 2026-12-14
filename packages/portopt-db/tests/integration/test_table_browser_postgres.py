"""The table browser's repository against a real PostgreSQL server.

What matters here cannot be faked: the read-only transaction and the statement limit are
server settings, the plan gate reads real ``EXPLAIN`` output, and a key cursor is only
proved when the server compares it with the stored values (floats, decimals, dates and
UUIDs all travel through the driver). Tables the migrations do not create are built in
the test's rolled-back transaction under a ``zz_`` name, before the repository is first
used, because that first use makes the transaction read-only.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.catalog.table_browser_repository import (
    TableBrowserRepository,
)
from portopt_db.table_browser import (
    PAGE_SIZE,
    ColumnFilter,
    ColumnKind,
    FilterOp,
    PageRequest,
    Refusal,
    SortDirection,
    TableDetail,
    TablePage,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
)

pytestmark = pytest.mark.integration

HOSTILE_VALUE = "'; DROP TABLE zz_hostile; --"
HOSTILE_NAME = 'zz_hostile"; DROP TABLE zz_hostile; --'
MAX_PAGES = 60


def _create(session: Session, *statements: str) -> None:
    for statement in statements:
        session.execute(text(statement))


def _ref(name: str) -> TableRef:
    return TableRef("public", name)


def _walk(
    repository: TableBrowserRepository, detail: TableDetail, request: PageRequest
) -> list[TablePage]:
    """Read every page of ``request`` by following the cursor to its end."""
    pages: list[TablePage] = []
    current = request
    while len(pages) < MAX_PAGES:
        page = repository.read_page(detail, current)
        assert page.refusal is None, page.detail
        pages.append(page)
        if page.next_cursor is None:
            return pages
        current = dataclasses.replace(request, after=page.next_cursor)
    raise AssertionError("the cursor never reached the end of the table")


def _rows(pages: list[TablePage]) -> list[tuple[object, ...]]:
    return [row for page in pages for row in page.rows]


def _scalar_ids(session: Session, statement: str) -> list[object]:
    return [row[0] for row in session.execute(text(statement))]


def test_a_composite_key_pages_without_gaps_or_repeats(pg_session: Session) -> None:
    """A three-column key is compared as one tuple: 120 rows come back in key order,
    in pages of 50, 50 and 20, none twice, and the short last page ends the cursor."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_composite(grp integer NOT NULL, day date NOT NULL,"
        " tag uuid NOT NULL, note text NOT NULL, PRIMARY KEY (grp, day, tag))",
        "INSERT INTO public.zz_composite SELECT g % 3, date '2026-01-01' + (g % 4),"
        " md5(g::text)::uuid, 'row ' || g FROM generate_series(1, 120) g",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_composite"))
    request = PageRequest(_ref("zz_composite"), ("grp", "day", "tag", "note"))

    pages = _walk(repository, detail, request)

    assert [len(page.rows) for page in pages] == [50, 50, 20]
    assert pages[-1].next_cursor is None
    assert pages[0].next_cursor is not None
    assert len({row[:3] for row in _rows(pages)}) == 120
    expected = [
        tuple(row)
        for row in pg_session.execute(
            text("SELECT grp, day, tag, note FROM public.zz_composite ORDER BY 1, 2, 3")
        )
    ]
    assert _rows(pages) == expected


@pytest.mark.parametrize("direction", list(SortDirection))
def test_a_sort_with_tied_values_pages_without_gaps_or_repeats(
    pg_session: Session, direction: SortDirection
) -> None:
    """Two hundred rows share seven dates, so a cursor that carried only the date would
    skip or repeat rows; the key breaks the ties and every row is seen once."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_tied(id integer PRIMARY KEY, day date NOT NULL)",
        "INSERT INTO public.zz_tied SELECT g, date '2026-01-01' + (g % 7)"
        " FROM generate_series(1, 200) g",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_tied"))
    request = PageRequest(
        _ref("zz_tied"), ("id", "day"), sort="day", direction=direction
    )

    pages = _walk(repository, detail, request)

    order = "DESC" if direction is SortDirection.DESC else "ASC"
    assert [row[0] for row in _rows(pages)] == _scalar_ids(
        pg_session, f"SELECT id FROM public.zz_tied ORDER BY day {order}, id {order}"
    )
    assert len({row[0] for row in _rows(pages)}) == 200


_ONE_WEEK_OF_DAYS = "timestamp '2026-01-01 08:30' + (g % 7) * interval '1 day'"


@pytest.mark.parametrize("direction", list(SortDirection))
@pytest.mark.parametrize(
    ("sql_type", "value"),
    [
        pytest.param("double precision", "((g % 7) / 7.0)::float8", id="float"),
        pytest.param("numeric(12,4)", "(g % 7) / 7.0", id="decimal"),
        pytest.param("integer", "g % 7", id="integer"),
        pytest.param("bigint", "g % 7", id="bigint"),
        pytest.param("date", "date '2026-01-01' + (g % 7)", id="date"),
        pytest.param(
            "uuid",
            "('00000000-0000-0000-0000-00000000000' || (g % 7))::uuid",
            id="uuid",
        ),
        pytest.param("timestamp with time zone", _ONE_WEEK_OF_DAYS, id="timestamptz"),
        pytest.param("timestamp without time zone", _ONE_WEEK_OF_DAYS, id="timestamp"),
        pytest.param("text", "'k' || (g % 7)", id="text"),
        pytest.param("boolean", "g % 2 = 0", id="boolean"),
    ],
)
def test_a_sort_cursor_of_each_column_type_pages_cleanly(
    pg_session: Session, sql_type: str, value: str, direction: SortDirection
) -> None:
    """The cursor value comes out of the driver as a Python object and goes back in as a
    bound parameter, so each type has to round-trip exactly or the tie at the page
    boundary skips or repeats a row."""
    _create(
        pg_session,
        f"CREATE TABLE public.zz_typed_sort(id integer PRIMARY KEY, v {sql_type} NOT NULL)",
        f"INSERT INTO public.zz_typed_sort SELECT g, {value} FROM generate_series(1, 120) g",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_typed_sort"))
    request = PageRequest(
        _ref("zz_typed_sort"), ("id", "v"), sort="v", direction=direction
    )

    pages = _walk(repository, detail, request)

    order = "DESC" if direction is SortDirection.DESC else "ASC"
    assert [len(page.rows) for page in pages] == [50, 50, 20]
    assert [row[0] for row in _rows(pages)] == _scalar_ids(
        pg_session,
        f"SELECT id FROM public.zz_typed_sort ORDER BY v {order}, id {order}",
    )


def test_a_filter_on_an_unindexed_column_of_a_large_table_is_refused(
    pg_session: Session,
) -> None:
    """Above the large-table limit a filter or sort is offered only on a column an index
    leads; the same request on a table under the limit is answered."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_large(id integer PRIMARY KEY, label text NOT NULL,"
        " grp integer NOT NULL)",
        "INSERT INTO public.zz_large SELECT g, 'row ' || g, g % 5"
        " FROM generate_series(1, 100) g",
        "ANALYZE public.zz_large",
    )
    large = TableBrowserRepository(pg_session, large_rows=10)
    detail = large.describe_table(_ref("zz_large"))
    filtered = PageRequest(
        _ref("zz_large"),
        ("id", "label"),
        filters=(ColumnFilter("label", FilterOp.EQUALS, "row 7"),),
    )
    sorted_ = PageRequest(_ref("zz_large"), ("id", "label"), sort="grp")

    refused_filter = large.read_page(detail, filtered)
    refused_sort = large.read_page(detail, sorted_)
    served = TableBrowserRepository(pg_session).read_page(detail, filtered)

    assert detail.info.estimated_rows == 100
    assert refused_filter.refusal is Refusal.COLUMN_NOT_INDEXED
    assert refused_filter.rows == ()
    assert refused_sort.refusal is Refusal.COLUMN_NOT_INDEXED
    assert served.refusal is None
    assert served.rows == ((7, "row 7"),)


def test_a_plan_that_scans_is_refused(pg_session: Session) -> None:
    """On a large table the plan is read before the query runs: a cost above the ceiling
    refuses the page."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_costly(id integer PRIMARY KEY, label text NOT NULL)",
        "INSERT INTO public.zz_costly SELECT g, 'row ' || g FROM generate_series(1, 100) g",
        "ANALYZE public.zz_costly",
    )
    repository = TableBrowserRepository(pg_session, large_rows=10, cost_ceiling=1.0)
    detail = repository.describe_table(_ref("zz_costly"))

    page = repository.read_page(detail, PageRequest(_ref("zz_costly"), ("id",)))

    assert page.refusal is Refusal.WOULD_SCAN
    assert page.rows == ()
    assert "cost" in page.detail


def test_a_filter_the_planner_answers_by_scanning_is_refused(
    pg_session: Session,
) -> None:
    """An indexed column does not guarantee an index scan: when the planner picks a
    sequential scan of the table, which a stale statistic can cause, the gate sees it in
    the real plan and refuses."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_skew(id integer PRIMARY KEY, grp integer NOT NULL)",
        "INSERT INTO public.zz_skew SELECT g, 1 FROM generate_series(1, 2000) g",
        "CREATE INDEX zz_skew_grp ON public.zz_skew(grp)",
        "ANALYZE public.zz_skew",
    )
    repository = TableBrowserRepository(pg_session, large_rows=10)
    detail = repository.describe_table(_ref("zz_skew"))
    request = PageRequest(
        _ref("zz_skew"),
        ("id", "grp"),
        filters=(ColumnFilter("grp", FilterOp.EQUALS, "1"),),
    )

    served = repository.read_page(detail, request)
    _create(
        pg_session,
        "SET LOCAL enable_indexscan = off",
        "SET LOCAL enable_indexonlyscan = off",
        "SET LOCAL enable_bitmapscan = off",
    )
    refused = repository.read_page(detail, request)

    assert served.refusal is None
    assert len(served.rows) == PAGE_SIZE
    assert refused.refusal is Refusal.WOULD_SCAN
    assert "zz_skew" in refused.detail


def test_a_large_table_pages_through_the_gate(pg_session: Session) -> None:
    """The gate must not refuse what an index answers: a key cursor over integers and a
    date filter with a date sort both stay on an index scan of a table the planner
    would rather not scan."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_big(id integer PRIMARY KEY, day date NOT NULL,"
        " label text NOT NULL)",
        "INSERT INTO public.zz_big SELECT g, date '2026-01-01' + (g % 400),"
        " 'row ' || g FROM generate_series(1, 100000) g",
        "CREATE INDEX zz_big_day ON public.zz_big(day)",
        "ANALYZE public.zz_big",
    )
    repository = TableBrowserRepository(pg_session, large_rows=10)
    detail = repository.describe_table(_ref("zz_big"))
    by_key = PageRequest(_ref("zz_big"), ("id", "label"))
    by_day = PageRequest(
        _ref("zz_big"),
        ("id", "day"),
        filters=(ColumnFilter("day", FilterOp.GREATER_EQUAL, "2026-11-01"),),
        sort="day",
    )

    key_pages = [repository.read_page(detail, by_key)]
    for _ in range(3):
        key_pages.append(
            repository.read_page(
                detail, dataclasses.replace(by_key, after=key_pages[-1].next_cursor)
            )
        )
    day_pages = [repository.read_page(detail, by_day)]
    for _ in range(2):
        day_pages.append(
            repository.read_page(
                detail, dataclasses.replace(by_day, after=day_pages[-1].next_cursor)
            )
        )

    assert [page.refusal for page in key_pages + day_pages] == [None] * 7
    assert [row[0] for row in _rows(key_pages)] == list(range(1, 201))
    days = [row[1] for row in _rows(day_pages)]
    assert days == sorted(days)
    assert len({row[0] for row in _rows(day_pages)}) == 3 * PAGE_SIZE


@pytest.mark.parametrize(
    "operator", [FilterOp.EQUALS, FilterOp.PREFIX, FilterOp.CONTAINS]
)
def test_a_hostile_filter_value_returns_no_rows_and_the_table_survives(
    pg_session: Session, operator: FilterOp
) -> None:
    """A value that looks like SQL is data: it matches nothing, and the table it names is
    still there with every row."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_hostile(id integer PRIMARY KEY, label text NOT NULL)",
        "INSERT INTO public.zz_hostile SELECT g, 'plain ' || g FROM generate_series(1, 5) g",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_hostile"))
    request = PageRequest(
        _ref("zz_hostile"),
        ("id", "label"),
        filters=(ColumnFilter("label", operator, HOSTILE_VALUE),),
    )
    always_true = dataclasses.replace(
        request, filters=(ColumnFilter("label", operator, "x' OR '1'='1"),)
    )

    page = repository.read_page(detail, request)
    other = repository.read_page(detail, always_true)

    assert page.refusal is None
    assert page.rows == ()
    assert other.refusal is None
    assert other.rows == ()
    survivors = pg_session.execute(text("SELECT count(*) FROM public.zz_hostile"))
    assert survivors.scalar_one() == 5


def test_a_hostile_table_or_column_name_is_refused(pg_session: Session) -> None:
    """A name that is not in the description of the table reaches no statement: it is
    refused with an error and the real table is untouched."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_hostile(id integer PRIMARY KEY, label text NOT NULL)",
        "INSERT INTO public.zz_hostile VALUES (1, 'a')",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_hostile"))
    table = _ref("zz_hostile")

    with pytest.raises(UnknownTableError):
        repository.read_page(detail, PageRequest(_ref(HOSTILE_NAME), ("id",)))
    with pytest.raises(UnknownTableError):
        repository.describe_table(_ref(HOSTILE_NAME))
    with pytest.raises(UnknownColumnError):
        repository.read_page(detail, PageRequest(table, (HOSTILE_NAME,)))
    with pytest.raises(UnknownColumnError):
        repository.read_page(
            detail,
            PageRequest(
                table,
                ("id",),
                filters=(ColumnFilter(HOSTILE_NAME, FilterOp.EQUALS, "1"),),
            ),
        )
    with pytest.raises(UnknownColumnError):
        repository.read_page(detail, PageRequest(table, ("id",), sort=HOSTILE_NAME))
    with pytest.raises(UnknownColumnError):
        repository.latest_value(detail, HOSTILE_NAME)

    assert repository.read_page(detail, PageRequest(table, ("id", "label"))).rows == (
        (1, "a"),
    )


@pytest.mark.parametrize(
    ("column", "op", "value"),
    [
        pytest.param("id", FilterOp.EQUALS, "abc", id="number"),
        pytest.param("amount", FilterOp.LESS, "1e999", id="number-too-large"),
        pytest.param("day", FilterOp.GREATER, "yesterday", id="date"),
        pytest.param("tag", FilterOp.EQUALS, "not-a-uuid", id="uuid"),
        pytest.param("flag", FilterOp.EQUALS, "maybe", id="boolean"),
        pytest.param("day", FilterOp.CONTAINS, "2026", id="operator-for-the-kind"),
    ],
)
def test_a_wrong_typed_value_is_a_bad_value_refusal(
    pg_session: Session, column: str, op: FilterOp, value: str
) -> None:
    """A value that does not fit its column is refused with a message, never raised, and
    the message does not repeat what was typed."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_typed(id integer PRIMARY KEY, day date NOT NULL,"
        " tag uuid NOT NULL, flag boolean NOT NULL, amount numeric NOT NULL)",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_typed"))
    request = PageRequest(
        _ref("zz_typed"), ("id",), filters=(ColumnFilter(column, op, value),)
    )

    page = repository.read_page(detail, request)

    assert page.refusal is Refusal.BAD_VALUE
    assert page.rows == ()
    assert value not in page.detail


def test_cursor_columns_are_fetched_but_not_returned(pg_session: Session) -> None:
    """Paging needs the sort column and the key in every row, but the page carries only
    the columns that were asked for, so a key column the user did not choose never
    reaches the grid or an export; the cursor still works."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_cols(id integer PRIMARY KEY, rank integer NOT NULL,"
        " label text NOT NULL)",
        "INSERT INTO public.zz_cols SELECT g, g % 9, 'row ' || g"
        " FROM generate_series(1, 120) g",
    )
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("zz_cols"))
    request = PageRequest(_ref("zz_cols"), ("label",), sort="rank")

    pages = _walk(repository, detail, request)

    assert all(page.columns == ("label",) for page in pages)
    assert all(len(row) == 1 for row in _rows(pages))
    assert pages[0].next_cursor is not None
    assert len(pages[0].next_cursor) == 2
    labels = [row[0] for row in _rows(pages)]
    assert len(labels) == len(set(labels)) == 120
    assert labels == _scalar_ids(
        pg_session, "SELECT label FROM public.zz_cols ORDER BY rank, id"
    )


def test_a_table_that_is_not_browsable_is_refused(pg_session: Session) -> None:
    """A table with no primary key to page by is listed as not browsable and a read of
    it is a refusal, whether it has no key at all or only a unique index."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_keyless(a integer)",
        "CREATE TABLE public.zz_unique_only(a integer NOT NULL, b integer)",
        "CREATE UNIQUE INDEX zz_unique_only_a ON public.zz_unique_only(a)",
    )
    repository = TableBrowserRepository(pg_session)

    for name in ("zz_keyless", "zz_unique_only"):
        detail = repository.describe_table(_ref(name))
        page = repository.read_page(detail, PageRequest(_ref(name), ("a",)))

        assert not detail.info.browsable
        assert page.refusal is Refusal.NOT_BROWSABLE
        assert page.rows == ()


def test_the_reader_cannot_write(pg_session: Session) -> None:
    """After the reader has run, the database itself refuses writes in the transaction
    (SQLSTATE 25006), whatever the role is allowed to do."""
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("price_history"))

    repository.read_page(detail, PageRequest(_ref("price_history"), ("id",)))

    with pytest.raises(DBAPIError) as refused:
        pg_session.execute(text("CREATE TABLE zz_w(i integer)"))
    assert getattr(refused.value.orig, "pgcode", None) == "25006"


def test_the_statement_limit_cancels_a_slow_scan(pg_session: Session) -> None:
    """A query that outlasts the limit is cancelled by the server and comes back as a
    timed-out refusal; the session can then be used for the next read."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_slow AS SELECT g AS id, md5(g::text) AS txt"
        " FROM generate_series(1, 300000) g",
        "ALTER TABLE public.zz_slow ADD PRIMARY KEY (id)",
    )
    detail = TableBrowserRepository(pg_session).describe_table(_ref("zz_slow"))
    request = PageRequest(
        _ref("zz_slow"),
        ("id", "txt"),
        filters=(ColumnFilter("txt", FilterOp.CONTAINS, "zzzz"),),
    )

    page = TableBrowserRepository(pg_session, timeout_ms=1).read_page(detail, request)

    assert not detail.info.is_large
    assert page.refusal is Refusal.TIMED_OUT
    assert page.rows == ()
    assert pg_session.execute(text("SELECT 1")).scalar_one() == 1


def test_latest_value_is_the_newest_date(pg_session: Session) -> None:
    """The newest non-empty date or timestamp: empty cells are ignored, an all-empty or
    non-date column answers ``None``, and a large table answers only for a column an
    index leads."""
    _create(
        pg_session,
        "CREATE TABLE public.zz_dates(id integer PRIMARY KEY, seen date,"
        " stamp timestamptz, never date)",
        "INSERT INTO public.zz_dates VALUES"
        " (1, '2026-03-01', '2026-03-01 10:00+00', NULL),"
        " (2, NULL, NULL, NULL),"
        " (3, '2026-04-15', '2026-04-15 09:30+00', NULL),"
        " (4, '2026-01-02', NULL, NULL)",
        "CREATE INDEX zz_dates_seen ON public.zz_dates(seen)",
        "ANALYZE public.zz_dates",
    )
    repository = TableBrowserRepository(pg_session)
    large = TableBrowserRepository(pg_session, large_rows=1)
    detail = repository.describe_table(_ref("zz_dates"))
    hidden = dataclasses.replace(
        detail,
        columns=tuple(
            dataclasses.replace(column, hidden=column.name == "seen")
            for column in detail.columns
        ),
    )

    assert repository.latest_value(detail, "seen") == dt.date(2026, 4, 15)
    assert repository.latest_value(detail, "stamp") == dt.datetime(
        2026, 4, 15, 9, 30, tzinfo=dt.UTC
    )
    assert repository.latest_value(detail, "never") is None
    assert repository.latest_value(detail, "id") is None
    assert repository.latest_value(hidden, "seen") is None
    assert large.latest_value(detail, "seen") == dt.date(2026, 4, 15)
    assert large.latest_value(detail, "stamp") is None


def test_latest_value_of_an_empty_table_is_none(pg_session: Session) -> None:
    repository = TableBrowserRepository(pg_session)
    detail = repository.describe_table(_ref("price_history"))

    assert detail.date_column == "date"
    assert repository.latest_value(detail, "date") is None


def test_exact_row_count_counts_a_small_table(pg_session: Session) -> None:
    _create(
        pg_session,
        "CREATE TABLE public.zz_count(id integer PRIMARY KEY)",
        "INSERT INTO public.zz_count SELECT g FROM generate_series(1, 37) g",
    )
    repository = TableBrowserRepository(pg_session)
    info = next(
        entry for entry in repository.list_tables() if entry.ref == _ref("zz_count")
    )

    assert info.estimated_rows is None
    assert repository.exact_row_count(info) == 37


def test_instrument_labels_maps_ids_to_tickers(pg_session: Session) -> None:
    exchange = get_or_create_exchange(pg_session, "NASDAQ")
    apple = add_and_flush(
        pg_session,
        Instrument(
            ticker="AAPL", short_name="AAPL", yfinance_ticker="AAPL", exchange=exchange
        ),
    )
    plain = add_and_flush(
        pg_session, Instrument(ticker="XYZ", short_name="XYZ", exchange=exchange)
    )
    repository = TableBrowserRepository(pg_session)

    labels = repository.instrument_labels([apple.id, plain.id, uuid.uuid4()])

    assert set(labels) == {apple.id, plain.id}
    assert labels[apple.id].ticker == "AAPL"
    assert labels[apple.id].yfinance_ticker == "AAPL"
    assert labels[plain.id].ticker == "XYZ"
    assert labels[plain.id].yfinance_ticker is None


def test_the_catalog_is_listed_and_described_through_the_reader(
    pg_session: Session,
) -> None:
    repository = TableBrowserRepository(pg_session)

    listed = {info.ref for info in repository.list_tables()}
    detail = repository.describe_table(_ref("price_history"))

    assert _ref("price_history") in listed
    assert detail.primary_key == ("id",)
    with pytest.raises(UnknownTableError):
        repository.describe_table(_ref("no_such_table"))


def test_every_browsable_table_serves_a_page_in_its_own_order_and_a_sorted_one(
    pg_session: Session,
) -> None:
    """The statements are built from the real catalog: every browsable table answers a
    first page of its visible columns, by key and by its first sortable column, so a
    type or a key the unit tests did not imagine fails here."""
    repository = TableBrowserRepository(pg_session)
    sortable_kinds = {
        ColumnKind.TEXT,
        ColumnKind.NUMBER,
        ColumnKind.DATE,
        ColumnKind.TIMESTAMP,
        ColumnKind.BOOLEAN,
        ColumnKind.UUID,
    }
    served = 0

    for info in repository.list_tables():
        if not info.browsable:
            continue
        detail = repository.describe_table(info.ref)
        names = tuple(column.name for column in detail.columns if not column.hidden)
        by_key = repository.read_page(detail, PageRequest(info.ref, names))
        assert by_key.refusal is None, f"{info.ref.qualified}: {by_key.detail}"
        sort = next(
            (
                column.name
                for column in detail.columns
                if column.kind in sortable_kinds and not column.nullable
            ),
            None,
        )
        by_sort = repository.read_page(detail, PageRequest(info.ref, names, sort=sort))
        assert by_sort.refusal is None, f"{info.ref.qualified}: {by_sort.detail}"
        served += 1

    assert served >= 60
