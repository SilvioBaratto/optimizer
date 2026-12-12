"""Tests for the table browser's repository that need no PostgreSQL server.

Two kinds of stand-in are used. A failing session raises the errors the driver would
(a query cancelled by the statement limit, a dropped connection), because those cannot be
provoked reliably on a real server. An in-memory SQLite database with a database attached
under the name ``public`` stands in for the schema the browser reads, so the statement
building, the key columns added to a request and the trimming of the page can run
end to end; the PostgreSQL-only behaviour (read-only transactions, the plan gate, the
column types) is proved in ``tests/integration/test_table_browser_postgres.py``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from _fixtures import add_and_flush, get_or_create_exchange
from sqlalchemy import create_engine, event, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.catalog.table_browser_repository import (
    TableBrowserRepository,
)
from portopt_db.table_browser import (
    PAGE_SIZE,
    SMALL_TABLE_BYTES,
    ColumnFilter,
    ColumnInfo,
    ColumnKind,
    FilterOp,
    PageRequest,
    Refusal,
    TableBrowserReader,
    TableDetail,
    TableInfo,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
)

REF = TableRef("public", "zz_rows")
FOREIGN_REF = TableRef("pg_catalog", "pg_class")
LOGGER_NAME = "portopt_db.repositories.catalog.table_browser_repository"


class _QueryCancelled(Exception):
    pgcode = "57014"


class _ConnectionLost(Exception):
    pgcode = "08006"


class _FailingSession:
    """A session whose every statement raises the error it was built with."""

    def __init__(self, error: Exception) -> None:
        self._error = error
        self.rollbacks = 0
        self.statements = 0

    def get_bind(self) -> SimpleNamespace:
        return SimpleNamespace(dialect=SimpleNamespace(name="sqlite"))

    def execute(self, *_args: object, **_kwargs: object) -> NoReturn:
        self.statements += 1
        raise self._error

    def rollback(self) -> None:
        self.rollbacks += 1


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


def _info(*, size_bytes: int = 1, estimated_rows: int | None = 10) -> TableInfo:
    return TableInfo(
        ref=REF,
        group="Market data",
        description="a table",
        estimated_rows=estimated_rows,
        size_bytes=size_bytes,
        mapped=True,
        browsable=True,
        reason=None,
    )


def _detail(
    *,
    estimated_rows: int | None = 10,
    extra_columns: tuple[ColumnInfo, ...] = (),
) -> TableDetail:
    return TableDetail(
        info=_info(estimated_rows=estimated_rows),
        columns=(
            _column("id", ColumnKind.NUMBER, indexed=True, in_primary_key=True),
            _column("rank", ColumnKind.NUMBER),
            _column("label", ColumnKind.TEXT),
            _column("seen", ColumnKind.DATE, nullable=True),
            *extra_columns,
        ),
        primary_key=("id",),
        unique_keys=(("id",),),
        date_column="seen",
        instrument_column=None,
    )


def _failing_repository(
    error: Exception,
) -> tuple[TableBrowserRepository, _FailingSession]:
    session = _FailingSession(error)
    return TableBrowserRepository(cast(Session, session)), session


@pytest.fixture
def attached_session() -> Iterator[Session]:
    engine = create_engine(
        "sqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    # The reader names tables ``public.<name>``; SQLite resolves that prefix as an
    # attached database.
    @event.listens_for(engine, "connect")
    def _attach(dbapi_connection: Any, _record: object) -> None:
        dbapi_connection.execute("ATTACH DATABASE ':memory:' AS public")

    with Session(engine) as session:
        session.execute(
            text(
                "CREATE TABLE public.zz_rows(id integer PRIMARY KEY, "
                "rank integer NOT NULL, label text NOT NULL, seen date)"
            )
        )
        session.execute(
            text(
                "INSERT INTO public.zz_rows VALUES "
                "(1, 30, 'alpha', '2026-03-01'), (2, 20, 'beta', NULL), "
                "(3, 10, 'gamma', '2026-04-15'), (4, 20, 'delta', '2026-01-02')"
            )
        )
        yield session
    engine.dispose()


def test_the_repository_satisfies_the_reader_port() -> None:
    repository, _ = _failing_repository(_ConnectionLost())

    assert isinstance(repository, TableBrowserReader)


def test_a_cancelled_query_maps_to_timed_out() -> None:
    """A query stopped by the statement limit (SQLSTATE 57014) is a refusal the cockpit
    can show, not an exception, and the session is rolled back so it can be used
    again."""
    cancelled = OperationalError("SELECT 1", {}, _QueryCancelled())
    repository, session = _failing_repository(cancelled)
    request = PageRequest(REF, ("id", "label"))

    page = repository.read_page(_detail(), request)

    assert page.refusal is Refusal.TIMED_OUT
    assert page.rows == ()
    assert page.next_cursor is None
    assert page.columns == ("id", "label")
    assert "5 s" in page.detail
    assert session.rollbacks == 1


def test_a_cancelled_query_is_logged_without_the_filter_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The user sees only a refusal, so the log is where an operator learns that a read
    hit the statement limit. The driver error repeats the statement with its bound
    values, which are what the user typed, so the record keeps only its class."""
    cancelled = OperationalError(
        "SELECT id FROM zz_rows WHERE label = %(label)s",
        {"label": "secret-needle"},
        _QueryCancelled(),
    )
    repository, _session = _failing_repository(cancelled)
    request = PageRequest(
        REF, ("id",), filters=(ColumnFilter("label", FilterOp.EQUALS, "secret-needle"),)
    )
    assert "secret-needle" in str(cancelled)

    with caplog.at_level("WARNING", logger=LOGGER_NAME):
        page = repository.read_page(_detail(), request)

    assert page.refusal is Refusal.TIMED_OUT
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert record.name == LOGGER_NAME
    assert record.exc_info is None
    assert REF.qualified in record.getMessage()
    assert "57014" in record.getMessage()
    assert "_QueryCancelled" in record.getMessage()
    assert "secret-needle" not in caplog.text
    assert "secret-needle" not in page.detail


def test_a_refusal_the_user_caused_is_not_logged_as_a_fault(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A filter value that does not fit its column is the user's mistake and is shown
    to them; logging it as a warning would bury the real faults."""
    repository, _session = _failing_repository(_ConnectionLost())
    request = PageRequest(
        REF, ("id",), filters=(ColumnFilter("rank", FilterOp.EQUALS, "abc"),)
    )

    with caplog.at_level("DEBUG", logger=LOGGER_NAME):
        page = repository.read_page(_detail(), request)

    assert page.refusal is Refusal.BAD_VALUE
    assert caplog.records == []


def test_any_other_database_error_rolls_back_and_propagates() -> None:
    """Only a cancelled query is a refusal; a lost connection reaches the caller, which
    shows its own message, after the session has been made usable again."""
    lost = OperationalError("SELECT 1", {}, _ConnectionLost())
    repository, session = _failing_repository(lost)

    with pytest.raises(OperationalError):
        repository.read_page(_detail(), PageRequest(REF, ("id",)))

    assert session.rollbacks == 1


def test_a_refused_request_runs_no_statement() -> None:
    """A filter value that does not fit its column is refused before the database is
    asked anything, and the refusal does not repeat the value."""
    repository, session = _failing_repository(_ConnectionLost())
    request = PageRequest(
        REF, ("id",), filters=(ColumnFilter("rank", FilterOp.EQUALS, "abc"),)
    )

    page = repository.read_page(_detail(), request)

    assert page.refusal is Refusal.BAD_VALUE
    assert "abc" not in page.detail
    assert session.statements == 0


def test_exact_row_count_refuses_a_large_table() -> None:
    """Counting a table above the size limit would scan it, so it is a caller error and
    nothing is run."""
    repository, session = _failing_repository(_ConnectionLost())
    info = _info(size_bytes=SMALL_TABLE_BYTES + 1)

    with pytest.raises(ValueError, match="too large"):
        repository.exact_row_count(info)

    assert session.statements == 0


def _foreign(ref: TableRef) -> TableDetail:
    """A detail built by hand for a table outside the schemas the browser reads."""
    detail = _detail()
    return dataclasses.replace(detail, info=dataclasses.replace(detail.info, ref=ref))


_ENTRY_POINTS: dict[str, Callable[[TableBrowserRepository, TableRef], object]] = {
    "read_page": lambda repository, ref: repository.read_page(
        _foreign(ref), PageRequest(ref, ("id",))
    ),
    "latest_value": lambda repository, ref: repository.latest_value(
        _foreign(ref), "seen"
    ),
    "exact_row_count": lambda repository, ref: repository.exact_row_count(
        _foreign(ref).info
    ),
}


@pytest.mark.parametrize("method", list(_ENTRY_POINTS))
@pytest.mark.parametrize("schema", ["pg_catalog", "information_schema", "pg_toast"])
def test_a_table_outside_the_browsable_schemas_is_refused_before_any_sql(
    method: str, schema: str
) -> None:
    """The three methods that take a caller-built description do not trust its schema:
    the check runs before the transaction is even made read-only, so no statement is
    sent for a reference to ``pg_catalog`` or any other unlisted schema."""
    repository, session = _failing_repository(_ConnectionLost())

    with pytest.raises(UnknownTableError, match=schema):
        _ENTRY_POINTS[method](repository, TableRef(schema, "pg_class"))

    assert session.statements == 0
    assert session.rollbacks == 0


@pytest.mark.parametrize("method", list(_ENTRY_POINTS))
def test_the_langgraph_schema_is_still_browsable(method: str) -> None:
    """The check is the catalog's own list of schemas, so ``langgraph`` passes it and
    the statement is sent."""
    repository, session = _failing_repository(_ConnectionLost())

    with pytest.raises(_ConnectionLost):
        _ENTRY_POINTS[method](repository, TableRef("langgraph", "store"))

    assert session.statements == 1


def test_exact_row_count_counts_a_table_at_the_size_limit(
    attached_session: Session,
) -> None:
    """The limit is exclusive: a table of exactly ``SMALL_TABLE_BYTES`` is counted."""
    repository = TableBrowserRepository(attached_session)

    assert repository.exact_row_count(_info(size_bytes=SMALL_TABLE_BYTES)) == 4


def test_read_page_serves_a_page_and_trims_the_key_columns(
    attached_session: Session,
) -> None:
    """The statement also selects the sort column and the primary key so the cursor can
    be read, but the page carries only the columns that were asked for."""
    repository = TableBrowserRepository(attached_session)
    request = PageRequest(REF, ("label",), sort="rank", limit=2)

    first = repository.read_page(_detail(), request)

    assert first.refusal is None
    assert first.columns == ("label",)
    assert first.rows == (("gamma",), ("beta",))
    assert first.next_cursor == (20, 2)
    second = repository.read_page(
        _detail(),
        PageRequest(REF, ("label",), sort="rank", limit=2, after=first.next_cursor),
    )
    assert second.rows == (("delta",), ("alpha",))


def test_a_cursor_column_already_selected_is_not_selected_twice(
    attached_session: Session,
) -> None:
    repository = TableBrowserRepository(attached_session)
    request = PageRequest(REF, ("id", "rank", "label"), sort="rank", limit=3)

    page = repository.read_page(_detail(), request)

    assert page.columns == ("id", "rank", "label")
    assert page.rows[0] == (3, 10, "gamma")
    assert page.next_cursor == (20, 4)


def test_latest_value_ignores_null_dates(attached_session: Session) -> None:
    repository = TableBrowserRepository(attached_session)

    assert repository.latest_value(_detail(), "seen") == dt.date(2026, 4, 15)


def test_latest_value_of_an_all_null_column_is_none(attached_session: Session) -> None:
    attached_session.execute(text("UPDATE public.zz_rows SET seen = NULL"))
    repository = TableBrowserRepository(attached_session)

    assert repository.latest_value(_detail(), "seen") is None


def test_latest_value_of_an_unusable_column_is_none_without_a_statement() -> None:
    """Only a visible date or timestamp column is read: a number, a hidden column or an
    unindexed column of a large table answers ``None`` and the database is not asked."""
    session = _FailingSession(_ConnectionLost())
    small = TableBrowserRepository(cast(Session, session))
    large = TableBrowserRepository(cast(Session, session), large_rows=5)
    detail = _detail(
        extra_columns=(
            _column("seen_hidden", ColumnKind.DATE, hidden=True),
            _column("seen_late", ColumnKind.TIMESTAMP),
        )
    )

    assert small.latest_value(detail, "rank") is None
    assert small.latest_value(detail, "seen_hidden") is None
    assert large.latest_value(detail, "seen_late") is None
    assert session.statements == 0


def test_latest_value_of_an_unknown_column_is_an_error() -> None:
    repository, _ = _failing_repository(_ConnectionLost())

    with pytest.raises(UnknownColumnError):
        repository.latest_value(_detail(), "nope")


def test_instrument_labels_maps_ids_to_tickers(db_session: Session) -> None:
    exchange = get_or_create_exchange(db_session, "NASDAQ")
    apple = add_and_flush(
        db_session,
        Instrument(
            ticker="AAPL", short_name="AAPL", yfinance_ticker="AAPL", exchange=exchange
        ),
    )
    plain = add_and_flush(
        db_session, Instrument(ticker="XYZ", short_name="XYZ", exchange=exchange)
    )
    repository = TableBrowserRepository(db_session)

    labels = repository.instrument_labels([apple.id, plain.id, uuid.uuid4()])

    assert set(labels) == {apple.id, plain.id}
    assert labels[apple.id].ticker == "AAPL"
    assert labels[apple.id].yfinance_ticker == "AAPL"
    assert labels[plain.id].yfinance_ticker is None


def test_instrument_labels_of_no_ids_is_empty(db_session: Session) -> None:
    assert TableBrowserRepository(db_session).instrument_labels([]) == {}


def test_instrument_labels_refuses_more_ids_than_a_page(db_session: Session) -> None:
    """A page holds at most ``PAGE_SIZE`` rows, so more distinct ids than that is a
    caller error rather than a query that grows without bound; repeats are not counted."""
    repository = TableBrowserRepository(db_session)
    ids = [uuid.uuid4() for _ in range(PAGE_SIZE + 1)]

    with pytest.raises(ValueError, match="at most"):
        repository.instrument_labels(ids)
    assert repository.instrument_labels([ids[0]] * (PAGE_SIZE + 1)) == {}
