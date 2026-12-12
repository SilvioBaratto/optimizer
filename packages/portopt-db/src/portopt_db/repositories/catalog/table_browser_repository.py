"""The PostgreSQL reader behind the cockpit's table browser.

:class:`TableBrowserRepository` implements the
:class:`~portopt_db.table_browser.TableBrowserReader` port on one SQLAlchemy session. It
adds no SQL of its own beyond a few fixed statements (the transaction setup, ``max`` and
``count`` over a described table, the instrument labels): the catalog and the page
statements come from :mod:`~portopt_db.repositories.catalog.table_catalog` and
:mod:`~portopt_db.repositories.catalog.table_queries`, and the plan check from
:mod:`~portopt_db.repositories.catalog.table_gate`.

Two guards make the reader safe to point at the live database. Every public method opens
by making the transaction read-only and giving it a statement time limit, both local to
the transaction, so the server refuses a write and cancels a slow read whatever the
role may do. And a request is refused, never raised, when the user could have caused it:
a table, column or value the described table does not fit comes back as a
:class:`~portopt_db.table_browser.TablePage` with a ``Refusal``. What is a caller bug
(an unknown table or column name, a cursor of the wrong shape) is raised.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import sqlalchemy as sa
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.sql.base import Executable
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.expression import ClauseElement

from portopt_db.models.universe.universe import Instrument
from portopt_db.repositories.catalog.table_catalog import (
    BROWSABLE_SCHEMAS,
    describe_catalog,
    list_catalog,
)
from portopt_db.repositories.catalog.table_gate import (
    DEFAULT_COST_CEILING,
    plan_refusal,
)
from portopt_db.repositories.catalog.table_queries import (
    check_request,
    next_cursor,
    page_statement,
)
from portopt_db.table_browser import (
    LARGE_TABLE_ROWS,
    PAGE_SIZE,
    SMALL_TABLE_BYTES,
    STATEMENT_TIMEOUT_MS,
    ColumnInfo,
    ColumnKind,
    InstrumentLabel,
    PageRequest,
    Refusal,
    TableDetail,
    TableInfo,
    TablePage,
    TableRef,
    UnknownColumnError,
    UnknownTableError,
)

logger = logging.getLogger(__name__)

# SQLSTATE of ``query_canceled``, which is what the server raises when
# ``statement_timeout`` expires.
_QUERY_CANCELED = "57014"
_MS_PER_SECOND = 1_000
# PostgreSQL reads a ``statement_timeout`` of 0 as no limit at all.
_MIN_TIMEOUT_MS = 1

_DATE_TYPES: dict[ColumnKind, sa.types.TypeEngine[Any]] = {
    ColumnKind.DATE: sa.Date(),
    ColumnKind.TIMESTAMP: sa.DateTime(timezone=True),
}


class _ExplainJson(Executable, ClauseElement):
    """``EXPLAIN (FORMAT JSON)`` of a statement.

    Compiling the wrapper compiles the statement inside it, so the plan is asked for
    the very statement that would run, with the same bound parameters. The driver
    binds them client-side, which means the planner sees the real values.
    """

    inherit_cache = False

    def __init__(self, statement: sa.Select[Any]) -> None:
        self.statement = statement


@compiles(_ExplainJson, "postgresql")
def _compile_explain_json(
    element: _ExplainJson, compiler: SQLCompiler, **kw: Any
) -> str:
    return "EXPLAIN (FORMAT JSON) " + compiler.process(element.statement, **kw)


def _refused(request: PageRequest, refusal: Refusal, detail: str) -> TablePage:
    return TablePage(
        columns=request.columns,
        rows=(),
        next_cursor=None,
        refusal=refusal,
        detail=detail,
    )


def _with_cursor_columns(detail: TableDetail, request: PageRequest) -> PageRequest:
    """Add the sort column and the primary key to what a request selects.

    The cursor is read from the last row, so those cells must be fetched even when the
    caller did not choose them; they are appended after the chosen columns so the
    chosen ones keep their positions.
    """
    sort = () if request.sort is None else (request.sort,)
    missing = tuple(
        dict.fromkeys(
            name for name in (*sort, *detail.primary_key) if name not in request.columns
        )
    )
    if not missing:
        return request
    return dataclasses.replace(request, columns=(*request.columns, *missing))


def _column_named(detail: TableDetail, name: str) -> ColumnInfo:
    for column in detail.columns:
        if column.name == name:
            return column
    raise UnknownColumnError(f"{detail.info.ref.qualified} has no column {name!r}")


def _is_cancelled(error: DBAPIError) -> bool:
    return getattr(error.orig, "pgcode", None) == _QUERY_CANCELED


def _table_of(ref: TableRef) -> sa.TableClause:
    return sa.table(ref.name, schema=ref.schema)


def _require_browsable_schema(ref: TableRef) -> None:
    """Refuse a table outside the browsable schemas before any statement names it.

    The methods that take a ``TableInfo`` or ``TableDetail`` trust the caller to have
    got it from the listing, so this is what keeps a hand-built one from pointing the
    reader at ``pg_catalog`` or any other schema. The table name is not looked up
    again; it only ever reaches SQL as a quoted identifier.
    """
    if ref.schema not in BROWSABLE_SCHEMAS:
        raise UnknownTableError(
            f"{ref.qualified!r} is not in a schema the browser reads"
        )


class TableBrowserRepository:
    """Reads the database's tables for the cockpit without ever writing.

    The repository holds no state beyond its session and limits, so one instance serves
    a session for as long as the caller keeps it.
    """

    def __init__(
        self,
        session: Session,
        *,
        large_rows: int = LARGE_TABLE_ROWS,
        cost_ceiling: float = DEFAULT_COST_CEILING,
        timeout_ms: int = STATEMENT_TIMEOUT_MS,
    ) -> None:
        """Bind the reader to a session.

        Args:
            session: The session to read through. The reader makes the session's current
                transaction read-only; the caller owns its end.
            large_rows: The estimated row count above which a table counts as large. A
                table never analysed is judged by its size on disk instead.
            cost_ceiling: The largest planner cost a page read of a large table may have.
            timeout_ms: How long the server may spend on one statement before it cancels
                it.

        Raises:
            ValueError: If ``timeout_ms`` is below 1, since PostgreSQL reads 0 as no
                limit.
        """
        if timeout_ms < _MIN_TIMEOUT_MS:
            raise ValueError(f"timeout_ms must be at least {_MIN_TIMEOUT_MS}")
        self._session = session
        self._large_rows = large_rows
        self._cost_ceiling = cost_ceiling
        self._timeout_ms = timeout_ms

    def list_tables(self) -> list[TableInfo]:
        """List the browsable schemas' tables.

        Returns:
            One entry per table, grouped by domain group and then ordered by name.
        """
        with self._reading():
            return list_catalog(self._session)

    def describe_table(self, ref: TableRef) -> TableDetail:
        """Read a table's columns and keys.

        Args:
            ref: The table to describe.

        Returns:
            The table's detail.

        Raises:
            UnknownTableError: If ``ref`` is not in the listing.
        """
        with self._reading():
            return describe_catalog(self._session, ref)

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        """Read one page of a table.

        Args:
            detail: The detail of the table the user is looking at.
            request: The page to read.

        Returns:
            The page, with exactly ``request.columns`` and a cursor for the next page
            unless this one was short. A page with a ``Refusal`` and no rows when the
            request is not run: the table is not browsable, a column is not indexed on a
            large table or not sortable, the plan would scan, a value does not fit its
            column, or the statement limit cancelled the read.

        Raises:
            UnknownTableError: If the table is not in a browsable schema, before any
                statement runs, or the request names another table than ``detail``.
            UnknownColumnError: If the request names a column the table does not have.
            ValueError: If the request is malformed (no column, a limit out of range, a
                cursor of the wrong length).
            sqlalchemy.exc.DBAPIError: For a database failure other than the limit, such
                as a lost connection; the session has been rolled back.
        """
        _require_browsable_schema(detail.info.ref)
        with self._reading():
            large = self._is_large(detail.info)
            refusal = check_request(detail, request, large=large)
            if refusal is not None:
                return _refused(request, *refusal)
            try:
                return self._serve(detail, request, large=large)
            except DBAPIError as error:
                if not _is_cancelled(error):
                    raise
                self._session.rollback()
                self._log_cancelled(detail.info.ref, error)
                return _refused(request, Refusal.TIMED_OUT, self._timed_out_message())

    def latest_value(
        self, detail: TableDetail, column: str
    ) -> dt.date | dt.datetime | None:
        """Read the newest value of a date or timestamp column.

        Args:
            detail: The table's detail.
            column: The column to read.

        Returns:
            The column's newest non-empty value; ``None`` when the table is empty, every
            value is empty, or the column is not a visible date or timestamp (on a large
            table, one that an index leads), since reading it could scan the table.

        Raises:
            UnknownTableError: If the table is not in a browsable schema, before any
                statement runs.
            UnknownColumnError: If the table has no such column.
        """
        _require_browsable_schema(detail.info.ref)
        with self._reading():
            described = _column_named(detail, column)
            if not self._can_read_latest(detail.info, described):
                return None
            statement = sa.select(
                sa.func.max(sa.column(described.name, _DATE_TYPES[described.kind]))
            ).select_from(_table_of(detail.info.ref))
            newest: dt.date | dt.datetime | None = self._session.execute(
                statement
            ).scalar_one()
            return newest

    def exact_row_count(self, info: TableInfo) -> int:
        """Count a table's rows exactly.

        Args:
            info: The table to count, as listed.

        Returns:
            The number of rows.

        Raises:
            UnknownTableError: If the table is not in a browsable schema, before any
                statement runs.
            ValueError: If the table is larger than ``SMALL_TABLE_BYTES``, where the
                count would scan it.
        """
        _require_browsable_schema(info.ref)
        with self._reading():
            if info.size_bytes > SMALL_TABLE_BYTES:
                raise ValueError(f"{info.ref.qualified} is too large to count exactly")
            statement = sa.select(sa.func.count()).select_from(_table_of(info.ref))
            return int(self._session.execute(statement).scalar_one())

    def instrument_labels(
        self, ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, InstrumentLabel]:
        """Look up the tickers of instrument ids.

        Args:
            ids: The instrument ids found in one page's cells. Repeats count once.

        Returns:
            A label per id that exists; an id with no instrument is absent.

        Raises:
            ValueError: If there are more than ``PAGE_SIZE`` distinct ids.
        """
        with self._reading():
            wanted = tuple(dict.fromkeys(ids))
            if len(wanted) > PAGE_SIZE:
                raise ValueError(f"at most {PAGE_SIZE} instrument ids can be looked up")
            if not wanted:
                return {}
            rows = self._session.execute(
                sa.select(
                    Instrument.id, Instrument.ticker, Instrument.yfinance_ticker
                ).where(Instrument.id.in_(wanted))
            )
            return {
                row.id: InstrumentLabel(row.ticker, row.yfinance_ticker) for row in rows
            }

    @contextmanager
    def _reading(self) -> Iterator[None]:
        # A failed statement leaves the transaction aborted until it is rolled back, so
        # every database error is unwound here before it reaches the caller.
        try:
            self._begin_read()
            yield
        except DBAPIError:
            self._session.rollback()
            raise

    def _begin_read(self) -> None:
        # SQLite, which the unit tests use, has neither a read-only mode nor the setting.
        if self._session.get_bind().dialect.name != "postgresql":
            return
        self._session.execute(sa.text("SET TRANSACTION READ ONLY"))
        # ``set_config(..., true)`` is local to the transaction, so the limit cannot leak
        # to whatever else the caller does with the connection afterwards.
        self._session.execute(
            sa.text("SELECT set_config('statement_timeout', :ms, true)"),
            {"ms": str(self._timeout_ms)},
        )

    def _is_large(self, info: TableInfo) -> bool:
        # Same rule as ``TableInfo.is_large``, but with this reader's threshold so a test
        # can make a small table count as large without filling it with a million rows.
        if info.estimated_rows is None:
            return info.size_bytes > SMALL_TABLE_BYTES
        return info.estimated_rows > self._large_rows

    def _can_read_latest(self, info: TableInfo, column: ColumnInfo) -> bool:
        return (
            column.kind in _DATE_TYPES
            and not column.hidden
            and (column.indexed or not self._is_large(info))
        )

    def _log_cancelled(self, ref: TableRef, error: DBAPIError) -> None:
        # The driver error's text and the traceback carry the statement with its bound
        # values, which are what the user typed into a filter, so only its class is kept.
        logger.warning(
            "table read stopped by the statement limit: table=%s sqlstate=%s "
            "driver_error=%s limit_ms=%d",
            ref.qualified,
            _QUERY_CANCELED,
            type(error.orig).__name__,
            self._timeout_ms,
        )

    def _timed_out_message(self) -> str:
        return (
            f"The database stopped the read after "
            f"{self._timeout_ms / _MS_PER_SECOND:g} s. "
            "Filter or sort on an indexed column to read less."
        )

    def _serve(
        self, detail: TableDetail, request: PageRequest, *, large: bool
    ) -> TablePage:
        widened = _with_cursor_columns(detail, request)
        statement = page_statement(detail, widened)
        if large:
            reason = self._gate(detail, statement)
            if reason is not None:
                return _refused(request, Refusal.WOULD_SCAN, reason)
        return self._run_page(detail, request, widened, statement)

    def _gate(self, detail: TableDetail, statement: sa.Select[Any]) -> str | None:
        plan = self._session.execute(_ExplainJson(statement)).scalar_one()
        return plan_refusal(plan, detail.info.ref.name, cost_ceiling=self._cost_ceiling)

    def _run_page(
        self,
        detail: TableDetail,
        request: PageRequest,
        widened: PageRequest,
        statement: sa.Select[Any],
    ) -> TablePage:
        fetched = [tuple(row) for row in self._session.execute(statement)]
        chosen = len(request.columns)
        return TablePage(
            columns=request.columns,
            rows=tuple(row[:chosen] for row in fetched),
            next_cursor=next_cursor(detail, widened, fetched),
        )


__all__ = ["TableBrowserRepository"]
