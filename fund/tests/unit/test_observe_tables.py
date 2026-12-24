"""Tests for the ``observe.table_*`` reads that feed the cockpit's table browser.

Each read opens a ``TableBrowserReader`` through ``fund.readers`` and passes the call
through, so the tests replace that factory with an in-memory reader. The instrument
lookup goes through the price port and runs against the SQLite test database.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
import textwrap
import uuid
from typing import Any

import pytest
from _table_fakes import (
    FakeTable,
    FakeTableReader,
    make_table,
    price_history_table,
)
from portopt_db.models import Exchange, Instrument
from portopt_db.table_browser import (
    SMALL_TABLE_BYTES,
    ColumnKind,
    InstrumentLabel,
    PageRequest,
    Refusal,
)
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from fund import observe, readers

_SESSION_DAY = dt.date(2026, 12, 11)
_SIX_DAYS_BEHIND = dt.date(2026, 12, 5)
_FIVE_DAYS_BEHIND = dt.date(2026, 12, 6)
_THIRTY_DAYS_BEHIND = dt.date(2026, 11, 11)
_SOME_SESSION = object()
_FIRST_ID = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000001")
_SECOND_ID = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000002")

_BARS = [("id", ColumnKind.UUID), ("day", ColumnKind.DATE)]


def _use_reader(monkeypatch: pytest.MonkeyPatch, reader: FakeTableReader) -> list[Any]:
    """Make ``fund.readers`` hand out ``reader``; return the sessions it was given."""
    sessions: list[Any] = []

    def factory(session: Any) -> FakeTableReader:
        sessions.append(session)
        return reader

    monkeypatch.setattr(readers, "table_browser_reader", factory)
    return sessions


def _dated_table(
    latest: dt.date, *, daily: bool, estimated_rows: int | None = 10
) -> FakeTable:
    return make_table(
        "public",
        "fx_rates",
        _BARS,
        [(_FIRST_ID, latest)],
        primary_key=("id",),
        indexed=("day",),
        date_column="day",
        daily=daily,
        estimated_rows=estimated_rows,
    )


def _tables(*tables: FakeTable) -> FakeTableReader:
    return FakeTableReader(tables)


def test_table_list_returns_the_readers_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    reader = _tables(
        _dated_table(_SIX_DAYS_BEHIND, daily=True),
        make_table(
            "langgraph", "store", [("key", ColumnKind.TEXT)], [], primary_key=("key",)
        ),
    )
    sessions = _use_reader(monkeypatch, reader)

    listed = observe.table_list(_SOME_SESSION)

    assert [info.ref.qualified for info in listed] == [
        "public.fx_rates",
        "langgraph.store",
    ]
    assert sessions == [_SOME_SESSION]


def test_table_detail_describes_the_table_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table))

    assert observe.table_detail(_SOME_SESSION, table.detail.info.ref) == table.detail


def test_table_page_passes_detail_and_request_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(
        "public",
        "things",
        [("id", ColumnKind.NUMBER), ("label", ColumnKind.TEXT)],
        [(1, "one"), (2, "two"), (3, "three")],
        primary_key=("id",),
    )
    reader = _tables(table)
    _use_reader(monkeypatch, reader)
    request = PageRequest(table=table.detail.info.ref, columns=("label",), limit=2)

    page = observe.table_page(_SOME_SESSION, table.detail, request)

    assert reader.calls == [("read_page", (table.detail, request))]
    assert page.rows == (("one",), ("two",))
    assert page.next_cursor == (2,)


def test_a_timeout_comes_back_as_a_refused_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True)
    reader = FakeTableReader([table], refusal=(Refusal.TIMED_OUT, "Stopped."))
    _use_reader(monkeypatch, reader)
    request = PageRequest(table=table.detail.info.ref, columns=("day",))

    page = observe.table_page(_SOME_SESSION, table.detail, request)

    assert page.refusal is Refusal.TIMED_OUT
    assert page.rows == ()


def test_a_database_error_reaches_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True)
    lost = OperationalError("SELECT 1", {}, Exception("connection lost"))
    _use_reader(monkeypatch, FakeTableReader([table], error=lost))
    request = PageRequest(table=table.detail.info.ref, columns=("day",))

    with pytest.raises(OperationalError):
        observe.table_page(_SOME_SESSION, table.detail, request)
    with pytest.raises(OperationalError):
        observe.table_as_of(_SOME_SESSION, table.detail)


def test_row_count_is_none_when_the_estimate_is_known(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True, estimated_rows=5)
    reader = _tables(table)
    _use_reader(monkeypatch, reader)

    assert observe.table_row_count(_SOME_SESSION, table.detail.info) is None
    assert reader.calls == []


def test_row_count_is_exact_for_a_small_unestimated_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True, estimated_rows=None)
    reader = _tables(table)
    _use_reader(monkeypatch, reader)

    assert observe.table_row_count(_SOME_SESSION, table.detail.info) == 1
    assert [name for name, _ in reader.calls] == ["exact_row_count"]


def test_row_count_is_none_for_a_large_unestimated_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(
        "public",
        "big",
        _BARS,
        [],
        primary_key=("id",),
        estimated_rows=None,
        size_bytes=SMALL_TABLE_BYTES + 1,
    )
    reader = _tables(table)
    _use_reader(monkeypatch, reader)

    assert observe.table_row_count(_SOME_SESSION, table.detail.info) is None
    assert reader.calls == []


def test_instrument_labels_pass_the_ids_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label = InstrumentLabel("AAPL", "AAPL")
    reader = FakeTableReader(labels={_FIRST_ID: label})
    _use_reader(monkeypatch, reader)

    found = observe.table_instrument_labels(_SOME_SESSION, [_FIRST_ID, _SECOND_ID])

    assert found == {_FIRST_ID: label}
    assert reader.calls == [("instrument_labels", ((_FIRST_ID, _SECOND_ID),))]


def test_as_of_flags_a_daily_table_six_days_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_SIX_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table, price_history_table(_SESSION_DAY)))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of == observe.TableAsOf(
        latest=_SIX_DAYS_BEHIND, session_date=_SESSION_DAY, stale=True
    )


def test_as_of_does_not_flag_five_days(monkeypatch: pytest.MonkeyPatch) -> None:
    table = _dated_table(_FIVE_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table, price_history_table(_SESSION_DAY)))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of.latest == _FIVE_DAYS_BEHIND
    assert as_of.stale is False


def test_as_of_never_flags_a_table_that_is_not_daily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_THIRTY_DAYS_BEHIND, daily=False)
    _use_reader(monkeypatch, _tables(table, price_history_table(_SESSION_DAY)))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of.latest == _THIRTY_DAYS_BEHIND
    assert as_of.stale is False


def test_as_of_without_a_date_column_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(
        "public",
        "plain",
        [("id", ColumnKind.UUID)],
        [(_FIRST_ID,)],
        primary_key=("id",),
    )
    reader = _tables(table, price_history_table(_SESSION_DAY))
    _use_reader(monkeypatch, reader)

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of == observe.TableAsOf(latest=None, session_date=None, stale=False)
    assert reader.calls == []


def test_as_of_is_unflagged_when_the_price_table_has_no_bars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_THIRTY_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table, price_history_table(None)))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of.latest == _THIRTY_DAYS_BEHIND
    assert as_of.session_date is None
    assert as_of.stale is False


def test_as_of_is_unflagged_when_the_price_table_is_not_listed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _dated_table(_THIRTY_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of.latest == _THIRTY_DAYS_BEHIND
    assert as_of.session_date is None
    assert as_of.stale is False


def test_a_missing_price_table_is_logged_not_swallowed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the price table no table can be flagged stale, which the screen cannot
    show, so the operator is told in the log."""
    table = _dated_table(_THIRTY_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table))

    with caplog.at_level("WARNING", logger="fund.observe"):
        observe.table_as_of(_SOME_SESSION, table.detail)

    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert record.name == "fund.observe"
    assert "public.price_history" in record.getMessage()
    assert "not listed" in record.getMessage()


def test_a_listed_price_table_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    table = _dated_table(_THIRTY_DAYS_BEHIND, daily=True)
    _use_reader(monkeypatch, _tables(table, price_history_table(_SESSION_DAY)))

    with caplog.at_level("DEBUG", logger="fund.observe"):
        observe.table_as_of(_SOME_SESSION, table.detail)

    assert caplog.records == []


def test_as_of_reads_a_timestamp_column_as_its_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = make_table(
        "public",
        "journal",
        [("id", ColumnKind.UUID), ("at", ColumnKind.TIMESTAMP)],
        [(_FIRST_ID, dt.datetime(2026, 12, 5, 23, 30))],
        primary_key=("id",),
        indexed=("at",),
        date_column="at",
        daily=True,
    )
    _use_reader(monkeypatch, _tables(table, price_history_table(_SESSION_DAY)))

    as_of = observe.table_as_of(_SOME_SESSION, table.detail)

    assert as_of.latest == _SIX_DAYS_BEHIND
    assert as_of.stale is True


def _listing(db_session: Session, symbol: str) -> Instrument:
    exchange = Exchange(name=f"EX-{symbol}-{uuid.uuid4().hex[:6]}")
    db_session.add(exchange)
    db_session.flush()
    instrument = Instrument(
        ticker=symbol,
        short_name=symbol,
        name=symbol,
        exchange=exchange,
        yfinance_ticker=symbol,
    )
    db_session.add(instrument)
    db_session.flush()
    return instrument


def test_instrument_id_for_an_unknown_symbol_is_none(db_session: Session) -> None:
    assert observe.table_instrument_id(db_session, "NOPE") is None


def test_instrument_id_is_the_listings_id(db_session: Session) -> None:
    instrument = _listing(db_session, "AAPL")

    assert observe.table_instrument_id(db_session, "AAPL") == instrument.id


def _loaded_modules_after(statement: str) -> set[str]:
    code = textwrap.dedent(
        f"""
        import sys
        {statement}
        print("\\n".join(sorted(sys.modules)))
        """
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(result.stdout.split())


def test_importing_observe_does_not_load_the_catalog_repository() -> None:
    loaded = _loaded_modules_after("import fund.observe")

    assert not any(
        name.startswith("portopt_db.repositories.catalog") for name in loaded
    )


def test_importing_readers_does_not_load_the_catalog_repository() -> None:
    loaded = _loaded_modules_after("import fund.readers")

    assert not any(
        name.startswith("portopt_db.repositories.catalog") for name in loaded
    )


def test_the_table_reader_factory_returns_the_catalog_repository(
    db_session: Session,
) -> None:
    from portopt_db.repositories.catalog.table_browser_repository import (
        TableBrowserRepository,
    )

    reader = readers.table_browser_reader(db_session)

    assert isinstance(reader, TableBrowserRepository)
    assert "table_browser_reader" in readers.__all__
