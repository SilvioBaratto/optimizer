"""Tests for ``portopt_db.table_browser``, the read port of the cockpit's table browser.

The module is the contract the repository, ``fund.observe`` and the cockpit views share,
so the tests pin what they rely on: the size thresholds, which operators a column may be
filtered with, and that the port imports nothing outside the standard library.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import subprocess
import sys
import uuid
from collections.abc import Sequence

import pytest

from portopt_db import table_browser
from portopt_db.table_browser import (
    CHART_ROW_LIMIT,
    EXPORT_ROW_CAP,
    LARGE_TABLE_ROWS,
    PAGE_SIZE,
    SMALL_TABLE_BYTES,
    STATEMENT_TIMEOUT_MS,
    ColumnFilter,
    ColumnKind,
    FilterOp,
    InstrumentLabel,
    PageRequest,
    SortDirection,
    TableBrowserReader,
    TableDetail,
    TableInfo,
    TablePage,
    TableRef,
    operators_for,
)

_COMPARISONS = (
    FilterOp.EQUALS,
    FilterOp.LESS,
    FilterOp.LESS_EQUAL,
    FilterOp.GREATER,
    FilterOp.GREATER_EQUAL,
)
_EQUALITY = (FilterOp.EQUALS, FilterOp.IS_NULL)


def _info(*, estimated_rows: int | None, size_bytes: int = 0) -> TableInfo:
    return TableInfo(
        ref=TableRef("public", "price_history"),
        group="Prices and FX",
        description="daily bars",
        estimated_rows=estimated_rows,
        size_bytes=size_bytes,
        mapped=True,
        browsable=True,
        reason=None,
    )


def test_the_thresholds_and_limits_have_the_agreed_values() -> None:
    """Validates the constants: the cockpit, the repository and the export agree on
    one set of limits."""
    assert LARGE_TABLE_ROWS == 1_000_000
    assert SMALL_TABLE_BYTES == 50 * 1024 * 1024
    assert PAGE_SIZE == 50
    assert CHART_ROW_LIMIT == 5_000
    assert EXPORT_ROW_CAP == 100_000
    assert STATEMENT_TIMEOUT_MS == 5_000


def test_operators_on_a_large_table_are_equality_and_range_only() -> None:
    """Validates operators_for: on a large table only the operators a btree index
    serves are offered, so no kind gets a free text match."""
    ranged = (*_COMPARISONS, FilterOp.IS_NULL)
    assert operators_for(ColumnKind.NUMBER, large=True) == ranged
    assert operators_for(ColumnKind.DATE, large=True) == ranged
    assert operators_for(ColumnKind.TIMESTAMP, large=True) == ranged
    assert operators_for(ColumnKind.TEXT, large=True) == _EQUALITY
    for kind in (ColumnKind.JSON, ColumnKind.BINARY, ColumnKind.OTHER):
        assert operators_for(kind, large=True) == ()
    for kind in ColumnKind:
        offered = operators_for(kind, large=True)
        assert FilterOp.CONTAINS not in offered
        assert FilterOp.PREFIX not in offered


def test_operators_on_a_small_table_add_text_matching() -> None:
    """Validates operators_for: a small table lets a text column be matched by prefix
    or substring, and the other kinds keep the large-table set."""
    text_operators = operators_for(ColumnKind.TEXT, large=False)
    assert FilterOp.PREFIX in text_operators
    assert FilterOp.CONTAINS in text_operators
    assert FilterOp.EQUALS in text_operators
    assert FilterOp.IS_NULL in text_operators
    assert operators_for(ColumnKind.UUID, large=False) == _EQUALITY
    assert operators_for(ColumnKind.BOOLEAN, large=False) == _EQUALITY
    for kind in ColumnKind:
        if kind is not ColumnKind.TEXT:
            assert operators_for(kind, large=False) == operators_for(kind, large=True)


@pytest.mark.parametrize("large", [True, False])
@pytest.mark.parametrize("kind", list(ColumnKind))
def test_every_kind_has_an_answer_for_both_table_sizes(
    kind: ColumnKind, large: bool
) -> None:
    """Validates operators_for: a kind added to the enum without an operator row
    fails here, not with a KeyError in the cockpit."""
    assert isinstance(operators_for(kind, large=large), tuple)


def test_is_large_uses_rows_then_size() -> None:
    """Validates TableInfo.is_large: the row estimate decides when there is one, and
    the size on disk decides only for a table that was never analysed."""
    assert _info(estimated_rows=1_000_001).is_large
    assert not _info(estimated_rows=1_000_000).is_large
    assert not _info(estimated_rows=10, size_bytes=SMALL_TABLE_BYTES * 10).is_large
    assert _info(estimated_rows=None, size_bytes=SMALL_TABLE_BYTES + 1).is_large
    assert not _info(estimated_rows=None, size_bytes=SMALL_TABLE_BYTES).is_large


def test_qualified_name_joins_schema_and_table() -> None:
    """Validates TableRef.qualified: the schema and the name, dot-joined."""
    assert TableRef("public", "price_history").qualified == "public.price_history"
    assert TableRef("langgraph", "store").qualified == "langgraph.store"


def test_a_page_request_defaults_to_the_first_ascending_page() -> None:
    """Validates PageRequest: a request that names only a table and columns asks for
    one page, from the start, in ascending order."""
    request = PageRequest(TableRef("public", "instruments"), ("id", "ticker"))

    assert request.filters == ()
    assert request.sort is None
    assert request.direction is SortDirection.ASC
    assert request.after is None
    assert request.limit == PAGE_SIZE


def test_a_page_carries_no_refusal_by_default() -> None:
    """Validates TablePage: a served page has no refusal and no detail text."""
    page = TablePage(columns=("id",), rows=((1,),), next_cursor=None)

    assert page.refusal is None
    assert page.detail == ""


def test_a_default_table_detail_is_not_daily() -> None:
    """Validates TableDetail.daily: a detail built without the flag does not claim the
    table gains a row every trading day, so a stale marker is opt-in."""
    detail = TableDetail(
        info=_info(estimated_rows=1),
        columns=(),
        primary_key=(),
        unique_keys=(),
        date_column=None,
        instrument_column=None,
    )

    assert detail.daily is False


def test_the_value_types_are_frozen() -> None:
    """Validates the value types: they cross threads between the reader and the
    cockpit, so none of them can be changed after it is built."""
    frozen: tuple[object, ...] = (
        TableRef("public", "t"),
        ColumnFilter("a", FilterOp.EQUALS, "1"),
        InstrumentLabel("AAPL", None),
        PageRequest(TableRef("public", "t"), ("a",)),
        TablePage(columns=(), rows=(), next_cursor=None),
        _info(estimated_rows=1),
    )
    for value in frozen:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, "zz_new_field", 1)  # noqa: B010


class _ReaderStub:
    def list_tables(self) -> list[TableInfo]:
        return []

    def describe_table(self, ref: TableRef) -> TableDetail:
        raise NotImplementedError

    def read_page(self, detail: TableDetail, request: PageRequest) -> TablePage:
        raise NotImplementedError

    def latest_value(
        self, detail: TableDetail, column: str
    ) -> dt.date | dt.datetime | None:
        return None

    def exact_row_count(self, info: TableInfo) -> int:
        return 0

    def instrument_labels(
        self, ids: Sequence[uuid.UUID]
    ) -> dict[uuid.UUID, InstrumentLabel]:
        return {}


def test_the_reader_port_is_a_runtime_checkable_protocol() -> None:
    """Validates TableBrowserReader: a class with the six operations satisfies it
    without inheriting, so the fund fakes need no import of a repository."""
    assert isinstance(_ReaderStub(), TableBrowserReader)
    assert not isinstance(object(), TableBrowserReader)


def test_the_port_module_imports_only_the_standard_library() -> None:
    """Validates portopt_db.table_browser: importing it loads no module outside the
    standard library and ``portopt_db`` itself, so the cockpit can type against the
    port without SQLAlchemy."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import portopt_db.table_browser\n"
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
    """Validates portopt_db.table_browser.__all__: every public name the module
    defines is exported, in sorted order, and nothing else is."""
    defined_here = {
        name
        for name, member in vars(table_browser).items()
        if not name.startswith("_")
        and (
            (name.isupper() and isinstance(member, int))
            or getattr(member, "__module__", None) == table_browser.__name__
        )
    }

    # The order ruff's RUF022 enforces: constants first, then classes and functions.
    assert table_browser.__all__ == sorted(
        defined_here, key=lambda name: (not name.isupper(), name)
    )
