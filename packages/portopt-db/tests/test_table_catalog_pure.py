"""Tests for the pure helpers of ``portopt_db.repositories.catalog.table_catalog``.

The catalog reader maps PostgreSQL's own spelling of a type and its planner estimate
onto the browser's vocabulary; both mappings are plain functions, so they are checked
here without a database.
"""

from __future__ import annotations

import pytest

from portopt_db.repositories.catalog.table_catalog import (
    estimate_from,
    kind_for_type,
)
from portopt_db.table_browser import ColumnKind


@pytest.mark.parametrize(
    ("type_name", "expected"),
    [
        ("uuid", ColumnKind.UUID),
        ("integer", ColumnKind.NUMBER),
        ("smallint", ColumnKind.NUMBER),
        ("bigint", ColumnKind.NUMBER),
        ("double precision", ColumnKind.NUMBER),
        ("real", ColumnKind.NUMBER),
        ("numeric", ColumnKind.NUMBER),
        ("numeric(12,4)", ColumnKind.NUMBER),
        ("date", ColumnKind.DATE),
        ("timestamp with time zone", ColumnKind.TIMESTAMP),
        ("timestamp without time zone", ColumnKind.TIMESTAMP),
        ("timestamp(3) with time zone", ColumnKind.TIMESTAMP),
        ("boolean", ColumnKind.BOOLEAN),
        ("json", ColumnKind.JSON),
        ("jsonb", ColumnKind.JSON),
        ("bytea", ColumnKind.BINARY),
        ("character varying(32)", ColumnKind.TEXT),
        ("character varying", ColumnKind.TEXT),
        ("character(2)", ColumnKind.TEXT),
        ("text", ColumnKind.TEXT),
        ("interval", ColumnKind.OTHER),
        ("time without time zone", ColumnKind.OTHER),
        ("integer[]", ColumnKind.OTHER),
        ("numeric(12,4)[]", ColumnKind.OTHER),
        ("tsvector", ColumnKind.OTHER),
        ("assetclass", ColumnKind.OTHER),
        ("", ColumnKind.OTHER),
    ],
)
def test_kind_for_type_maps_catalog_names(type_name: str, expected: ColumnKind) -> None:
    """Validates kind_for_type: ``format_type`` spellings, with or without a length or
    precision, land on the browser's kinds, and anything it does not know (arrays,
    intervals, enums) is ``OTHER`` instead of being guessed."""
    assert kind_for_type(type_name) is expected


def test_estimate_from_minus_one_is_unknown() -> None:
    """Validates estimate_from: PostgreSQL's ``-1`` for a table never analysed becomes
    ``None``, so the cockpit never shows ``-1 rows``."""
    assert estimate_from(-1.0) is None
    assert estimate_from(-0.5) is None


def test_estimate_from_keeps_a_real_estimate() -> None:
    """Validates estimate_from: zero is a real estimate (an analysed empty table), and
    the float the catalog stores is shown as a whole number of rows."""
    assert estimate_from(0.0) == 0
    assert estimate_from(33_012_345.0) == 33_012_345
    assert estimate_from(1_234.9) == 1_234
