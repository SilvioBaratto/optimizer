"""Introspection of the PostgreSQL catalog for the table browser.

The browser lists the tables of the ``public`` and ``langgraph`` schemas and describes one
at a time: its columns, its keys and which columns an index leads. Everything comes from
``pg_class``, ``pg_attribute`` and ``pg_index`` through fixed SQL with bound parameters, so
a table name is only ever compared with the catalog, never written into a statement. The
curated parts (group, description, hidden columns) come from
:mod:`portopt_db.table_notes`.

A column counts as *indexed* only when it leads a valid, non-partial, plain btree index:
that is the one case where a filter or a sort on it is served without reading the table.
A table is *browsable* only when it has a primary key, because pages are keyed on it. A
table whose only key is a unique index is described with that key but not offered for
browsing: the statement builders order and continue by the primary key.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.orm import Session

from portopt_db.table_browser import (
    ColumnInfo,
    ColumnKind,
    TableDetail,
    TableInfo,
    TableRef,
    UnknownTableError,
)
from portopt_db.table_notes import (
    TABLE_GROUPS,
    TABLE_NOTES,
    TableNote,
    is_hidden,
    note_for,
)

BROWSABLE_SCHEMAS: tuple[str, ...] = ("public", "langgraph")

_NO_KEY_REASON = "it has no primary key to page by"

_TABLES_SQL = sa.text(
    """
    SELECT n.nspname AS schema_name,
           c.relname AS table_name,
           c.reltuples::float8 AS reltuples,
           pg_total_relation_size(c.oid) AS size_bytes
    FROM pg_class c
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relkind IN ('r', 'p')
      AND n.nspname IN :schemas
    """
).bindparams(sa.bindparam("schemas", expanding=True))

_COLUMNS_SQL = sa.text(
    """
    SELECT a.attname::text AS column_name,
           format_type(a.atttypid, a.atttypmod) AS type_name,
           NOT a.attnotnull AS nullable
    FROM pg_attribute a
    JOIN pg_class c ON c.oid = a.attrelid
    JOIN pg_namespace n ON n.oid = c.relnamespace
    WHERE n.nspname = :schema
      AND c.relname = :name
      AND a.attnum > 0
      AND NOT a.attisdropped
    ORDER BY a.attnum
    """
)

# Indexes that cannot back a filter or a key are dropped here, in one place: an invalid
# index is ignored by the planner, a partial one covers only some rows, and an expression
# index is not a plain column. INCLUDE columns follow the key columns in ``indkey``, so
# only the first ``indnkeyatts`` positions are the index's key. Unique indexes are always
# btree, which is why ``is_btree`` matters only for the ``indexed`` flag.
_INDEXES_SQL = sa.text(
    """
    SELECT n.nspname AS schema_name,
           t.relname AS table_name,
           i.indisprimary AS is_primary,
           i.indisunique AS is_unique,
           am.amname = 'btree' AS is_btree,
           array_agg(a.attname::text ORDER BY k.position) AS key_columns
    FROM pg_index i
    JOIN pg_class t ON t.oid = i.indrelid
    JOIN pg_namespace n ON n.oid = t.relnamespace
    JOIN pg_class ic ON ic.oid = i.indexrelid
    JOIN pg_am am ON am.oid = ic.relam
    CROSS JOIN LATERAL unnest(i.indkey::int2[]) WITH ORDINALITY AS k(attnum, position)
    JOIN pg_attribute a ON a.attrelid = t.oid AND a.attnum = k.attnum
    WHERE n.nspname IN :schemas
      AND t.relkind IN ('r', 'p')
      AND i.indisvalid
      AND i.indpred IS NULL
      AND i.indexprs IS NULL
      AND k.position <= i.indnkeyatts
    GROUP BY n.nspname, t.relname, i.indexrelid, ic.relname,
             i.indisprimary, i.indisunique, am.amname
    ORDER BY n.nspname, t.relname, i.indisprimary DESC, ic.relname
    """
).bindparams(sa.bindparam("schemas", expanding=True))

_TYPE_MODIFIER = re.compile(r"\([^)]*\)")

_KIND_BY_TYPE: dict[str, ColumnKind] = {
    "uuid": ColumnKind.UUID,
    "smallint": ColumnKind.NUMBER,
    "integer": ColumnKind.NUMBER,
    "bigint": ColumnKind.NUMBER,
    "numeric": ColumnKind.NUMBER,
    "real": ColumnKind.NUMBER,
    "double precision": ColumnKind.NUMBER,
    "date": ColumnKind.DATE,
    "timestamp without time zone": ColumnKind.TIMESTAMP,
    "timestamp with time zone": ColumnKind.TIMESTAMP,
    "boolean": ColumnKind.BOOLEAN,
    "json": ColumnKind.JSON,
    "jsonb": ColumnKind.JSON,
    "bytea": ColumnKind.BINARY,
    "text": ColumnKind.TEXT,
    "character varying": ColumnKind.TEXT,
    "character": ColumnKind.TEXT,
}

_GROUP_RANK = {group: rank for rank, group in enumerate(TABLE_GROUPS)}


@dataclass(frozen=True)
class _TableRow:
    ref: TableRef
    reltuples: float
    size_bytes: int


@dataclass(frozen=True)
class _IndexRow:
    primary: bool
    unique: bool
    btree: bool
    key_columns: tuple[str, ...]


@dataclass(frozen=True)
class _ColumnRow:
    name: str
    type_name: str
    nullable: bool


def kind_for_type(type_name: str) -> ColumnKind:
    """Classify a PostgreSQL type the way the browser treats its values.

    Args:
        type_name: The type as ``format_type`` spells it, with or without a length,
            precision or fractional-seconds modifier (``numeric(12,4)``,
            ``timestamp(3) with time zone``).

    Returns:
        The column kind. Arrays, enums, intervals and every other type the browser has
        no filter for are :attr:`ColumnKind.OTHER`, never guessed.
    """
    return _KIND_BY_TYPE.get(_TYPE_MODIFIER.sub("", type_name), ColumnKind.OTHER)


def estimate_from(reltuples: float) -> int | None:
    """Turn ``pg_class.reltuples`` into the row estimate the cockpit shows.

    Args:
        reltuples: The planner's row count. PostgreSQL stores ``-1`` for a table that
            was never vacuumed or analysed.

    Returns:
        The estimate as a whole number, or ``None`` when there is none.
    """
    if reltuples < 0:
        return None
    return int(reltuples)


def list_catalog(session: Session) -> list[TableInfo]:
    """List the tables the browser can show.

    Args:
        session: A session on the database to read. The caller owns the transaction and
            its read-only setting.

    Returns:
        One entry per ordinary or partitioned table of the ``public`` and ``langgraph``
        schemas, in the domain order of the groups and then by name. A table without a
        curated note is listed under ``Unmapped``.
    """
    return _listing(session)[0]


def describe_catalog(session: Session, ref: TableRef) -> TableDetail:
    """Describe one table's columns and keys.

    Args:
        session: A session on the database to read. The caller owns the transaction and
            its read-only setting.
        ref: The table to describe. It reaches SQL only as a bound value, and only after
            it matches the listing.

    Returns:
        The table's list entry with its columns in table order, its primary key and
        unique keys in key order, and the date, instrument and daily markers from the
        table notes.

    Raises:
        UnknownTableError: If ``ref`` is not in the listing.
    """
    infos, indexes = _listing(session)
    info = next((entry for entry in infos if entry.ref == ref), None)
    if info is None:
        raise UnknownTableError(f"{ref.qualified!r} is not a table the browser lists")
    table_indexes = indexes.get(ref, [])
    note = note_for(ref.schema, ref.name)
    primary_key = _primary_key(table_indexes)
    leading = _leading_columns(table_indexes)
    columns = tuple(
        _column_info(row, note, primary_key, leading)
        for row in _column_rows(session, ref)
    )
    return TableDetail(
        info=info,
        columns=columns,
        primary_key=primary_key,
        unique_keys=_unique_keys(table_indexes),
        date_column=note.date_column,
        instrument_column=note.instrument_column,
        daily=note.daily,
    )


def _listing(
    session: Session,
) -> tuple[list[TableInfo], dict[TableRef, list[_IndexRow]]]:
    # One index read serves both the list (is there a key) and the description (which
    # key), so a describe never sees a table the list would not have shown.
    indexes = _index_rows(session)
    infos = [_table_info(row, indexes.get(row.ref, [])) for row in _table_rows(session)]
    return sorted(infos, key=_list_order), indexes


def _list_order(info: TableInfo) -> tuple[int, str, str]:
    rank = _GROUP_RANK.get(info.group, len(TABLE_GROUPS))
    return (rank, info.ref.name, info.ref.schema)


def _table_info(row: _TableRow, indexes: list[_IndexRow]) -> TableInfo:
    note = note_for(row.ref.schema, row.ref.name)
    keyed = any(index.primary for index in indexes)
    return TableInfo(
        ref=row.ref,
        group=note.group,
        description=note.description,
        estimated_rows=estimate_from(row.reltuples),
        size_bytes=row.size_bytes,
        mapped=row.ref.qualified in TABLE_NOTES,
        browsable=keyed,
        reason=None if keyed else _NO_KEY_REASON,
    )


def _column_info(
    row: _ColumnRow,
    note: TableNote,
    primary_key: tuple[str, ...],
    leading: frozenset[str],
) -> ColumnInfo:
    kind = kind_for_type(row.type_name)
    return ColumnInfo(
        name=row.name,
        type_name=row.type_name,
        kind=kind,
        nullable=row.nullable,
        indexed=row.name in leading,
        in_primary_key=row.name in primary_key,
        hidden=is_hidden(note, row.name, kind),
    )


def _primary_key(indexes: list[_IndexRow]) -> tuple[str, ...]:
    return next((index.key_columns for index in indexes if index.primary), ())


def _unique_keys(indexes: list[_IndexRow]) -> tuple[tuple[str, ...], ...]:
    # Two unique indexes over the same columns are one key to the caller.
    return tuple(dict.fromkeys(index.key_columns for index in indexes if index.unique))


def _leading_columns(indexes: list[_IndexRow]) -> frozenset[str]:
    return frozenset(index.key_columns[0] for index in indexes if index.btree)


def _table_rows(session: Session) -> list[_TableRow]:
    result = session.execute(_TABLES_SQL, {"schemas": list(BROWSABLE_SCHEMAS)})
    return [
        _TableRow(
            ref=TableRef(row.schema_name, row.table_name),
            reltuples=float(row.reltuples),
            size_bytes=int(row.size_bytes),
        )
        for row in result
    ]


def _column_rows(session: Session, ref: TableRef) -> list[_ColumnRow]:
    result = session.execute(_COLUMNS_SQL, {"schema": ref.schema, "name": ref.name})
    return [
        _ColumnRow(
            name=row.column_name,
            type_name=row.type_name,
            nullable=bool(row.nullable),
        )
        for row in result
    ]


def _index_rows(session: Session) -> dict[TableRef, list[_IndexRow]]:
    result = session.execute(_INDEXES_SQL, {"schemas": list(BROWSABLE_SCHEMAS)})
    grouped: dict[TableRef, list[_IndexRow]] = {}
    for row in result:
        ref = TableRef(row.schema_name, row.table_name)
        grouped.setdefault(ref, []).append(
            _IndexRow(
                primary=bool(row.is_primary),
                unique=bool(row.is_unique),
                btree=bool(row.is_btree),
                key_columns=tuple(row.key_columns),
            )
        )
    return grouped


__all__ = [
    "BROWSABLE_SCHEMAS",
    "describe_catalog",
    "estimate_from",
    "kind_for_type",
    "list_catalog",
]
