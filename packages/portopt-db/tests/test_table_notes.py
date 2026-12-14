"""The table browser's curated notes: coverage of every table, shape and hidden columns."""

from __future__ import annotations

import sqlalchemy as sa

from portopt_db.models import Base
from portopt_db.table_browser import ColumnKind
from portopt_db.table_notes import (
    RUNTIME_CREATED,
    TABLE_GROUPS,
    TABLE_NOTES,
    UNMAPPED_NOTE,
    is_hidden,
    note_for,
)

LANGGRAPH_TABLES = frozenset(
    f"langgraph.{name}"
    for name in (
        "checkpoint_migrations",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoints",
        "store",
        "store_migrations",
    )
)
EXPECTED_RUNTIME_CREATED = frozenset(
    {
        "public.apscheduler_jobs",
        "public.fund_apscheduler_jobs",
        "public.alembic_version",
    }
)
ORM_TABLES = {f"public.{name}": table for name, table in Base.metadata.tables.items()}
MAX_DESCRIPTION_LENGTH = 100
# The tables the daily pipeline advances every run: yfinance bars, FX, the daily FRED
# series and the digest it builds last.
EXPECTED_DAILY_TABLES = {
    "public.price_history",
    "public.fx_rates",
    "public.fred_observations",
    "public.market_journal",
}
NOT_DAILY_BY_NAME = (
    "financial_statements",
    "earnings_history",
    "institutional_holders",
    "mutual_fund_holders",
    "sec_filings",
    "analyst_actions",
    "insider_transactions",
    "earnings_calendar",
    "earnings_dates",
    "economic_event_calendar",
    "ipo_calendar",
    "split_calendar",
    "dividends",
    "stock_splits",
    "options_chain",
    "market_summaries",
    "agent_decisions",
    "agent_runs",
    "human_audit_log",
    "paper_orders",
    "nav_history",
)


def test_every_orm_table_has_a_note() -> None:
    missing = sorted(key for key in ORM_TABLES if key not in TABLE_NOTES)

    assert missing == []


def test_the_langgraph_and_runtime_tables_have_notes() -> None:
    expected = LANGGRAPH_TABLES | RUNTIME_CREATED

    assert sorted(key for key in expected if key not in TABLE_NOTES) == []
    assert RUNTIME_CREATED == EXPECTED_RUNTIME_CREATED


def test_no_note_names_a_table_that_does_not_exist() -> None:
    known = set(ORM_TABLES) | LANGGRAPH_TABLES | RUNTIME_CREATED

    assert sorted(key for key in TABLE_NOTES if key not in known) == []


def test_note_columns_exist_in_the_orm_tables() -> None:
    problems = []
    for key, table in ORM_TABLES.items():
        note = TABLE_NOTES[key]
        named = {
            column
            for column in (
                note.date_column,
                note.instrument_column,
                *note.hidden_columns,
            )
            if column is not None
        }
        problems += [f"{key}.{column}" for column in named if column not in table.c]

    assert sorted(problems) == []


def test_instrument_column_is_set_wherever_the_model_has_one() -> None:
    unset = [
        key
        for key, table in ORM_TABLES.items()
        if "instrument_id" in table.c
        and TABLE_NOTES[key].instrument_column != "instrument_id"
    ]

    assert unset == []


def test_notes_are_one_plain_line() -> None:
    problems = []
    for key, note in TABLE_NOTES.items():
        text = note.description
        if not text or len(text) > MAX_DESCRIPTION_LENGTH or "\n" in text:
            problems.append(key)
        if note.group not in TABLE_GROUPS:
            problems.append(f"{key} group {note.group!r}")

    assert problems == []


def test_every_group_but_unmapped_is_used() -> None:
    used = {note.group for note in TABLE_NOTES.values()}

    assert used == set(TABLE_GROUPS) - {"Unmapped"}


def test_payload_columns_are_hidden() -> None:
    plain = note_for("public", "price_history")
    decisions = note_for("public", "agent_decisions")
    job_errors = note_for("public", "background_job_errors")
    audit = note_for("public", "human_audit_log")

    assert is_hidden(plain, "anything", ColumnKind.JSON)
    assert is_hidden(plain, "anything", ColumnKind.BINARY)
    assert is_hidden(decisions, "llm_prompt", ColumnKind.TEXT)
    assert is_hidden(decisions, "llm_response", ColumnKind.TEXT)
    assert is_hidden(job_errors, "message", ColumnKind.TEXT)
    assert not is_hidden(audit, "rationale", ColumnKind.TEXT)
    assert not is_hidden(plain, "close", ColumnKind.NUMBER)
    assert not is_hidden(decisions, "agent", ColumnKind.TEXT)


def test_the_hidden_free_text_columns_are_exactly_the_three_named() -> None:
    hidden = {
        f"{key.removeprefix('public.')}.{column}"
        for key, note in TABLE_NOTES.items()
        for column in note.hidden_columns
    }

    assert hidden == {
        "agent_decisions.llm_prompt",
        "agent_decisions.llm_response",
        "background_job_errors.message",
    }


def test_an_unknown_table_gets_the_unmapped_note() -> None:
    note = note_for("public", "zz_not_in_the_map")

    assert note is UNMAPPED_NOTE
    assert note.group == "Unmapped"
    assert note.description == "not described yet"
    assert note_for("langgraph", "price_history") is UNMAPPED_NOTE


def test_a_mapped_table_gets_its_own_note() -> None:
    note = note_for("public", "price_history")

    assert note is TABLE_NOTES["public.price_history"]
    assert (note.date_column, note.instrument_column) == ("date", "instrument_id")


def test_daily_flag_is_set_on_price_history_and_fx_rates() -> None:
    assert note_for("public", "price_history").daily
    assert note_for("public", "fx_rates").daily


def test_the_daily_pipeline_tables_are_the_only_daily_ones() -> None:
    daily = {key for key, note in TABLE_NOTES.items() if note.daily}

    assert daily == EXPECTED_DAILY_TABLES


def test_period_and_event_tables_are_not_daily() -> None:
    named = [TABLE_NOTES[f"public.{name}"] for name in NOT_DAILY_BY_NAME]
    nullable_dated = [
        key
        for key, table in ORM_TABLES.items()
        if (column := TABLE_NOTES[key].date_column) is not None
        and table.c[column].nullable
    ]

    assert not any(note.daily for note in named)
    assert nullable_dated
    assert [key for key in nullable_dated if TABLE_NOTES[key].daily] == []


def test_a_daily_table_has_a_date_column() -> None:
    daily_without_date = [
        key for key, note in TABLE_NOTES.items() if note.daily and not note.date_column
    ]

    assert daily_without_date == []


def test_every_orm_binary_or_json_column_is_hidden_by_kind() -> None:
    uncovered = []
    for key, table in ORM_TABLES.items():
        note = TABLE_NOTES[key]
        for column in table.columns:
            if isinstance(column.type, sa.JSON):
                kind = ColumnKind.JSON
            elif isinstance(column.type, sa.LargeBinary):
                kind = ColumnKind.BINARY
            else:
                continue
            if not is_hidden(note, column.name, kind):
                uncovered.append(f"{key}.{column.name}")

    assert uncovered == []
