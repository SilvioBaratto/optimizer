"""Tests for the table browser's EXPLAIN gate.

The plans are canned ``EXPLAIN (FORMAT JSON)`` output, parsed: a list holding one
object with a ``Plan`` key and children under ``Plans``. The gate is pure, so no
database is needed.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from portopt_db.repositories.catalog.table_gate import (
    DEFAULT_COST_CEILING,
    plan_refusal,
)

TABLE = "price_history"


def _index_scan(table: str = TABLE, cost: object = 8.4) -> dict[str, Any]:
    return {
        "Node Type": "Index Scan",
        "Relation Name": table,
        "Total Cost": cost,
    }


def _seq_scan(table: str = TABLE, cost: float = 1500.0) -> dict[str, Any]:
    return {
        "Node Type": "Seq Scan",
        "Relation Name": table,
        "Total Cost": cost,
    }


def _explain(root: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"Plan": root}]


def test_an_index_scan_passes() -> None:
    assert plan_refusal(_explain(_index_scan()), TABLE) is None


def test_a_seq_scan_of_the_table_is_refused() -> None:
    reason = plan_refusal(_explain(_seq_scan()), TABLE)

    assert reason is not None
    assert TABLE in reason


def test_a_nested_seq_scan_is_found() -> None:
    plan = _explain(
        {
            "Node Type": "Limit",
            "Total Cost": 120.0,
            "Plans": [
                {
                    "Node Type": "Incremental Sort",
                    "Total Cost": 118.0,
                    "Plans": [_seq_scan(cost=110.0)],
                }
            ],
        }
    )

    reason = plan_refusal(plan, TABLE)

    assert reason is not None
    assert TABLE in reason


def test_a_seq_scan_of_another_table_is_ignored() -> None:
    plan = _explain(
        {
            "Node Type": "Nested Loop",
            "Total Cost": 40.0,
            "Plans": [_index_scan(), _seq_scan("instruments", cost=12.0)],
        }
    )

    assert plan_refusal(plan, TABLE) is None


def test_a_cost_above_the_ceiling_is_refused() -> None:
    plan = _explain(_index_scan(cost=DEFAULT_COST_CEILING + 1))

    reason = plan_refusal(plan, TABLE)

    assert reason is not None
    assert "100,000" in reason


def test_a_cost_at_the_ceiling_passes() -> None:
    plan = _explain(_index_scan(cost=DEFAULT_COST_CEILING))

    assert plan_refusal(plan, TABLE) is None


def test_the_ceiling_can_be_lowered_per_call() -> None:
    plan = _explain(_index_scan(cost=500.0))

    assert plan_refusal(plan, TABLE, cost_ceiling=400.0) is not None
    assert plan_refusal(plan, TABLE, cost_ceiling=500.0) is None


def test_the_cost_ceiling_looks_at_the_top_node_only() -> None:
    plan = _explain(
        {
            "Node Type": "Limit",
            "Total Cost": 50.0,
            "Plans": [_index_scan(cost=DEFAULT_COST_CEILING * 10)],
        }
    )

    assert plan_refusal(plan, TABLE) is None


@pytest.mark.parametrize(
    "plan",
    [
        None,
        "Seq Scan",
        {"Plan": _index_scan()},
        [],
        [{}],
        [{"Plan": None}],
        [{"Plan": "Index Scan"}],
        [None],
        [{"Plan": _index_scan()}, {"Plan": _index_scan()}],
        _explain({"Node Type": "Index Scan", "Relation Name": TABLE}),
        _explain(_index_scan(cost="8.4")),
        _explain(_index_scan(cost=True)),
        _explain(_index_scan(cost=math.nan)),
        _explain(_index_scan(cost=math.inf)),
        _explain({**_index_scan(), "Plans": "Seq Scan"}),
        _explain({**_index_scan(), "Plans": [None]}),
        _explain({**_index_scan(), "Plans": ["Seq Scan"]}),
        _explain({**_index_scan(), "Plans": {"Node Type": "Seq Scan"}}),
    ],
    ids=[
        "none",
        "string",
        "bare object instead of a list",
        "empty list",
        "no Plan key",
        "null Plan",
        "string Plan",
        "null element",
        "two statements",
        "no Total Cost",
        "text Total Cost",
        "boolean Total Cost",
        "NaN Total Cost",
        "infinite Total Cost",
        "children as a string",
        "null child",
        "string child",
        "children as an object",
    ],
)
def test_a_malformed_plan_is_refused_not_raised(plan: object) -> None:
    reason = plan_refusal(plan, TABLE)

    assert isinstance(reason, str)
    assert reason
