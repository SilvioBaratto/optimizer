"""The plan check that stops a table-browser query from scanning a large table.

On a large table the browser only offers filters and sorts an index can serve, but the
planner has the last word: a stale statistic or an unlucky predicate can still turn a
page read into a sequential scan. The caller runs a plain ``EXPLAIN (FORMAT JSON)`` of
the statement it is about to send and hands the parsed answer here; this module decides
whether the statement may run. It runs no SQL itself.

The gate fails closed. A plan whose shape this module does not recognise is refused with
a reason instead of raising, so a change in what the database returns can only make the
browser stricter, never let a scan through.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_COST_CEILING: float = 100_000.0
"""Planner cost above which a query is refused.

A key-paged read of fifty rows costs a few units; a sequential scan of a table of the
size the gate protects costs far more than this, so the ceiling catches a plan that
reads most of a table even when the scan is hidden behind another node type.
"""

_PLAN_KEY = "Plan"
_CHILDREN_KEY = "Plans"
_NODE_TYPE_KEY = "Node Type"
_RELATION_KEY = "Relation Name"
_TOTAL_COST_KEY = "Total Cost"
_SEQ_SCAN = "Seq Scan"

_UNREADABLE_PLAN = (
    "The database returned a query plan this check cannot read, so the query was not "
    "run."
)


class _MalformedPlanError(ValueError):
    """The plan does not have the shape ``EXPLAIN (FORMAT JSON)`` produces."""


def _root_node(plan: object) -> dict[str, Any]:
    if not isinstance(plan, list) or len(plan) != 1:
        raise _MalformedPlanError("expected one statement")
    statement = plan[0]
    root = statement.get(_PLAN_KEY) if isinstance(statement, dict) else None
    if not isinstance(root, dict):
        raise _MalformedPlanError("the statement has no plan")
    return root


def _nodes(node: object) -> Iterator[dict[str, Any]]:
    if not isinstance(node, dict):
        raise _MalformedPlanError("a plan node is not an object")
    yield node
    children = node.get(_CHILDREN_KEY, [])
    if not isinstance(children, list):
        raise _MalformedPlanError("the children of a plan node are not a list")
    for child in children:
        yield from _nodes(child)


def _total_cost(root: dict[str, Any]) -> float:
    cost = root.get(_TOTAL_COST_KEY)
    # ``bool`` is an ``int``; a NaN would pass every ``>`` comparison, so both are
    # rejected here instead of being allowed to look cheap.
    if isinstance(cost, bool) or not isinstance(cost, int | float):
        raise _MalformedPlanError("the top node has no numeric total cost")
    if not math.isfinite(cost):
        raise _MalformedPlanError("the top node's total cost is not finite")
    return float(cost)


def _is_seq_scan_of(node: dict[str, Any], table: str) -> bool:
    return node.get(_NODE_TYPE_KEY) == _SEQ_SCAN and node.get(_RELATION_KEY) == table


def plan_refusal(
    plan: object, table: str, *, cost_ceiling: float = DEFAULT_COST_CEILING
) -> str | None:
    """Decide whether a query plan may run.

    Args:
        plan: The parsed output of ``EXPLAIN (FORMAT JSON)``: a list holding one
            object whose ``Plan`` key is the top node, with child nodes under
            ``Plans``. Anything else is treated as unreadable.
        table: The unqualified name of the table being browsed. A sequential scan of
            any other relation, such as a small lookup table joined in, is allowed.
        cost_ceiling: The largest total cost of the top node that may run. A cost equal
            to the ceiling passes.

    Returns:
        ``None`` when the plan has no sequential scan of ``table`` at any depth and its
        top node costs no more than ``cost_ceiling``; otherwise a sentence saying why
        the query must not run. An unreadable plan also returns a sentence, never
        raises, so the caller refuses what it cannot check.
    """
    try:
        root = _root_node(plan)
        if any(_is_seq_scan_of(node, table) for node in _nodes(root)):
            return (
                f"The query would read every row of {table}. Filter or sort on an "
                "indexed column instead."
            )
        cost = _total_cost(root)
    except _MalformedPlanError as error:
        # Only the fixed reason is logged: the plan itself repeats the request's filter
        # values in its conditions.
        logger.warning("query plan of %s is unreadable: %s", table, error)
        return _UNREADABLE_PLAN
    if cost > cost_ceiling:
        return (
            f"The query is estimated to cost {cost:,.0f}, above the limit of "
            f"{cost_ceiling:,.0f}. Narrow the filter or pick an indexed sort."
        )
    return None
