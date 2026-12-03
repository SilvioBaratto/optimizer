"""The cockpit workspace: panels that each host one registered function.

Re-exports the function registry and the layout model. Keep this package import-light:
no ``deepagents``, ``langgraph``, ``optimizer`` or ``skfolio`` at module scope.
"""

from __future__ import annotations

from fund.tui.workspace.layout import (
    DEFAULT_LAYOUT,
    SLOT_COUNT,
    Arrangement,
    LayoutSpec,
    fit_arrangement,
    layout_from_record,
    layout_to_record,
)
from fund.tui.workspace.registry import (
    FUNCTIONS,
    GROUPS,
    LEGACY_KEYS,
    Accepts,
    FunctionSpec,
    find_function,
    functions_by_group,
    get_function,
)

__all__ = [
    "DEFAULT_LAYOUT",
    "FUNCTIONS",
    "GROUPS",
    "LEGACY_KEYS",
    "SLOT_COUNT",
    "Accepts",
    "Arrangement",
    "FunctionSpec",
    "LayoutSpec",
    "find_function",
    "fit_arrangement",
    "functions_by_group",
    "get_function",
    "layout_from_record",
    "layout_to_record",
]
