"""The cockpit workspace: panels that each host one registered function.

Re-exports the function registry. Keep this package import-light: no ``deepagents``,
``langgraph``, ``optimizer`` or ``skfolio`` at module scope.
"""

from __future__ import annotations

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
    "FUNCTIONS",
    "GROUPS",
    "LEGACY_KEYS",
    "Accepts",
    "FunctionSpec",
    "find_function",
    "functions_by_group",
    "get_function",
]
