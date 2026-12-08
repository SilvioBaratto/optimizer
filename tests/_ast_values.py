"""Module-level assignments read from source text, shared by the ``ast`` guard tests.

Leading-underscore module name: pytest never collects it, so it is an ordinary
import beside the guard tests that use it. The guards read source with ``ast`` and
never import the code under test, which the root suite does not depend on.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator


def assignments(node: ast.stmt) -> Iterator[tuple[str, ast.expr]]:
    """Yield ``(name, value)`` for ``NAME = value`` and ``NAME: T = value``."""
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name):
                yield target.id, node.value
    elif (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    ):
        yield node.target.id, node.value


def module_value(source: str, name: str) -> ast.expr:
    """Return the value assigned to the module-level ``name``."""
    for node in ast.parse(source).body:
        for target, value in assignments(node):
            if target == name:
                return value
    raise AssertionError(f"{name} is not assigned at module level")
