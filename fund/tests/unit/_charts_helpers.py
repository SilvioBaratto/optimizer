"""Shared helpers of the chart engine tests."""

from __future__ import annotations

import os
from pathlib import Path

_GOLDEN_DIR = Path(__file__).parent / "golden" / "charts"
_UPDATE_VARIABLE = "UPDATE_GOLDEN"


def assert_golden(name: str, text: str) -> None:
    """Compare rendered text with the stored golden file of the same name.

    Setting ``UPDATE_GOLDEN=1`` rewrites the file instead of comparing, so a changed
    chart is regenerated, read by a person and committed.

    Args:
        name: File stem under ``golden/charts``; the file is ``<name>.txt``.
        text: The rendered chart, rows joined by a line feed.

    Raises:
        AssertionError: When the golden file is missing or differs from ``text``.
    """
    path = _GOLDEN_DIR / f"{name}.txt"
    if os.environ.get(_UPDATE_VARIABLE) == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        return
    if not path.exists():
        raise AssertionError(
            f"golden file {path} is missing: run with {_UPDATE_VARIABLE}=1, "
            "then read the file and check it shows the chart it names"
        )
    expected = path.read_text(encoding="utf-8").removesuffix("\n")
    assert text == expected, (
        f"{name} differs from {path}; run with {_UPDATE_VARIABLE}=1 and review the diff"
    )
