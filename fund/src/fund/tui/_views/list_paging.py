"""The paging of the list screens that show a bounded list of stored rows.

``INS``, ``FIL``, ``N`` and ``CAL`` load a bounded list in one read and show it 25 rows
at a time. This module holds the arithmetic and the status line they share, so each
screen only keeps the zero-based page the user is on. It is pure, so every bound is
tested without a terminal.

This imports only the standard library.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar

__all__ = ["PAGE_SIZE", "clamp_page", "page_count", "page_slice", "page_status"]

PAGE_SIZE = 25

_Row = TypeVar("_Row")


def page_count(loaded: int) -> int:
    """Count the pages that ``loaded`` rows make.

    Args:
        loaded: How many rows were loaded.

    Returns:
        The number of pages of :data:`PAGE_SIZE` rows, at least one so an empty list
        still has a first page to show.
    """
    return max(1, -(-loaded // PAGE_SIZE))


def clamp_page(page: int, loaded: int) -> int:
    """Pull a page inside the loaded rows.

    Args:
        page: The zero-based page asked for, which may lie outside the rows after a
            reload loaded fewer of them.
        loaded: How many rows were loaded.

    Returns:
        The nearest zero-based page that exists.
    """
    return min(max(page, 0), page_count(loaded) - 1)


def page_slice(rows: Sequence[_Row], page: int) -> Sequence[_Row]:
    """Pick the rows of one page.

    Args:
        rows: Every loaded row, in the order they are shown.
        page: The zero-based page wanted; one outside the rows is pulled to the nearest
            page that exists.

    Returns:
        At most :data:`PAGE_SIZE` rows, fewer on the last page and none for no rows.
    """
    first = clamp_page(page, len(rows)) * PAGE_SIZE
    return rows[first : first + PAGE_SIZE]


def page_status(page: int, loaded: int, total: int) -> str:
    """Say which rows of the list the page shows.

    Args:
        page: The zero-based page shown; one outside the rows is read as the nearest.
        loaded: How many rows were loaded.
        total: How many rows the database holds. A total below ``loaded`` would
            contradict the table, so the larger of the two is the one shown.

    Returns:
        ``showing 26-50 of 981``; when the database holds more than was loaded,
        ``showing 26-50 (first 200 of 981)``; ``showing 0 of 0`` for no row. A number
        of a thousand or more has a thousands separator (``4,213``).
    """
    known = max(total, loaded)
    if loaded == 0:
        return f"showing 0 of {known:,}"
    first = clamp_page(page, loaded) * PAGE_SIZE
    last = min(first + PAGE_SIZE, loaded)
    span = f"{first + 1:,}-{last:,}"
    if known > loaded:
        return f"showing {span} (first {loaded:,} of {known:,})"
    return f"showing {span} of {known:,}"
