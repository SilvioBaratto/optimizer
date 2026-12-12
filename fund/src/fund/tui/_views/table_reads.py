"""What the reads of the TABLE function share: their numbering and their session scope.

The list, the grid and the chart read on worker threads, and an answer that comes back
after the user moved on must be dropped. :class:`ReadCounter` numbers the reads so that
can be told. It lives apart from the grid so the modules the grid is built from can take
it without importing the grid.

This imports only the standard library.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

__all__ = ["READ_GROUP", "ReadCounter", "SessionScope"]

READ_GROUP = "table-read"
SessionScope = Callable[[], AbstractContextManager[Any]]


class ReadCounter:
    """Numbers a view's reads so an answer older than the newest read can be told apart.

    A host shares one counter between all the screens it reads for. Starting a read, or
    closing a screen, makes every earlier answer stale; the answer of a read that was
    cancelled while its thread was still running is therefore dropped when it arrives.
    """

    def __init__(self) -> None:
        self._latest = 0

    @property
    def started(self) -> bool:
        """Whether any read has been started."""
        return self._latest > 0

    def start(self) -> int:
        """Number a new read, which makes every earlier one stale.

        Returns:
            The number to stamp on the read and to ask :meth:`is_current` about.
        """
        self._latest += 1
        return self._latest

    def is_current(self, request: int) -> bool:
        """Whether no read has started since ``request`` did."""
        return request == self._latest
