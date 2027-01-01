"""Keep what native code prints off the screen the cockpit draws on.

SciPy's mixed-integer solver prints a line of its own to file descriptor 1, below
anything Python can redirect, and that is the terminal the cockpit is drawn on.
Textual draws on standard error but reads the window size through ``sys.__stdout__``,
so that stream has to move to a copy of the terminal before descriptor 1 goes away.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
from collections.abc import Iterator
from pathlib import Path

__all__ = ["native_output_dropped"]

_STDOUT_DESCRIPTOR = 1


@contextlib.contextmanager
def native_output_dropped() -> Iterator[None]:
    """Send native writes to standard output nowhere until the block ends.

    Python writes still reach the terminal, and ``sys.__stdout__`` still answers for
    its size. It moves a descriptor of the whole process, so it belongs around the
    whole run of the screen, never around one thread's work.
    """
    terminal = sys.__stdout__
    if terminal is None:
        yield
        return
    terminal.flush()
    with (
        os.fdopen(os.dup(_STDOUT_DESCRIPTOR), "w", encoding=terminal.encoding) as kept,
        Path(os.devnull).open("wb") as nowhere,
        contextlib.redirect_stdout(kept),
    ):
        os.dup2(nowhere.fileno(), _STDOUT_DESCRIPTOR)
        sys.__stdout__ = kept
        try:
            yield
        finally:
            # What the C library still holds would otherwise surface on the terminal.
            ctypes.CDLL(None).fflush(None)
            kept.flush()
            os.dup2(kept.fileno(), _STDOUT_DESCRIPTOR)
            sys.__stdout__ = terminal
