"""Keeping what native code prints off the screen the cockpit draws on.

A library below Python, such as SciPy's mixed-integer solver, writes straight to
file descriptor 1, where no Python redirection can catch it. While the screen is up
that descriptor goes nowhere, and Python's own stream moves to a copy of the
terminal, which Textual also asks for the window size.
"""

from __future__ import annotations

import contextlib
import ctypes
import fcntl
import os
import pty
import shutil
import struct
import sys
import termios
from collections.abc import Iterator

import pytest

from fund.tui.native_output import native_output_dropped

_COLUMNS, _ROWS = 132, 50


@contextlib.contextmanager
def _stdout_on_a_terminal(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Put a pseudo-terminal of a known size on descriptor 1."""
    primary, secondary = pty.openpty()
    size = struct.pack("HHHH", _ROWS, _COLUMNS, 0, 0)
    fcntl.ioctl(secondary, termios.TIOCSWINSZ, size)
    saved = os.dup(1)
    os.dup2(secondary, 1)
    try:
        with open(1, "w", closefd=False) as stream:
            monkeypatch.setattr(sys, "__stdout__", stream)
            yield
    finally:
        os.dup2(saved, 1)
        for descriptor in (saved, primary, secondary):
            os.close(descriptor)


def test_a_native_write_is_dropped_and_a_python_one_is_not(capfd) -> None:
    with native_output_dropped():
        os.write(1, b"native line\n")
        print("python line")
    os.write(1, b"later line\n")

    shown = capfd.readouterr().out
    assert "native line" not in shown
    assert "python line" in shown
    assert "later line" in shown


def test_a_line_the_c_library_still_holds_does_not_surface_later(capfd) -> None:
    libc = ctypes.CDLL(None)

    with native_output_dropped():
        libc.printf(b"held line\n")
    libc.fflush(None)

    assert "held line" not in capfd.readouterr().out


def test_the_screen_still_reads_the_size_of_its_terminal(monkeypatch) -> None:
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)

    with _stdout_on_a_terminal(monkeypatch), native_output_dropped():
        size = shutil.get_terminal_size()

    assert size == os.terminal_size((_COLUMNS, _ROWS))


def test_output_comes_back_when_the_block_raises(capfd) -> None:
    stream = sys.__stdout__

    with pytest.raises(RuntimeError, match="crashed"), native_output_dropped():
        raise RuntimeError("crashed")
    os.write(1, b"later line\n")

    assert sys.__stdout__ is stream
    assert "later line" in capfd.readouterr().out


def test_a_process_with_no_standard_output_runs_the_block(monkeypatch) -> None:
    monkeypatch.setattr(sys, "__stdout__", None)
    ran = []

    with native_output_dropped():
        ran.append(True)

    assert ran == [True]
