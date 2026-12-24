"""Write a browsed table to a CSV file that a spreadsheet cannot turn into a formula.

Cells hold text nobody here wrote, so a string that opens with a formula trigger gets
an apostrophe in front (:func:`fund.tui.exports.csv_safe`) while numbers, dates and
booleans are written as they are. The file is created through
:func:`fund.tui.exports.open_private`: owner-only, and a symlink in its place is
refused.

At import time this needs only the standard library, ``portopt_db.table_browser``
(standard library only) and :mod:`fund.tui.exports`, so the cockpit import stays light.
"""

from __future__ import annotations

import csv
import datetime as dt
import itertools
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from portopt_db.table_browser import EXPORT_ROW_CAP

from fund.tui.exports import csv_safe, open_private

__all__ = ["ExportResult", "write_table_csv"]

# Written without the guard: a negative number or an ISO date must stay what it is.
_PLAIN_TYPES = (bool, int, float, Decimal, dt.date)
_BINARY_TYPES = (bytes, bytearray, memoryview)
_NO_MORE_ROWS = object()


@dataclass(frozen=True)
class ExportResult:
    """What an export wrote.

    Attributes:
        rows: Data rows written, not counting the header.
        capped: ``True`` when the source had at least one more row than the cap
            allowed, so the file is a cut, not the whole table.
    """

    rows: int
    capped: bool


def write_table_csv(
    path: str | Path,
    header: Sequence[str],
    rows: Iterable[Sequence[object]],
    *,
    cap: int = EXPORT_ROW_CAP,
) -> ExportResult:
    """Write a header and up to ``cap`` rows to ``path`` as a private CSV file.

    A string cell (and a header cell) that starts with ``=``, ``+``, ``-``, ``@``, a
    tab or a carriage return gets a leading apostrophe. A number, a boolean and a date
    or timestamp is written plainly, ``None`` is an empty cell, a ``dict`` or ``list``
    is its sorted-key JSON (guarded as text) and binary is ``(binary N bytes)``.

    ``rows`` is read one row at a time and never held whole, and one row past ``cap``
    is read to tell whether the file was cut.

    Args:
        path: The file to write, normally from :func:`fund.tui.exports.export_path`.
            An existing file is replaced.
        header: The column names, written as the first row.
        rows: The data rows, in file order.
        cap: The most data rows to write.

    Returns:
        How many rows were written and whether more were left out.

    Raises:
        OSError: The file cannot be opened, or ``path`` is a symlink.
        ValueError: ``cap`` is negative.
    """
    if cap < 0:
        raise ValueError(f"cap must not be negative, got {cap}")
    pending = iter(rows)
    with open_private(path, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([csv_safe(name) for name in header])
        written = 0
        for row in itertools.islice(pending, cap):
            writer.writerow([_csv_cell(value) for value in row])
            written += 1
    # Read after the loop so a cap that equals the row count is not reported as cut.
    capped = next(pending, _NO_MORE_ROWS) is not _NO_MORE_ROWS
    return ExportResult(rows=written, capped=capped)


def _csv_cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, _PLAIN_TYPES):
        return value
    if isinstance(value, _BINARY_TYPES):
        return f"(binary {memoryview(value).nbytes} bytes)"
    if isinstance(value, dict | list):
        return csv_safe(json.dumps(value, sort_keys=True, default=str))
    return csv_safe(str(value))
