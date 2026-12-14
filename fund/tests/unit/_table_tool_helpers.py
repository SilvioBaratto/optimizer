"""Tables and waits the chart, export and as-of tests of TABLE share.

:func:`series_table` is a dated table of one instrument's daily values with a hidden
JSON column, so one table serves the chart (a numeric column against the date), the
export (a hidden column that must stay out of the file, free text that a spreadsheet
could read as a formula) and the as-of header (a latest date and a daily flag).
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Callable
from decimal import Decimal
from operator import methodcaller

from _table_fakes import FakeTable, FakeTableReader, make_table
from portopt_db.table_browser import ColumnFilter, ColumnKind, FilterOp
from test_tui_table import _page_requests, _until_read
from textual.pilot import Pilot

from fund.tui._views.table import TableView
from fund.tui._views.table_filterbar import FilterBar

SERIES = "public.series"
SERIES_ID = uuid.UUID("aaaaaaaa-0000-0000-0000-0000000000b1")
FIRST_DAY = dt.date(2026, 1, 1)
BASE_CLOSE = 100
BASE_VOLUME = 1_000


def series_table(
    days: int = 40,
    *,
    first_day: dt.date = FIRST_DAY,
    daily: bool = False,
    nullable_close: bool = False,
    close: Callable[[int], Decimal | None] | None = None,
    note: Callable[[int], str] | None = None,
) -> FakeTable:
    """Build ``public.series``: one row a day for one instrument, newest dated last.

    Args:
        days: How many daily rows to hold.
        first_day: The date of the first row.
        daily: Whether the table gains a row on every trading day.
        nullable_close: Whether ``close`` accepts ``NULL``.
        close: The value of ``close`` on day ``n``; ``Decimal(100 + n)`` by default.
        note: The text of ``note`` on day ``n``; ``note n`` by default.

    Returns:
        A table with an indexed, non-null ``date`` as its date column, the key
        ``(instrument_id, date)`` and the hidden column ``payload``.
    """
    value = close or (lambda n: Decimal(BASE_CLOSE + n))
    text = note or (lambda n: f"note {n}")
    rows = [
        (
            SERIES_ID,
            first_day + dt.timedelta(days=n),
            value(n),
            BASE_VOLUME + n,
            text(n),
            {"n": n},
        )
        for n in range(days)
    ]
    return make_table(
        "public",
        "series",
        [
            ("instrument_id", ColumnKind.UUID),
            ("date", ColumnKind.DATE),
            ("close", ColumnKind.NUMBER),
            ("volume", ColumnKind.NUMBER),
            ("note", ColumnKind.TEXT),
            ("payload", ColumnKind.JSON),
        ],
        rows,
        primary_key=("instrument_id", "date"),
        indexed=("date",),
        nullable=("close",) if nullable_close else (),
        hidden=("payload",),
        date_column="date",
        instrument_column="instrument_id",
        estimated_rows=days,
        group="Fund",
        daily=daily,
    )


async def filter_to_the_instrument(
    view: TableView, pilot: Pilot, fake: FakeTableReader
) -> None:
    """Filter the open grid to the series' instrument and wait for the page."""
    reads = len(_page_requests(fake))
    condition = ColumnFilter("instrument_id", FilterOp.EQUALS, str(SERIES_ID))
    edit = methodcaller("add_filter", condition)
    view.grid.filter_bar.post_message(FilterBar.Edited(edit))
    await _until_read(pilot, fake, reads)
