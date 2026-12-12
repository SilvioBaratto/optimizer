"""How the TABLE grid shows an instrument column: tickers in place of ids.

A few tables hold an ``instruments.id`` in one column (the table notes name it), which
reads as a UUID nobody can recognise. For each page the grid collects the distinct ids
of that column, looks their tickers up once, and draws the ticker; a click on one then
follows the instrument in the workspace. The rules for that are here, in plain Python,
apart from any widget or database.

This imports only the standard library and ``portopt_db.table_browser``, itself standard
library only.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field

from portopt_db.table_browser import (
    PAGE_SIZE,
    InstrumentLabel,
    TableDetail,
    TablePage,
)

__all__ = ["SHORT_ID_CHARS", "InstrumentLabels", "as_instrument_id", "instrument_ids"]

# Enough of a UUID to tell two apart by eye when no ticker is known for it.
SHORT_ID_CHARS = 8


def as_instrument_id(value: object) -> uuid.UUID | None:
    """Read a cell as an instrument id.

    Args:
        value: What the reader returned for the cell: a ``UUID``, or its text.

    Returns:
        The id, or ``None`` for an empty cell and for anything that is not a UUID.
    """
    if isinstance(value, uuid.UUID):
        return value
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


def instrument_ids(detail: TableDetail, page: TablePage) -> tuple[uuid.UUID, ...]:
    """Collect the distinct instrument ids of one page, in order of appearance.

    Args:
        detail: The table the page belongs to, which names its instrument column.
        page: The page read; it may have left the instrument column out.

    Returns:
        At most one page's worth of ids: ``()`` for a table with no instrument column or
        a page without it, so no lookup is made.
    """
    column = detail.instrument_column
    if column is None or column not in page.columns:
        return ()
    position = page.columns.index(column)
    found = (as_instrument_id(row[position]) for row in page.rows)
    distinct = dict.fromkeys(
        identifier for identifier in found if identifier is not None
    )
    return tuple(distinct)[:PAGE_SIZE]


@dataclass(frozen=True)
class InstrumentLabels:
    """The tickers read for the ids on one page.

    Attributes:
        by_id: A label for each id that has an instrument; an id with none is absent.
    """

    by_id: Mapping[uuid.UUID, InstrumentLabel] = field(default_factory=dict)

    def cell_text(self, value: object) -> str | None:
        """Say what an instrument cell shows in place of its id.

        Args:
            value: The cell's value.

        Returns:
            The ticker, or the first characters of the id when no instrument has it;
            ``None`` when the cell is not an id at all, so it is drawn like any other.
        """
        identifier = as_instrument_id(value)
        if identifier is None:
            return None
        label = self.by_id.get(identifier)
        return str(identifier)[:SHORT_ID_CHARS] if label is None else label.ticker

    def symbol(self, value: object) -> str | None:
        """Name the Yahoo symbol that following an instrument cell should load.

        Args:
            value: The cell's value.

        Returns:
            The instrument's Yahoo symbol, else its ticker; ``None`` when the cell is
            not an id or no instrument has it.
        """
        identifier = as_instrument_id(value)
        label = None if identifier is None else self.by_id.get(identifier)
        if label is None:
            return None
        return label.yfinance_ticker or label.ticker
