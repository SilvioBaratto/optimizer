"""The text of the LIST screen: its header, its table and its notes.

:func:`list_table` spells one line for each name of a source. A table too wide for the
panel takes shorter headings, then gives up the name and then the date of the last
price; a figure is never cut. A name without figures carries the reason in their place.

Text from the database is folded to one line and stripped of control characters by the
table layout; Rich markup stays literal and the widget draws with markup off. The module
is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe`` module and no
reader.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

from fund.analysis_types import SourceOption
from fund.lab_types import LabBook, ListRow
from fund.tui._views.analysis_model import (
    NO_FIGURE,
    PART_GAP,
    candidate_line,
    percent,
    price_date_parts,
    reason_words,
)
from fund.tui._views.anr_actions import one_line
from fund.tui._views.stored_text import Column, table_lines

__all__ = ["LIST_NOTES", "list_header_lines", "list_sentence", "list_table"]

# The help overlay has no room for the second sentence, so the screen carries both.
LIST_NOTES = (
    "No price: days another name of the source has a price and this one does not.\n"
    "Another market's holiday counts as a day without a price."
)

_OWN_HISTORY = "Each name's figures use its own history."
_NOT_IN_WINDOW = "no prices in this window"
_TICKER_CHARS = 16
_CURRENCY_CHARS = 6

# Headings by column; the order of the keys is the order of the columns.
_HEADINGS = {
    "ticker": "Ticker",
    "name": "Name",
    "currency": "Cur",
    "first": "Prices from",
    "last": "Last",
    "missing": "No price",
    "return": "Return",
    "volatility": "Volatility",
}
_SHORT_HEADINGS = _HEADINGS | {"first": "From", "volatility": "Volat."}
_RIGHT_ALIGNED = frozenset({"missing", "return", "volatility"})
# Tried in turn until the table fits: the headings, then what is given up.
_LAYOUTS: tuple[tuple[dict[str, str], frozenset[str]], ...] = (
    (_HEADINGS, frozenset()),
    (_SHORT_HEADINGS, frozenset()),
    (_SHORT_HEADINGS, frozenset({"name"})),
    (_SHORT_HEADINGS, frozenset({"name", "last"})),
)


def list_header_lines(
    book: LabBook, *, today: dt.date, option: SourceOption | None = None
) -> tuple[str, ...]:
    """Say how fresh the prices are, in what currency and over which history.

    Args:
        book: What was read about the source.
        today: Prices older than ``STALE_AFTER_DAYS`` before this day are flagged.
        option: The holdings or candidate shown, or ``None`` for a list.

    Returns:
        One sentence per line; an empty line is never among them.
    """
    dated = price_date_parts(book.asof, today)
    priced = PART_GAP.join((*dated, f"returns in {book.base_currency}"))
    lines = (priced if dated else "no prices", candidate_line(book, option))
    return (*(line for line in lines if line), _OWN_HISTORY)


def list_sentence(book: LabBook) -> str:
    """Say why a source has no rows.

    Args:
        book: What was read about the source.

    Returns:
        The sentence, or an empty string when the source has names.
    """
    if book.tickers:
        return ""
    held = "list" if book.source.list_name is not None else "source"
    return f"this {held} has no names yet"


def list_table(rows: Sequence[ListRow], width: int) -> tuple[str, ...]:
    """Lay the names out as a table that fits the panel.

    Args:
        rows: One row per name, in the order to draw them.
        width: The most columns a line may take.

    Returns:
        The heading line and one line for each row. A line is wider than ``width`` only
        when the figures alone are.
    """
    lines: tuple[str, ...] = ()
    for headings, given_up in _LAYOUTS:
        kept = {key: head for key, head in headings.items() if key not in given_up}
        lines = _table(rows, kept, width)
        if max(len(line) for line in lines) <= width:
            break
    return lines


def _table(
    rows: Sequence[ListRow], headings: dict[str, str], width: int
) -> tuple[str, ...]:
    spelled = [_cells(row) for row in rows]
    columns = tuple(
        Column(
            heading,
            tuple(cells[key] for cells in spelled),
            right=key in _RIGHT_ALIGNED,
            flexible=key == "name",
        )
        for key, heading in headings.items()
    )
    heading_line, *lines = table_lines(columns, width)
    # Where the figures start: a name that has none says why from there on.
    figures_at = heading_line.index(headings["first"])
    return (
        heading_line,
        *(_noted(line, row, figures_at) for line, row in zip(lines, rows, strict=True)),
    )


def _cells(row: ListRow) -> dict[str, str]:
    return {
        "ticker": one_line(row.ticker, _TICKER_CHARS),
        "name": row.name or NO_FIGURE,
        "currency": one_line(row.currency or NO_FIGURE, _CURRENCY_CHARS),
        "first": NO_FIGURE if row.first is None else row.first.isoformat(),
        "last": NO_FIGURE if row.last is None else row.last.isoformat(),
        "missing": NO_FIGURE if row.missing is None else str(row.missing),
        "return": percent(row.annual_return),
        "volatility": percent(row.volatility),
    }


def _noted(line: str, row: ListRow, figures_at: int) -> str:
    if row.reason is not None:
        return line[:figures_at] + reason_words(row.reason)
    if row.first is None:
        return line[:figures_at] + _NOT_IN_WINDOW
    return line
