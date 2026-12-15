"""The text of the FIL screen: stored SEC filings as a header, chips and a table.

:func:`build_filings_page` lays one page of the filings table out as plain text with a
row cursor, names the form chips and spells the link of the selected row. Every rule
about the form filter, the paging, missing values and widths is decided here without a
terminal; the view only draws the strings and keeps what the user chose
(:class:`FilState`).

The filter works on the filings that were loaded (the newest 200), not on the whole
table, because that is all the screen holds. The chips therefore carry the counts of the
whole table, and the status line says so whenever the load was capped. A link is plain
text: it is folded to one line, stripped of control characters, cut at a bound and
wrapped; it is never opened.

Text that came from the database passes through ``instrument_text.safe`` after its line
breaks are folded to spaces. Rich markup is left in as literal characters and the widget
layer draws the lines with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fund.tui._views.anr_actions import one_line
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.list_paging import (
    clamp_page,
    page_count,
    page_slice,
    page_status,
)
from fund.tui._views.stored_text import (
    CURSOR_WIDTH,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    link_text,
    rule,
    table_lines,
    with_cursor,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.stored_views import Filing, FilingsView

__all__ = [
    "ALL_LABEL",
    "CHIP_COUNT",
    "FilState",
    "FilingsPage",
    "build_filings_page",
    "chip_form",
    "chip_text",
    "filings_header",
]

# The chip of every form, then the chips of the six most frequent: the keys 1 to 7.
CHIP_COUNT = 7
ALL_LABEL = "All"

_CODE = "FIL"
# The filings table is refreshed by the weekly sweep, so ten days is the point where the
# stored filings are called stale.
_STAMP_DOMAIN = Domain.WEEKLY
_FORM_CHARS = 16
_NUMERIC_FORM_PREFIX = "Form "
_NO_LINK = "no link stored for this filing"
_CHOSEN_MARK = "● "
_NO_MARK = "  "


@dataclass(frozen=True)
class FilState:
    """What the user chose on the screen.

    Attributes:
        form: The form type the table is limited to, or ``None`` for every form.
        page: The zero-based page of the table.
        row: The zero-based row of the page the cursor is on.
    """

    form: str | None = None
    page: int = 0
    row: int = 0

    def select_form(self, form: str | None) -> FilState:
        """Limit the table to one form and go back to its first row.

        Args:
            form: The form type to keep, or ``None`` for every form.

        Returns:
            The state for that form, on its first page and first row.
        """
        return FilState(form=form)

    def with_page(self, page: int) -> FilState:
        """Turn to a page, with the cursor on its first row.

        Args:
            page: The zero-based page wanted.

        Returns:
            The state on that page.
        """
        return FilState(form=self.form, page=page)

    def with_row(self, row: int) -> FilState:
        """Move the cursor to a row of the page.

        Args:
            row: The zero-based row wanted.

        Returns:
            The state with the cursor there.
        """
        return dataclasses.replace(self, row=row)


@dataclass(frozen=True)
class FilingsPage:
    """One page of the filings table with its chips and the link of the selected row.

    Attributes:
        title: The rule that opens the block.
        status: ``showing 1-25 (first 200 of 1,095)``, or empty when no row is shown.
        table: The column names and one row for each filing of the page behind the
            cursor's mark column, or the sentence that none is shown.
        forms: The chips: ``All`` with the number of filings stored, then the six most
            frequent forms with their counts, all of the whole table whatever was
            loaded. A form is its stored spelling.
        page: The zero-based page this is, after it was pulled inside the rows.
        pages: How many pages the filtered rows make, at least one.
        selected_url: The link of the row under the cursor, as wrapped plain text; the
            sentence that it has none; empty when no row is shown.
        row: The row the cursor is on, after it was pulled inside the page.
        rows: How many rows the page shows.
    """

    title: str
    status: str
    table: str
    forms: tuple[tuple[str, int], ...]
    page: int
    pages: int
    selected_url: str
    row: int
    rows: int


def filings_header(
    symbol: str,
    view: FilingsView,
    now: dt.datetime,
    name: str | None = None,
    width: int = LINE_WIDTH,
) -> str:
    """Build the pinned header: symbol, name and the stamp with its stale flag and age.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        view: The stored filings; its newest ``updated_at`` is the stamp.
        now: The current time the age of the filings is measured against.
        name: The listing's name, or ``None`` when it has none.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The header, on two lines when the name does not fit beside the rest.
    """
    return header_text(
        _CODE,
        symbol,
        name,
        view.updated_at,
        _STAMP_DOMAIN,
        now,
        bounded_width(width),
    )


def build_filings_page(view: FilingsView, state: FilState, width: int) -> FilingsPage:
    """Lay one page of the loaded filings out as a table.

    Args:
        view: The stored filings; the loaded ones are filtered and paged, newest first.
        state: The form, page and row the user chose. A page or a row outside the rows
            is pulled to the nearest one that exists.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        The page: title, status, table, chips and the link of the selected row.
    """
    line_width = bounded_width(width)
    matching = _matching(view.filings, state.form)
    page = clamp_page(state.page, len(matching))
    shown = page_slice(matching, page)
    row = min(max(state.row, 0), len(shown) - 1) if shown else 0
    return FilingsPage(
        title=rule("Filings", line_width),
        status=_status(view, state.form, len(matching), page),
        table=_table(shown, row, state.form, view, line_width),
        forms=_chips(view),
        page=page,
        pages=page_count(len(matching)),
        selected_url=_link(shown, row, line_width),
        row=row,
        rows=len(shown),
    )


def chip_text(key: int, label: str, count: int, *, chosen: bool) -> str:
    """Spell one form chip.

    Args:
        key: The key that picks the chip, 1 to :data:`CHIP_COUNT`.
        label: ``All`` or the form type as stored.
        count: How many filings of that form the table holds.
        chosen: Whether the chip is the one the table is limited to; it is marked in its
            text too, so the choice never rests on colour.

    Returns:
        ``● 2 10-K (1,234)``, with two blanks in place of the mark for a chip not
        chosen. The count is in brackets so it never runs on from the form, and a form
        that is a number reads ``Form 4``: ``5 4 8`` would be three bare numbers.
    """
    mark = _CHOSEN_MARK if chosen else _NO_MARK
    form = one_line(label, _FORM_CHARS)
    if form.isdigit():
        form = f"{_NUMERIC_FORM_PREFIX}{form}"
    return f"{mark}{key} {form} ({count:,})"


def chip_form(page: FilingsPage, position: int) -> str | None:
    """Name the form a chip limits the table to.

    Args:
        page: The page whose chips are asked.
        position: The zero-based chip, ``0`` being the chip of every form.

    Returns:
        The form type, or ``None`` for the chip of every form.

    Raises:
        IndexError: The page has no such chip.
    """
    if not 0 <= position < len(page.forms):
        raise IndexError(f"the page has {len(page.forms)} chips, not a chip {position}")
    return None if position == 0 else page.forms[position][0]


def _matching(filings: Sequence[Filing], form: str | None) -> tuple[Filing, ...]:
    return tuple(
        filing for filing in filings if form is None or filing.form_type == form
    )


def _chips(view: FilingsView) -> tuple[tuple[str, int], ...]:
    # The count of the whole table can never be under what was loaded.
    every = (ALL_LABEL, max(view.total, len(view.filings)))
    forms = tuple((count.form_type, count.filings) for count in view.forms)
    return (every, *forms[: CHIP_COUNT - 1])


def _status(view: FilingsView, form: str | None, matching: int, page: int) -> str:
    if not matching:
        return ""
    if form is None:
        return page_status(page, matching, view.total)
    loaded = len(view.filings)
    qualifier = one_line(form, _FORM_CHARS)
    if view.total > loaded:
        qualifier = f"{qualifier}, newest {loaded:,} of {view.total:,} loaded"
    return f"{page_status(page, matching, matching)} ({qualifier})"


def _table(
    shown: Sequence[Filing],
    row: int,
    form: str | None,
    view: FilingsView,
    width: int,
) -> str:
    if not shown:
        return _nothing_to_show(form, view)
    lines = table_lines(_columns(shown), width - CURSOR_WIDTH)
    return "\n".join(with_cursor(lines, row))


def _nothing_to_show(form: str | None, view: FilingsView) -> str:
    if form is None:
        return "no filing stored"
    return (
        f"no {one_line(form, _FORM_CHARS)} filing among the {len(view.filings)} loaded"
    )


def _columns(rows: Sequence[Filing]) -> tuple[Column, ...]:
    return (
        Column("date", tuple(_day(row.filing_date) for row in rows)),
        Column("form", tuple(row.form_type for row in rows), flexible=True),
        Column("title", tuple(row.title for row in rows), flexible=True),
    )


def _link(shown: Sequence[Filing], row: int, width: int) -> str:
    if not shown:
        return ""
    return link_text(shown[row].url, width, _NO_LINK)


def _day(day: dt.date | None) -> str:
    return NO_VALUE if day is None else day.isoformat()
