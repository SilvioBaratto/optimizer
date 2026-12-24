"""The words of the FA screen: the header over the grid and the sentence in its place.

:func:`header_line` builds the line above the grid, :func:`missing_sentence` the
sentence that stands in for a grid with nothing to draw and :func:`fetched_text` the
``fetched <age>`` words the headers of the forward modes share. All are pure, so what
the header names, when it flags a table as stale and which sentence a fund gets are
decided without a terminal; the view only draws the strings.

Text that came from the database (the symbol) passes through ``instrument_text.safe``;
the widget layer draws the lines with Rich markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from fund.tui._views.fa_model import MODE_LABELS, PERIOD_WORDS, FaMode
from fund.tui._views.instrument_format import currency_label
from fund.tui._views.instrument_fresh import Domain, age_text, freshness
from fund.tui._views.instrument_text import (
    currency_not_stored,
    fund_has_no_statements,
    is_fund,
    no_data,
    safe,
)

if TYPE_CHECKING:
    from portopt_db.instrument_views import StatementTable

    from fund.tui._views.fa_model import FaData, FaState

__all__ = ["fetched_text", "header_line", "missing_sentence"]

_TITLE = "FA"
_SEPARATOR = "  "
_SYMBOL_CHARS = 16
_CURRENCY_CHARS = 8
_NO_DATE = "-"
# Yahoo rewrites the statements and the valuation panel in the weekly sweep.
_FRESHNESS_DOMAIN = Domain.WEEKLY
_STATEMENT_NOUNS: dict[FaMode, str] = {
    FaMode.INCOME: "income statement",
    FaMode.BALANCE: "balance sheet",
    FaMode.CASH_FLOW: "cash flow statement",
    FaMode.VALUATION: "valuation measures",
}


def header_line(
    symbol: str,
    state: FaState,
    table: StatementTable | None,
    now: dt.datetime,
    shown_periods: int | None = None,
) -> str:
    """Build the line above the grid.

    Args:
        symbol: The listing's Yahoo symbol.
        state: The mode in force.
        table: The stored table on screen, or ``None`` for a mode that reads none.
        now: The current time, which the age of the table is measured against.
        shown_periods: How many period columns the grid draws, or ``None`` when that
            is not known (before the grid has been laid out).

    Returns:
        The symbol and the mode, then for a table its period, currency, newest period
        date, ``showing <k> of <n> periods`` when the grid cannot draw every stored
        period, and age; a table older than ten days is flagged ``stale`` next to its
        age.
    """
    parts = [f"{_TITLE} {safe(symbol, _SYMBOL_CHARS)}", MODE_LABELS[state.mode]]
    if table is not None:
        parts += [
            PERIOD_WORDS[table.period_kind],
            _currency_text(table.currency),
            f"latest {_newest_period(table)}",
            *_hidden_periods_note(table, shown_periods),
            fetched_text(table.fetched_at, now),
        ]
    return _SEPARATOR.join(parts)


def _hidden_periods_note(
    table: StatementTable, shown_periods: int | None
) -> tuple[str, ...]:
    # A grid that hides older periods without saying so reads as if the history ended.
    stored = len(table.periods)
    if shown_periods is None or shown_periods >= stored:
        return ()
    return (f"showing {shown_periods} of {stored} periods",)


def _currency_text(currency: str | None) -> str:
    if currency is None:
        return currency_not_stored()
    return safe(currency_label(currency), _CURRENCY_CHARS)


def _newest_period(table: StatementTable) -> str:
    return table.periods[0].isoformat() if table.periods else _NO_DATE


def fetched_text(fetched_at: dt.datetime | None, now: dt.datetime) -> str:
    """Spell when a stored table was fetched, flagged when it is stale.

    Every FA mode refreshes weekly, so one threshold serves the statements, the
    valuation, the estimates and the surprises.

    Args:
        fetched_at: When the table was stored, or ``None`` when no stamp is known.
        now: The current time, which the age is measured against.

    Returns:
        ``fetched 4 h``, or ``stale, fetched 11.0 d`` once the age is over ten days;
        with no stamp known, ``stale, fetched unknown``.
    """
    seen = freshness(fetched_at, _FRESHNESS_DOMAIN, now)
    age = f"fetched {age_text(seen.age)}"
    return f"stale, {age}" if seen.stale else age


def missing_sentence(symbol: str, state: FaState, fa_read: FaData) -> str:
    """Say why a statement mode has no grid to draw.

    Args:
        symbol: The listing's Yahoo symbol.
        state: The mode and period in force, a statement mode.
        fa_read: What was read for the listing.

    Returns:
        For a listing with no statement group, the fund sentence for an ETF and the
        no-statements sentence for any other; otherwise that the group of the mode in
        force is not stored.
    """
    if not fa_read.overview:
        if is_fund(fa_read.instrument_type):
            return fund_has_no_statements(symbol)
        return no_data("statements", symbol)
    noun = _STATEMENT_NOUNS.get(state.mode, "statements")
    if state.has_period():
        noun = f"{PERIOD_WORDS[state.period]} {noun}"
    return no_data(noun, symbol)
