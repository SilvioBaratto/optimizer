"""The text of the OMON screen: a stored options snapshot as header, totals and ladder.

:func:`ladder` pairs the calls and puts of one expiry by strike and lays them out as one
table, :func:`expiry_summary` adds the volume and open interest of each side, and
:func:`options_header` builds the pinned header. Every rule about units, missing values
and which columns survive a narrow panel is decided here without a terminal; the view
only draws the strings and keeps the expiry the user chose.

Implied volatility is stored as a fraction (``0.3`` is 30 %) and printed as a percent;
it reaches 13.9 on illiquid contracts, which print as stored (``1387.5%``). Strikes and
prices are per share in the unit the listing is quoted in, which the ladder's heading
names over the strike column (pence for a ``GBp`` listing); nothing is converted. A
missing figure prints ``-`` and is never treated as zero: a total over no stored figure
is not given, and neither is a put to call ratio over a call total of zero. The
snapshot is stored once a week, so its age is judged against the weekly threshold.

Everything the table prints is a figure of the stored contracts or a sum or ratio named
here; the underlying's price is not shown, because the table stores the in-the-money
flag and a price compared with the strike here could disagree with it.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, NamedTuple

from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_fresh import Domain
from fund.tui._views.instrument_text import safe
from fund.tui._views.stored_text import (
    COLUMN_GAP,
    LINE_WIDTH,
    NO_VALUE,
    Column,
    bounded_width,
    header_text,
    table_lines,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from portopt_db.stored_views import ExpiryCount, OptionContract, OptionsView

__all__ = [
    "EXPIRY_CHIPS",
    "SIDE_HEADINGS",
    "ExpiryKey",
    "ExpirySummary",
    "LadderText",
    "OmonState",
    "chip_text",
    "expiry_summary",
    "ladder",
    "more_label",
    "nearest_index",
    "options_header",
    "pager_status",
    "price_unit",
    "selected_expiry",
    "stored_contracts",
    "summary_text",
]

# Only the nearest expiries get a chip; the others are reached with the pager keys.
EXPIRY_CHIPS = 8

_CODE = "OMON"
_SNAPSHOT_LABEL = "snapshot"
_NO_CURRENCY = "no currency"
# The options job runs weekly, so ten days is where a snapshot is called stale.
_STAMP_DOMAIN = Domain.WEEKLY
_SEPARATOR = "  "
_CALL = "call"
_PUT = "put"
_STRIKE = "strike"
_CALLS_LABEL = "calls"
_PUTS_LABEL = "puts"
# A ladder narrower than a bid and an ask on each side is not a ladder.
_MIN_SIDE_COLUMNS = 2
_ITM_MARK = "*"
_NO_MARK = ""
_CHOSEN_MARK = "● "
_NOT_CHOSEN_MARK = "  "
_NO_CONTRACTS = "no contracts stored for this expiry"


class ExpiryKey(NamedTuple):
    """What names one expiry read: the snapshot it belongs to and the expiry itself.

    Attributes:
        as_of: The snapshot date, from ``OptionsView.as_of``.
        expiry: The expiry date, one of ``OptionsView.expiries``.
    """

    as_of: dt.date
    expiry: dt.date


@dataclass(frozen=True)
class OmonState:
    """Which expiry of the snapshot the user is looking at.

    Attributes:
        expiry_index: The zero-based position in the snapshot's expiry list.
    """

    expiry_index: int = 0

    def next(self, expiries: Sequence[ExpiryCount]) -> OmonState:
        """Move to the next expiry; the last one stays where it is.

        Args:
            expiries: The snapshot's expiry list, which bounds the move.

        Returns:
            The new state.
        """
        return self.select(self.expiry_index + 1, expiries)

    def previous(self, expiries: Sequence[ExpiryCount]) -> OmonState:
        """Move to the previous expiry; the first one stays where it is.

        Args:
            expiries: The snapshot's expiry list, which bounds the move.

        Returns:
            The new state.
        """
        return self.select(self.expiry_index - 1, expiries)

    def select(self, position: int, expiries: Sequence[ExpiryCount]) -> OmonState:
        """Move to a given expiry, pulled to the nearest one the list has.

        Args:
            position: The zero-based position wanted.
            expiries: The snapshot's expiry list, which bounds the position.

        Returns:
            The new state; the first position for an empty list.
        """
        last = max(len(expiries) - 1, 0)
        return OmonState(min(max(position, 0), last))


@dataclass(frozen=True)
class ExpirySummary:
    """The totals of one expiry's contracts, by side.

    A total is ``None`` when no contract of that side stores the figure, which is not
    the same as a total of zero; a ratio is ``None`` when either total is unknown or the
    call total is zero.

    Attributes:
        contracts: How many contracts were summed.
        call_volume: The contracts traded today over the calls.
        put_volume: The contracts traded today over the puts.
        call_open_interest: The open contracts over the calls.
        put_open_interest: The open contracts over the puts.
        put_call_volume: Put volume divided by call volume.
        put_call_open_interest: Put open interest divided by call open interest.
    """

    contracts: int
    call_volume: int | None
    put_volume: int | None
    call_open_interest: int | None
    put_open_interest: int | None
    put_call_volume: Decimal | None
    put_call_open_interest: Decimal | None


@dataclass(frozen=True)
class LadderText:
    """The strike ladder of one expiry as text.

    Attributes:
        columns: The headings of the columns each side shows, the first of
            :data:`SIDE_HEADINGS` that fit the line.
        head: The two heading lines (the side labels over their columns, and the column
            names), or empty when no contract is stored.
        rows: One line for each strike, or the sentence that none is stored.
        strikes: How many lines the ladder has.
    """

    columns: tuple[str, ...]
    head: str
    rows: str
    strikes: int


@dataclass(frozen=True)
class _StrikeRow:
    strike: Decimal | None
    call: OptionContract | None
    put: OptionContract | None


@dataclass
class _Sides:
    calls: list[OptionContract] = field(default_factory=list)
    puts: list[OptionContract] = field(default_factory=list)


@dataclass(frozen=True)
class _Cells:
    """The text of every cell, built once so a narrower line can lay it out again."""

    calls: tuple[tuple[str, ...], ...]
    strikes: tuple[str, ...]
    puts: tuple[tuple[str, ...], ...]


def _price(value: Decimal | None) -> str:
    return format_value(value, UnitKind.PER_SHARE)


def _whole(value: int | None) -> str:
    return NO_VALUE if value is None else f"{value:,}"


def _in_the_money(in_the_money: bool | None) -> str:
    if in_the_money is None:
        return NO_VALUE
    return _ITM_MARK if in_the_money else _NO_MARK


# Listed from the figure a trader reads first to the one read last: a narrow line drops
# the columns from the end, so the mark goes before the last price and the volatility.
_SIDE_COLUMNS: tuple[tuple[str, Callable[[OptionContract], str]], ...] = (
    ("bid", lambda contract: _price(contract.bid)),
    ("ask", lambda contract: _price(contract.ask)),
    ("vol", lambda contract: _whole(contract.volume)),
    ("oi", lambda contract: _whole(contract.open_interest)),
    (
        "iv",
        lambda contract: format_value(contract.implied_volatility, UnitKind.PERCENT),
    ),
    ("last", lambda contract: _price(contract.last_price)),
    ("itm", lambda contract: _in_the_money(contract.in_the_money)),
)
SIDE_HEADINGS: tuple[str, ...] = tuple(heading for heading, _ in _SIDE_COLUMNS)


def options_header(
    symbol: str,
    name: str | None,
    as_of: dt.date,
    now: dt.datetime,
    width: int = LINE_WIDTH,
) -> str:
    """Build the pinned header: symbol, name and the snapshot with its age.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, or ``None`` when it has none.
        as_of: The snapshot date, from ``OptionsView.as_of``.
        now: The current time the age of the snapshot is measured against.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        ``OMON AAPL  Apple Inc.  snapshot 2026-12-11  age 1.5 d``, with ``stale,``
        before the age once the snapshot is older than ten days; on two lines when the
        name does not fit beside the rest. The unit of the prices is not here: it is in
        the ladder's heading, see :func:`ladder`.
    """
    # The table stores a date, not a time, so the snapshot counts from the start of its
    # day in UTC, the zone the database stamps in.
    stamp = dt.datetime.combine(as_of, dt.time.min, tzinfo=dt.timezone.utc)
    return header_text(
        _CODE,
        symbol,
        name,
        stamp,
        _STAMP_DOMAIN,
        now,
        bounded_width(width),
        label=_SNAPSHOT_LABEL,
    )


def nearest_index(options: OptionsView) -> int:
    """Find the place of the expiry the snapshot brought contracts for.

    Args:
        options: The snapshot; its ``first`` is the nearest expiry on or after the
            snapshot date, which is not always the first of the list.

    Returns:
        The zero-based place of that expiry in the list, or ``0`` when the snapshot
        brought none or the list does not hold it.
    """
    first = options.first
    if first is None:
        return 0
    for position, count in enumerate(options.expiries):
        if count.expiry == first.expiry:
            return position
    return 0


def chip_text(key: int, expiry: dt.date, *, chosen: bool) -> str:
    """Spell one expiry chip.

    Args:
        key: The key that picks the chip, 1 to :data:`EXPIRY_CHIPS`.
        expiry: The expiry date the chip stands for.
        chosen: Whether the chip is the expiry on screen; it is marked in its text too,
            so the choice never rests on colour.

    Returns:
        ``● 2 2026-12-24``, with two blanks in place of the mark for a chip not chosen.
    """
    mark = _CHOSEN_MARK if chosen else _NOT_CHOSEN_MARK
    return f"{mark}{key} {expiry.isoformat()}"


def more_label(expiries: Sequence[ExpiryCount]) -> str:
    """Count the expiries that have no chip.

    Args:
        expiries: The snapshot's expiry list.

    Returns:
        ``+16 more``, or an empty string when every expiry has a chip.
    """
    left_out = len(expiries) - EXPIRY_CHIPS
    return f"+{left_out} more" if left_out > 0 else ""


def selected_expiry(
    expiries: Sequence[ExpiryCount], state: OmonState
) -> dt.date | None:
    """Name the expiry a state points at.

    Args:
        expiries: The snapshot's expiry list.
        state: The user's place in it; one outside the list is pulled to the nearest.

    Returns:
        The expiry date, or ``None`` for an empty list.
    """
    if not expiries:
        return None
    return expiries[state.select(state.expiry_index, expiries).expiry_index].expiry


def stored_contracts(expiries: Sequence[ExpiryCount], expiry: dt.date) -> int | None:
    """Look up how many contracts the database holds for an expiry.

    Args:
        expiries: The snapshot's expiry list with its counts.
        expiry: The expiry date asked about.

    Returns:
        The stored count, which can exceed what was loaded, or ``None`` when the list
        does not hold the expiry.
    """
    return next((count.contracts for count in expiries if count.expiry == expiry), None)


def pager_status(
    expiries: Sequence[ExpiryCount],
    selected: int,
    showing: dt.date | None = None,
) -> str:
    """Name the expiry that is chosen, where it sits in the list and what has no chip.

    Args:
        expiries: The snapshot's expiry list.
        selected: The zero-based place of the chosen expiry; one outside the list is
            pulled to the nearest.
        showing: The expiry whose contracts are on screen, or ``None`` when they are
            the chosen expiry's. They differ while the chosen expiry is read and stay
            different when that read failed, so the line states the fact instead of
            promising that the contracts are on their way.

    Returns:
        ``expiry 2026-12-24 (2 of 24)  showing 2026-12-17  +16 more``, or an empty
        string for no expiry.
    """
    if not expiries:
        return ""
    place = min(max(selected, 0), len(expiries) - 1)
    chosen = expiries[place].expiry
    parts = [f"expiry {chosen.isoformat()} ({place + 1} of {len(expiries)})"]
    if showing is not None and showing != chosen:
        parts.append(f"showing {showing.isoformat()}")
    more = more_label(expiries)
    if more:
        parts.append(more)
    return _SEPARATOR.join(parts)


def expiry_summary(contracts: Sequence[OptionContract]) -> ExpirySummary:
    """Add the volume and open interest of an expiry's calls and puts.

    Args:
        contracts: The contracts of one expiry; one whose type is neither call nor put
            counts in no total.

    Returns:
        The totals and the put to call ratios. A missing figure is left out of a total,
        and a side that stores none has no total; see :class:`ExpirySummary`.
    """
    calls = [contract for contract in contracts if _kind(contract) == _CALL]
    puts = [contract for contract in contracts if _kind(contract) == _PUT]
    call_volume = _total(contract.volume for contract in calls)
    put_volume = _total(contract.volume for contract in puts)
    call_interest = _total(contract.open_interest for contract in calls)
    put_interest = _total(contract.open_interest for contract in puts)
    return ExpirySummary(
        contracts=len(contracts),
        call_volume=call_volume,
        put_volume=put_volume,
        call_open_interest=call_interest,
        put_open_interest=put_interest,
        put_call_volume=_ratio(put_volume, call_volume),
        put_call_open_interest=_ratio(put_interest, call_interest),
    )


def summary_text(
    expiry: dt.date,
    summary: ExpirySummary,
    stored: int | None,
    width: int = LINE_WIDTH,
) -> str:
    """Lay the totals of the expiry on screen out as a small table.

    Args:
        expiry: The expiry the contracts belong to.
        summary: The totals, from :func:`expiry_summary`.
        stored: How many contracts the expiry holds in the database, or ``None`` when
            that is not known; the heading says so when it is more than were loaded.
        width: The width of a line, from ``stored_text.layout_width``.

    Returns:
        Three lines: the expiry and its contract count over the call, put and put to
        call columns, then the volume row and the open interest row.
    """
    title = f"expiry {expiry.isoformat()}{_SEPARATOR}{_contracts_text(summary, stored)}"
    columns = (
        Column(title, ("volume", "open interest")),
        Column(
            _CALLS_LABEL,
            (_whole(summary.call_volume), _whole(summary.call_open_interest)),
            right=True,
        ),
        Column(
            _PUTS_LABEL,
            (_whole(summary.put_volume), _whole(summary.put_open_interest)),
            right=True,
        ),
        Column(
            "put/call",
            (
                format_value(summary.put_call_volume, UnitKind.RATIO),
                format_value(summary.put_call_open_interest, UnitKind.RATIO),
            ),
            right=True,
        ),
    )
    return "\n".join(table_lines(columns, bounded_width(width)))


def price_unit(currency: str | None) -> str:
    """Name the unit of every strike and price of a listing's ladder.

    Args:
        currency: The listing's quote currency as stored, or ``None`` when none is.

    Returns:
        The currency's label (``pence`` for ``GBp``), or ``no currency`` when none is
        stored: the longer ``currency not stored`` would not fit over the strike column
        of a ladder on an 80-column terminal.
    """
    return currency_label(currency) or _NO_CURRENCY


def ladder(
    contracts: Sequence[OptionContract], width: int, unit: str = ""
) -> LadderText:
    """Pair the calls and puts of one expiry by strike and lay them out as a table.

    Args:
        contracts: The contracts of one expiry, in any order.
        width: The width of a line, from ``stored_text.layout_width``; a value outside
            the bounds of the instrument screens is brought inside them.
        unit: The unit of every strike and price, from :func:`price_unit`; it is printed
            over the strike column in the heading. Empty prints none.

    Returns:
        The ladder: calls on the left, the strike in the middle, puts on the right, one
        line for each strike in ascending order. A strike with a contract on one side
        only leaves the other side blank, while a stored contract with a missing figure
        prints ``-``. Columns are dropped from the end of :data:`SIDE_HEADINGS` until no
        line is wider than the width, but never below a bid and an ask. A contract with
        no finite strike gets a line of its own after the others.
    """
    rows = _strike_rows(contracts)
    if not rows:
        return LadderText((), "", _NO_CONTRACTS, 0)
    line_width = bounded_width(width)
    cells = _Cells(
        calls=_side_cells([row.call for row in rows]),
        strikes=tuple(_price(row.strike) for row in rows),
        puts=_side_cells([row.put for row in rows]),
    )
    shown = len(SIDE_HEADINGS)
    lines = _laid_out(cells, shown, line_width)
    while shown > _MIN_SIDE_COLUMNS and max(len(line) for line in lines) > line_width:
        shown -= 1
        lines = _laid_out(cells, shown, line_width)
    return LadderText(
        columns=SIDE_HEADINGS[:shown],
        head=_head(lines[0], unit),
        rows="\n".join(lines[1:]),
        strikes=len(rows),
    )


def _kind(contract: OptionContract) -> str:
    return contract.option_type.strip().lower()


def _total(figures: Iterable[int | None]) -> int | None:
    stored = [figure for figure in figures if figure is not None]
    return sum(stored) if stored else None


def _ratio(numerator: int | None, denominator: int | None) -> Decimal | None:
    if numerator is None or not denominator:
        return None
    return Decimal(numerator) / Decimal(denominator)


def _contracts_text(summary: ExpirySummary, stored: int | None) -> str:
    loaded = summary.contracts
    if stored is not None and stored > loaded:
        return f"{loaded:,} of {stored:,} contracts"
    return f"{loaded:,} contract" if loaded == 1 else f"{loaded:,} contracts"


def _strike_rows(contracts: Sequence[OptionContract]) -> list[_StrikeRow]:
    placed: dict[Decimal, _Sides] = {}
    unplaced: list[_StrikeRow] = []
    for contract in contracts:
        kind = _kind(contract)
        if kind not in (_CALL, _PUT):
            continue
        if contract.strike is None or not contract.strike.is_finite():
            unplaced.append(_alone(contract, kind))
            continue
        sides = placed.setdefault(contract.strike, _Sides())
        (sides.calls if kind == _CALL else sides.puts).append(contract)
    paired = [
        _StrikeRow(strike, call, put)
        for strike in sorted(placed)
        for call, put in itertools.zip_longest(
            placed[strike].calls, placed[strike].puts
        )
    ]
    return [*paired, *unplaced]


def _alone(contract: OptionContract, kind: str) -> _StrikeRow:
    # Without a strike there is nothing to pair it with.
    if kind == _CALL:
        return _StrikeRow(None, contract, None)
    return _StrikeRow(None, None, contract)


def _side_cells(
    contracts: Sequence[OptionContract | None],
) -> tuple[tuple[str, ...], ...]:
    # A side with no contract at the strike is blank, which a stored contract with a
    # missing figure (``-``) is never.
    return tuple(
        tuple("" if contract is None else cell(contract) for contract in contracts)
        for _, cell in _SIDE_COLUMNS
    )


def _laid_out(cells: _Cells, shown: int, width: int) -> tuple[str, ...]:
    headings = SIDE_HEADINGS[:shown]
    calls = [
        Column(heading, column, right=True)
        for heading, column in zip(headings, cells.calls[:shown], strict=True)
    ]
    puts = [
        Column(heading, column, right=True)
        for heading, column in zip(headings, cells.puts[:shown], strict=True)
    ]
    strikes = Column(_STRIKE, cells.strikes, right=True)
    return table_lines((*calls, strikes, *puts), width)


def _head(headings: str, unit: str) -> str:
    # The strike column is right-aligned, so its heading ends where the column does and
    # the puts start one gap after it. The unit ends there too, over the strikes.
    strike_ends = headings.index(_STRIKE) + len(_STRIKE)
    room = strike_ends - len(_CALLS_LABEL) - 1
    calls = _CALLS_LABEL
    if unit and room > 0:
        calls = f"{calls} {safe(unit, room).rjust(room)}"
    band = calls.ljust(strike_ends + COLUMN_GAP) + _PUTS_LABEL
    return f"{band}\n{headings}"
