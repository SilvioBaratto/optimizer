"""The text of the ANR screen: stored analyst data turned into labelled lines.

:func:`build_anr_text` lays the header, the rating distribution and the price-target
block out as plain text lines, and :func:`actions_page` one page of the rating-change
table. Every rule about units, missing values, the price marker and widths is decided
here without a terminal; the view only draws the strings.

Text that came from the database passes through ``instrument_text.safe`` after its line
breaks are folded to spaces, so a firm name cannot add a row to the table. Rich markup
is left in as literal characters and the widget layer draws the lines with markup
interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import TYPE_CHECKING

from fund.tui._views.instrument_format import UnitKind, currency_label, format_value
from fund.tui._views.instrument_fresh import Domain, age_text, freshness
from fund.tui._views.instrument_text import currency_not_stored, safe

if TYPE_CHECKING:
    from collections.abc import Sequence

    from portopt_db.instrument_views import (
        AnalystAction,
        AnalystView,
        PriceTarget,
        RecommendationRow,
    )

__all__ = [
    "LINE_WIDTH",
    "MAX_LINE_WIDTH",
    "PAGE_SIZE",
    "ActionsPage",
    "AnrData",
    "AnrText",
    "actions_page",
    "analyst_count",
    "build_anr_text",
    "layout_width",
    "page_count",
]

# The view of an 80-column terminal is 78 wide and its scroll bar takes two.
LINE_WIDTH = 76
# Past this a line is harder to read than the extra bar length is worth.
MAX_LINE_WIDTH = 120
PAGE_SIZE = 25

_SCROLLBAR_COLUMNS = 2
_NO_VALUE = "-"
_RULE = "─"
_TITLE = "ANR"
_SEPARATOR = "  "
_SYMBOL_CHARS = 16
# Yahoo refreshes analyst ratings and targets every day, so four days (a long weekend)
# is the point where the snapshot is called stale.
_STAMP_DOMAIN = Domain.DAILY

_PERIOD_HEADING = "period"
_BUCKETS = ("strong buy", "buy", "hold", "sell", "strong sell")
_LABEL_WIDTH = 14
_COUNT_WIDTH = 4
# One space between a bar and its count, one before the next column.
_CELL_PADDING = 2
_EIGHTHS = 8
_FULL_BLOCK = "█"
_PARTIAL_BLOCKS = ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")
_NOW_LABEL = "now"
# Bounded so a stored label of thousands of digits is never turned into an integer.
_PERIOD_OFFSET = re.compile(r"-(\d{1,4})m")
_NO_OLDER_SNAPSHOT = "no older snapshot to compare"

_TARGET_LABEL_WIDTH = 17
_FIGURE_CHARS = 20
_UNIT_CHARS = 24
_MARKER = "●"
_TRACK = "─"
_LEFT_CAP = "├"
_RIGHT_CAP = "┤"
# Two spaces and the two caps around the track.
_BAR_FRAME = 4
_MIN_TRACK = 3
_UPSIDE_PLACES = Decimal("0.1")
_WHOLE = Decimal(1)
_PERCENT = Decimal(100)
# Exact for any stored figure, so a value near the limit of a numeric column never
# raises where the default 28 digits would.
_CONTEXT = Context(prec=400, rounding=ROUND_HALF_UP)

_DATE_WIDTH = 10
_ACTION_WIDTH = 10
_COLUMN_GAP = 2
_GRADES_SEPARATOR = " -> "
# What the date, the action and the three gaps leave to the firm and the grades.
_FIXED_ACTION_COLUMNS = _DATE_WIDTH + _ACTION_WIDTH + 3 * _COLUMN_GAP
# Grades are longer than firm names ("Market Perform -> Outperform"), so they get more.
_FIRM_SHARE_PERCENT = 40
_ACTION_WORDS = {
    "up": "upgrade",
    "down": "downgrade",
    "init": "initiated",
    "main": "maintained",
    "reit": "reiterated",
}


@dataclass(frozen=True)
class AnrData:
    """What the ANR screen reads for one listing.

    Attributes:
        analysts: The stored ratings, price targets and rating changes.
        price: The listing's last price from its profile, in the unit the price targets
            use; ``None`` when the profile has none or none is stored.
    """

    analysts: AnalystView
    price: Decimal | None


@dataclass(frozen=True)
class AnrText:
    """The pinned header and the two blocks that depend on the panel width.

    Attributes:
        header: The one-line header with the stale flag and the age.
        ratings: The rating distribution and its change against the oldest snapshot.
        target: The price-target block with its range bar.
    """

    header: str
    ratings: str
    target: str


@dataclass(frozen=True)
class ActionsPage:
    """One page of the rating-change table.

    Attributes:
        title: The rule that opens the block.
        status: ``showing 1-25 of 981``, or empty when no change is loaded.
        table: The column names and one row for each change of the page, or ``-``.
        page: The zero-based page this is, after it was pulled inside the loaded rows.
        pages: How many pages the loaded rows make, at least one.
    """

    title: str
    status: str
    table: str
    page: int
    pages: int


@dataclass(frozen=True)
class _Columns:
    """The geometry of one bucket column of the rating table."""

    cell: int
    bar: int


def layout_width(panel_width: int) -> int:
    """Turn the width of the view into the width of the text lines.

    Args:
        panel_width: The width of the view in terminal columns, scroll bar included;
            zero before the view has been laid out.

    Returns:
        The panel width less the scroll bar, never under :data:`LINE_WIDTH` (the width
        of an 80-column terminal) and never over :data:`MAX_LINE_WIDTH`.
    """
    return min(max(panel_width - _SCROLLBAR_COLUMNS, LINE_WIDTH), MAX_LINE_WIDTH)


def page_count(loaded: int) -> int:
    """Count the pages that ``loaded`` rating changes make.

    Args:
        loaded: How many rating changes were loaded.

    Returns:
        The number of pages of :data:`PAGE_SIZE` rows, at least one.
    """
    return max(1, -(-loaded // PAGE_SIZE))


def analyst_count(rows: Sequence[RecommendationRow]) -> int | None:
    """Count the analysts of the current rating snapshot.

    Args:
        rows: The rating snapshots in the order they were read.

    Returns:
        The sum of the five buckets of the first ``0m`` row, a bucket that is not
        stored counting as nothing, or ``None`` when there is no such row or none of
        its buckets is stored.
    """
    current = next((row for row in rows if row.period == "0m"), None)
    if current is None:
        return None
    stored = [count for count in _bucket_counts(current) if count is not None]
    return sum(stored) if stored else None


def build_anr_text(
    symbol: str,
    anr: AnrData,
    currency: str | None,
    now: dt.datetime,
    width: int = LINE_WIDTH,
) -> AnrText:
    """Lay the header, the ratings and the price target out as text lines.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        anr: The stored analyst data and the listing's price.
        currency: The listing's quote currency, the unit of the price targets;
            ``None`` when none is stored.
        now: The current time the age of the data is measured against.
        width: The width of a line, from :func:`layout_width`; a value outside
            :data:`LINE_WIDTH` and :data:`MAX_LINE_WIDTH` is brought inside.

    Returns:
        The header and the two blocks. No line is longer than the width; a database
        text that does not fit is cut with an ellipsis.
    """
    line_width = _bounded(width)
    return AnrText(
        header=_header(symbol, anr.analysts, now),
        ratings=_ratings(anr.analysts.recommendations, line_width),
        target=_target(anr.analysts.target, anr.price, currency, line_width),
    )


def actions_page(
    analysts: AnalystView, page: int = 0, width: int = LINE_WIDTH
) -> ActionsPage:
    """Lay one page of the loaded rating changes out as a table.

    Args:
        analysts: The stored analyst data; its loaded changes are paged, newest first.
        page: The zero-based page wanted; one outside the loaded rows is pulled to the
            nearest page that exists.
        width: The width of a line, from :func:`layout_width`.

    Returns:
        The title, the status text, the table and the page that was drawn.
    """
    line_width = _bounded(width)
    pages = page_count(len(analysts.actions))
    shown_page = min(max(page, 0), pages - 1)
    first = shown_page * PAGE_SIZE
    shown = analysts.actions[first : first + PAGE_SIZE]
    return ActionsPage(
        title=_titled("Rating changes", line_width),
        status=_status(
            first, len(shown), len(analysts.actions), analysts.actions_total
        ),
        table=_actions_table(shown, line_width),
        page=shown_page,
        pages=pages,
    )


def _bounded(width: int) -> int:
    return min(max(width, LINE_WIDTH), MAX_LINE_WIDTH)


def _text(text: str | None, limit: int) -> str:
    """Make one line of stored text: line breaks become spaces, controls are removed."""
    return safe(None if text is None else " ".join(text.split()), limit)


def _titled(title: str, width: int) -> str:
    return f"{_RULE} {title} ".ljust(width, _RULE)


def _bucket_counts(row: RecommendationRow) -> tuple[int | None, ...]:
    return (row.strong_buy, row.buy, row.hold, row.sell, row.strong_sell)


# --- the header -------------------------------------------------------------------


def _header(symbol: str, analysts: AnalystView, now: dt.datetime) -> str:
    count = analyst_count(analysts.recommendations)
    people = _NO_VALUE if count is None else str(count)
    noun = "analyst" if count == 1 else "analysts"
    parts = (
        f"{_TITLE} {_text(symbol, _SYMBOL_CHARS)}",
        f"{people} {noun}",
        _stamp(_stamp_of(analysts), now),
    )
    return _SEPARATOR.join(parts)


def _stamp_of(analysts: AnalystView) -> dt.datetime | None:
    if analysts.recommendations_updated_at is not None:
        return analysts.recommendations_updated_at
    return None if analysts.target is None else analysts.target.updated_at


def _stamp(updated_at: dt.datetime | None, now: dt.datetime) -> str:
    seen = freshness(updated_at, _STAMP_DOMAIN, now)
    day = _NO_VALUE if updated_at is None else updated_at.date().isoformat()
    age = f"age {age_text(seen.age)}"
    state = f"stale, {age}" if seen.stale else age
    return f"updated {day}{_SEPARATOR}{state}"


# --- the rating distribution --------------------------------------------------------


def _columns(width: int) -> _Columns:
    cell = (width - _LABEL_WIDTH) // len(_BUCKETS)
    return _Columns(cell=cell, bar=cell - _COUNT_WIDTH - _CELL_PADDING)


def _ratings(rows: Sequence[RecommendationRow], width: int) -> str:
    title = _titled("Ratings (analysts in each bucket)", width)
    if not rows:
        return "\n".join([title, _NO_VALUE])
    columns = _columns(width)
    largest = max(
        (count for row in rows for count in _bucket_counts(row) if count is not None),
        default=0,
    )
    lines = [title, _bucket_header(columns)]
    lines += [_rating_row(row, columns, largest) for row in rows]
    return "\n".join([*lines, *_changes(rows, columns, width)])


def _bucket_header(columns: _Columns) -> str:
    names = "".join(name.ljust(columns.cell) for name in _BUCKETS)
    return f"{_PERIOD_HEADING:<{_LABEL_WIDTH}}{names}".rstrip()


def _rating_row(row: RecommendationRow, columns: _Columns, largest: int) -> str:
    cells = "".join(
        _bar(count, largest, columns.bar).ljust(columns.bar)
        + f" {_count_text(count):>{_COUNT_WIDTH}} "
        for count in _bucket_counts(row)
    )
    return f"{_period_label(row.period):<{_LABEL_WIDTH}}{cells}".rstrip()


def _bar(count: int | None, largest: int, glyphs: int) -> str:
    if count is None or count <= 0 or largest <= 0:
        return ""
    full_bar = glyphs * _EIGHTHS
    # A count that exists always shows at least the thinnest sliver.
    eighths = max(1, (count * full_bar + largest // 2) // largest)
    whole, part = divmod(min(eighths, full_bar), _EIGHTHS)
    return _FULL_BLOCK * whole + _PARTIAL_BLOCKS[part]


def _count_text(count: int | None) -> str:
    return _NO_VALUE if count is None else safe(str(count), _COUNT_WIDTH)


def _period_label(period: str) -> str:
    if period == "0m":
        return _NOW_LABEL
    offset = _PERIOD_OFFSET.fullmatch(period)
    if offset is None:
        return _text(period, _LABEL_WIDTH - 1)
    months = int(offset[1])
    unit = "month" if months == 1 else "months"
    return _text(f"{months} {unit} ago", _LABEL_WIDTH - 1)


def _changes(
    rows: Sequence[RecommendationRow], columns: _Columns, width: int
) -> list[str]:
    *newer, oldest = rows
    if not newer:
        return [_NO_OLDER_SNAPSHOT]
    title = _titled(f"Change against {_period_label(oldest.period)}", width)
    return [
        title,
        _bucket_header(columns),
        *(_change_row(row, oldest, columns) for row in newer),
    ]


def _change_row(
    row: RecommendationRow, oldest: RecommendationRow, columns: _Columns
) -> str:
    # Each change sits under the count it belongs to, so the bars' room stays blank.
    blank_bar = " " * (columns.bar + 1)
    cells = "".join(
        f"{blank_bar}{_change_text(count, before):>{_COUNT_WIDTH}} "
        for count, before in zip(
            _bucket_counts(row), _bucket_counts(oldest), strict=True
        )
    )
    return f"{_period_label(row.period):<{_LABEL_WIDTH}}{cells}".rstrip()


def _change_text(count: int | None, before: int | None) -> str:
    if count is None or before is None:
        return _NO_VALUE
    difference = count - before
    return "0" if difference == 0 else safe(f"{difference:+d}", _COUNT_WIDTH)


# --- the price target -----------------------------------------------------------------


def _target(
    target: PriceTarget | None,
    price: Decimal | None,
    currency: str | None,
    width: int,
) -> str:
    unit = currency_label(currency) or currency_not_stored()
    title = _titled(f"Price target ({_text(unit, _UNIT_CHARS)})", width)
    if target is None:
        return "\n".join([title, _NO_VALUE])
    bar = _range_bar(target, price, width)
    price_text = _money(price) + (f" {_MARKER}" if bar else "")
    rows = [
        _target_row("Low target", _money(target.low)),
        _target_row("Mean target", _money(target.mean)),
        _target_row("Median target", _money(target.median)),
        _target_row("High target", _money(target.high)),
        _target_row("Current price", price_text),
    ]
    upside = _upside(target.mean, price)
    if upside is not None:
        rows.append(_target_row("Upside to mean", upside))
    if bar:
        rows.append(bar)
    return "\n".join([title, *rows])


def _target_row(label: str, value: str) -> str:
    return f"{label:<{_TARGET_LABEL_WIDTH}}{value}"


def _money(value: Decimal | None) -> str:
    # The unit is named once, in the title, so a figure carries none.
    return safe(format_value(value, UnitKind.PER_SHARE), _FIGURE_CHARS)


def _finite(value: Decimal | None) -> Decimal | None:
    return value if value is not None and value.is_finite() else None


def _upside(mean: Decimal | None, price: Decimal | None) -> str | None:
    mean, price = _finite(mean), _finite(price)
    if mean is None or price is None or price == 0:
        return None
    ratio_less_one = _CONTEXT.subtract(_CONTEXT.divide(mean, price), 1)
    rounded = _CONTEXT.quantize(
        _CONTEXT.multiply(ratio_less_one, _PERCENT), _UPSIDE_PLACES
    )
    # A change that rounds to nothing carries no sign, and never a negative zero.
    spelled = f"{abs(rounded)}" if rounded == 0 else f"{rounded:+}"
    return safe(f"{spelled}%", _FIGURE_CHARS)


def _range_bar(target: PriceTarget, price: Decimal | None, width: int) -> str:
    low, high, last = _finite(target.low), _finite(target.high), _finite(price)
    if low is None or high is None or last is None or low > high:
        return ""
    low_text, high_text = _money(low), _money(high)
    track_width = width - len(low_text) - len(high_text) - _BAR_FRAME
    if track_width < _MIN_TRACK:
        return ""
    at = _marker_at(last, low, high, track_width)
    track = _TRACK * at + _MARKER + _TRACK * (track_width - at - 1)
    return f"{low_text} {_LEFT_CAP}{track}{_RIGHT_CAP} {high_text}"


def _marker_at(price: Decimal, low: Decimal, high: Decimal, track_width: int) -> int:
    """Place the price on the track; one outside the range sits on the nearer end."""
    if price <= low:
        return 0
    if price >= high:
        return track_width - 1
    share = _CONTEXT.divide(_CONTEXT.subtract(price, low), _CONTEXT.subtract(high, low))
    along = _CONTEXT.multiply(share, track_width - 1)
    return int(_CONTEXT.quantize(along, _WHOLE))


# --- the rating changes ---------------------------------------------------------------


def _status(first: int, shown: int, loaded: int, total: int) -> str:
    if loaded == 0:
        return ""
    # A total below what was loaded would contradict the table, so the larger stands.
    known = max(total, loaded)
    text = f"showing {first + 1}-{first + shown} of {known}"
    return f"{text} (newest {loaded} loaded)" if known > loaded else text


def _actions_table(shown: Sequence[AnalystAction], width: int) -> str:
    if not shown:
        return _NO_VALUE
    firm_width, grades_width = _action_columns(width)
    header = _action_line(
        "date", "firm", "from -> to", "action", firm_width, grades_width
    )
    rows = [_action_row(change, firm_width, grades_width) for change in shown]
    return "\n".join([header, *rows])


def _action_columns(width: int) -> tuple[int, int]:
    room = width - _FIXED_ACTION_COLUMNS
    firm_width = room * _FIRM_SHARE_PERCENT // 100
    return firm_width, room - firm_width


def _action_row(change: AnalystAction, firm_width: int, grades_width: int) -> str:
    before, after = _fit_pair(
        change.from_grade, change.to_grade, grades_width - len(_GRADES_SEPARATOR)
    )
    return _action_line(
        change.action_date.isoformat(),
        _text(change.firm, firm_width),
        f"{before}{_GRADES_SEPARATOR}{after}",
        _action_word(change.action),
        firm_width,
        grades_width,
    )


def _action_line(
    day: str, firm: str, grades: str, action: str, firm_width: int, grades_width: int
) -> str:
    gap = " " * _COLUMN_GAP
    return (
        f"{day:<{_DATE_WIDTH}}{gap}{firm:<{firm_width}}{gap}"
        f"{grades:<{grades_width}}{gap}{action}"
    ).rstrip()


def _action_word(code: str | None) -> str:
    word = None if code is None else _ACTION_WORDS.get(code)
    return word or _text(code, _ACTION_WIDTH)


def _fit_pair(first: str | None, second: str | None, room: int) -> tuple[str, str]:
    """Cut two grades to share ``room``; a short one leaves its slack to the other."""
    left, right = _text(first, room), _text(second, room)
    if len(left) + len(right) <= room:
        return left, right
    half = room // 2
    if len(left) <= half:
        return left, _text(second, room - len(left))
    if len(right) <= room - half:
        return _text(first, room - len(right)), right
    return _text(first, half), _text(second, room - half)
