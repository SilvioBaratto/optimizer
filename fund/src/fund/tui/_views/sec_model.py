"""The text of the SEC hub: what is stored for one listing, one row for each screen.

:func:`build_sec_rows` turns a ``SecuritySummary`` (fetch stamps, counts and the newest
period dates, never a figure) into a row for each screen that opens the listing, with
the stale flag and the age of what the row opens, and :func:`build_sec_header` spells
the line above them. Every rule about what a row says, which rows a listing has, when a
row counts as stale, what a listing with nothing stored prints and where a long row
breaks is decided here, so the view only has to draw the strings.

Text that came from the database (the name) passes through ``instrument_text.safe``
after its line breaks are folded to spaces; Rich markup is left in as literal characters
and the widget layer draws the lines with markup interpretation off.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

import datetime as dt
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING

from portopt_db.instrument_views import PeriodKind, StatementKind

from fund.tui._views.instrument_fresh import Domain, Freshness, freshness
from fund.tui._views.instrument_fresh import age_text as age_words
from fund.tui._views.instrument_text import is_fund, safe

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from portopt_db.instrument_views import SecuritySummary, StatementSummary

__all__ = [
    "LINE_WIDTH",
    "MARKER",
    "ROW_KEYS",
    "SEPARATOR",
    "SecData",
    "SecRow",
    "build_sec_header",
    "build_sec_rows",
    "row_label",
    "wrap_row",
]

# The view of an 80-column terminal is 78 wide; the header stays inside it as the other
# instrument screens' lines do.
LINE_WIDTH = 76
MARKER = "▸"
ROW_KEYS = (
    "gp",
    "des",
    "fa",
    "anr",
    "hds",
    "ins",
    "omon",
    "fil",
    "n",
    "evt",
    "hold",
    "mix",
)
SEPARATOR = "  "

_TITLE = "SEC"
_NO_VALUE = "-"
_SYMBOL_CHARS = 16
_CODES = {
    "gp": "GP",
    "des": "DES",
    "fa": "FA",
    "anr": "ANR",
    "hds": "HDS",
    "ins": "INS",
    "omon": "OMON",
    "fil": "FIL",
    "n": "N",
    "evt": "EVT",
    "hold": "HOLD",
    "mix": "MIX",
}
# Every label is as wide as the longest code, so the texts line up.
_CODE_WIDTH = max(len(code) for code in _CODES.values())
_CHART_TEXT = "price chart"
_FUND_NO_STATEMENTS = "no statements (fund)"
_NONE_STORED = "none stored"
# The profile, the analyst data, the holders, insiders, news and events are rewritten
# every day; the statements, the options snapshot and the fund data every week.
_DAILY = Domain.DAILY
_WEEKLY = Domain.WEEKLY
_LATEST = dt.timedelta.max


@dataclass(frozen=True)
class SecData:
    """What the SEC hub reads for one listing.

    Attributes:
        summary: The stamps and counts stored for the listing.
        instrument_type: The profile's ``STOCK`` or ``ETF``, read only while the listing
            has no statement group, else ``None``.
    """

    summary: SecuritySummary
    instrument_type: str | None


@dataclass(frozen=True)
class SecRow:
    """One row of the hub: a screen, what is stored for it and how fresh that is.

    Attributes:
        key: The function key the row opens.
        code: The function code shown in front of the row.
        segments: What is stored, one phrase for each part, without its freshness.
        stale: ``True`` when what the row opens is older than its domain allows. A row
            that holds nothing stored, or reads nothing, is never stale: there is no
            figure to age.
        age_text: The age spelled for the line (``4 h``, ``1.4 d`` or ``unknown``), or
            empty for a row with no age to show.
        after_age: What follows the freshness, for a row whose age belongs to a figure
            in the middle of it: the news row puts the age beside its fetch stamp and
            the newest article after it, so the age is never read as the article's.
    """

    key: str
    code: str
    segments: tuple[str, ...]
    stale: bool
    age_text: str
    after_age: tuple[str, ...] = ()

    @property
    def summary(self) -> str:
        """What is stored, without its freshness, the segments apart by two spaces."""
        return SEPARATOR.join((*self.segments, *self.after_age))

    @property
    def freshness_text(self) -> str:
        """The flag and the age (``stale, age 11.0 d``), empty for a row with no age."""
        if not self.age_text:
            return ""
        age = f"age {self.age_text}"
        return f"stale, {age}" if self.stale else age

    @property
    def parts(self) -> tuple[str, ...]:
        """The segments, the freshness when there is one, then what follows it.

        A row wraps by these, so a part moves to the next line whole.
        """
        freshness_text = self.freshness_text
        age = (freshness_text,) if freshness_text else ()
        return (*self.segments, *age, *self.after_age)

    @property
    def text(self) -> str:
        """The whole row: what is stored, then the flag and the age when it has one."""
        return SEPARATOR.join(self.parts)


def build_sec_header(symbol: str, name: str | None) -> str:
    """Spell the line above the rows.

    Args:
        symbol: The Yahoo symbol the screen was asked for, as given.
        name: The listing's name, or ``None`` for a listing without one.

    Returns:
        ``SEC <symbol>  <name>`` with ``-`` for a missing name, never longer than
        :data:`LINE_WIDTH`; a longer name is cut with an ellipsis.
    """
    lead = f"{_TITLE} {safe(symbol, _SYMBOL_CHARS)}"
    # The name is the only part of unbounded length, so it takes what the lead leaves.
    room = LINE_WIDTH - len(lead) - len(SEPARATOR)
    return f"{lead}{SEPARATOR}{_one_line(name, room)}"


def build_sec_rows(
    instrument_type: str | None, summary: SecuritySummary | None, now: dt.datetime
) -> tuple[SecRow, ...]:
    """Lay what is stored for one listing out as one row for each screen.

    Args:
        instrument_type: The profile's ``STOCK`` or ``ETF`` when it was read, else
            ``None``; it only tells a fund from a stock that stores no statement.
        summary: The stamps and counts stored for the listing, or ``None`` for a listing
            with nothing stored. Its ``instrument_type`` decides whether the listing
            has the two rows of a fund.
        now: The current time the ages are measured against.

    Returns:
        The rows in the order of :data:`ROW_KEYS`, one for each key whatever is stored,
        except that ``HOLD`` and ``MIX`` are there for a fund only: a screen with
        nothing stored for it says so in its own row. ``CAL`` has no row, because it
        follows no listing.
    """
    rows = _rows_of_every_listing(instrument_type, summary, now)
    if summary is None or not is_fund(summary.instrument_type):
        return rows
    return (*rows, _fund_holdings_row(summary, now), _mix_row(summary, now))


def _rows_of_every_listing(
    instrument_type: str | None, summary: SecuritySummary | None, now: dt.datetime
) -> tuple[SecRow, ...]:
    return (
        _plain_row("gp", _CHART_TEXT),
        _profile_row(summary, now),
        _statements_row(instrument_type, summary, now),
        _analysts_row(summary, now),
        _holders_row(summary, now),
        _insiders_row(summary, now),
        _options_row(summary, now),
        _filings_row(summary),
        _news_row(summary, now),
        _events_row(summary, now),
    )


def row_label(row: SecRow, selected: bool) -> str:
    """Spell the cursor and the code in front of a row.

    Args:
        row: The row.
        selected: Whether the cursor is on the row. The marker is a glyph, so the
            selection never rests on colour alone.

    Returns:
        The marker or a space, then the code padded to the longest code, then the gap to
        the text. Every label is as wide, so the texts line up.
    """
    marker = MARKER if selected else " "
    return f"{marker} {row.code:<{_CODE_WIDTH}}{SEPARATOR}"


def wrap_row(row: SecRow, room: int) -> tuple[str, ...]:
    """Break a row into lines no wider than ``room``, between its parts.

    A part moves to the next line whole, so a date never loses its ``to`` and the age
    never splits from its flag; a general-purpose wrapper breaks at any space.

    Args:
        row: The row to lay out.
        room: The characters a line may hold, what is left of the panel after the label.

    Returns:
        The lines, at least one. A single part wider than ``room`` is cut into lines of
        ``room`` characters instead of running off the edge.
    """
    width = max(room, 1)
    lines: list[str] = []
    current = ""
    for part in row.parts:
        joined = SEPARATOR.join((current, part)) if current else part
        if len(joined) <= width:
            current = joined
            continue
        if current:
            lines.append(current)
        *whole, current = textwrap.wrap(part, width) or [part]
        lines.extend(whole)
    lines.append(current)
    return tuple(lines)


def _plain_row(key: str, *segments: str) -> SecRow:
    return SecRow(key, _CODES[key], segments, stale=False, age_text="")


def _aged_row(
    key: str,
    segments: tuple[str, ...],
    seen: Freshness,
    after_age: tuple[str, ...] = (),
) -> SecRow:
    return SecRow(
        key, _CODES[key], segments, seen.stale, age_words(seen.age), after_age
    )


def _profile_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    stamp = None if summary is None else summary.profile_updated_at
    if stamp is None:
        return _plain_row("des", _NONE_STORED)
    segments = (f"profile updated {_stamp_day(stamp)}",)
    return _aged_row("des", segments, freshness(stamp, _DAILY, now))


def _statements_row(
    instrument_type: str | None, summary: SecuritySummary | None, now: dt.datetime
) -> SecRow:
    statements = () if summary is None else summary.statements
    if not statements:
        text = _FUND_NO_STATEMENTS if is_fund(instrument_type) else _NONE_STORED
        return _plain_row("fa", text)
    fetched = (each.fetched_at for each in statements)
    seen = _newest(fetched, _WEEKLY, now)
    return _aged_row("fa", _statement_segments(statements), seen)


def _analysts_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    if summary is None or not _has_analyst_data(summary):
        return _plain_row("anr", _NONE_STORED)
    stamps = (summary.recommendations_updated_at, summary.target_updated_at)
    seen = _newest(stamps, _DAILY, now)
    return _aged_row("anr", _analyst_segments(summary), seen)


def _holders_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    stamp = None if summary is None else summary.holders_updated_at
    if stamp is None:
        return _plain_row("hds", _NONE_STORED)
    segments = (f"updated {_stamp_day(stamp)}",)
    return _aged_row("hds", segments, freshness(stamp, _DAILY, now))


def _insiders_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    if summary is None or (
        summary.insiders_updated_at is None and summary.insider_transactions == 0
    ):
        return _plain_row("ins", _NONE_STORED)
    stamp = summary.insiders_updated_at
    segments = (
        _counted(summary.insider_transactions, "transaction", "transactions"),
        f"updated {_stamp_day(stamp)}",
    )
    return _aged_row("ins", segments, freshness(stamp, _DAILY, now))


def _options_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    if summary is None or summary.options_as_of is None:
        return _plain_row("omon", _NONE_STORED)
    as_of = summary.options_as_of
    segments = (
        _counted(summary.options_expiries, "expiry", "expiries"),
        f"snapshot {as_of.isoformat()}",
    )
    # The table stores a date, not a time, so the snapshot counts from the start of its
    # day in UTC, as the OMON header does.
    snapshot = dt.datetime.combine(as_of, dt.time.min, tzinfo=dt.timezone.utc)
    return _aged_row("omon", segments, freshness(snapshot, _WEEKLY, now))


def _filings_row(summary: SecuritySummary | None) -> SecRow:
    if summary is None or summary.filings_total == 0:
        return _plain_row("fil", _NONE_STORED)
    # No age and no flag: the summary dates the newest filing, not the last fetch, and a
    # filer that is quiet for a fortnight would read stale while the FIL screen, which
    # holds the fetch stamp, says its data is current.
    return _plain_row(
        "fil",
        _counted(summary.filings_total, "filing", "filings"),
        f"newest {_day(summary.filings_newest)}",
    )


def _news_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    if summary is None or (summary.news_total == 0 and summary.news_fetched_at is None):
        return _plain_row("n", _NONE_STORED)
    fetched = summary.news_fetched_at
    segments = (
        _counted(summary.news_total, "article", "articles"),
        f"fetched {_stamp_day(fetched)}",
    )
    # The flag is judged on the fetch, as on the N screen: a quiet stock fetched today
    # is current, and a stalled fetch shows on a busy one.
    newest = (f"newest {_utc_day(summary.news_newest)}",)
    return _aged_row("n", segments, freshness(fetched, _DAILY, now), newest)


def _events_row(summary: SecuritySummary | None, now: dt.datetime) -> SecRow:
    if summary is None or (
        summary.events_updated_at is None
        and summary.dividends_total == 0
        and summary.next_earnings is None
    ):
        return _plain_row("evt", _NONE_STORED)
    segments = (
        _counted(summary.dividends_total, "dividend", "dividends"),
        f"next earnings {_day(summary.next_earnings)}",
    )
    seen = freshness(summary.events_updated_at, _DAILY, now)
    return _aged_row("evt", segments, seen)


def _fund_holdings_row(summary: SecuritySummary, now: dt.datetime) -> SecRow:
    stamp = summary.holdings_updated_at
    if stamp is None:
        return _plain_row("hold", _NONE_STORED)
    segments = (
        _counted(summary.holdings_count, "holding", "holdings"),
        f"updated {_stamp_day(stamp)}",
    )
    return _aged_row("hold", segments, freshness(stamp, _WEEKLY, now))


def _mix_row(summary: SecuritySummary, now: dt.datetime) -> SecRow:
    stamp = summary.mix_updated_at
    if stamp is None:
        return _plain_row("mix", _NONE_STORED)
    segments = (f"updated {_stamp_day(stamp)}",)
    return _aged_row("mix", segments, freshness(stamp, _WEEKLY, now))


def _has_analyst_data(summary: SecuritySummary) -> bool:
    return not (
        summary.analyst_count is None
        and summary.recommendations_updated_at is None
        and summary.last_action is None
        and summary.target_updated_at is None
    )


def _statement_segments(statements: Sequence[StatementSummary]) -> tuple[str, ...]:
    kinds = {each.kind for each in statements}
    noun = "statement" if len(kinds) == 1 else "statements"
    segments = [f"{len(kinds)} {noun}"]
    newest_by_label = (
        ("annual to", _newest_date(statements, _is_period(PeriodKind.ANNUAL))),
        ("quarterly to", _newest_date(statements, _is_period(PeriodKind.QUARTERLY))),
        ("valuation", _newest_date(statements, _is_valuation)),
    )
    for label, newest in newest_by_label:
        if newest is not None:
            segments.append(f"{label} {newest.isoformat()}")
    return tuple(segments)


def _is_period(period_kind: PeriodKind) -> Callable[[StatementSummary], bool]:
    return lambda each: each.period_kind is period_kind


def _is_valuation(each: StatementSummary) -> bool:
    return each.kind is StatementKind.VALUATION


def _newest_date(
    statements: Sequence[StatementSummary],
    matches: Callable[[StatementSummary], bool],
) -> dt.date | None:
    return max((each.newest for each in statements if matches(each)), default=None)


def _analyst_segments(summary: SecuritySummary) -> tuple[str, ...]:
    count = summary.analyst_count
    people = _NO_VALUE if count is None else str(count)
    noun = "analyst" if count == 1 else "analysts"
    return (
        f"{people} {noun}",
        f"last action {_day(summary.last_action)}",
        f"targets updated {_stamp_day(summary.target_updated_at)}",
    )


def _newest(
    stamps: Iterable[dt.datetime | None], domain: Domain, now: dt.datetime
) -> Freshness:
    """Measure the youngest stamp; every stamp is compared as the clock reads it."""
    known = [freshness(stamp, domain, now) for stamp in stamps if stamp is not None]
    if not known:
        return freshness(None, domain, now)
    return min(known, key=_age_or_latest)


def _age_or_latest(seen: Freshness) -> dt.timedelta:
    # A stamp that is not None always has an age; the fallback only satisfies the types.
    return _LATEST if seen.age is None else seen.age


def _counted(count: int, singular: str, plural: str) -> str:
    return f"{count:,} {singular if count == 1 else plural}"


def _utc_day(moment: dt.datetime | None) -> str:
    # An article time is timestamptz, so its day is the UTC day whatever zone it
    # carries; a naive time is read as UTC, as the freshness check reads it.
    if moment is None:
        return _NO_VALUE
    if moment.tzinfo is None:
        return moment.date().isoformat()
    return moment.astimezone(dt.timezone.utc).date().isoformat()


def _stamp_day(stamp: dt.datetime | None) -> str:
    return _day(None if stamp is None else stamp.date())


def _day(day: dt.date | None) -> str:
    return _NO_VALUE if day is None else day.isoformat()


def _one_line(text: str | None, limit: int) -> str:
    """Make one line of stored text: line breaks become spaces, controls are removed."""
    return safe(None if text is None else " ".join(text.split()), limit)
