"""The line above the TABLE grid, and the date the table it shows is current to.

:class:`HeaderLine` draws the table's name, size, page and order together with the date
of its newest row. :class:`AsOfReader` reads that date on a worker after the first page
is on screen, so a slow answer never holds the grid back. A table that is behind the
newest price bar says so in words and with a marker, so the state is not told by colour
alone.

At module scope this imports Textual, the stdlib, ``fund.observe`` (agent-stack-free)
and the standard-library-only ``portopt_db`` port, so ``import fund.tui.app`` stays
light.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Any

from portopt_db.table_browser import TableDetail, TableRef
from rich.cells import cell_len
from textual.widget import Widget
from textual.widgets import Static

from fund import observe
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_reads import READ_GROUP, SessionScope
from fund.tui._views.table_text import one_line

__all__ = ["AsOfReader", "HeaderLine", "as_of_text", "header_rows"]

_FRESH_MARK = "●"
_STALE_MARK = "!"
_PART_SEPARATOR = "  "


def as_of_text(asof: observe.TableAsOf) -> str:
    """Spell how current a table is for the grid's header.

    Args:
        asof: What :func:`fund.observe.table_as_of` found.

    Returns:
        ``● latest 2026-12-11``, or ``! latest 2026-12-01 · stale (10 days behind the
        newest price bar)`` for a stale table; empty when no date is known, which is
        also the answer for a table without a date column.
    """
    if asof.latest is None:
        return ""
    text = f"latest {asof.latest.isoformat()}"
    if not asof.stale or asof.session_date is None:
        return f"{_FRESH_MARK} {text}"
    behind = (asof.session_date - asof.latest).days
    return f"{_STALE_MARK} {text} · stale ({behind} days behind the newest price bar)"


def header_rows(head: str, as_of: str, width: int) -> tuple[str, ...]:
    """Lay the grid's header out in rows.

    Args:
        head: The table, its size, its page and its order, on one line.
        as_of: The text from :func:`as_of_text`; empty when no date is known.
        width: The columns the header has; zero or less before it is laid out.

    Returns:
        One row when everything fits, or while the width is not known; otherwise the
        head and the date text, each on a row, so that the date text is not cut.
    """
    joined = _PART_SEPARATOR.join(part for part in (head, as_of) if part)
    if not (head and as_of) or width <= 0 or cell_len(joined) <= width:
        return (joined,)
    return (head, as_of)


class HeaderLine(Static):
    """The table, its size, its page and order, and how current it is.

    The page number comes right after the size, so it stays in view whatever the width.
    The date text goes last, on the same line when it fits and on a line of its own when
    it does not, so it is never cut; a panel too narrow even for that wraps it.

    Attributes:
        text: The header as drawn, with terminal escapes removed; its rows are joined
            by a line feed.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Start empty.

        Args:
            **kwargs: Passed to the widget, such as ``id``.
        """
        super().__init__("", markup=False, **kwargs)
        self.text = ""
        self._lead = ""
        self._trail = ""
        self._as_of = ""

    def show(self, lead: str, trail: str = "") -> None:
        """Draw the header from the part that leads and the part that follows it.

        Args:
            lead: What leads: the table's name and its size.
            trail: What follows the lead: the page and the order; may be empty.
        """
        self._lead, self._trail = lead, trail
        self._redraw()

    def set_as_of(self, as_of: str) -> None:
        """Put the date text after the other parts, or take it out when empty.

        Args:
            as_of: The text from :func:`as_of_text`.
        """
        self._as_of = as_of
        self._redraw()

    def on_resize(self) -> None:
        """Lay the rows out again: whether the date fits depends on the width."""
        self._redraw()

    def _redraw(self) -> None:
        head = _PART_SEPARATOR.join(p for p in (self._lead, self._trail) if p)
        # The name comes from the catalog, so terminal escapes are removed.
        rows = header_rows(one_line(head), one_line(self._as_of), self.size.width)
        text = "\n".join(rows)
        if text != self.text:
            self.text = text
            self.update(text)


@dataclass(frozen=True)
class _AsOfRead:
    """One read of a table's as-of date.

    Attributes:
        token: The number of the table opening the read belongs to.
        ref: The table read.
        asof: What was found; ``None`` when the read failed.
        exc: What the read raised, else ``None``.
    """

    token: int
    ref: TableRef
    asof: observe.TableAsOf | None = None
    exc: BaseException | None = None


class AsOfReader:
    """Reads the date a table is current to and shows it in a :class:`HeaderLine`.

    Each table opened takes a new number, and an answer for an earlier one, or one that
    arrives after the table was closed, is dropped. The read never blocks the grid, and
    one that fails is logged and leaves the header without a date.
    """

    def __init__(
        self, host: Widget, session_scope: SessionScope, header: HeaderLine
    ) -> None:
        """Hold what a read needs.

        Args:
            host: The widget the worker runs on.
            session_scope: Opens a short-lived, read-only database session as a
                context manager; called on a worker thread.
            header: The line the date is drawn in.
        """
        self._host = host
        self._session_scope = session_scope
        self._header = header
        self._token = 0
        self._failures = FailureLog("as-of read")

    def begin(self, detail: TableDetail) -> None:
        """Read how current ``detail``'s table is, unless it has no date column.

        Args:
            detail: The table just opened, whose first page is on screen.
        """
        self.clear()
        if detail.date_column is None:
            return
        self._host.run_worker(
            partial(self._read, self._token, detail),
            thread=True,
            group=READ_GROUP,
            # A page read that starts meanwhile must not be the one to cancel this.
            exclusive=False,
        )

    def clear(self) -> None:
        """Forget the date and drop an answer still on its way."""
        self._token += 1
        self._failures.clear()
        self._header.set_as_of("")

    def _read(self, token: int, detail: TableDetail) -> None:
        """Read on a worker and hand the answer to the loop; a failure is returned."""
        ref = detail.info.ref
        try:
            with self._session_scope() as session:
                result = _AsOfRead(token, ref, observe.table_as_of(session, detail))
        except Exception as exc:  # a failed read leaves the header without a date
            result = _AsOfRead(token, ref, exc=exc)
        # The loop is gone once the app has exited while a read was still running.
        with suppress(RuntimeError):
            self._host.app.call_from_thread(self._apply, result)

    def _apply(self, result: _AsOfRead) -> None:
        """Show a finished read, unless its table is no longer the one on screen."""
        if result.exc is not None:
            self._failures.record(result.ref, result.exc)
        if result.token != self._token or result.asof is None:
            return
        self._header.set_as_of(as_of_text(result.asof))
