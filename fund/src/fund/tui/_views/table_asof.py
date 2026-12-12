"""The line above the TABLE grid, and the date the table it shows is current to.

:class:`HeaderLine` draws the table's name, size, order and page together with the date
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
from textual.widget import Widget
from textual.widgets import Static

from fund import observe
from fund.text_safety import strip_control
from fund.tui._views.table_failures import FailureLog
from fund.tui._views.table_reads import READ_GROUP, SessionScope

__all__ = ["AsOfReader", "HeaderLine", "as_of_text"]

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


class HeaderLine(Static):
    """One line: the table, its size, how current it is, its order and its page.

    The date comes second, right after the size, so a narrow screen that cuts the line
    cuts the order and the page number, not the staleness.

    Attributes:
        text: The line as drawn, with terminal escapes removed.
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
        """Draw the line from the part before the date and the part after it.

        Args:
            lead: What leads the line: the table's name and its size.
            trail: What follows the date: the order and the page; may be empty.
        """
        self._lead, self._trail = lead, trail
        self._redraw()

    def set_as_of(self, as_of: str) -> None:
        """Put the date text between the two parts, or take it out when empty.

        Args:
            as_of: The text from :func:`as_of_text`.
        """
        self._as_of = as_of
        self._redraw()

    def _redraw(self) -> None:
        parts = (self._lead, self._as_of, self._trail)
        # The name comes from the catalog, so terminal escapes are removed.
        self.text = strip_control(_PART_SEPARATOR.join(p for p in parts if p))
        self.update(self.text)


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
