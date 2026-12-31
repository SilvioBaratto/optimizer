"""The choice the LIST, CORR, EST and VIEWS screens share, and the words they share.

The four screens work on one source (the holdings, a run's candidate or a saved list),
one window and one set of left-out names. LIST describes each name from its own history;
the screens that compare names use the days all of them have a price, and take the
header and the sentences of that shared period from here.

The module is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe`` module
and no reader.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from fund.analysis_types import (
    MIN_SHARED_DAYS,
    AnalysisSource,
    Period,
    SourceOption,
    Window,
)
from fund.lab_types import InstrumentList, LabSource, View
from fund.text_safety import strip_control
from fund.tui._views.analysis_model import (
    PricedBook,
    candidate_line,
    history_line,
    left_out_line,
    resolve_source,
    source_note_line,
)

__all__ = [
    "LabSelection",
    "PriceColumns",
    "SavedLists",
    "counted",
    "flat_line",
    "next_lab_source",
    "nothing_to_show",
    "offered_list",
    "resolve_lab_source",
    "shared_header_lines",
    "shared_sentence",
]

_NO_LIST = "no saved list yet: make one on LIST"
_UNREADABLE = "the saved lists cannot be read; press r to try again"
_GONE = "the list picked is not saved any more; press l to pick one"


@dataclass(frozen=True)
class LabSelection:
    """What the four screens work on, never saved.

    Attributes:
        source: The source the user picked; ``None`` follows the opening order.
        window: How far back the history reaches.
        dropped: Names the user left out.
    """

    source: LabSource | None = None
    window: Window = Window.MAX
    dropped: frozenset[str] = frozenset()

    def with_source(self, source: AnalysisSource) -> LabSelection:
        """Analyse the holdings or a candidate, with nothing left out.

        Args:
            source: The source picked.

        Returns:
            The new selection.
        """
        return self.picking(LabSource(analysis=source))

    def with_list(self, name: str) -> LabSelection:
        """Analyse a saved list, with nothing left out.

        Args:
            name: The list picked.

        Returns:
            The new selection, or this one when the list is already picked.
        """
        return self.picking(LabSource(list_name=name))

    def pinning(self, name: str) -> LabSelection:
        """Keep a list shown as the user's own pick, with what is left out of it.

        A list shown by the opening order can give way to another source once it is
        changed, so the user's change makes it the pick.

        Args:
            name: The list on screen.

        Returns:
            The new selection.
        """
        return replace(self, source=LabSource(list_name=name))

    def following_rename(self, old: str, new: str) -> LabSelection:
        """Move the pick of a renamed list to its new name.

        Args:
            old: The name the list had.
            new: The name it has now.

        Returns:
            The new selection, or this one when ``old`` is not the list picked.
        """
        if self.source != LabSource(list_name=old):
            return self
        return replace(self, source=LabSource(list_name=new))

    def with_window(self, window: Window) -> LabSelection:
        """Change how far back the history reaches.

        Args:
            window: The window picked.

        Returns:
            The new selection.
        """
        return replace(self, window=window)

    def leaving_out(self, tickers: Iterable[str]) -> LabSelection:
        """Leave more names out.

        Args:
            tickers: The names to leave out as well as those already left out.

        Returns:
            The new selection.
        """
        return replace(self, dropped=self.dropped | frozenset(tickers))

    def putting_all_back(self) -> LabSelection:
        """Return the selection with nothing left out."""
        return replace(self, dropped=frozenset())

    def for_new_portfolio(self) -> LabSelection:
        """Return the selection another portfolio starts with.

        A picked list belongs to no portfolio, so it stays with what is left out of it.
        The holdings and candidates are the portfolio's own, so a pick of one is lost.
        """
        if self.source is not None and self.source.list_name is not None:
            return self
        return LabSelection(window=self.window)

    def picking(self, source: LabSource) -> LabSelection:
        """Analyse any source, with nothing left out.

        Args:
            source: The source picked.

        Returns:
            The new selection, or this one when the source is already picked.
        """
        if source == self.source:
            return self
        return replace(self, source=source, dropped=frozenset())


@dataclass(frozen=True)
class SavedLists:
    """The saved lists as last read.

    Attributes:
        lists: The lists, sorted by name.
        readable: ``False`` when the store cannot be reached, so nothing is saved.
    """

    lists: tuple[InstrumentList, ...] = ()
    readable: bool = True

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the lists."""
        return tuple(kept.name for kept in self.lists)

    def tickers_of(self, name: str) -> tuple[str, ...] | None:
        """Return the names of the list ``name``, or ``None`` when there is none."""
        return next((kept.tickers for kept in self.lists if kept.name == name), None)

    def views_of(self, name: str) -> tuple[View, ...]:
        """Return the views kept with the list ``name``; none when there is no list."""
        return next((kept.views for kept in self.lists if kept.name == name), ())


class PriceColumns(PricedBook, Protocol):
    """A book whose usable names are the columns of its prices."""

    @property
    def prices(self) -> _Columned:
        """The closes, one column per usable name."""
        ...


class _Columned(Protocol):
    @property
    def columns(self) -> Iterable[object]: ...


def offered_list(
    names: Sequence[str], wanted: LabSource | None, last_used: str | None
) -> str | None:
    """Say which saved list the list chip stands for.

    Args:
        names: The saved lists, sorted.
        wanted: The source the user picked, or ``None``.
        last_used: The list picked last in this session, or ``None``.

    Returns:
        The picked list, else the one used last, else the first by name; ``None``
        without a list, or when the picked one is not saved any more.
    """
    if wanted is not None and wanted.list_name is not None:
        return wanted.list_name if wanted.list_name in names else None
    if last_used in names:
        return last_used
    return names[0] if names else None


def resolve_lab_source(
    options: Sequence[SourceOption], wanted: LabSource | None, offered: str | None
) -> LabSource | None:
    """Choose the source to show: the one picked, else the opening order.

    Args:
        options: The holdings and candidates of the portfolio; empty without one.
        wanted: The source the user picked, or ``None``.
        offered: What :func:`offered_list` returned.

    Returns:
        The picked list while it is saved; else the picked holdings or candidate while
        it can be analysed, the first that can, or the offered list. ``None`` when a
        picked list is gone or there is nothing at all.
    """
    if wanted is not None and wanted.list_name is not None:
        return wanted if wanted.list_name == offered else None
    analysis = resolve_source(options, None if wanted is None else wanted.analysis)
    if analysis is not None:
        return LabSource(analysis=analysis)
    return None if offered is None else LabSource(list_name=offered)


def next_lab_source(
    options: Sequence[SourceOption], offered: str | None, current: LabSource | None
) -> LabSource | None:
    """Return the source after the one shown, going round the chips.

    Args:
        options: The holdings and candidates of the portfolio.
        offered: The list on the list chip, or ``None``.
        current: The source shown now, or ``None``.

    Returns:
        The next source, or ``None`` when there is no other.
    """
    ring = [LabSource(analysis=each.source) for each in options if each.available]
    if offered is not None:
        ring.append(LabSource(list_name=offered))
    if current in ring:
        after = ring.index(current) + 1
        ring = (ring[after:] + ring[:after])[:-1]
    return ring[0] if ring else None


def nothing_to_show(
    options: Sequence[SourceOption], wanted: LabSource | None, saved: SavedLists
) -> str:
    """Say why there is no source to show.

    Args:
        options: The holdings and candidates of the portfolio, none of them shown.
        wanted: The source the user picked, or ``None``.
        saved: The saved lists.

    Returns:
        The sentence, with what to do about it.
    """
    if wanted is not None and wanted.list_name is not None and saved.names:
        head = _GONE
    else:
        head = _NO_LIST if saved.readable else _UNREADABLE
    reasons = source_note_line(options)
    return f"{head}. {reasons}" if reasons else head


def shared_header_lines(
    book: PricedBook,
    period: Period,
    *,
    today: dt.date,
    option: SourceOption | None = None,
) -> tuple[str, ...]:
    """Head figures computed over the days the analysed names share.

    Args:
        book: What was read about the source.
        period: The period the figures were computed over.
        today: Prices older than ``STALE_AFTER_DAYS`` before this day are flagged.
        option: The holdings or candidate shown, or ``None`` for a list.

    Returns:
        One sentence per line; an empty line is never among them.
    """
    whole = "list" if option is None else "portfolio"
    lines = (
        history_line(book, period, today),
        candidate_line(book, option),
        left_out_line(book, period, whole=whole),
    )
    return tuple(line for line in lines if line)


def counted(count: int, noun: str) -> str:
    """Write a count with its noun, which takes an ``s`` unless the count is one.

    Args:
        count: How many there are.
        noun: The singular, one whose plural only adds an ``s``.

    Returns:
        Such as ``1 name`` or ``3 views``.
    """
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def flat_line(flat: Sequence[str]) -> str:
    """Name the names whose price never moved.

    Args:
        flat: Their tickers.

    Returns:
        The sentence, or an empty string when there are none.
    """
    named = ", ".join(strip_control(ticker) for ticker in flat)
    return f"No movement: {named}" if named else ""


def shared_sentence(book: PriceColumns, period: Period) -> str:
    """Say why the days the names share give no figures.

    Args:
        book: What was read about the source.
        period: The period computed from it.

    Returns:
        The sentence, or an empty string when there are figures.
    """
    priced = {str(ticker) for ticker in book.prices.columns}
    if priced and priced <= set(period.dropped):
        return "every name is left out; press X to put all back"
    if not priced:
        return "no name has usable prices"
    if period.days < MIN_SHARED_DAYS:
        return f"fewer than {MIN_SHARED_DAYS} shared days: no figures"
    return ""
