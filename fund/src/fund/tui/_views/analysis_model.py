"""What the RISK and PORT screens say, and the choice the two of them share.

Every reason a source, a holding or a benchmark is missing gets its words here, so no
screen prints the name of an enum member. The module is pure: it imports no Textual, no
``sqlalchemy``, no ``fund.observe`` module and no reader.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol, TypeVar

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import (
    MIN_SHARED_DAYS,
    STALE_AFTER_DAYS,
    Analysis,
    AnalysisSource,
    BenchmarkNote,
    Book,
    Period,
    SourceNote,
    SourceOption,
    Window,
)
from fund.text_safety import strip_control

__all__ = [
    "BAR_CELLS",
    "NO_FIGURE",
    "PART_GAP",
    "PERCENT_FACTOR",
    "TALLER_HINT",
    "AnalysisSelection",
    "PricedBook",
    "bar",
    "benchmark_sentence",
    "candidate_line",
    "figures_sentence",
    "fitted_line",
    "header_lines",
    "history_line",
    "left_out_line",
    "next_member",
    "next_source",
    "next_window",
    "nothing_to_analyse",
    "percent",
    "price_date_parts",
    "reason_words",
    "resolve_source",
    "source_note_line",
    "switch",
]

NO_FIGURE = "—"
PART_GAP = " · "
# The longest bar either screen draws.
BAR_CELLS = 20
PERCENT_FACTOR = 100.0
# Ends the line that stands in for a chart the screen has no room for.
TALLER_HINT = "(a taller panel draws it)"
_BAR_CELL = "█"
_Choice = TypeVar("_Choice", bound=Enum)

_REASON_WORDS = {
    LeftOutReason.NO_PRICES: "no prices",
    LeftOutReason.DELISTED: "delisted",
    LeftOutReason.STALE: "prices too old",
    LeftOutReason.NO_FX: "no exchange rate",
}
_SOURCE_WORDS = {
    SourceNote.NO_HOLDINGS: "nothing held",
    SourceNote.NO_RUN: "no recent run stores candidates",
    SourceNote.NO_WEIGHTS: "no weights",
    SourceNote.BREAKS_LIMIT: "breaks a limit",
}
_BENCHMARK_WORDS = {
    BenchmarkNote.NOT_SET: "the mandate names no benchmark",
    BenchmarkNote.NO_PORTFOLIO: "no portfolio, so no benchmark",
    BenchmarkNote.NO_PRICES: "benchmark {symbol} has no stored prices",
    BenchmarkNote.DELISTED: "benchmark {symbol} was delisted",
    BenchmarkNote.NO_FX: "benchmark {symbol} cannot be converted to your currency",
}
_SIMULATED = (
    "Simulated from these weights on stored prices, not what the portfolio did."
)
_AS_BOUGHT = f"{PART_GAP}weights as bought"


class PricedBook(Protocol):
    """What a header says of a source, whichever screen read it."""

    @property
    def asof(self) -> dt.date | None:
        """Date of the newest price."""
        ...

    @property
    def run_asof(self) -> dt.date | None:
        """Decision date of the run a candidate comes from."""
        ...

    @property
    def left_out(self) -> tuple[tuple[str, LeftOutReason], ...]:
        """``(ticker, reason)`` for each name without prices."""
        ...


@dataclass(frozen=True)
class AnalysisSelection:
    """What RISK and PORT analyse, shared by the two and never saved.

    Attributes:
        source: The source the user picked; ``None`` takes the holdings, or without
            them the first candidate that can be analysed.
        window: How far back the history reaches.
        dropped: Holdings the user left out.
    """

    source: AnalysisSource | None = None
    window: Window = Window.MAX
    dropped: frozenset[str] = frozenset()

    def with_source(self, source: AnalysisSource) -> AnalysisSelection:
        """Analyse another source, with nothing left out.

        Args:
            source: The source picked.

        Returns:
            The new selection.
        """
        return replace(self, source=source, dropped=frozenset())

    def with_window(self, window: Window) -> AnalysisSelection:
        """Change how far back the history reaches.

        Args:
            window: The window picked.

        Returns:
            The new selection.
        """
        return replace(self, window=window)

    def leaving_out(self, tickers: Iterable[str]) -> AnalysisSelection:
        """Leave more holdings out.

        Args:
            tickers: The holdings to leave out as well as those already left out.

        Returns:
            The new selection.
        """
        return replace(self, dropped=self.dropped | frozenset(tickers))

    def putting_all_back(self) -> AnalysisSelection:
        """Return the selection with nothing left out."""
        return replace(self, dropped=frozenset())

    def for_new_portfolio(self) -> AnalysisSelection:
        """Return the selection another portfolio starts with: only the window stays."""
        return AnalysisSelection(window=self.window)


def resolve_source(
    options: Sequence[SourceOption], wanted: AnalysisSource | None
) -> AnalysisSource | None:
    """Choose the source to analyse.

    Args:
        options: The sources of the portfolio, the holdings first.
        wanted: The source the user picked, or ``None``.

    Returns:
        ``wanted`` when it can be analysed, else the first source that can, else
        ``None``.
    """
    available = [option.source for option in options if option.available]
    if wanted in available:
        return wanted
    return available[0] if available else None


def next_source(
    options: Sequence[SourceOption], current: AnalysisSource | None
) -> AnalysisSource | None:
    """Return the source after the one analysed, going round.

    Args:
        options: The sources of the portfolio.
        current: The source analysed now, or ``None``.

    Returns:
        The next source that can be analysed, or ``None`` when there is no other.
    """
    order = [option.source for option in options]
    start = 0
    if current is not None and current in order:
        start = order.index(current) + 1
    for option in (*options[start:], *options[:start]):
        if option.available and option.source is not current:
            return option.source
    return None


def next_window(window: Window) -> Window:
    """Return the window after ``window``, going round.

    Args:
        window: The window shown now.

    Returns:
        The next member of :class:`~fund.analysis_types.Window`.
    """
    return next_member(window)


def next_member(choice: _Choice) -> _Choice:
    """Return the member after ``choice`` in its enum, going round.

    Args:
        choice: The choice in force.

    Returns:
        The next choice.
    """
    order = list(type(choice))
    return order[(order.index(choice) + 1) % len(order)]


def switch(labels: Mapping[_Choice, str], selected: _Choice) -> str:
    """Write the choices of a switch in a row, the one in force in brackets.

    Args:
        labels: The words of each choice, in the order to write them.
        selected: The choice in force.

    Returns:
        The line.
    """
    return " ".join(
        f"[{label}]" if choice is selected else label
        for choice, label in labels.items()
    )


def percent(fraction: float | None) -> str:
    """Spell a fraction as a percentage with one decimal.

    Args:
        fraction: The fraction, where 0.1 is 10%, or ``None`` when there is no figure.

    Returns:
        The percentage, or ``—``.
    """
    if fraction is None:
        return NO_FIGURE
    # Adding zero keeps a rounded loss of nothing from reading "-0.0%".
    return f"{round(fraction * PERCENT_FACTOR, 1) + 0.0:.1f}%"


def bar(fraction: float | None, *, largest: float, cells: int) -> str:
    """Draw a fraction of a table as a bar.

    Args:
        fraction: The fraction of the row, or ``None``.
        largest: The fraction that fills the bar, the largest of the table.
        cells: The columns a full bar takes.

    Returns:
        At least one cell for a fraction above zero, however small; nothing for a
        fraction that is zero, negative or ``None``, or when there is no room.
    """
    if fraction is None or fraction <= 0 or largest <= 0 or cells < 1:
        return ""
    return _BAR_CELL * max(1, round(cells * min(fraction / largest, 1.0)))


def header_lines(
    book: Book,
    analysis: Analysis,
    *,
    today: dt.date,
    option: SourceOption | None = None,
) -> tuple[str, ...]:
    """Say which history the figures cover and what they leave out.

    Args:
        book: What was read about the source.
        analysis: The figures computed from it.
        today: Prices older than ``STALE_AFTER_DAYS`` before this day are flagged.
        option: The source analysed, which says whether a candidate breaks a limit.

    Returns:
        One sentence per line; an empty line is never among them.
    """
    lines = (
        history_line(book, analysis.period, today),
        _SIMULATED + (_AS_BOUGHT if book.weights_as_bought else ""),
        candidate_line(book, option),
        left_out_line(book, analysis.period),
    )
    return tuple(line for line in lines if line)


def fitted_line(label: str) -> str:
    """Say which optimiser result is shown, and that it was fitted on that history.

    Args:
        label: The row's name, or which point of the frontier it is.

    Returns:
        The line.
    """
    return f"From OPT: {strip_control(label)}. Fitted on the history shown."


def nothing_to_analyse(options: Sequence[SourceOption]) -> str:
    """Say that no source of the portfolio can be analysed, and why.

    Args:
        options: The sources of the portfolio, none of them available.

    Returns:
        The sentence.
    """
    return f"nothing to analyse. {_reasons(options)}"


def source_note_line(options: Sequence[SourceOption]) -> str:
    """Say why each greyed-out source cannot be analysed.

    Args:
        options: The sources of the portfolio.

    Returns:
        The sentence, or an empty string when every source can be analysed.
    """
    reasons = _reasons(options)
    return f"Not available. {reasons}" if reasons else ""


def figures_sentence(book: Book, analysis: Analysis) -> str:
    """Say why a source has no figures.

    Args:
        book: What was read about the source.
        analysis: The figures computed from it.

    Returns:
        The sentence, or an empty string when there are figures.
    """
    if not book.weights:
        return "nothing to analyse in this source"
    if not analysis.weights and analysis.period.dropped:
        return "every holding is left out; press X to put all back"
    if not analysis.weights:
        return "no holding has usable prices"
    if analysis.risk is None:
        return f"fewer than {MIN_SHARED_DAYS} shared days: no figures"
    return ""


def benchmark_sentence(note: BenchmarkNote, symbol: str | None) -> str:
    """Say why there is no benchmark to compare with.

    Args:
        note: Why.
        symbol: The benchmark's symbol; unused when the mandate names none.

    Returns:
        The sentence.
    """
    return _BENCHMARK_WORDS[note].format(symbol=strip_control(symbol or ""))


def reason_words(reason: LeftOutReason) -> str:
    """Say why a listing has no prices to analyse.

    Args:
        reason: Why it was left out.

    Returns:
        A few words, such as ``delisted``.
    """
    return _REASON_WORDS[reason]


def price_date_parts(asof: dt.date | None, today: dt.date) -> tuple[str, ...]:
    """Date the newest price the figures rest on and flag an old one.

    Args:
        asof: Date of that price, or ``None`` without any.
        today: A price older than ``STALE_AFTER_DAYS`` before this day is stale.

    Returns:
        The parts of a header line; none without a price.
    """
    if asof is None:
        return ()
    stale = ("stale",) if (today - asof).days > STALE_AFTER_DAYS else ()
    return (f"prices to {asof}", *stale)


def history_line(book: PricedBook, period: Period, today: dt.date) -> str:
    """Say which shared history the figures cover and who cuts it short.

    Args:
        book: What was read about the source.
        period: The period the figures were computed over.
        today: Prices older than ``STALE_AFTER_DAYS`` before this day are flagged.

    Returns:
        The line, or an empty string when there is neither a period nor a price.
    """
    parts: list[str] = []
    if period.start is not None:
        since = f"Since {period.start}" if period.days else "No shared days"
        limiters = _named(period.limiters)
        parts.append(f"{since}, limited by {limiters}" if limiters else since)
    return PART_GAP.join((*parts, *price_date_parts(book.asof, today)))


def candidate_line(book: PricedBook, option: SourceOption | None) -> str:
    """Name the run a candidate comes from and the limits it breaks.

    Args:
        book: What was read about the source.
        option: The source analysed, or ``None``.

    Returns:
        The line, or an empty string for a source that is no candidate.
    """
    if book.run_asof is None:
        return ""
    line = f"Candidate of the run decided {book.run_asof}"
    if option is None or option.note is not SourceNote.BREAKS_LIMIT:
        return line
    return f"{line}{PART_GAP}{_SOURCE_WORDS[option.note]}{_breaches(option)}"


def left_out_line(book: PricedBook, period: Period, *, whole: str = "portfolio") -> str:
    """Warn that the figures are not those of every name of the source.

    Args:
        book: What was read about the source.
        period: The period, with what the user left out of it.
        whole: What the names belong to, such as ``list``.

    Returns:
        The line, or an empty string when nothing is missing. Where it names both
        what the user left out and what has no prices, the user's are marked
        ``(left out)``.
    """
    unpriced = [
        f"{strip_control(ticker)} ({reason_words(reason)})"
        for ticker, reason in book.left_out
    ]
    # Beside names that say why, a bare one would read as having the same reason.
    mark = " (left out)" if unpriced else ""
    dropped = (f"{strip_control(ticker)}{mark}" for ticker in period.dropped)
    names = ", ".join((*dropped, *unpriced))
    return f"Without {names}: not your full {whole}" if names else ""


def _reasons(options: Sequence[SourceOption]) -> str:
    """Name the unavailable sources, those with one reason together."""
    labels: dict[str, list[str]] = {}
    for option in options:
        if option.available or option.note is None:
            continue
        reason = f"{_SOURCE_WORDS[option.note]}{_breaches(option)}"
        labels.setdefault(reason, []).append(option.label)
    return "; ".join(
        f"{', '.join(named)}: {reason}" for reason, named in labels.items()
    )


def _breaches(option: SourceOption) -> str:
    kinds = _named(option.breaches)
    return f" ({kinds})" if kinds else ""


def _named(names: Sequence[str]) -> str:
    return ", ".join(strip_control(name) for name in names)
