"""The pure side of the FA screen: its modes, what it reads and what a listing can show.

:class:`FaState` holds the mode and the period the user chose and says what that choice
reads; :func:`mode_reasons` and :func:`period_reasons` say which choices a listing's
stored groups cannot answer, and why, and :func:`status_line` joins the reasons into the
line the screen shows. The header and the sentences are in
:mod:`fund.tui._views.fa_text`. Everything is decided here without a terminal; the view
only draws the strings.

This module imports only the standard library and the pure instrument modules, never
Textual.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from portopt_db.instrument_views import PeriodKind, StatementKind

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable, Sequence

    from portopt_db.instrument_views import (
        EstimatesView,
        StatementSummary,
        StatementTable,
        SurprisesView,
    )

__all__ = [
    "CHOOSABLE_PERIODS",
    "FORWARD_NOUNS",
    "MODE_LABELS",
    "MODE_ORDER",
    "PERIOD_LABELS",
    "PERIOD_WORDS",
    "FaData",
    "FaMode",
    "FaState",
    "missing_forward_reason",
    "mode_reasons",
    "period_reasons",
    "status_line",
]

_NO_PERIOD_NOTE = "Annual, Quarterly: statements only"


class FaMode(str, Enum):
    """What the FA screen shows; the first four read one stored statement group."""

    INCOME = "income"
    BALANCE = "balance"
    CASH_FLOW = "cash_flow"
    VALUATION = "valuation"
    ESTIMATES = "estimates"
    SURPRISES = "surprises"


MODE_ORDER: tuple[FaMode, ...] = tuple(FaMode)
MODE_LABELS: dict[FaMode, str] = {
    FaMode.INCOME: "Income",
    FaMode.BALANCE: "Balance",
    FaMode.CASH_FLOW: "Cash flow",
    FaMode.VALUATION: "Valuation",
    FaMode.ESTIMATES: "Estimates",
    FaMode.SURPRISES: "Surprises",
}
CHOOSABLE_PERIODS: tuple[PeriodKind, PeriodKind] = (
    PeriodKind.ANNUAL,
    PeriodKind.QUARTERLY,
)
PERIOD_LABELS: dict[PeriodKind, str] = {
    PeriodKind.ANNUAL: "Annual",
    PeriodKind.QUARTERLY: "Quarterly",
}
PERIOD_WORDS: dict[PeriodKind, str] = {
    PeriodKind.ANNUAL: "annual",
    PeriodKind.QUARTERLY: "quarterly",
    PeriodKind.POINT_IN_TIME: "point in time",
}

# What each forward mode holds, in the words of "no <noun> stored".
FORWARD_NOUNS: dict[FaMode, str] = {
    FaMode.ESTIMATES: "estimates",
    FaMode.SURPRISES: "earnings surprises",
}

_STATEMENT_KINDS: dict[FaMode, StatementKind] = {
    FaMode.INCOME: StatementKind.INCOME,
    FaMode.BALANCE: StatementKind.BALANCE,
    FaMode.CASH_FLOW: StatementKind.CASH_FLOW,
    FaMode.VALUATION: StatementKind.VALUATION,
}
# The three statements come in both periods; the valuation panel and the forward modes
# have none to choose.
_PERIOD_MODES = frozenset({FaMode.INCOME, FaMode.BALANCE, FaMode.CASH_FLOW})


@dataclass
class FaState:
    """The mode and the period the user chose, and what that choice reads.

    Attributes:
        mode: What the screen shows.
        period: Annual or quarterly, for the three statements; the other modes ignore
            it, and it is kept while they are shown.
    """

    mode: FaMode = FaMode.INCOME
    period: PeriodKind = PeriodKind.ANNUAL

    def has_period(self) -> bool:
        """Say whether the mode in force reads an annual or a quarterly table."""
        return self.mode in _PERIOD_MODES

    def select_mode(self, mode: FaMode) -> None:
        """Show another mode.

        Args:
            mode: The mode to show.
        """
        self.mode = mode

    def select_period(self, period: PeriodKind) -> bool:
        """Choose annual or quarterly columns for the three statements.

        Args:
            period: ``ANNUAL`` or ``QUARTERLY``.

        Returns:
            ``False`` when the mode in force has no period, so nothing changed.

        Raises:
            ValueError: ``period`` is neither annual nor quarterly.
        """
        if period not in CHOOSABLE_PERIODS:
            raise ValueError("a period is annual or quarterly")
        if not self.has_period():
            return False
        self.period = period
        return True

    def toggle_period(self) -> bool:
        """Switch between annual and quarterly columns.

        Returns:
            ``False`` when the mode in force has no period, so nothing changed.
        """
        other = (
            PeriodKind.QUARTERLY
            if self.period is PeriodKind.ANNUAL
            else PeriodKind.ANNUAL
        )
        return self.select_period(other)

    def read_key(self) -> Hashable:
        """Name what a read depends on besides the symbol.

        Returns:
            The mode and, for a statement, the period: choosing the period in a mode
            that has none leaves the key as it was, so it reads nothing again.
        """
        return (self.mode, self.period if self.has_period() else None)

    def statement_args(self) -> tuple[StatementKind, PeriodKind] | None:
        """Name the stored group the mode in force reads.

        Returns:
            The statement kind and period kind to read (the valuation panel is point in
            time), or ``None`` for the two forward modes.
        """
        kind = _STATEMENT_KINDS.get(self.mode)
        if kind is None:
            return None
        if self.mode is FaMode.VALUATION:
            return kind, PeriodKind.POINT_IN_TIME
        return kind, self.period


@dataclass(frozen=True)
class FaData:
    """What the FA screen reads for one listing and one choice.

    Attributes:
        table: The stored table of the mode in force, or ``None`` when none is stored
            for it or the mode reads no table.
        overview: The statement groups stored for the listing, empty for a fund.
        instrument_type: The profile's ``STOCK`` or ``ETF``, read only while
            ``overview`` is empty, else ``None``.
        estimates: The stored forward estimates, read only in the Estimates mode and
            ``None`` when the listing has none or another mode is shown.
        surprises: The stored earnings surprises and dates, read only in the Surprises
            mode and ``None`` when the listing has none or another mode is shown.
    """

    table: StatementTable | None
    overview: tuple[StatementSummary, ...]
    instrument_type: str | None
    estimates: EstimatesView | None = None
    surprises: SurprisesView | None = None


def missing_forward_reason(mode: FaMode) -> str:
    """Name what a forward mode has nothing stored of.

    Args:
        mode: ``ESTIMATES`` or ``SURPRISES``.

    Returns:
        The reason a chip is greyed, such as ``no estimates stored``.

    Raises:
        KeyError: ``mode`` is not a forward mode.
    """
    return f"no {FORWARD_NOUNS[mode]} stored"


def mode_reasons(
    overview: Sequence[StatementSummary],
    period: PeriodKind,
    forward_missing: Collection[FaMode] = (),
) -> dict[FaMode, str]:
    """Say which modes the listing cannot show, and why.

    Args:
        overview: The statement groups stored for the listing.
        period: The period in force, which the three statements are checked for.
        forward_missing: The forward modes already read and found empty for the listing;
            a forward mode cannot be told from the statement groups, only by reading it.

    Returns:
        One sentence for each statement mode with no stored group (none while nothing is
        stored at all, as for a fund, or while the listing is not read yet: the screen
        explains that itself) and one for each forward mode in ``forward_missing``.
    """
    reasons = _statement_reasons(overview, period)
    for mode in FORWARD_NOUNS:
        if mode in forward_missing:
            reasons[mode] = missing_forward_reason(mode)
    return reasons


def _statement_reasons(
    overview: Sequence[StatementSummary], period: PeriodKind
) -> dict[FaMode, str]:
    if not overview:
        return {}
    stored = {(summary.kind, summary.period_kind) for summary in overview}
    reasons: dict[FaMode, str] = {}
    for mode, kind in _STATEMENT_KINDS.items():
        has_period = mode in _PERIOD_MODES
        wanted = period if has_period else PeriodKind.POINT_IN_TIME
        if (kind, wanted) not in stored:
            reasons[mode] = _none_stored(
                MODE_LABELS[mode], wanted if has_period else None
            )
    return reasons


def period_reasons(
    overview: Sequence[StatementSummary], mode: FaMode
) -> dict[PeriodKind, str]:
    """Say which periods the listing cannot show for a statement mode, and why.

    Args:
        overview: The statement groups stored for the listing.
        mode: The mode in force.

    Returns:
        One sentence for each of annual and quarterly with no stored group of the
        mode's statement; empty for a mode with no period or for an empty overview.
    """
    kind = _STATEMENT_KINDS.get(mode)
    if not overview or mode not in _PERIOD_MODES or kind is None:
        return {}
    stored = {summary.period_kind for summary in overview if summary.kind is kind}
    return {
        period: f"{PERIOD_LABELS[period]}: none stored for {MODE_LABELS[mode]}"
        for period in CHOOSABLE_PERIODS
        if period not in stored
    }


def status_line(
    overview: Sequence[StatementSummary],
    state: FaState,
    forward_missing: Collection[FaMode] = (),
) -> str:
    """Join the reasons a chip is greyed into the screen's status line.

    Args:
        overview: The statement groups stored for the listing.
        state: The mode and period in force.
        forward_missing: The forward modes already read and found empty for the listing.

    Returns:
        The reasons separated by semicolons, empty when every chip is available.
    """
    reasons = _grouped_mode_reasons(overview, state.period)
    if state.has_period():
        reasons.extend(period_reasons(overview, state.mode).values())
    else:
        reasons.append(_NO_PERIOD_NOTE)
    reasons.extend(
        missing_forward_reason(mode)
        for mode in FORWARD_NOUNS
        if mode in forward_missing
    )
    return "; ".join(reasons)


def _grouped_mode_reasons(
    overview: Sequence[StatementSummary], period: PeriodKind
) -> list[str]:
    """Name the greyed statements once for their period, and the valuation apart.

    One sentence for each mode would repeat the same cause up to three times on a line
    that has a panel's width to spare.
    """
    greyed = mode_reasons(overview, period)
    statements = [MODE_LABELS[mode] for mode in greyed if mode in _PERIOD_MODES]
    reasons = []
    if statements:
        reasons.append(_none_stored(", ".join(statements), period))
    if FaMode.VALUATION in greyed:
        reasons.append(_none_stored(MODE_LABELS[FaMode.VALUATION], None))
    return reasons


def _none_stored(names: str, period: PeriodKind | None) -> str:
    qualifier = "" if period is None else f" ({PERIOD_WORDS[period]})"
    return f"{names}: none stored{qualifier}"
