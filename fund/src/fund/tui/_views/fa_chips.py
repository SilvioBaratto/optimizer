"""The chips of the FA screen: a button for each mode and period, and the status line.

:func:`compose_chips` builds the widgets once and :func:`refresh_chips` marks the chosen
ones and greys the ones the listing cannot answer, with the reason on the status line.
What is available and why is decided by :mod:`fund.tui._views.fa_model`; this module
only draws it. A button sized to its label keeps the width it was measured with, so
every chip reserves the room of the mark in front of its name and the chosen one never
clips it.

At module scope this imports Textual, the stdlib and the pure modules of the screen.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.containers import Horizontal
from textual.widgets import Button, Static

from fund.tui._views.fa_model import (
    CHOOSABLE_PERIODS,
    MODE_LABELS,
    MODE_ORDER,
    PERIOD_LABELS,
    mode_reasons,
    period_reasons,
    status_line,
)
from fund.tui._views.table_widgets import toolbar_button

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from portopt_db.instrument_views import StatementSummary
    from textual.app import ComposeResult
    from textual.widget import Widget

    from fund.tui._views.fa_model import FaMode, FaState

__all__ = [
    "MODES_ID",
    "MODE_PREFIX",
    "PERIODS_ID",
    "PERIOD_PREFIX",
    "STATUS_ID",
    "compose_chips",
    "refresh_chips",
]

MODES_ID = "fa-modes"
PERIODS_ID = "fa-periods"
STATUS_ID = "fa-status"
MODE_PREFIX = "fa-mode-"
PERIOD_PREFIX = "fa-period-"
_CHOSEN = "●"


def _chip_label(label: str, *, chosen: bool) -> str:
    # A chosen chip is marked in its text too, so the choice never rests on colour.
    return f"{_CHOSEN if chosen else ' '} {label}"


def compose_chips() -> ComposeResult:
    """Yield the mode chips, then the period chips and the status line."""
    with Horizontal(id=MODES_ID):
        for mode in MODE_ORDER:
            yield toolbar_button(
                _chip_label(MODE_LABELS[mode], chosen=False),
                f"{MODE_PREFIX}{mode.value}",
            )
    with Horizontal(id=PERIODS_ID):
        for period in CHOOSABLE_PERIODS:
            yield toolbar_button(
                _chip_label(PERIOD_LABELS[period], chosen=False),
                f"{PERIOD_PREFIX}{period.value}",
            )
        yield Static("", id=STATUS_ID, markup=False)


def refresh_chips(
    view: Widget,
    state: FaState,
    overview: Sequence[StatementSummary],
    forward_missing: Collection[FaMode] = (),
) -> None:
    """Mark the chips of the choice and grey the ones the listing cannot answer.

    Args:
        view: The FA view the chips were composed into.
        state: The mode and period the chips have chosen.
        overview: The statement groups the listing stores, empty before a read.
        forward_missing: The forward modes already read and found empty, which are
            greyed with their reason on the status line.
    """
    greyed_modes = mode_reasons(overview, state.period, forward_missing)
    greyed_periods = period_reasons(overview, state.mode) if state.has_period() else {}
    for mode in MODE_ORDER:
        _set_chip(
            view,
            f"{MODE_PREFIX}{mode.value}",
            MODE_LABELS[mode],
            chosen=mode is state.mode,
            greyed=mode in greyed_modes,
        )
    for period in CHOOSABLE_PERIODS:
        _set_chip(
            view,
            f"{PERIOD_PREFIX}{period.value}",
            PERIOD_LABELS[period],
            chosen=state.has_period() and period is state.period,
            greyed=not state.has_period() or period in greyed_periods,
        )
    view.query_one(f"#{STATUS_ID}", Static).update(
        status_line(overview, state, forward_missing)
    )


def _set_chip(
    view: Widget, chip_id: str, label: str, *, chosen: bool, greyed: bool
) -> None:
    chip = view.query_one(f"#{chip_id}", Button)
    chip.label = _chip_label(label, chosen=chosen)
    chip.variant = "primary" if chosen else "default"
    chip.disabled = greyed
