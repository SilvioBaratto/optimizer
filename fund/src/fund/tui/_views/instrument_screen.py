"""What the shared instrument view shows around a screen's own content.

:func:`screen_for` turns the state of a screen (a linked symbol or none, the answer on
hand, a failed read) into the lines the base view draws: the delisted line, one
sentence and whether the screen's own widgets are shown. It is pure, so every state is
tested without a terminal.

Text that came from the database (a symbol, the cause of a failure) passes through
:func:`~fund.tui._views.instrument_text.safe`; the widget layer draws the lines with
Rich markup off.

At module scope this imports the stdlib, the pure wording module and the
agent-stack-free ``fund.observe``, so ``import fund.tui.app`` stays light.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fund import observe
from fund.tui._views.instrument_text import (
    NO_LINK,
    delisted_banner,
    safe,
    unknown_symbol,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

__all__ = ["DRAWN_STATUSES", "Failed", "Screen", "screen_for"]

# Yahoo symbols are a few characters long; this bounds what a stored one can stretch a
# sentence to. A cause is a class name and a short reason.
_SYMBOL_CHARS = 32
_CAUSE_CHARS = 200

_READING = "reading {symbol}…"
_UNREADABLE = "could not read {symbol}: {cause}; press Reload (r)"
_KEPT = "could not refresh {symbol}: {cause}; showing the last read; press Reload (r)"

# The statuses a screen draws itself; an unknown symbol is the base's own sentence.
DRAWN_STATUSES = frozenset(
    {
        observe.InstrumentStatus.OK,
        observe.InstrumentStatus.DELISTED,
        observe.InstrumentStatus.NO_DATA,
    }
)


@dataclass(frozen=True)
class Failed:
    """A failed read, as far as the screen shows it: the cause, never a value.

    Attributes:
        symbol: The symbol the read was started for.
        key: The read key it was started for.
        cause: One line naming the class of the error, from ``failure_cause``.
    """

    symbol: str
    key: Hashable
    cause: str


@dataclass(frozen=True)
class Screen:
    """The lines the base view draws around a screen's own content.

    Attributes:
        banner: The delisted line above the content, or empty.
        message: The sentence that stands in for, or sits above, the content, or empty.
        show_content: Whether the screen's own widgets are shown.
    """

    banner: str
    message: str
    show_content: bool


def _failure_message(symbol: str, failed: Failed, *, kept: bool) -> str:
    template = _KEPT if kept else _UNREADABLE
    return template.format(
        symbol=safe(symbol, _SYMBOL_CHARS), cause=safe(failed.cause, _CAUSE_CHARS)
    )


def screen_for(
    symbol: str | None, held: observe.InstrumentRead[Any] | None, failed: Failed | None
) -> Screen:
    """Decide what the base view shows for the state of a screen.

    Args:
        symbol: The linked symbol, or ``None`` for none.
        held: The answer for the symbol and read key on screen, or ``None`` when there
            is none yet.
        failed: The failed read for that symbol and key, or ``None``.

    Returns:
        With no symbol the no-link sentence. Without an answer, the failure or else
        that the read is under way. With one, the delisted line for a delisted listing,
        the unknown-symbol sentence for no listing, and a failure of a later read as
        the sentence over what was read before.
    """
    if symbol is None:
        return Screen("", NO_LINK, False)
    if held is None:
        if failed is not None:
            return Screen("", _failure_message(symbol, failed, kept=False), False)
        return Screen("", _READING.format(symbol=safe(symbol, _SYMBOL_CHARS)), False)
    banner = ""
    if held.status is observe.InstrumentStatus.DELISTED:
        banner = delisted_banner(held.symbol, held.delisted_at)
    unknown = held.status is observe.InstrumentStatus.NO_INSTRUMENT
    if failed is not None:
        message = _failure_message(symbol, failed, kept=True)
    else:
        message = unknown_symbol(symbol) if unknown else ""
    return Screen(banner, message, not unknown)
