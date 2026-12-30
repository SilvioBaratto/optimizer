"""What the RISK screen says: the one-day losses, the shares of risk and the drawdown.

The module is pure: it imports no Textual, no ``sqlalchemy``, no ``fund.observe``
module and no reader.
"""

from __future__ import annotations

from collections.abc import Sequence

from fund.analysis_types import RiskFigures, RiskMeasureName, RiskShare
from fund.tui._views.analysis_model import (
    BAR_CELLS,
    PART_GAP,
    PERCENT_FACTOR,
    TALLER_HINT,
    bar,
    percent,
    switch,
)
from fund.tui._views.instrument_format import currency_label
from fund.tui._views.instrument_text import safe

__all__ = [
    "DRAWDOWN_HEADING",
    "DRAWDOWN_TITLE",
    "drawdown_line",
    "share_heading",
    "share_rows",
    "tail_lines",
]

DRAWDOWN_TITLE = "Drawdown"
DRAWDOWN_HEADING = f"{DRAWDOWN_TITLE} from the highest value so far"
_MEASURE_LABELS = {
    RiskMeasureName.VOLATILITY: "volatility",
    RiskMeasureName.SHORTFALL: "expected shortfall",
}
_LABEL_WIDTH = len("Expected shortfall")
_LOSS_GAP = "    "
_PERCENT_WIDTH = len("100.0%")
_COLUMN_GAP = "  "
_TICKER_HEADING = "Holding"
_TICKER_CHARS = 12
_WEIGHT_HEADING = "Weight"
# The longest share a row can carry, an offsetting holding's.
_SHARE_WIDTH = len("-100.0%")


def tail_lines(
    figures: RiskFigures, value: float | None, currency: str
) -> tuple[str, ...]:
    """Say what one day could lose, and how much the history moved.

    Args:
        figures: The risk figures.
        value: The portfolio's value, cash included, on which the amounts are taken;
            ``None`` gives percentages only.
        currency: The currency of ``value``, as stored.

    Returns:
        A heading with the confidence levels, a line each for value at risk and
        expected shortfall, and one with volatility, drawdown and the days used. A
        loss the history is too short for reads ``—``.
    """
    losses = (
        ("Value at risk", [tail.value_at_risk for tail in figures.tails]),
        ("Expected shortfall", [tail.expected_shortfall for tail in figures.tails]),
    )
    amount_width = max(
        len(_amount(fraction, value, currency))
        for _label, fractions in losses
        for fraction in fractions
    )
    levels = [_cell(f"{tail.level:.0%}", "", amount_width) for tail in figures.tails]
    rows = (
        _row(
            label,
            [
                _cell(percent(each), _amount(each, value, currency), amount_width)
                for each in fractions
            ],
        )
        for label, fractions in losses
    )
    return (_row("One-day loss", levels), *rows, _summary(figures))


def share_heading(shares: Sequence[RiskShare], measure: RiskMeasureName) -> str:
    """Name the columns of the share table and the risk that is shared out.

    Args:
        shares: The rows under the heading, which set the width of the first column.
        measure: The risk shared out, written in brackets among the choices.

    Returns:
        The line.
    """
    columns = (
        _TICKER_HEADING.ljust(_ticker_width(shares)),
        _WEIGHT_HEADING,
        "Share of risk",
        switch(_MEASURE_LABELS, measure),
    )
    return _COLUMN_GAP.join(columns)


def share_rows(shares: Sequence[RiskShare], *, width: int) -> tuple[str, ...]:
    """Lay each holding's part of the risk out with a bar.

    Args:
        shares: The holdings, in the order to show them.
        width: The columns a row may take; a narrow one shortens the bars.

    Returns:
        One row per holding with its weight, bar and share. A holding that offsets
        the others shows its negative share and no bar.
    """
    tickers = _ticker_width(shares)
    fixed = tickers + len(_WEIGHT_HEADING) + _SHARE_WIDTH + 2 * len(_COLUMN_GAP) + 1
    cells = max(min(BAR_CELLS, width - fixed), 0)
    largest = max((row.share or 0.0 for row in shares), default=0.0)
    return tuple(
        _share_row(row, tickers, bar(row.share, largest=largest, cells=cells), cells)
        for row in shares
    )


def drawdown_line(figures: RiskFigures) -> str:
    """Say the drawdown in one line, for a screen too short for its chart.

    Args:
        figures: The risk figures.

    Returns:
        How far below its peak the history ends, and its deepest fall with the day.
    """
    deepest = min(range(len(figures.drawdown)), key=figures.drawdown.__getitem__)
    now = percent(figures.drawdown[-1] / PERCENT_FACTOR)
    worst = percent(figures.drawdown[deepest] / PERCENT_FACTOR)
    return (
        f"{DRAWDOWN_TITLE} now {now}, deepest {worst} on "
        f"{figures.dates[deepest]} {TALLER_HINT}"
    )


def _amount(fraction: float | None, value: float | None, currency: str) -> str:
    if fraction is None or value is None:
        return ""
    # Adding zero keeps a rounded loss of nothing from reading "-0.00".
    return f"{round(fraction * value, 2) + 0.0:,.2f} {currency_label(currency)}"


def _cell(figure: str, amount: str, amount_width: int) -> str:
    cell = figure.rjust(_PERCENT_WIDTH)
    if not amount_width:
        return cell
    return f"{cell}{_COLUMN_GAP}{amount:>{amount_width}}"


def _row(label: str, cells: Sequence[str]) -> str:
    columns = "".join(_LOSS_GAP + cell for cell in cells)
    return (label.ljust(_LABEL_WIDTH) + columns).rstrip()


def _summary(figures: RiskFigures) -> str:
    return PART_GAP.join(
        (
            f"Volatility {percent(figures.volatility)} a year",
            f"Max drawdown {percent(-figures.max_drawdown)}",
            f"{len(figures.dates)} daily returns",
        )
    )


def _ticker_width(shares: Sequence[RiskShare]) -> int:
    longest = max((len(safe(row.ticker, _TICKER_CHARS)) for row in shares), default=0)
    return max(longest, len(_TICKER_HEADING))


def _share_row(row: RiskShare, tickers: int, drawn: str, cells: int) -> str:
    return (
        f"{safe(row.ticker, _TICKER_CHARS):<{tickers}}{_COLUMN_GAP}"
        f"{percent(row.weight):>{len(_WEIGHT_HEADING)}}{_COLUMN_GAP}"
        f"{drawn.ljust(cells)} {percent(row.share):>{_SHARE_WIDTH}}"
    )
