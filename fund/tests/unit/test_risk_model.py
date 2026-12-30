"""The words and tables of the RISK screen, on hand-built figures.

Pure functions, so nothing here needs a terminal or a database. How the figures are
computed is pinned by ``test_analysis_measures.py``; here the question is how they read.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from fund.analysis_types import RiskFigures, RiskMeasureName, RiskShare, TailLoss
from fund.tui._views.risk_model import (
    drawdown_line,
    share_heading,
    share_rows,
    tail_lines,
)

_VALUE = 10_000.0


def _figures(**changes: Any) -> RiskFigures:
    values: dict[str, Any] = {
        "tails": (TailLoss(0.95, 0.012, 0.018), TailLoss(0.99, 0.021, 0.029)),
        "volatility": 0.11,
        "max_drawdown": 0.143,
        "shares": (),
        "dates": (dt.date(2026, 1, 5), dt.date(2026, 1, 6), dt.date(2026, 1, 7)),
        "drawdown": (0.0, -14.3, -3.2),
    }
    return RiskFigures(**(values | changes))


def _shares(*shares: float | None) -> tuple[RiskShare, ...]:
    return tuple(
        RiskShare(f"T{position}", 0.25, share) for position, share in enumerate(shares)
    )


def test_losses_read_as_percentages_and_as_amounts_of_the_value() -> None:
    header, at_risk, shortfall, _summary = tail_lines(_figures(), _VALUE, "EUR")

    assert header.split() == ["One-day", "loss", "95%", "99%"]
    assert at_risk.split()[3:] == ["1.2%", "120.00", "EUR", "2.1%", "210.00", "EUR"]
    assert shortfall.split()[2:] == ["1.8%", "180.00", "EUR", "2.9%", "290.00", "EUR"]


def test_without_a_value_there_are_percentages_only() -> None:
    lines = tail_lines(_figures(), None, "EUR")

    assert lines[1].split()[3:] == ["1.2%", "2.1%"]
    assert "EUR" not in "\n".join(lines)


def test_a_pence_book_is_labelled_in_words() -> None:
    assert "pence" in tail_lines(_figures(), _VALUE, "GBp")[1]


def test_99_reads_a_dash_under_100_days() -> None:
    short = _figures(
        tails=(TailLoss(0.95, 0.012, 0.018), TailLoss(0.99, None, None)),
    )

    _header, at_risk, shortfall, _summary = tail_lines(short, _VALUE, "EUR")

    assert at_risk.split()[3:] == ["1.2%", "120.00", "EUR", "—"]
    assert shortfall.split()[2:] == ["1.8%", "180.00", "EUR", "—"]


def test_the_block_ends_with_volatility_drawdown_and_the_days_behind_them() -> None:
    summary = tail_lines(_figures(), None, "EUR")[-1]

    assert summary == (
        "Volatility 11.0% a year · Max drawdown -14.3% · 3 daily returns"
    )


def test_a_flat_history_reads_no_negative_zero() -> None:
    flat = _figures(
        tails=(TailLoss(0.95, -0.0, -0.0), TailLoss(0.99, None, None)),
        volatility=0.0,
        max_drawdown=0.0,
    )

    assert "-0.0" not in "\n".join(tail_lines(flat, _VALUE, "EUR"))


def test_a_negative_share_has_no_bar() -> None:
    offsetting = share_rows(_shares(1.1, -0.1), width=60)

    assert "█" in offsetting[0]
    assert "█" not in offsetting[1]
    assert offsetting[1].endswith("-10.0%")


def test_bars_scale_to_the_largest_share() -> None:
    rows = share_rows(_shares(0.6, 0.3, 0.001), width=76)

    assert rows[0].count("█") == 20
    assert rows[1].count("█") == 10
    assert rows[2].count("█") == 1


def test_a_portfolio_without_risk_reads_a_dash_and_no_bar() -> None:
    (row,) = share_rows(_shares(None), width=60)

    assert row.endswith("—")
    assert "█" not in row


def test_rows_fit_the_width_and_keep_no_control_characters() -> None:
    hostile = (RiskShare("VERYLONGTICKER.XY\x1b[2J", 1.0, 1.0),)

    for width in (20, 40, 50, 76):
        (row,) = share_rows(hostile, width=width)
        assert len(row) <= max(width, 30)
        assert "\x1b" not in row


def test_the_heading_marks_the_measure_and_lines_up_with_the_rows() -> None:
    shares = _shares(0.5, 0.5)

    by_volatility = share_heading(shares, RiskMeasureName.VOLATILITY)
    by_shortfall = share_heading(shares, RiskMeasureName.SHORTFALL)

    assert "Share of risk  [volatility] expected shortfall" in by_volatility
    assert "Share of risk  volatility [expected shortfall]" in by_shortfall
    weight_ends = by_volatility.index("Weight") + len("Weight")
    assert share_rows(shares, width=76)[0].index("25.0%") + 5 == weight_ends


def test_the_drawdown_line_says_where_it_stands_and_how_deep_it_went() -> None:
    assert drawdown_line(_figures()) == (
        "Drawdown now -3.2%, deepest -14.3% on 2026-01-06 (a taller panel draws it)"
    )
