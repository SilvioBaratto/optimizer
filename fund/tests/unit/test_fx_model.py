"""The text of the FX screen: the currency pairs as a table.

``build_fx_text`` spells each stored pair as base units per one quote unit, with its
changes as percent, so what is tested here is the direction of the pair line, that a
small rate keeps its digits and when a pair is called stale.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _macro_fakes import make_pair

from fund.tui._views.fx_model import build_fx_text, pair_key, split_pair_key

_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_COMPACT_LINE = 75
_CURSOR_WIDTH = 2


def test_a_row_key_splits_back_into_the_codes_it_was_made_of() -> None:
    (row,) = build_fx_text((make_pair(),), _NOW, _COMPACT_LINE).rows

    assert row.key == pair_key("EUR", "GBP")
    assert split_pair_key(row.key) == ("EUR", "GBP")


def test_the_pair_line_reads_base_units_per_quote() -> None:
    (row,) = build_fx_text((make_pair(),), _NOW, _COMPACT_LINE).rows

    assert row.line.startswith("1 GBP = 1.1545 EUR")
    assert row.key == "EUR/GBP"


def test_a_row_shows_the_three_changes_as_percent_and_the_date() -> None:
    text = build_fx_text((make_pair(),), _NOW, _COMPACT_LINE)

    assert text.heading.split() == ["pair", "1d", "1m", "1y", "date"]
    assert text.rows[0].line.split()[-4:] == [
        "+0.39%",
        "+1.27%",
        "-3.79%",
        "2026-12-11",
    ]


def test_a_pair_with_under_a_year_of_history_has_dashes() -> None:
    pair = make_pair(month_ago=None, year_ago=None)

    (row,) = build_fx_text((pair,), _NOW, _COMPACT_LINE).rows

    assert row.line.split()[-4:] == ["+0.39%", "-", "-", "2026-12-11"]


@pytest.mark.parametrize(
    ("rate", "spelled"),
    [
        (1.1545, "1.1545"),
        (152.3, "152.3000"),
        (0.006123, "0.006123"),
        (0.000581, "0.0005810"),
        (float("nan"), "-"),
    ],
)
def test_a_small_rate_keeps_four_significant_digits(rate: float, spelled: str) -> None:
    (row,) = build_fx_text((make_pair(rate=rate),), _NOW, _COMPACT_LINE).rows

    assert row.line.startswith(f"1 GBP = {spelled} EUR")


def test_a_stale_pair_says_so_with_its_age() -> None:
    fetched = _NOW - dt.timedelta(days=6)

    text = build_fx_text((make_pair(updated_at=fetched),), _NOW, _COMPACT_LINE)

    assert "stale, age 6.0 d" in text.rows[0].note
    assert "stale, age 6.0 d" in text.header


def test_a_fresh_pair_has_no_note() -> None:
    (row,) = build_fx_text((make_pair(),), _NOW, _COMPACT_LINE).rows

    assert row.note == ""


def test_no_line_is_wider_than_the_panel_and_no_figure_is_cut() -> None:
    pair = make_pair(
        base="EUR",
        quote="IDR",
        rate=0.000055123,
        day_ago=0.00003,
        month_ago=0.00003,
        year_ago=0.00003,
        updated_at=None,
    )

    text = build_fx_text((pair,), _NOW, _COMPACT_LINE)

    assert len(text.rows[0].line) <= _COMPACT_LINE - _CURSOR_WIDTH
    assert len(text.rows[0].note) <= _COMPACT_LINE - 2 * _CURSOR_WIDTH
    assert "…" not in text.rows[0].line
    assert len(text.footnote) <= _COMPACT_LINE


def test_codes_from_the_database_are_folded_to_one_line() -> None:
    pair = make_pair(base="E\nR", quote="G\x1b[31mP")

    (row,) = build_fx_text((pair,), _NOW, _COMPACT_LINE).rows

    assert "\n" not in row.line
    assert "\x1b" not in row.line + row.chart.heading + row.chart.label


def test_the_chart_of_a_pair_is_headed_by_what_it_prices() -> None:
    (row,) = build_fx_text((make_pair(),), _NOW, _COMPACT_LINE).rows

    assert row.chart.heading == (
        "1 GBP in EUR, EUR per 1 GBP\nfetched 2026-12-12  age 5 h"
    )
    assert (row.chart.label, row.chart.decimals) == ("1 GBP in EUR", 4)


def test_no_pair_gives_no_rows() -> None:
    assert build_fx_text((), _NOW, _COMPACT_LINE).rows == ()
