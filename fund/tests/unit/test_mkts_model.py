"""Tests for the text of the MKTS screen: quotes, sectors and one sector's lists."""

from __future__ import annotations

import datetime as dt

from _macro_fakes import (
    make_company,
    make_detail,
    make_quote,
    make_quote_board,
    make_sector,
    make_sector_board,
)

from fund.tui._views.mkts_model import (
    REGIONS,
    build_detail_text,
    build_quote_text,
    build_sector_text,
)
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH

_NOW = dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
_OLD_DAY = dt.date(2026, 11, 20)
_OLD_STAMP = dt.datetime(2026, 11, 20, 8, 0)


def test_the_header_names_the_fetch_and_says_the_currency_is_not_stored() -> None:
    text = build_quote_text(make_quote_board(make_quote()), _NOW)

    assert text.header.startswith("MKTS  quotes  fetched 2026-12-12  age ")
    assert text.header.endswith("currency not stored")
    assert text.heading.split() == ["name", "price", "chg", "chg", "%", "state"]


def test_each_market_opens_with_its_name_and_day() -> None:
    board = make_quote_board(
        make_quote(),
        make_quote(symbol="^DJI", name="Dow 30"),
        make_quote(market="CURRENCIES", symbol="EURUSD=X", as_of=_OLD_DAY),
        make_quote(market="ZZ", symbol="ZZ1"),
    )

    titles = [row.title for row in build_quote_text(board, _NOW).rows]

    assert titles == [
        "US  as of 2026-12-11",
        "",
        "Currencies  as of 2026-11-20",
        "ZZ  as of 2026-12-11",
    ]


def test_a_market_fetched_long_ago_says_so() -> None:
    board = make_quote_board(
        make_quote(), make_quote(market="GB", updated_at=_OLD_STAMP)
    )

    titles = [row.title for row in build_quote_text(board, _NOW).rows]

    assert "stale" not in titles[0]
    assert titles[1].startswith("GB  as of 2026-12-11  fetched 2026-11-20  stale, age ")


def test_change_percent_is_percent_points() -> None:
    (row,) = build_quote_text(make_quote_board(make_quote()), _NOW).rows

    assert row.line.split() == [
        "S&P",
        "500",
        "6,912.45",
        "+85.30",
        "+1.25%",
        "CLOSED",
    ]


def test_a_small_price_keeps_four_digits_and_the_change_follows_it() -> None:
    quote = make_quote(price=0.0000123, change=-0.0000004, change_percent=-3.149)

    (row,) = build_quote_text(make_quote_board(quote), _NOW).rows

    assert "0.00001230" in row.line
    assert "-0.00000040" in row.line
    assert "-3.15%" in row.line


def test_a_move_that_rounds_to_nothing_has_no_sign() -> None:
    quote = make_quote(change=-0.001, change_percent=-0.001)

    (row,) = build_quote_text(make_quote_board(quote), _NOW).rows

    assert row.line.split()[3:5] == ["0.00", "0.00%"]


def test_a_figure_that_is_not_stored_reads_as_a_dash() -> None:
    quote = make_quote(
        name=None, price=None, change=None, change_percent=None, state=None
    )

    (row,) = build_quote_text(make_quote_board(quote), _NOW).rows

    assert row.line.split() == ["^GSPC", "-", "-", "-", "-"]
    assert row.key == "US ^GSPC"
    assert row.chart is None


def test_a_hostile_name_stays_on_its_one_line() -> None:
    quote = make_quote(name="[red]two\nlines\x1b[2J" + "x" * 200)

    (row,) = build_quote_text(make_quote_board(quote), _NOW).rows

    assert "\n" not in row.line
    assert "\x1b" not in row.line
    assert row.line.startswith("[red]two lines")
    assert "6,912.45" in row.line
    assert len(row.line) <= LINE_WIDTH - CURSOR_WIDTH


def test_no_quote_leaves_no_row() -> None:
    text = build_quote_text(make_quote_board(), _NOW)

    assert (text.header, text.rows) == ("MKTS  quotes", ())


def test_the_us_shows_weight_and_company_count() -> None:
    text = build_sector_text(make_sector_board("US", make_sector()), _NOW)

    (row,) = text.rows
    assert text.header.startswith("MKTS  sectors US  as of 2026-12-11  fetched ")
    assert text.heading.split() == ["sector", "weight", "companies"]
    assert row.line.split() == ["Technology", "31.7%", "812"]
    assert row.key == "technology"
    assert text.footnote == "weight: share of the whole market"


def test_a_non_us_region_has_no_weight_column() -> None:
    board = make_sector_board(
        "DE", make_sector(market_weight=None, companies_count=None)
    )

    text = build_sector_text(board, _NOW)

    (row,) = text.rows
    assert text.heading.split() == ["sector"]
    assert row.line.strip() == "Technology"
    assert text.footnote == ""


def test_a_weight_above_the_whole_is_marked_as_stored() -> None:
    board = make_sector_board("US", make_sector(market_weight=1.2))

    text = build_sector_text(board, _NOW)

    assert "120.0%*" in text.rows[0].line
    assert text.footnote.endswith("* over 100% as stored")


def test_a_sector_behind_the_others_says_its_day() -> None:
    board = make_sector_board(
        "US",
        make_sector(),
        make_sector(sector_key="energy", name="Energy", as_of=_OLD_DAY),
    )

    notes = [row.note for row in build_sector_text(board, _NOW).rows]

    assert notes == ["", "as of 2026-11-20"]


def test_no_sector_leaves_no_row() -> None:
    text = build_sector_text(make_sector_board("IT"), _NOW)

    assert (text.header, text.rows) == ("MKTS  sectors IT", ())


def test_a_sector_lists_its_industries_and_companies() -> None:
    detail = make_detail(
        companies=(
            make_company(),
            make_company(symbol="ZZZ", name=None, weight=None, rating=None),
        )
    )

    text = build_detail_text(detail, "Technology")

    heading, first, second = text.table.split("\n")
    assert text.title == "Technology, US  as of 2026-12-11"
    assert text.industries == "Industries (2): Semiconductors, Software"
    assert heading.split() == ["symbol", "name", "weight", "rating"]
    assert first.split() == ["NVDA", "NVIDIA", "Corporation", "21.3%", "Strong", "Buy"]
    assert second.split() == ["ZZZ", "-", "-", "-"]
    assert text.footnote == "weight: share of the sector"


def test_many_industries_wrap_inside_the_line() -> None:
    names = tuple(f"Industry number {number}" for number in range(12))

    text = build_detail_text(make_detail(industries=names), "Technology")

    assert len(text.industries.split("\n")) > 1
    assert max(map(len, text.industries.split("\n"))) <= LINE_WIDTH


def test_a_sector_with_nothing_stored_says_so() -> None:
    detail = make_detail(industries=(), companies=())

    text = build_detail_text(detail, "Technology")

    assert text.industries == "no industries stored"
    assert text.table == "no companies stored"
    assert text.footnote == ""


def test_the_regions_are_those_ingestion_sweeps() -> None:
    assert REGIONS == ("US", "GB", "DE", "FR", "IT", "ES", "SE", "CA")
