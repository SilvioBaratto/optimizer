"""The words of the instrument screens, and the one place their text is made safe.

Names, summaries, firm names and grades come from the database and are untrusted: a
terminal escape must never reach the screen, and Rich markup must survive as literal
characters, which the widget layer then draws without interpreting.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable

import pytest

from fund.tui._views.instrument_text import (
    NO_LINK,
    currency_not_stored,
    delisted_banner,
    fund_has_no_statements,
    is_fund,
    linked_not_an_etf,
    no_data,
    none_for,
    none_stored_for,
    not_an_etf,
    safe,
    unit_not_known,
    unknown_symbol,
)

ESCAPE = "\x1b"


def test_a_firm_name_loses_its_escape_but_keeps_its_markup_literal() -> None:
    shown = safe("[red]x[/]\x1b[31m", 80)

    assert ESCAPE not in shown
    assert "[red]x[/]" in shown
    assert shown == "[red]x[/][31m"


@pytest.mark.parametrize("control", ["\x00", "\x07", "\x08", "\r", "\x7f", "\x9b"])
def test_terminal_control_characters_are_removed(control: str) -> None:
    assert safe(f"a{control}b", 10) == "ab"


def test_line_feeds_and_tabs_are_kept_as_layout() -> None:
    assert safe("a\nb\tc", 10) == "a\nb\tc"


@pytest.mark.parametrize("text", [None, "", "\x1b", "\x1b\x07", "   ", "\n\t"])
def test_nothing_to_show_is_a_dash(text: str | None) -> None:
    assert safe(text, 10) == "-"


def test_text_that_fits_is_returned_as_it_is() -> None:
    assert safe("Apple Inc.", 10) == "Apple Inc."
    assert safe("Apple Inc.", 11) == "Apple Inc."


def test_text_past_the_limit_is_cut_with_one_ellipsis_at_the_limit() -> None:
    shown = safe("Apple Inc. and sons", 10)

    assert shown == "Apple Inc…"
    assert len(shown) == 10
    assert shown.count("…") == 1


def test_the_cut_follows_the_removal_of_control_characters() -> None:
    assert safe("ab\x1bcdef", 4) == "abc…"


def test_a_limit_below_one_still_gives_one_ellipsis() -> None:
    assert safe("abc", 1) == "…"
    assert safe("abc", 0) == "…"


def test_no_link_is_the_sentence_of_the_design() -> None:
    assert NO_LINK == (
        "no instrument linked: link an instrument in the command bar (press /)"
    )


def test_an_unknown_symbol_is_named_in_a_plain_sentence() -> None:
    sentence = unknown_symbol("ZZZZ")

    assert sentence.startswith("ZZZZ: ")
    assert "no listing" in sentence


def test_a_delisted_banner_names_the_date_when_it_is_known() -> None:
    sentence = delisted_banner("OLD", dt.date(2025, 3, 7))

    assert sentence.startswith("OLD: ")
    assert "delisted" in sentence
    assert "2025-03-07" in sentence


def test_a_delisted_banner_without_a_date_still_says_so() -> None:
    sentence = delisted_banner("OLD", None)

    assert "delisted" in sentence
    assert "None" not in sentence


def test_no_data_names_what_is_missing_and_for_which_symbol() -> None:
    sentence = no_data("analyst ratings", "AAPL")

    assert sentence == "AAPL: no analyst ratings stored"


def test_a_fund_is_pointed_at_the_etf_screens() -> None:
    sentence = fund_has_no_statements("SPY")

    assert sentence == "SPY: funds report no statements here; see HOLD and MIX"


def test_the_sentences_of_the_etf_screens_name_the_listing() -> None:
    assert not_an_etf("AAPL", "HOLD", "holdings") == (
        "AAPL is not an ETF; HOLD shows holdings."
    )
    assert none_stored_for("holdings", "SPY") == "no holdings stored for SPY"
    assert none_for("exposure figures", "SPY") == "no exposure figures for SPY"
    assert linked_not_an_etf("AAPL") == "linked: AAPL is not an ETF"


@pytest.mark.parametrize("instrument_type", ["ETF", "etf", "Etf"])
def test_an_etf_is_a_fund_whatever_its_case(instrument_type: str) -> None:
    assert is_fund(instrument_type) is True


@pytest.mark.parametrize("instrument_type", ["STOCK", "EQUITY", "", None])
def test_nothing_else_is_taken_for_a_fund(instrument_type: str | None) -> None:
    assert is_fund(instrument_type) is False


def test_the_two_notes_are_short_plain_sentences() -> None:
    assert currency_not_stored() == "currency not stored"
    assert unit_not_known() == "unit not known"


@pytest.mark.parametrize(
    "build",
    [
        unknown_symbol,
        lambda symbol: delisted_banner(symbol, dt.date(2025, 3, 7)),
        lambda symbol: no_data("statements", symbol),
        fund_has_no_statements,
        lambda symbol: not_an_etf(symbol, "HOLD", "holdings"),
        lambda symbol: none_stored_for("holdings", symbol),
        lambda symbol: none_for("exposure figures", symbol),
        linked_not_an_etf,
    ],
)
def test_a_symbol_in_a_sentence_comes_through_safe(
    build: Callable[[str], str],
) -> None:
    sentence = build("[red]X\x1b[31m")

    assert ESCAPE not in sentence
    assert "[red]X" in sentence


def test_a_symbol_longer_than_any_listing_is_cut() -> None:
    assert len(unknown_symbol("A" * 500)) < 200


def test_no_sentence_gives_advice() -> None:
    sentences = [
        NO_LINK,
        unknown_symbol("AAPL"),
        delisted_banner("AAPL", dt.date(2025, 3, 7)),
        no_data("statements", "AAPL"),
        fund_has_no_statements("SPY"),
        not_an_etf("SPY", "HOLD", "holdings"),
        none_stored_for("holdings", "SPY"),
        none_for("exposure figures", "SPY"),
        linked_not_an_etf("SPY"),
        currency_not_stored(),
        unit_not_known(),
    ]

    for sentence in sentences:
        lowered = sentence.lower()
        assert "advice" not in lowered
        assert "adviser" not in lowered
        assert "recommend" not in lowered
