"""The pure models of the LIST screen and of the choice it shares with later screens."""

from __future__ import annotations

import datetime as dt

import pytest

from fund.analysis_left_out import LeftOutReason
from fund.analysis_types import (
    AnalysisSource,
    Period,
    SourceNote,
    SourceOption,
    Window,
)
from fund.lab_types import InstrumentList, LabBook, LabSource, ListRow
from fund.tui._views.lab_model import (
    LabSelection,
    SavedLists,
    next_lab_source,
    nothing_to_show,
    offered_list,
    resolve_lab_source,
    shared_header_lines,
    shared_sentence,
)
from fund.tui._views.list_model import list_header_lines, list_table

_TODAY = dt.date(2024, 3, 29)
_HOLDINGS = LabSource(analysis=AnalysisSource.HOLDINGS)
_HRP = LabSource(analysis=AnalysisSource.HRP)
_BANKS = LabSource(list_name="banks")
_WIDTH = 73


def _option(source: AnalysisSource, available: bool = True) -> SourceOption:
    note = None if available else SourceNote.NO_HOLDINGS
    return SourceOption(source, source.value.title(), available, note)


def _book(
    *,
    asof: dt.date | None = _TODAY,
    source: LabSource = _BANKS,
    left_out: tuple[tuple[str, LeftOutReason], ...] = (),
    run_asof: dt.date | None = None,
    columns: tuple[str, ...] = (),
) -> LabBook:
    import pandas as pd

    return LabBook(
        source=source,
        tickers=columns,
        weights=None,
        base_currency="CHF",
        run_asof=run_asof,
        candidate_method=None,
        prices=pd.DataFrame(columns=list(columns)),
        left_out=left_out,
        asof=asof,
        names={},
        currencies={},
        sectors={},
    )


def _row(ticker: str = "AAA.MI", **changes: object) -> ListRow:
    fields: dict[str, object] = {
        "name": "Alpha Bank",
        "currency": "EUR",
        "first": dt.date(2021, 10, 25),
        "last": _TODAY,
        "missing": 3,
        "annual_return": 0.12,
        "volatility": 0.24,
    }
    return ListRow(ticker, **(fields | changes))  # type: ignore[arg-type]


# --- the shared choice ----------------------------------------------------------


def test_another_source_starts_with_nothing_left_out() -> None:
    selection = LabSelection().leaving_out(["AAA"])

    assert selection.with_source(AnalysisSource.HRP) == LabSelection(source=_HRP)
    assert selection.with_list("banks") == LabSelection(source=_BANKS)


def test_picking_the_list_already_picked_changes_nothing() -> None:
    selection = LabSelection(source=_BANKS).leaving_out(["AAA"])

    assert selection.with_list("banks") is selection


def test_the_window_and_what_is_left_out_change_alone() -> None:
    selection = LabSelection(source=_BANKS)

    changed = selection.with_window(Window.ONE_YEAR).leaving_out(["AAA"])

    assert (changed.source, changed.window) == (_BANKS, Window.ONE_YEAR)
    assert changed.dropped == {"AAA"}
    assert changed.putting_all_back().dropped == frozenset()


def test_another_portfolio_keeps_a_picked_list_but_not_its_own_sources() -> None:
    listed = LabSelection(_BANKS, Window.ONE_YEAR, frozenset({"AAA"}))
    weighed = LabSelection(_HRP, Window.ONE_YEAR, frozenset({"AAA"}))

    assert listed.for_new_portfolio() is listed
    assert weighed.for_new_portfolio() == LabSelection(window=Window.ONE_YEAR)


def test_an_edited_list_becomes_the_pick_and_keeps_what_is_left_out() -> None:
    followed = LabSelection(dropped=frozenset({"AAA"})).pinning("banks")

    assert followed == LabSelection(_BANKS, dropped=frozenset({"AAA"}))
    assert followed.pinning("banks") == followed


def test_a_renamed_list_is_followed_only_by_its_own_pick() -> None:
    picked = LabSelection(_BANKS, dropped=frozenset({"AAA"}))
    other = LabSelection(_HRP)

    renamed = picked.following_rename("banks", "lenders")

    assert renamed.source == LabSource(list_name="lenders")
    assert renamed.dropped == {"AAA"}
    assert other.following_rename("banks", "lenders") is other


def test_saved_lists_answer_by_name() -> None:
    saved = SavedLists((InstrumentList("banks", ("AAA",)),))

    assert saved.names == ("banks",)
    assert saved.tickers_of("banks") == ("AAA",)
    assert saved.tickers_of("gone") is None


# --- which source is shown ------------------------------------------------------


def test_the_list_offered_is_the_picked_one_then_the_last_used_then_the_first() -> None:
    names = ("alpha", "banks", "zeta")

    assert offered_list(names, _BANKS, "zeta") == "banks"
    assert offered_list(names, None, "zeta") == "zeta"
    assert offered_list(names, _HRP, "gone") == "alpha"
    assert offered_list(names, LabSource(list_name="gone"), "zeta") is None
    assert offered_list((), None, "zeta") is None


def test_the_opening_order_is_holdings_then_a_candidate_then_a_list() -> None:
    held = (_option(AnalysisSource.HOLDINGS), _option(AnalysisSource.HRP))
    proposed = (_option(AnalysisSource.HOLDINGS, False), _option(AnalysisSource.HRP))
    neither = (_option(AnalysisSource.HOLDINGS, False),)

    assert resolve_lab_source(held, None, "banks") == _HOLDINGS
    assert resolve_lab_source(proposed, None, "banks") == _HRP
    assert resolve_lab_source(neither, None, "banks") == _BANKS
    assert resolve_lab_source((), None, "banks") == _BANKS
    assert resolve_lab_source(neither, None, None) is None


def test_a_picked_source_is_kept_while_it_can_be_shown() -> None:
    held = (_option(AnalysisSource.HOLDINGS), _option(AnalysisSource.HRP, False))

    assert resolve_lab_source(held, _BANKS, "banks") == _BANKS
    assert resolve_lab_source(held, _HRP, "banks") == _HOLDINGS


def test_a_picked_list_that_is_gone_is_not_replaced_by_another_source() -> None:
    held = (_option(AnalysisSource.HOLDINGS),)

    assert resolve_lab_source(held, LabSource(list_name="gone"), None) is None


def test_the_next_source_goes_round_the_chips() -> None:
    held = (_option(AnalysisSource.HOLDINGS), _option(AnalysisSource.HRP, False))

    assert next_lab_source(held, "banks", _HOLDINGS) == _BANKS
    assert next_lab_source(held, "banks", _BANKS) == _HOLDINGS
    assert next_lab_source(held, None, None) == _HOLDINGS
    assert next_lab_source((), "banks", _BANKS) is None


# --- sentences ------------------------------------------------------------------


def test_with_no_list_the_sentence_says_to_make_one() -> None:
    assert "make one on LIST" in nothing_to_show((), None, SavedLists())


def test_with_no_list_and_no_weights_the_sentence_says_both() -> None:
    options = (_option(AnalysisSource.HOLDINGS, False),)

    sentence = nothing_to_show(options, None, SavedLists())

    assert "make one on LIST" in sentence
    assert "Holdings: nothing held" in sentence


def test_a_list_that_is_gone_asks_to_pick_one() -> None:
    saved = SavedLists((InstrumentList("banks", ()),))

    sentence = nothing_to_show((), LabSource(list_name="gone"), saved)

    assert "press l to pick one" in sentence


def test_lists_that_cannot_be_read_are_not_said_to_be_missing() -> None:
    sentence = nothing_to_show((), None, SavedLists(readable=False))

    assert "cannot be read" in sentence
    assert "make one" not in sentence


def test_the_shared_period_header_names_the_limiter_and_who_is_missing() -> None:
    book = _book(left_out=(("OLD", LeftOutReason.DELISTED),), columns=("AAA", "NEWF"))
    period = Period(dt.date(2024, 3, 4), _TODAY, 25, ("NEWF",), ("AAA",))

    lines = shared_header_lines(book, period, today=_TODAY)

    assert lines == (
        "Since 2024-03-04, limited by NEWF · prices to 2024-03-29",
        "Without AAA (left out), OLD (delisted): not your full list",
    )


@pytest.mark.parametrize(
    ("dropped", "unpriced", "warning"),
    [
        (("AAA", "BBB"), (), "Without AAA, BBB: not your full list"),
        (
            (),
            (("OLD", LeftOutReason.DELISTED),),
            "Without OLD (delisted): not your full list",
        ),
    ],
)
def test_one_kind_of_missing_name_needs_no_mark_of_the_user_s_choice(
    dropped: tuple[str, ...],
    unpriced: tuple[tuple[str, LeftOutReason], ...],
    warning: str,
) -> None:
    book = _book(left_out=unpriced, columns=("NEWF",))
    period = Period(dt.date(2024, 3, 4), _TODAY, 25, (), dropped)

    lines = shared_header_lines(book, period, today=_TODAY)

    assert lines[-1] == warning


def test_fewer_than_twenty_shared_days_give_no_figures() -> None:
    book = _book(columns=("AAA", "NEWF"))
    short = Period(_TODAY, _TODAY, 19, (), ())
    enough = Period(_TODAY, _TODAY, 20, (), ())
    none_kept = Period(None, None, 0, (), ("AAA", "NEWF"))

    assert shared_sentence(book, short) == "fewer than 20 shared days: no figures"
    assert shared_sentence(book, enough) == ""
    assert "press X" in shared_sentence(book, none_kept)
    assert shared_sentence(_book(), Period(None, None, 0, (), ())) == (
        "no name has usable prices"
    )


# --- the LIST header ------------------------------------------------------------


def test_the_header_dates_the_prices_and_says_whose_history_is_used() -> None:
    lines = list_header_lines(_book(), today=_TODAY)

    assert lines == (
        "prices to 2024-03-29 · returns in CHF",
        "Each name's figures use its own history.",
    )


def test_prices_older_than_four_days_are_flagged_stale() -> None:
    fresh = list_header_lines(_book(), today=_TODAY + dt.timedelta(days=4))
    old = list_header_lines(_book(), today=_TODAY + dt.timedelta(days=5))

    assert "stale" not in fresh[0]
    assert "stale" in old[0]


def test_a_source_without_a_price_says_so_and_a_candidate_names_its_run() -> None:
    book = _book(asof=None, source=_HRP, run_asof=dt.date(2024, 3, 1))

    lines = list_header_lines(book, today=_TODAY)

    assert lines[0] == "no prices"
    assert "Candidate of the run decided 2024-03-01" in lines


# --- the LIST table -------------------------------------------------------------


def test_the_table_spells_each_figure_of_a_name() -> None:
    heading, line = list_table([_row()], 120)

    assert " ".join(heading.split()) == (
        "Ticker Name Cur Prices from Last No price Return Volatility"
    )
    for cell in ("AAA.MI", "Alpha Bank", "EUR", "2021-10-25", "2024-03-29"):
        assert cell in line
    assert line.split()[-3:] == ["3", "12.0%", "24.0%"]


def test_a_narrow_panel_keeps_every_figure_within_its_width() -> None:
    lines = list_table([_row(name="A very long name of a bank " * 3)], _WIDTH)

    assert max(len(line) for line in lines) <= _WIDTH
    assert "A very" in lines[1]
    for cell in ("2021-10-25", "2024-03-29", "12.0%", "24.0%"):
        assert cell in lines[1]


def test_a_panel_too_narrow_for_the_name_drops_it_and_no_figure() -> None:
    lines = list_table([_row("VERYLONGTICKER.MI")], 66)

    assert max(len(line) for line in lines) <= 66
    assert "Name" not in lines[0]
    assert "12.0%" in lines[1]


def test_a_name_with_too_short_a_history_shows_its_dates_and_dashes() -> None:
    line = list_table([_row(annual_return=None, volatility=None)], _WIDTH)[1]

    assert "2021-10-25" in line
    assert line.split()[-2:] == ["—", "—"]


def test_a_left_out_name_is_marked_with_the_reason_in_place_of_its_figures() -> None:
    gone = ListRow("OLD.MI", "Old Bank", "EUR", reason=LeftOutReason.DELISTED)

    line = list_table([_row(), gone], _WIDTH)[2]

    assert line.startswith("OLD.MI")
    assert line.endswith("delisted")
    assert "—" not in line


def test_a_name_without_a_price_in_the_window_says_so() -> None:
    silent = ListRow("FX.L", None, None)

    line = list_table([silent], _WIDTH)[1]

    assert line.endswith("no prices in this window")


def test_a_stored_name_is_cleaned_before_it_is_drawn() -> None:
    row = _row(name="Al\x1b]0;x\x07pha\nBank [b]", currency="E\x1bUR")

    lines = list_table([row], 120)

    assert not any("\x1b" in line or "\x07" in line for line in lines)
    assert len(lines) == 2
    assert "[b]" in lines[1]
