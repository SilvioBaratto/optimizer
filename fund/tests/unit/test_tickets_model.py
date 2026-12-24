"""The text of the TICKETS screen, from tickets built by hand.

The read that makes these values is tested in ``test_observe_tickets.py`` and the screen
in ``test_tui_tickets.py``; here the question is what each figure is spelled as, which
rows are shown, which columns a narrow line drops and which row leads to which ticker.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from typing import Any

from fund import observe
from fund.tui._views.stored_text import CURSOR_WIDTH, LINE_WIDTH, MAX_LINE_WIDTH
from fund.tui._views.tickets_model import (
    TicketDetailText,
    build_ticket_detail,
    build_ticket_list,
    followed_selection,
)

_BAR = dt.date(2026, 12, 8)
_FILL = dt.date(2026, 12, 9)
_TABLE_WIDTH = LINE_WIDTH - CURSOR_WIDTH
_DROP_ORDER = ("slippage", "commission", "effective", "shares", "close")
_ALL_HEADINGS = [
    "ticker",
    "weight",
    "value",
    "trade",
    "shares",
    "close",
    "effective",
    "commission",
    "slippage",
]
_EXIT_NOTE = "exited names have no stored line; their costs are in the totals"
_OTHER_JOURNAL = "the journal for this bar records a different ticket"


def _line(ticker: str = "VWCE.DE", **changes: Any) -> observe.TicketLineRow:
    line = observe.TicketLineRow(
        ticker=ticker,
        weight=0.6,
        position_value=60_000.0,
        traded_amount=20_000.0,
        shares=412.5,
        close_price=145.2,
        effective_price=145.35,
        commission=10.0,
        slippage_cost=20.0,
        currency="EUR",
    )
    return replace(line, **changes)


def _exit(ticker: str = "AAA", amount: float = -25_000.0) -> observe.TicketLineRow:
    return observe.TicketLineRow(
        ticker, 0.0, 0.0, amount, None, None, None, None, None, None, exited=True
    )


def _ticket(*rows: observe.TicketLineRow, **changes: Any) -> observe.Ticket:
    ticket = observe.Ticket(
        asof=_BAR,
        fill_date=_FILL,
        status="filled",
        notional=100_000.0,
        commission=50.0,
        slippage_cost=100.0,
        slippage_bps=10.0,
        rows=rows or (_line(),),
        journal=observe.JournalMatch.NONE,
        drift=(),
        narrative=None,
    )
    return replace(ticket, **changes)


def _book(
    *tickets: observe.Ticket, base: str | None = "GBP", total: int | None = None
) -> observe.TicketBook:
    listed = tickets or (_ticket(),)
    return observe.TicketBook(base, listed, len(listed) if total is None else total)


def _detail(ticket: observe.Ticket, width: int = MAX_LINE_WIDTH) -> TicketDetailText:
    return build_ticket_detail(_book(ticket), 0, width)


def _row_of(detail: TicketDetailText, ticker: str) -> str:
    """The first scrolled line that leads to ``ticker``."""
    return detail.rows[1 + detail.tickers.index(ticker)]


def _headings(detail: TicketDetailText) -> list[str]:
    """The column names of the lines table, which opens the scrolled lines."""
    return detail.rows[1].split()


def _body(detail: TicketDetailText) -> str:
    return "\n".join(detail.rows)


def _words(detail: TicketDetailText) -> str:
    """The detail as one run of words, so a wrapped sentence can be found."""
    return " ".join(_body(detail).split())


# --- the list of tickets -------------------------------------------------------------


def test_money_is_labelled_with_the_base_currency() -> None:
    header = build_ticket_list(_book(base="GBP"), LINE_WIDTH).header

    assert header == "TICKETS  1 paper ticket, newest first  money in GBP"


def test_a_book_without_a_mandate_says_the_currency_is_not_stored() -> None:
    header = build_ticket_list(_book(base=None), LINE_WIDTH).header

    assert header.endswith("money: currency not stored")


def test_the_list_has_one_line_per_ticket_with_its_totals() -> None:
    newer = _ticket(_line("AAA"), _line("BBB"), _exit("CCC"))
    older = _ticket(asof=dt.date(2026, 12, 1), fill_date=dt.date(2026, 12, 2))

    listing = build_ticket_list(_book(newer, older), LINE_WIDTH)

    assert "2 paper tickets, newest first" in listing.header
    heading, first, second = listing.rows
    assert heading.split() == [
        "bar",
        "fill",
        "date",
        "status",
        "lines",
        "notional",
        "commission",
        "slippage",
    ]
    # Two lines, not three: a sold-out name has no line.
    assert first.split() == [
        "2026-12-08",
        "2026-12-09",
        "filled",
        "2",
        "100,000.00",
        "50.00",
        "100.00",
    ]
    assert second.split()[:2] == ["2026-12-01", "2026-12-02"]


def test_more_tickets_than_are_listed_says_so() -> None:
    header = build_ticket_list(_book(total=120), LINE_WIDTH).header

    assert "newest 1 of 120 paper tickets" in header


# --- one ticket ----------------------------------------------------------------------


def test_the_title_places_the_ticket_and_gives_its_slippage_rate() -> None:
    book = _book(_ticket(), _ticket(slippage_bps=None))

    assert build_ticket_detail(book, 0, LINE_WIDTH).title == (
        "ticket 1 of 2  bar 2026-12-08  filled 2026-12-09  slippage rate 10 bp"
    )
    assert build_ticket_detail(book, 1, LINE_WIDTH).title.endswith("slippage rate -")


def test_a_line_shows_the_position_and_the_trade() -> None:
    detail = _detail(_ticket(_line()))

    assert _headings(detail) == _ALL_HEADINGS
    assert _row_of(detail, "VWCE.DE").split() == [
        "VWCE.DE",
        "60.0%",
        "60,000.00",
        "buy",
        "+20,000.00",
        "412.50",
        "145.20",
        "EUR",
        "145.35",
        "EUR",
        "10.00",
        "20.00",
    ]
    assert len(detail.tickers) == len(detail.rows) - 1


def test_the_lines_heading_scrolls_with_the_lines_it_names() -> None:
    detail = _detail(_ticket(_line("AAA")))

    # A heading that stayed pinned would sit over the drift figures once their own
    # heading had scrolled out.
    assert detail.rows[0] == ""
    assert _headings(detail) == _ALL_HEADINGS
    assert detail.tickers[:2] == (None, "AAA")


def test_pence_listing_prices_say_pence() -> None:
    line = _line(currency="GBp", close_price=200.0, effective_price=199.8)

    row = _row_of(_detail(_ticket(line)), "VWCE.DE")

    assert "200.00 pence" in row
    assert "199.80 pence" in row
    assert "GBp" not in row


def test_the_trade_column_marks_sells_held_names_and_exits() -> None:
    detail = _detail(
        _ticket(
            _line("AAA", traded_amount=-40_000.0),
            _line("BBB", traded_amount=-1e-9),
            _exit("CCC"),
        )
    )

    assert "sell -40,000.00" in _row_of(detail, "AAA")
    assert "held 0.00" in _row_of(detail, "BBB")
    assert "exited -25,000.00" in _row_of(detail, "CCC")


def test_a_missing_figure_is_a_dash() -> None:
    line = _line(
        shares=None,
        close_price=None,
        effective_price=None,
        commission=None,
        slippage_cost=None,
        currency=None,
    )

    row = _row_of(_detail(_ticket(line)), "VWCE.DE")

    assert row.split()[-5:] == ["-", "-", "-", "-", "-"]
    assert "None" not in row


def test_exits_bring_the_note_about_their_costs() -> None:
    assert _EXIT_NOTE in _words(_detail(_ticket(_line(), _exit())))
    assert _EXIT_NOTE not in _words(_detail(_ticket(_line())))


def test_a_ticket_without_a_line_says_so() -> None:
    detail = _detail(replace(_ticket(), rows=()))

    assert "no lines stored for this ticket" in _body(detail)


# --- what the journal says of it -----------------------------------------------------


def test_a_matching_journal_shows_drift_and_narrative() -> None:
    ticket = _ticket(
        _line("AAA"),
        journal=observe.JournalMatch.MATCHED,
        drift=(observe.DriftRow("AAA", 0.4, 0.6, 0.2),),
        narrative="Rotated into world equity.\nSecond paragraph.",
    )

    detail = _detail(ticket)

    drift = [row.split() for row in detail.rows if "+20.0%" in row]
    assert drift == [["AAA", "40.0%", "60.0%", "+20.0%"]]
    # The line and the drift row both lead to the instrument.
    assert detail.tickers.count("AAA") == 2
    assert "Rotated into world equity." in _body(detail)
    assert "Second paragraph." in _body(detail)
    assert _OTHER_JOURNAL not in _words(detail)


def test_a_drift_row_of_zeros_is_not_shown() -> None:
    ticket = _ticket(
        journal=observe.JournalMatch.MATCHED,
        drift=(
            observe.DriftRow("DUST", 1e-9, 0.0, -1e-9),
            observe.DriftRow("GONE", 0.4, 0.0, -0.4),
            observe.DriftRow("ZERO", 0.0, 0.0, 0.0),
        ),
    )

    detail = _detail(ticket)

    assert "DUST" not in _body(detail)
    assert "ZERO" not in _body(detail)
    assert "GONE" in detail.tickers


def test_another_tickets_journal_is_said() -> None:
    detail = _detail(_ticket(journal=observe.JournalMatch.OTHER_TICKET))

    assert _OTHER_JOURNAL in _words(detail)


def test_a_bar_without_a_journal_entry_says_so() -> None:
    assert "no journal entry for this bar" in _words(_detail(_ticket()))


# --- a newer read --------------------------------------------------------------------

_OLDER = _ticket(asof=dt.date(2026, 12, 1), fill_date=dt.date(2026, 12, 2))
_NEWER = _ticket()
_NEWEST = _ticket(asof=dt.date(2026, 12, 15), fill_date=dt.date(2026, 12, 16))


def test_someone_on_the_newest_ticket_stays_on_the_newest() -> None:
    before, after = _book(_NEWER, _OLDER), _book(_NEWEST, _NEWER, _OLDER)

    assert followed_selection(before, after, 0, 0) == (0, 0)


def test_a_chosen_older_ticket_stays_open_with_the_cursor_on_it() -> None:
    before, after = _book(_NEWER, _OLDER), _book(_NEWEST, _NEWER, _OLDER)

    assert followed_selection(before, after, 1, 1) == (2, 2)
    # The cursor can sit on another ticket than the open one.
    assert followed_selection(before, after, 1, 0) == (2, 1)


def test_a_cursor_among_the_lines_stays_on_its_line() -> None:
    before, after = _book(_NEWER, _OLDER), _book(_NEWEST, _NEWER, _OLDER)

    # The first line of the older ticket, past a list of two and then of three.
    assert followed_selection(before, after, 1, 2) == (2, 3)


def test_a_ticket_the_journal_now_speaks_of_is_the_same_ticket() -> None:
    journalled = replace(
        _OLDER, journal=observe.JournalMatch.MATCHED, narrative="Written later."
    )

    chosen = followed_selection(_book(_NEWER, _OLDER), _book(_NEWER, journalled), 1, 1)

    assert chosen == (1, 1)


def test_an_open_ticket_no_longer_listed_gives_way_to_the_newest() -> None:
    assert followed_selection(_book(_NEWER, _OLDER), _book(_NEWEST), 1, 1) == (0, 0)
    assert followed_selection(None, _book(_NEWEST), 0, 0) == (0, 0)


# --- width and hostile text ----------------------------------------------------------


def test_a_narrow_line_keeps_the_columns_that_fit() -> None:
    heading = _headings(_detail(_ticket(), LINE_WIDTH))

    assert heading == ["ticker", "weight", "value", "trade", "shares", "close"]


def test_large_figures_drop_the_share_count_before_the_close() -> None:
    line = _line(
        position_value=12_345_678.9,
        traded_amount=-12_345_678.9,
        shares=1_234_567.0,
        close_price=1234.5,
        currency="GBp",
    )

    heading = _headings(_detail(_ticket(line), LINE_WIDTH))

    assert heading == ["ticker", "weight", "value", "trade", "close"]


def test_columns_drop_in_one_order_at_every_width() -> None:
    for width in range(LINE_WIDTH, MAX_LINE_WIDTH + 1):
        heading = _headings(_detail(_ticket(), width))

        dropped = tuple(name for name in _DROP_ORDER if name not in heading)

        assert dropped == _DROP_ORDER[: len(dropped)], width


def test_lines_fit_80_columns() -> None:
    line = _line(
        "A" * 40,
        position_value=999_999_999.0,
        traded_amount=-999_999_999.0,
        shares=99_999_999.0,
        close_price=999_999.0,
    )
    ticket = _ticket(
        line,
        _exit(),
        status="s" * 60,
        notional=999_999_999.0,
        commission=9_999_999.0,
        slippage_cost=9_999_999.0,
        slippage_bps=12.5,
        journal=observe.JournalMatch.MATCHED,
        drift=(observe.DriftRow("B" * 40, 0.4, 0.6, 0.2),),
        narrative="word " * 100 + "x" * 300,
    )
    book = _book(ticket, base=None, total=1200)

    listing = build_ticket_list(book, LINE_WIDTH)
    detail = build_ticket_detail(book, 0, LINE_WIDTH)

    assert max(len(row) for row in (*listing.rows, *detail.rows)) <= _TABLE_WIDTH
    assert max(len(listing.header), len(detail.title)) <= LINE_WIDTH


def test_database_text_is_drawn_literally_without_control_characters() -> None:
    ticket = _ticket(
        _line("[red]x[/]", currency="E\x1b[2JUR"),
        status="\x1b[31mfilled",
        journal=observe.JournalMatch.MATCHED,
        drift=(observe.DriftRow("[b]\x07", 0.4, 0.6, 0.2),),
        narrative="[red]x[/] \x1b[2J\x07done",
    )
    book = _book(ticket, base="GB\x1b\x07P")

    listing = build_ticket_list(book, MAX_LINE_WIDTH)
    detail = build_ticket_detail(book, 0, MAX_LINE_WIDTH)
    drawn = "\n".join((listing.header, *listing.rows, detail.title, *detail.rows))

    assert "\x1b" not in drawn
    assert "\x07" not in drawn
    assert "[red]x[/]" in drawn
    assert "money in GBP" in listing.header
    # The ticker handed on to the workspace is the stored one.
    assert "[red]x[/]" in detail.tickers
