"""What the base view of the instrument screens shows, decided without a terminal.

``screen_for`` takes the linked symbol, the answer on hand and a failed read, and
returns the delisted line, the sentence and whether the screen's own widgets show. Every
state of the screen has one answer here.
"""

from __future__ import annotations

import datetime as dt

import pytest

from fund import observe
from fund.tui._views.instrument_screen import DRAWN_STATUSES, Failed, screen_for
from fund.tui._views.instrument_text import NO_LINK, delisted_banner, unknown_symbol

_STATUS = observe.InstrumentStatus
_DELISTED_ON = dt.date(2026, 6, 30)
_KEY = "overview"


def _read(
    status: observe.InstrumentStatus, symbol: str = "AAA"
) -> observe.InstrumentRead[object]:
    delisted_at = _DELISTED_ON if status is _STATUS.DELISTED else None
    return observe.InstrumentRead(symbol, status, "Aaa Inc", "USD", delisted_at, None)


def _failed(cause: str = "OperationalError: Driver (sqlstate 57014)") -> Failed:
    return Failed("AAA", _KEY, cause)


def test_no_symbol_says_nothing_is_linked_and_hides_the_content() -> None:
    screen = screen_for(None, None, None)

    assert (screen.banner, screen.message, screen.show_content) == ("", NO_LINK, False)


def test_a_symbol_without_an_answer_says_it_is_reading() -> None:
    screen = screen_for("AAA", None, None)

    assert screen.message == "reading AAA…"
    assert (screen.banner, screen.show_content) == ("", False)


def test_a_failure_before_any_answer_names_the_cause_and_offers_reload() -> None:
    screen = screen_for("AAA", None, _failed())

    assert screen.message == (
        "could not read AAA: OperationalError: Driver (sqlstate 57014); "
        "press Reload (r)"
    )
    assert screen.show_content is False


@pytest.mark.parametrize("status", [_STATUS.OK, _STATUS.NO_DATA])
def test_an_answer_with_or_without_data_shows_the_content_and_no_sentence(
    status: observe.InstrumentStatus,
) -> None:
    screen = screen_for("AAA", _read(status), None)

    assert (screen.banner, screen.message, screen.show_content) == ("", "", True)


def test_a_delisted_listing_gets_the_banner_and_keeps_its_content() -> None:
    screen = screen_for("OLD", _read(_STATUS.DELISTED, "OLD"), None)

    assert screen.banner == delisted_banner("OLD", _DELISTED_ON)
    assert (screen.message, screen.show_content) == ("", True)


def test_an_unknown_symbol_gets_its_sentence_and_no_content() -> None:
    screen = screen_for("ZZZ", _read(_STATUS.NO_INSTRUMENT, "ZZZ"), None)

    assert screen.message == unknown_symbol("ZZZ")
    assert (screen.banner, screen.show_content) == ("", False)


def test_a_failed_reload_keeps_the_content_and_says_the_last_read_is_shown() -> None:
    screen = screen_for("AAA", _read(_STATUS.OK), _failed())

    assert screen.message.startswith("could not refresh AAA: OperationalError")
    assert "showing the last read" in screen.message
    assert screen.show_content is True


def test_a_failed_reload_of_an_unknown_symbol_has_no_content_to_keep() -> None:
    screen = screen_for("ZZZ", _read(_STATUS.NO_INSTRUMENT, "ZZZ"), _failed())

    assert screen.show_content is False


def test_a_failed_reload_of_a_delisted_listing_keeps_the_banner() -> None:
    screen = screen_for("OLD", _read(_STATUS.DELISTED, "OLD"), _failed())

    assert screen.banner == delisted_banner("OLD", _DELISTED_ON)
    assert screen.show_content is True


def test_a_symbol_and_a_cause_with_escapes_and_a_great_length_are_made_safe() -> None:
    symbol = "A\x1b[2J" + "X" * 100
    cause = "Boom: \x1b[31m" + "y" * 400

    screen = screen_for(symbol, None, Failed(symbol, _KEY, cause))

    assert "\x1b" not in screen.message
    assert len(screen.message) < 300


def test_markup_in_a_symbol_stays_in_the_text_as_literal_characters() -> None:
    assert "[red]x[/]" in screen_for("[red]x[/]", None, None).message


def test_only_the_statuses_a_screen_can_draw_are_drawn() -> None:
    drawn = {_STATUS.OK, _STATUS.DELISTED, _STATUS.NO_DATA}

    assert drawn == DRAWN_STATUSES
