"""No stored text takes a terminal control character to a stored-data screen.

Every text of every reader result gets a hostile tail, whatever its field, and every
string a screen's pure model would draw is then searched for what is left of it. A new
text field or a new block is covered without a test of its own.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import re
from collections.abc import Callable, Iterator
from enum import Enum
from typing import Any

import pytest
from _instrument_fakes import make_stored_summary
from _stored_fakes import (
    make_calendar,
    make_events,
    make_filings,
    make_holders,
    make_insiders,
    make_news_article,
    make_news_feed,
    make_options,
)
from portopt_db.stored_views import CalendarKind, EconomicCalendarRow

from fund.tui._views.cal_model import (
    CalState,
    build_cal_page,
    lookup_failed,
    not_in_universe,
)
from fund.tui._views.evt_model import build_evt_text
from fund.tui._views.fil_model import (
    FilState,
    build_filings_page,
    chip_text,
    filings_header,
)
from fund.tui._views.hds_model import build_hds_text
from fund.tui._views.ins_model import build_ins_text, transactions_page
from fund.tui._views.instrument_text import delisted_banner, no_data, unknown_symbol
from fund.tui._views.news_model import (
    article_text,
    news_header,
    news_list,
    pending_article,
)
from fund.tui._views.omon_model import (
    expiry_summary,
    ladder,
    options_header,
    pager_status,
    price_unit,
    summary_text,
)
from fund.tui._views.sec_model import build_sec_header, build_sec_rows
from fund.tui._views.stored_text import MAX_LINE_WIDTH

_NOW = dt.datetime(2026, 12, 12, 11, 0, tzinfo=dt.timezone.utc)
_DAY = dt.date(2026, 12, 11)
# The widest line, so no cell is cut before what follows its hostile tail is seen.
_WIDE = MAX_LINE_WIDTH
_CONTROLS = "\x1b[2J\x07\x9b"
_AFTER_BREAK = "INJECTED"
_HOSTILE_TAIL = f"{_CONTROLS}\t\n{_AFTER_BREAK}"
# The linked symbol reaches a screen already folded to one line by the workspace.
_SYMBOL = f"AB{_CONTROLS}"
# Everything but the line feed that ends a line of a screen.
_LEFT_IN = re.compile("[\x00-\x09\x0b-\x1f\x7f-\x9f]")
# Compared with a constant and never drawn: a tail would only drop the contract.
_COMPARED_ONLY = frozenset({"option_type"})
# Raw keys a view hands back to a reader; what it draws of them is built separately.
_KEYS_NOT_DRAWN = frozenset({"forms", "tickers", "chips"})


def _poisoned(stored: Any) -> Any:
    """Append the hostile tail to every text a reader result holds, at any depth."""
    if isinstance(stored, Enum):
        return stored
    if isinstance(stored, str):
        return stored + _HOSTILE_TAIL
    if isinstance(stored, tuple):
        return tuple(_poisoned(part) for part in stored)
    if dataclasses.is_dataclass(stored):
        changes = {
            field.name: _poisoned(getattr(stored, field.name))
            for field in dataclasses.fields(stored)
            if field.name not in _COMPARED_ONLY
        }
        return dataclasses.replace(stored, **changes)
    return stored


def _drawn(built: Any, skipped: frozenset[str] = frozenset()) -> Iterator[str]:
    """Yield every string a model built, but for the raw keys and ``skipped``."""
    if isinstance(built, str):
        yield built
    elif isinstance(built, (tuple, list)):
        for part in built:
            yield from _drawn(part, skipped)
    elif dataclasses.is_dataclass(built):
        for field in dataclasses.fields(built):
            if field.name not in _KEYS_NOT_DRAWN | skipped:
                yield from _drawn(getattr(built, field.name), skipped)


def _holders_screen() -> Any:
    return build_hds_text(
        _SYMBOL,
        _poisoned(make_holders()),
        _poisoned("USD"),
        _NOW,
        name=_poisoned("Apple"),
        width=_WIDE,
    )


def _insiders_screen() -> Any:
    insiders = _poisoned(make_insiders())
    return (
        build_ins_text(_SYMBOL, insiders, _NOW, name=_poisoned("Apple"), width=_WIDE),
        transactions_page(insiders, 0, _WIDE, _SYMBOL),
    )


def _options_screen() -> Any:
    options = _poisoned(make_options())
    contracts = options.first.contracts
    return (
        options_header(_SYMBOL, _poisoned("Apple"), options.as_of, _NOW, _WIDE),
        ladder(contracts, _WIDE, price_unit(_poisoned("USD"))),
        summary_text(options.as_of, expiry_summary(contracts), 2, _WIDE),
        pager_status(options.expiries, 0),
    )


def _filings_screen() -> Any:
    view = dataclasses.replace(_poisoned(make_filings()), total=5)
    page = build_filings_page(view, FilState(), _WIDE)
    stored_form = view.filings[0].form_type
    return (
        filings_header(_SYMBOL, view, _NOW, _poisoned("Apple"), _WIDE),
        page,
        build_filings_page(view, FilState(form=stored_form), _WIDE),
        build_filings_page(view, FilState(form=_poisoned("20-F")), _WIDE),
        tuple(chip_text(1, form, count, chosen=False) for form, count in page.forms),
    )


def _news_screen() -> Any:
    feed = _poisoned(make_news_feed())
    headline = feed.articles[0]
    return (
        news_header(_SYMBOL, feed, _NOW, _poisoned("Apple"), _WIDE),
        news_list(feed, 0, 0, _WIDE),
        article_text(headline, _poisoned(make_news_article()), _WIDE),
        pending_article(headline, _WIDE),
    )


def _events_screen() -> Any:
    return build_evt_text(
        _SYMBOL,
        make_events(),
        _poisoned("USD"),
        _DAY,
        _NOW,
        name=_poisoned("Apple"),
        width=_WIDE,
    )


def _calendar_screen(kind: CalendarKind) -> Any:
    view = make_calendar(kind)
    if kind is CalendarKind.ECONOMIC:
        # The default release has no actual figure, which would leave that text unseen.
        release = EconomicCalendarRow(_DAY, "US", "CPI", "3.0%", "3.1%")
        view = make_calendar(kind, rows=(release,))
    page = build_cal_page(_poisoned(view), CalState(kind=kind), _WIDE, _NOW)
    notes = tuple(
        sentence(ticker)
        for ticker in page.tickers
        if ticker is not None
        for sentence in (not_in_universe, lookup_failed)
    )
    return page, notes


def _hub_screen() -> Any:
    return (
        build_sec_header(_SYMBOL, _poisoned("Apple")),
        build_sec_rows(_poisoned("ETF"), _poisoned(make_stored_summary()), _NOW),
    )


def _shared_sentences() -> Any:
    return (
        delisted_banner(_SYMBOL, _DAY),
        unknown_symbol(_SYMBOL),
        no_data("holders", _SYMBOL),
    )


_SCREENS: dict[str, Callable[[], Any]] = {
    "HDS": _holders_screen,
    "INS": _insiders_screen,
    "OMON": _options_screen,
    "FIL": _filings_screen,
    "N": _news_screen,
    "EVT": _events_screen,
    **{
        f"CAL {kind.value}": lambda kind=kind: _calendar_screen(kind)
        for kind in CalendarKind
    },
    "SEC": _hub_screen,
    "shared sentences": _shared_sentences,
}


@pytest.mark.parametrize("code", _SCREENS)
def test_no_stored_control_character_reaches_a_screen(code: str) -> None:
    texts = list(_drawn(_SCREENS[code]()))

    assert any(texts)
    assert [text for text in texts if _LEFT_IN.search(text)] == []


@pytest.mark.parametrize("code", _SCREENS)
def test_a_stored_line_break_adds_no_line_to_a_screen(code: str) -> None:
    # An article's body keeps its paragraphs, so its line breaks are meant to stay.
    texts = _drawn(_SCREENS[code](), skipped=frozenset({"body"}))

    lines = [line for text in texts for line in text.split("\n")]

    assert [line for line in lines if line.lstrip().startswith(_AFTER_BREAK)] == []
