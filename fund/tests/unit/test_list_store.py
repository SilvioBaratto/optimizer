"""``fund.tui.list_store``: named instrument lists kept in the LangGraph store.

The lists are the user's own work and are read while a screen is drawn, so no store
failure may reach the caller: every method answers its documented failure value.
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from fund.lab_types import (
    MAX_LIST_NAMES,
    InstrumentList,
    ListFull,
    Relation,
    Subject,
    View,
    ViewKind,
)
from fund.tui.list_store import ListStore

_NAMESPACE = ("workspace", "lists")

_BEATS_SECTOR = View(
    ViewKind.RETURN,
    Subject("1321.T"),
    Relation.AT_LEAST,
    0.02,
    other=Subject("Financial Services", is_sector=True),
)
_CALMER = View(
    ViewKind.VOLATILITY, Subject("BRK-B"), Relation.AT_MOST, 1.5, times_current=True
)
_BANKS = InstrumentList(
    "banks", ("AAA.MI", "BRK-B", "1321.T"), (_BEATS_SECTOR, _CALMER)
)
_ENERGY = InstrumentList("energy", ("CCC.DE",))


class RaisingStore:
    """A store whose every call fails, as a Postgres store does when the link drops."""

    def put(self, *args: Any, **kwargs: Any) -> None:
        raise ConnectionError("store down")

    def get(self, *args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("store down")

    def search(self, *args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("store down")

    def delete(self, *args: Any, **kwargs: Any) -> None:
        raise ConnectionError("store down")


class UndeletableStore(InMemoryStore):
    """A store that writes and reads but fails on every delete."""

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        raise ConnectionError("store down")


def _kept(*instrument_lists: InstrumentList) -> ListStore:
    lists = ListStore(InMemoryStore())
    for instrument_list in instrument_lists:
        assert lists.save(instrument_list) is True
    return lists


def test_a_list_and_its_views_come_back_as_saved() -> None:
    store = InMemoryStore()
    lists = ListStore(store)
    assert lists.load("banks") is None

    assert lists.save(_BANKS) is True

    assert lists.load("banks") == _BANKS
    # The live store keeps JSON, which the in-memory one does not exercise by itself.
    item = store.get(_NAMESPACE, "banks")
    assert item is not None
    store.put(_NAMESPACE, "banks", json.loads(json.dumps(item.value)))
    assert lists.load("banks") == _BANKS

    wider = _BANKS.adding("DDD.PA")
    assert lists.save(wider) is True
    assert lists.load("banks") == wider


def test_adding_and_removing_return_new_lists() -> None:
    wider = _BANKS.adding("DDD.PA")

    assert wider.tickers == ("AAA.MI", "BRK-B", "1321.T", "DDD.PA")
    assert _BANKS.tickers == ("AAA.MI", "BRK-B", "1321.T")
    assert wider.adding("DDD.PA") == wider
    narrower = wider.removing("BRK-B")
    assert narrower.tickers == ("AAA.MI", "1321.T", "DDD.PA")
    # A view of a removed name stays with the list, for when the name comes back.
    assert narrower.views == _BANKS.views
    assert wider.removing("not there") == wider


def test_names_are_sorted_and_paged_past_100() -> None:
    names = [f"list {number:03d}" for number in range(120)]
    lists = _kept(*(InstrumentList(name, ()) for name in reversed(names)))

    assert lists.names() == names


def test_every_list_is_read_at_once_and_a_broken_store_is_told_apart() -> None:
    assert _kept(_ENERGY, _BANKS).load_all() == (_BANKS, _ENERGY)
    assert _kept().load_all() == ()
    assert ListStore(RaisingStore()).load_all() is None


def test_rename_refuses_a_taken_name() -> None:
    lists = _kept(_BANKS, _ENERGY)

    assert lists.rename("banks", "energy") is False

    assert lists.load("banks") == _BANKS
    assert lists.load("energy") == _ENERGY
    assert lists.rename("banks", "lenders") is True
    assert lists.names() == ["energy", "lenders"]
    assert lists.load("lenders") == replace(_BANKS, name="lenders")
    assert lists.rename("lenders", "lenders") is True
    assert lists.rename("banks", "gone") is False
    assert lists.rename("lenders", "\x07 ") is False
    assert lists.names() == ["energy", "lenders"]


def test_delete_removes_only_that_list() -> None:
    lists = _kept(_BANKS, _ENERGY)

    assert lists.delete("banks") is True

    assert lists.names() == ["energy"]
    assert lists.load("banks") is None
    assert lists.load("energy") == _ENERGY
    assert lists.delete("never kept") is True


def test_an_unreadable_item_is_skipped() -> None:
    view = {
        "kind": "return",
        "subject": {"name": "AAA.MI", "is_sector": False},
        "relation": "is",
        "value": 0.08,
        "other": None,
        "times_current": False,
    }
    unreadable: dict[str, dict[str, Any]] = {
        "no tickers": {"views": []},
        "tickers as text": {"tickers": "AAA.MI", "views": []},
        "a number for a ticker": {"tickers": [7], "views": []},
        "unknown kind": {"tickers": [], "views": [{**view, "kind": "nonsense"}]},
        "value in words": {"tickers": [], "views": [{**view, "value": "eight"}]},
        "bare subject": {"tickers": [], "views": [{**view, "subject": "AAA.MI"}]},
    }
    store = InMemoryStore()
    lists = ListStore(store)
    assert lists.save(_ENERGY) is True
    for key, record in unreadable.items():
        store.put(_NAMESPACE, key, record)
    store.put(_NAMESPACE, "not\x07 clean", {"tickers": [], "views": []})

    assert lists.names() == ["energy"]
    assert [lists.load(key) for key in unreadable] == [None] * len(unreadable)
    # An unreadable list still holds its name, so a rename must not overwrite it.
    assert lists.rename("energy", "no tickers") is False
    assert lists.load("energy") == _ENERGY


def test_a_broken_store_returns_false_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lists = ListStore(RaisingStore())

    with caplog.at_level(logging.WARNING, logger="fund.tui.list_store"):
        assert lists.save(_BANKS) is False
        assert lists.rename("banks", "lenders") is False
        assert lists.delete("banks") is False
        assert lists.load("banks") is None
        assert lists.names() == []

    assert [record.levelno for record in caplog.records] == [logging.WARNING] * 5
    assert "store down" in caplog.text
    assert "banks" not in caplog.text

    half_down = ListStore(UndeletableStore())
    assert half_down.save(_BANKS) is True
    assert half_down.rename("banks", "lenders") is False
    assert half_down.load("banks") == _BANKS


def test_the_201st_name_is_refused() -> None:
    full = InstrumentList("big", ())
    for number in range(MAX_LIST_NAMES):
        full = full.adding(f"T{number:03d}")
    assert MAX_LIST_NAMES == 200
    assert len(full.tickers) == MAX_LIST_NAMES
    assert full.adding("T000") == full

    with pytest.raises(ListFull):
        full.adding("ONE.MORE")


def test_a_list_name_is_cleaned() -> None:
    dirty_name = "ba\x1b[2Jnks\x07\n eu"
    dirty_view = replace(_CALMER, subject=Subject("BRK\x1b-B"))
    lists = _kept(InstrumentList(dirty_name, ("AAA\x1b.MI",), (dirty_view,)))

    assert lists.names() == ["ba[2Jnks eu"]
    assert lists.load(dirty_name) == InstrumentList(
        "ba[2Jnks eu", ("AAA.MI",), (_CALMER,)
    )
    assert lists.save(InstrumentList("\x1b\x07  ", ())) is False
    # A blank ticker would make the saved record unreadable, so it is never written.
    assert lists.save(InstrumentList("blank", ("\x07",))) is False
    assert lists.names() == ["ba[2Jnks eu"]
    assert lists.load("blank") is None
