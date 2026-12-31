"""``fund.tui.list_changes``: one change to the saved lists, and why it was not made."""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore
from test_list_store import RaisingStore

from fund.lab_types import (
    MAX_LIST_NAMES,
    InstrumentList,
    Relation,
    Subject,
    View,
    ViewKind,
)
from fund.tui import list_changes
from fund.tui.list_store import ListStore

_NAMESPACE = ("workspace", "lists")
_UNREADABLE = {"tickers": "not a list", "views": []}
_VIEW = View(ViewKind.RETURN, Subject("AAA"), Relation.IS, 0.08)
_OTHER_VIEW = View(ViewKind.SKEW, Subject("AAA"), Relation.AT_MOST, -0.2)


def _views(store: Any, name: str) -> tuple[View, ...] | None:
    kept = ListStore(store).load(name)
    return None if kept is None else kept.views


def _store(*kept: InstrumentList) -> InMemoryStore:
    store = InMemoryStore()
    for each in kept:
        assert ListStore(store).save(each)
    return store


def _tickers(store: Any, name: str) -> tuple[str, ...] | None:
    kept = ListStore(store).load(name)
    return None if kept is None else kept.tickers


def test_a_new_list_is_saved_empty() -> None:
    store = _store()

    assert list_changes.create(ListStore(store), "banks") is None
    assert _tickers(store, "banks") == ()


def test_a_taken_name_is_not_written_over() -> None:
    store = _store(InstrumentList("banks", ("AAA",)))

    refusal = list_changes.create(ListStore(store), "banks")

    assert refusal is not None
    assert "already exists" in refusal.sentence
    assert _tickers(store, "banks") == ("AAA",)


@pytest.mark.parametrize("change", ["create", "rename"])
def test_a_record_that_cannot_be_read_still_takes_its_name(change: str) -> None:
    store = _store(InstrumentList("energy", ("AAA",)))
    store.put(_NAMESPACE, "banks", _UNREADABLE)
    lists = ListStore(store)

    refusal = (
        list_changes.create(lists, "banks")
        if change == "create"
        else list_changes.rename(lists, "energy", "banks")
    )

    assert refusal is not None
    assert "already exists" in refusal.sentence
    item = store.get(_NAMESPACE, "banks")
    assert item is not None and item.value == _UNREADABLE
    assert _tickers(store, "energy") == ("AAA",)


def test_a_rename_moves_the_list() -> None:
    store = _store(InstrumentList("banks", ("AAA",)))

    assert list_changes.rename(ListStore(store), "banks", "lenders") is None
    assert _tickers(store, "lenders") == ("AAA",)
    assert _tickers(store, "banks") is None


def test_a_rename_to_the_same_name_changes_nothing() -> None:
    store = _store(InstrumentList("banks", ("AAA",)))

    assert list_changes.rename(ListStore(store), "banks", "banks") is None
    assert _tickers(store, "banks") == ("AAA",)


def test_an_added_name_goes_to_the_end_and_a_removed_one_leaves() -> None:
    store = _store(InstrumentList("banks", ("AAA",)))
    lists = ListStore(store)

    assert list_changes.add(lists, "banks", "BRK-B") is None
    assert _tickers(store, "banks") == ("AAA", "BRK-B")
    assert list_changes.remove(lists, "banks", "AAA") is None
    assert _tickers(store, "banks") == ("BRK-B",)


def test_a_name_already_there_is_said_and_is_no_warning() -> None:
    store = _store(InstrumentList("banks", ("AAA",)))

    refusal = list_changes.add(ListStore(store), "banks", "AAA")

    assert refusal is not None
    assert "already on" in refusal.sentence
    assert refusal.severity == "information"


def test_a_full_list_takes_no_further_name() -> None:
    held = tuple(f"T{number:03d}" for number in range(MAX_LIST_NAMES))
    store = _store(InstrumentList("big", held))

    refusal = list_changes.add(ListStore(store), "big", "AAA")

    assert refusal is not None
    assert f"at most {MAX_LIST_NAMES} names" in refusal.sentence
    assert _tickers(store, "big") == held


@pytest.mark.parametrize(
    "change",
    [
        lambda lists: list_changes.add(lists, "gone", "AAA"),
        lambda lists: list_changes.remove(lists, "gone", "AAA"),
    ],
)
def test_a_list_gone_from_the_store_is_not_made_again(change) -> None:
    store = _store()

    refusal = change(ListStore(store))

    assert refusal is not None
    assert "not saved" in refusal.sentence
    assert _tickers(store, "gone") is None


@pytest.mark.parametrize(
    "change",
    [
        lambda lists: list_changes.create(lists, "banks"),
        lambda lists: list_changes.rename(lists, "banks", "lenders"),
        lambda lists: list_changes.delete(lists, "banks"),
        lambda lists: list_changes.add(lists, "banks", "AAA"),
        lambda lists: list_changes.remove(lists, "banks", "AAA"),
    ],
)
def test_a_store_that_is_down_says_the_change_was_not_saved(change) -> None:
    refusal = change(ListStore(RaisingStore()))

    assert refusal is not None
    assert "not saved" in refusal.sentence


def test_a_view_is_added_at_the_end_and_removed_by_what_it_says() -> None:
    store = _store(InstrumentList("banks", ("AAA",), (_VIEW,)))
    lists = ListStore(store)

    assert list_changes.add_view(lists, "banks", _OTHER_VIEW) is None
    assert _views(store, "banks") == (_VIEW, _OTHER_VIEW)
    assert list_changes.remove_view(lists, "banks", _VIEW) is None
    assert _views(store, "banks") == (_OTHER_VIEW,)
    assert _tickers(store, "banks") == ("AAA",)


def test_a_view_already_there_is_said_and_is_no_warning() -> None:
    store = _store(InstrumentList("banks", ("AAA",), (_VIEW,)))

    refusal = list_changes.add_view(ListStore(store), "banks", _VIEW)

    assert refusal is not None
    assert "already" in refusal.sentence
    assert refusal.severity == "information"
    assert _views(store, "banks") == (_VIEW,)


@pytest.mark.parametrize(
    "change",
    [
        lambda lists: list_changes.add_view(lists, "gone", _VIEW),
        lambda lists: list_changes.remove_view(lists, "gone", _VIEW),
    ],
)
def test_a_view_of_a_list_gone_from_the_store_is_not_saved(change) -> None:
    store = _store()

    refusal = change(ListStore(store))

    assert refusal is not None
    assert "not saved" in refusal.sentence
    assert _tickers(store, "gone") is None


@pytest.mark.parametrize(
    "change",
    [
        lambda lists: list_changes.add_view(lists, "banks", _VIEW),
        lambda lists: list_changes.remove_view(lists, "banks", _VIEW),
    ],
)
def test_a_store_that_is_down_says_the_view_was_not_saved(change) -> None:
    refusal = change(ListStore(RaisingStore()))

    assert refusal is not None
    assert "not saved" in refusal.sentence


def test_a_change_brings_back_the_lists_as_they_are_after_it() -> None:
    outcome = list_changes.apply_change(
        _store(), lambda lists: list_changes.create(lists, "banks")
    )

    assert outcome.refusal is None
    assert (outcome.saved.names, outcome.saved.readable) == (("banks",), True)


def test_without_a_store_nothing_is_saved() -> None:
    outcome = list_changes.apply_change(
        None, lambda lists: list_changes.create(lists, "banks")
    )

    assert outcome.refusal is not None
    assert "not saved" in outcome.refusal.sentence
    assert not outcome.saved.readable
