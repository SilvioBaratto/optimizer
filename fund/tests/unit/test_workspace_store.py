"""``fund.tui.workspace.store``: layouts kept in the LangGraph store.

The store is a user-interface preference read on every cockpit start and written from
the UI thread, so no store failure may reach the caller: every method answers its
documented failure value instead of raising.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from fund.tui.workspace import FUNCTIONS, LEGACY_KEYS, Arrangement, LayoutSpec
from fund.tui.workspace.store import MAX_NAMED_LAYOUTS, LayoutStore

_KNOWN_KEYS = frozenset(LEGACY_KEYS)
_NAMESPACE = ("workspace", "layout")

_RISK_DESK = LayoutSpec(
    name="risk desk",
    arrangement=Arrangement.FOUR,
    slots=("posture", "audit", "ask", "brief"),
    linked=(True, False, True, False),
    ticker="AAPL",
)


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


def _layout_named(name: str) -> LayoutSpec:
    return LayoutSpec(name, Arrangement.ONE, ("posture",), (True,), None)


def test_last_layout_round_trip() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)

    assert layouts.load_last() is None
    assert layouts.save_last(_RISK_DESK) is True

    assert layouts.load_last() == _RISK_DESK


def test_named_layouts_are_listed_sorted_and_deletable() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)
    for name in ("zebra", "alpha", "mid"):
        assert layouts.save_named(_layout_named(name)) is True

    assert layouts.names() == ["alpha", "mid", "zebra"]
    assert layouts.load_named("mid") == _layout_named("mid")

    assert layouts.delete_named("mid") is True

    assert layouts.names() == ["alpha", "zebra"]
    assert layouts.load_named("mid") is None


def test_named_layouts_do_not_include_the_last_layout() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)
    layouts.save_last(_RISK_DESK)
    layouts.save_named(_layout_named("alpha"))

    assert layouts.names() == ["alpha"]


def test_load_returns_none_when_the_store_raises() -> None:
    layouts = LayoutStore(RaisingStore(), _KNOWN_KEYS)

    assert layouts.load_last() is None
    assert layouts.load_named("alpha") is None
    assert layouts.names() == []


def test_save_returns_false_when_the_store_raises() -> None:
    layouts = LayoutStore(RaisingStore(), _KNOWN_KEYS)

    assert layouts.save_last(_RISK_DESK) is False
    assert layouts.save_named(_RISK_DESK) is False
    assert layouts.delete_named("alpha") is False


def test_a_store_failure_is_logged_as_a_warning_without_the_layout_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    layouts = LayoutStore(RaisingStore(), _KNOWN_KEYS)

    with caplog.at_level(logging.WARNING, logger="fund.tui.workspace.store"):
        layouts.save_named(_RISK_DESK)

    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "store down" in caplog.text
    assert "risk desk" not in caplog.text


def test_a_stored_layout_naming_gp_round_trips_through_the_store() -> None:
    known = frozenset(function.key for function in FUNCTIONS)
    layout = LayoutSpec(
        "prices", Arrangement.SIDE_BY_SIDE, ("gp", "posture"), (True, False), "ABC.L"
    )
    layouts = LayoutStore(InMemoryStore(), known)

    assert layouts.save_last(layout) is True

    assert layouts.load_last() == layout
    assert "gp" in known
    assert "gp" not in LEGACY_KEYS


def test_unknown_function_keys_are_replaced_on_load() -> None:
    store = InMemoryStore()
    store.put(
        _NAMESPACE,
        "last",
        {
            "name": "old",
            "arrangement": "side",
            "slots": ["retired_function", "audit"],
            "linked": [True, False],
            "ticker": None,
        },
    )

    loaded = LayoutStore(store, _KNOWN_KEYS).load_last()

    assert loaded is not None
    assert loaded.slots[1] == "audit"
    assert loaded.slots[0] in _KNOWN_KEYS
    assert loaded.slots[0] != "audit"


def test_a_record_that_cannot_be_read_as_a_layout_loads_as_none() -> None:
    store = InMemoryStore()
    store.put(_NAMESPACE, "last", {"arrangement": "nonsense", "slots": []})

    assert LayoutStore(store, _KNOWN_KEYS).load_last() is None


def test_a_twenty_first_named_layout_is_refused() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)
    for number in range(MAX_NAMED_LAYOUTS):
        assert layouts.save_named(_layout_named(f"layout {number:02d}")) is True

    assert layouts.save_named(_layout_named("one too many")) is False

    assert len(layouts.names()) == MAX_NAMED_LAYOUTS
    assert layouts.load_named("one too many") is None


def test_an_existing_name_can_be_overwritten_when_the_limit_is_reached() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)
    for number in range(MAX_NAMED_LAYOUTS):
        layouts.save_named(_layout_named(f"layout {number:02d}"))
    replacement = replace(_RISK_DESK, name="layout 03")

    assert layouts.save_named(replacement) is True

    assert layouts.load_named("layout 03") == replacement
    assert len(layouts.names()) == MAX_NAMED_LAYOUTS


def test_a_name_with_control_characters_is_stored_clean() -> None:
    store = InMemoryStore()
    layouts = LayoutStore(store, _KNOWN_KEYS)

    assert layouts.save_named(_layout_named("ri\x1b[2Jsk\x07\n desk")) is True

    assert layouts.names() == ["ri[2Jsk desk"]
    stored = store.get(_NAMESPACE, "named:ri[2Jsk desk")
    assert stored is not None
    assert stored.value["name"] == "ri[2Jsk desk"
    assert layouts.load_named("ri\x1b[2Jsk\x07\n desk") is not None


def test_a_name_that_is_only_control_characters_is_refused() -> None:
    layouts = LayoutStore(InMemoryStore(), _KNOWN_KEYS)

    assert layouts.save_named(_layout_named("\x1b\x07  ")) is False
    assert layouts.names() == []


def test_more_than_one_page_of_stored_rows_is_still_listed() -> None:
    store = InMemoryStore()
    for number in range(120):
        store.put(_NAMESPACE, f"named:hand edited {number:03d}", {"slots": []})

    assert len(LayoutStore(store, _KNOWN_KEYS).names()) == 120
