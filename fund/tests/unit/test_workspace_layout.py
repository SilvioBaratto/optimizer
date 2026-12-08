"""``fund.tui.workspace.layout``: arrangements, size fitting and safe loading.

A saved layout comes back from a store the user can edit and from older versions of the
cockpit, so loading must never raise and must never hand the shell a layout it cannot
draw: every slot names a known function, legacy views appear at most once, and the
tuples match the arrangement's panel count.
"""

from __future__ import annotations

import json

import pytest

from fund.tui.workspace import (
    DEFAULT_LAYOUT,
    LEGACY_KEYS,
    SLOT_COUNT,
    Arrangement,
    LayoutSpec,
    fit_arrangement,
    layout_from_record,
    layout_to_record,
)

_KNOWN_KEYS = frozenset(LEGACY_KEYS)

_FOUR_PANEL_LAYOUT = LayoutSpec(
    name="risk desk",
    arrangement=Arrangement.FOUR,
    slots=("posture", "audit", "ask", "brief"),
    linked=(True, False, True, False),
    ticker="AAPL",
)


def _has_control_character(text: str) -> bool:
    return any(
        ord(character) < 32 or 127 <= ord(character) <= 159 for character in text
    )


@pytest.mark.parametrize(
    ("requested", "width", "height", "expected"),
    [
        (Arrangement.FOUR, 160, 40, Arrangement.FOUR),
        (Arrangement.FOUR, 159, 40, Arrangement.SIDE_BY_SIDE),
        (Arrangement.FOUR, 160, 39, Arrangement.SIDE_BY_SIDE),
        (Arrangement.FOUR, 99, 40, Arrangement.STACKED),
        (Arrangement.FOUR, 99, 29, Arrangement.ONE),
        (Arrangement.SIDE_BY_SIDE, 100, 24, Arrangement.SIDE_BY_SIDE),
        (Arrangement.SIDE_BY_SIDE, 99, 50, Arrangement.ONE),
        (Arrangement.STACKED, 80, 30, Arrangement.STACKED),
        (Arrangement.STACKED, 80, 29, Arrangement.ONE),
        (Arrangement.STACKED, 59, 30, Arrangement.ONE),
        (Arrangement.ONE, 10, 5, Arrangement.ONE),
    ],
)
def test_fit_arrangement_table(
    requested: Arrangement, width: int, height: int, expected: Arrangement
) -> None:
    assert fit_arrangement(requested, width, height) is expected


def test_slot_count_and_default_layout_agree() -> None:
    assert SLOT_COUNT == {
        Arrangement.ONE: 1,
        Arrangement.SIDE_BY_SIDE: 2,
        Arrangement.STACKED: 2,
        Arrangement.FOUR: 4,
    }
    assert (DEFAULT_LAYOUT.name, DEFAULT_LAYOUT.arrangement) == (
        "default",
        Arrangement.ONE,
    )
    assert DEFAULT_LAYOUT.slots == ("posture",)
    assert DEFAULT_LAYOUT.linked == (True,)
    assert DEFAULT_LAYOUT.ticker is None
    restored = layout_from_record(layout_to_record(DEFAULT_LAYOUT), _KNOWN_KEYS)
    assert restored == DEFAULT_LAYOUT


def test_record_round_trip() -> None:
    record = layout_to_record(_FOUR_PANEL_LAYOUT)

    assert json.loads(json.dumps(record)) == record
    assert layout_from_record(record, _KNOWN_KEYS) == _FOUR_PANEL_LAYOUT
    assert layout_from_record(json.loads(json.dumps(record)), _KNOWN_KEYS) == (
        _FOUR_PANEL_LAYOUT
    )


@pytest.mark.parametrize(
    "garbage",
    [
        None,
        [],
        "x",
        {},
        {"arrangement": "nope"},
        {"slots": 5},
        {"arrangement": "one", "slots": 5},
        {"arrangement": "one", "slots": "posture"},
        {"arrangement": 1, "slots": ["posture"]},
    ],
)
def test_from_record_returns_none_for_garbage(garbage: object) -> None:
    assert layout_from_record(garbage, _KNOWN_KEYS) is None


def test_from_record_replaces_unknown_function_keys_and_fixes_lengths() -> None:
    padded = layout_from_record(
        {
            "name": "n",
            "arrangement": "four",
            "slots": ["posture", "gone"],
            "linked": [False],
        },
        _KNOWN_KEYS,
    )

    assert padded is not None
    assert padded.slots == LEGACY_KEYS[:4]
    assert padded.linked == (False, True, True, True)

    truncated = layout_from_record(
        {
            "name": "n",
            "arrangement": "one",
            "slots": ["audit", "ask"],
            "linked": [False, False, False],
        },
        _KNOWN_KEYS,
    )

    assert truncated is not None
    assert truncated.slots == ("audit",)
    assert truncated.linked == (False,)


def test_from_record_keeps_a_valid_key_that_a_replacement_would_have_taken() -> None:
    layout = layout_from_record(
        {"arrangement": "side", "slots": ["gone", LEGACY_KEYS[0]]}, _KNOWN_KEYS
    )

    assert layout is not None
    assert layout.slots == (LEGACY_KEYS[1], LEGACY_KEYS[0])


def test_from_record_deduplicates_legacy_views() -> None:
    layout = layout_from_record(
        {"arrangement": "four", "slots": ["audit", "audit", "audit", "ask"]},
        _KNOWN_KEYS,
    )

    assert layout is not None
    assert layout.slots[0] == "audit"
    assert layout.slots[3] == "ask"
    assert len(set(layout.slots)) == 4
    assert all(key in _KNOWN_KEYS for key in layout.slots)


def test_from_record_allows_a_repeated_key_that_is_not_a_legacy_view() -> None:
    known = _KNOWN_KEYS | {"chart"}

    layout = layout_from_record(
        {"arrangement": "side", "slots": ["chart", "chart"]}, known
    )

    assert layout is not None
    assert layout.slots == ("chart", "chart")


def test_from_record_keeps_gp_once_and_repairs_a_repeat_of_it() -> None:
    known = _KNOWN_KEYS | {"gp"}

    layout = layout_from_record({"arrangement": "side", "slots": ["gp", "gp"]}, known)

    assert layout is not None
    assert layout.slots[0] == "gp"
    assert layout.slots[1] in LEGACY_KEYS
    assert layout_from_record({"arrangement": "one", "slots": ["gp"]}, known) == (
        LayoutSpec("layout", Arrangement.ONE, ("gp",), (True,), None)
    )


def test_from_record_treats_non_string_slots_and_non_bool_links_as_damaged() -> None:
    layout = layout_from_record(
        {
            "arrangement": "side",
            "slots": [None, 7],
            "linked": ["yes", False],
            "ticker": 5,
            "name": ["not", "text"],
        },
        _KNOWN_KEYS,
    )

    assert layout is not None
    assert layout.slots == LEGACY_KEYS[:2]
    assert layout.linked == (True, False)
    assert layout.ticker is None
    assert layout.name


def test_name_and_ticker_lose_control_characters_and_are_clipped() -> None:
    layout = layout_from_record(
        {
            "arrangement": "one",
            "slots": ["posture"],
            "name": "a\x1b[31mb" + "x" * 100,
            "ticker": "\x07ab\tc\n" + "T" * 100,
        },
        _KNOWN_KEYS,
    )

    assert layout is not None
    assert layout.name.startswith("a[31mbxx")
    assert len(layout.name) <= 40
    assert layout.ticker is not None
    assert layout.ticker.startswith("ab c TTT")
    assert len(layout.ticker) <= 24
    assert not _has_control_character(layout.name)
    assert not _has_control_character(layout.ticker)


def test_blank_name_and_ticker_fall_back() -> None:
    layout = layout_from_record(
        {"arrangement": "one", "slots": ["posture"], "name": " \x1b ", "ticker": "  "},
        _KNOWN_KEYS,
    )

    assert layout is not None
    assert layout.name
    assert layout.ticker is None
