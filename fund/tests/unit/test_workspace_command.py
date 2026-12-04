"""``fund.tui.workspace.command``: the grammar of the command bar.

The command bar takes one line of text: a function name, an instrument or both
(``NVDA decisions``). The grammar is pure so it can be tested without a terminal.
"""

from __future__ import annotations

import pytest

from fund.tui.workspace import (
    COMMAND_CHARS,
    FUNCTIONS,
    Accepts,
    FunctionSpec,
    ParsedCommand,
    find_function,
    parse_command,
    suggest_functions,
)
from fund.tui.workspace import command as command_module


def _function(key: str, code: str, title: str) -> FunctionSpec:
    return FunctionSpec(
        key=key,
        code=code,
        title=title,
        group="Fund",
        accepts=Accepts.NONE,
        singleton=True,
    )


def _require(key: str) -> FunctionSpec:
    function = find_function(key)
    assert function is not None
    return function


def test_function_alone() -> None:
    assert parse_command("decisions") == ParsedCommand(_require("decisions"), "")


def test_code_is_case_insensitive() -> None:
    command = parse_command("CONSTRAINTS")

    assert command.function is not None
    assert command.function.key == "mandate"
    assert command.query == ""


def test_instrument_alone() -> None:
    assert parse_command("NVDA") == ParsedCommand(None, "NVDA")


def test_instrument_then_function() -> None:
    command = parse_command("NVDA decisions")

    assert command.function is not None
    assert command.function.key == "decisions"
    assert command.query == "NVDA"


def test_only_the_first_function_token_counts() -> None:
    command = parse_command("NVDA decisions audit")

    assert command.function is not None
    assert command.function.key == "decisions"
    assert command.query == "NVDA audit"


def test_the_query_keeps_the_original_order_of_the_other_tokens() -> None:
    command = parse_command("BRK B audit class")

    assert command.function is not None
    assert command.function.key == "audit"
    assert command.query == "BRK B class"


def test_control_characters_and_length_are_handled() -> None:
    command = parse_command("NV\x1b\x07DA\tdecisions\r\n")

    assert command.function is not None
    assert command.function.key == "decisions"
    assert command.query == "NVDA"

    clipped = parse_command("X" * 500)
    assert clipped.function is None
    assert clipped.query == "X" * COMMAND_CHARS


def test_the_clip_applies_before_the_text_is_split_into_tokens() -> None:
    fitting = "A" * (COMMAND_CHARS - len("decisions") - 1)
    kept = parse_command(f"{fitting} decisions audit")

    assert kept.function is not None
    assert kept.function.key == "decisions"
    assert kept.query == fitting

    # The function word straddles the limit: "decisions" is cut to "decision".
    overflowing = "A" * (COMMAND_CHARS - len("decision") - 1)
    cut = parse_command(f"{overflowing} decisions")

    assert cut.function is None
    assert cut.query == f"{overflowing} decision"


def test_command_chars_is_eighty() -> None:
    assert COMMAND_CHARS == 80


@pytest.mark.parametrize("text", ["", " ", "\t\r\n", "\x1b\x07"])
def test_blank_text_parses_to_nothing(text: str) -> None:
    assert parse_command(text) == ParsedCommand(None, "")


def test_a_function_can_be_typed_by_key_or_by_code() -> None:
    by_key = parse_command("mandate")

    assert by_key == parse_command("Constraints")
    assert by_key.function is not None
    assert by_key.function.code == "CONSTRAINTS"


def test_an_instrument_with_control_characters_keeps_only_printable_text() -> None:
    command = parse_command("\x1b[31mNVDA\x00 decisions")

    assert command.function is not None
    assert command.function.key == "decisions"
    assert command.query == "[31mNVDA"


def test_every_registered_function_is_resolved_from_its_own_code() -> None:
    for function in FUNCTIONS:
        assert parse_command(function.code) == ParsedCommand(function, "")


def test_suggestions_rank_code_prefix_before_title_substring() -> None:
    suggestions = suggest_functions("dec")

    assert suggestions
    assert suggestions[0].key == "decisions"


def test_empty_text_has_no_suggestions() -> None:
    assert suggest_functions("") == ()


@pytest.mark.parametrize("text", [" ", "\t\n", "\x1b\x07"])
def test_blank_text_has_no_suggestions(text: str) -> None:
    assert suggest_functions(text) == ()


def test_suggestions_are_case_insensitive() -> None:
    assert suggest_functions("DeC") == suggest_functions("dec")
    assert suggest_functions("DEC") == suggest_functions("dec")


def test_a_key_that_differs_from_its_code_is_suggested_by_either() -> None:
    assert [f.key for f in suggest_functions("mandate")] == ["mandate"]
    assert [f.key for f in suggest_functions("constr")] == ["mandate"]


@pytest.mark.parametrize("limit", [0, -1, -100])
def test_a_limit_below_one_returns_nothing(limit: int) -> None:
    assert suggest_functions("a", limit=limit) == ()


def test_limit_caps_the_result() -> None:
    everything = suggest_functions("a", limit=len(FUNCTIONS))

    assert len(everything) > 2
    assert suggest_functions("a", limit=2) == everything[:2]
    assert suggest_functions("a", limit=1) == everything[:1]


def test_the_default_limit_is_eight(monkeypatch: pytest.MonkeyPatch) -> None:
    many = tuple(_function(f"key{n}", f"ZETA{n}", f"Title {n}") for n in range(12))
    monkeypatch.setattr(command_module, "FUNCTIONS", many)

    assert suggest_functions("zeta") == many[:8]
    assert suggest_functions("zeta", limit=12) == many


def test_ranking_runs_code_prefix_then_key_prefix_then_title_substring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    by_title = _function("alpha", "ALPHA", "The zeta screen")
    by_key = _function("zeta-view", "OMEGA", "Omega")
    by_code = _function("beta", "ZETA", "Beta")
    monkeypatch.setattr(command_module, "FUNCTIONS", (by_title, by_key, by_code))

    assert suggest_functions("zet") == (by_code, by_key, by_title)


def test_a_function_is_listed_once_at_its_best_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    everywhere = _function("zeta", "ZETA", "Zeta zeta")
    title_only = _function("alpha", "ALPHA", "About zeta")
    monkeypatch.setattr(command_module, "FUNCTIONS", (title_only, everywhere))

    assert suggest_functions("zet") == (everywhere, title_only)


def test_ties_keep_registry_order(monkeypatch: pytest.MonkeyPatch) -> None:
    first = _function("zeta-one", "ZETA1", "One")
    second = _function("zeta-two", "ZETA2", "Two")
    third = _function("zeta-three", "ZETA3", "Three")
    monkeypatch.setattr(command_module, "FUNCTIONS", (second, third, first))

    assert suggest_functions("zeta") == (second, third, first)


def test_real_code_prefix_ties_keep_registry_order() -> None:
    assert [f.key for f in suggest_functions("a", limit=2)] == ["audit", "ask"]


def test_the_cleaned_text_is_matched_as_one_string() -> None:
    assert suggest_functions("NVDA dec") == ()

    daily = suggest_functions("daily b")
    assert [f.key for f in daily] == ["brief"]
    assert suggest_functions("  DAILY \t B  ") == daily


def test_suggestions_clean_and_clip_the_text_like_parse_command() -> None:
    assert suggest_functions("de\x1bc") == suggest_functions("dec")
    assert suggest_functions("dec" + " " * 200) == suggest_functions("dec")
    assert suggest_functions("decisions" + "x" * COMMAND_CHARS) == ()
