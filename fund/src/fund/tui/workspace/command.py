"""Grammar of the workspace command bar.

The user types one line: a function name, an instrument or both, in either order
(``decisions``, ``NVDA``, ``NVDA decisions``). This module turns that line into a
:class:`ParsedCommand` and lists the functions a half-typed word could stand for. It
does no I/O and draws nothing, so the bar widget stays a thin shell around it.

Stdlib plus ``fund.text_safety`` (through ``clean_label`` in the layout module) and the
registry only, so the package stays free of ``deepagents``, ``langgraph``,
``optimizer`` and ``skfolio`` (guard: ``test_import_workspace_is_light``).
"""

from __future__ import annotations

from dataclasses import dataclass

from fund.tui.workspace.layout import clean_label
from fund.tui.workspace.registry import FUNCTIONS, FunctionSpec, find_function

__all__ = [
    "COMMAND_CHARS",
    "ParsedCommand",
    "parse_command",
    "suggest_functions",
]

# One line of a terminal bar; a longer paste is cut before it is split into tokens.
COMMAND_CHARS = 80
DEFAULT_SUGGESTION_LIMIT = 8

_CODE_PREFIX, _KEY_PREFIX, _TITLE_SUBSTRING = range(3)


# Not named Command: the approval guard reads that name as a LangGraph resume object.
@dataclass(frozen=True)
class ParsedCommand:
    """What a line typed in the command bar asks for.

    Attributes:
        function: The function to open, or ``None`` when the text names none.
        query: The remaining words, in the order typed and joined by one space: the
            instrument to point the function at. Empty when there are none.
    """

    function: FunctionSpec | None
    query: str


def parse_command(text: str) -> ParsedCommand:
    """Split command-bar text into a function and an instrument query.

    The text is cleaned the way a label is (control characters removed, whitespace runs
    collapsed to one space) and cut to :data:`COMMAND_CHARS` characters before it is
    split into words, so a long paste cannot grow the query past that bound.

    Args:
        text: The raw line the user typed.

    Returns:
        A command whose function is the first word that names one (by code, key or
        title, in any case) and whose query is every other word in the order typed.
        Later words that name a function stay in the query. When no word names a
        function, ``function`` is ``None`` and the whole text is the query. Empty or
        blank text gives ``ParsedCommand(None, "")``.
    """
    words = clean_label(text, COMMAND_CHARS).split()
    for position, word in enumerate(words):
        function = find_function(word)
        if function is not None:
            others = words[:position] + words[position + 1 :]
            return ParsedCommand(function, " ".join(others))
    return ParsedCommand(None, " ".join(words))


def suggest_functions(
    text: str, limit: int = DEFAULT_SUGGESTION_LIMIT
) -> tuple[FunctionSpec, ...]:
    """List the functions that a half-typed word could stand for.

    The text is cleaned and cut exactly as in :func:`parse_command`, then matched as
    one string, not word by word: ``dec`` suggests Decisions, ``daily b`` suggests the
    Daily brief by its title, and ``NVDA dec`` suggests nothing because no function
    code, key or title contains it. Matching ignores case.

    Args:
        text: The raw line the user typed so far.
        limit: The most functions to return. Below 1 nothing is returned.

    Returns:
        The functions whose code starts with the text, then those whose key starts with
        it, then those whose title contains it. A function appears once, at its best
        rank, and functions of equal rank keep registry order. Empty for blank text.
    """
    needle = clean_label(text, COMMAND_CHARS).casefold()
    if not needle or limit < 1:
        return ()
    ranked = [
        (rank, function)
        for function in FUNCTIONS
        if (rank := _match_rank(function, needle)) is not None
    ]
    # list.sort is stable, so equal ranks stay in registry order.
    ranked.sort(key=lambda match: match[0])
    return tuple(function for _rank, function in ranked[:limit])


def _match_rank(function: FunctionSpec, needle: str) -> int | None:
    if function.code.casefold().startswith(needle):
        return _CODE_PREFIX
    if function.key.casefold().startswith(needle):
        return _KEY_PREFIX
    if needle in function.title.casefold():
        return _TITLE_SUBSTRING
    return None
