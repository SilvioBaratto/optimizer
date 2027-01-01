"""Why typed views give no figures, in the words every screen uses.

Standard library only, so the screens' text models and the computation behind an
optimiser row can both say it.
"""

from __future__ import annotations

from collections.abc import Sequence

from fund.lab_types import View, ViewRefusal, ViewResult, black_litterman_allows

__all__ = ["black_litterman_words", "named_views", "refusal_words"]

_FAILED_VIEWS = "The views could not be applied to these days and names."
_FAILED_PLAIN = "These figures could not be worked out from these days and names."


def named_views(positions: Sequence[int]) -> str:
    """Name views by their numbers on screen, such as ``views 1 and 3``.

    Args:
        positions: One or more positions in the list of views, counted from 0.
    """
    numbers = [str(position + 1) for position in positions]
    if len(numbers) == 1:
        return f"view {numbers[0]}"
    return f"views {', '.join(numbers[:-1])} and {numbers[-1]}"


def black_litterman_words(
    views: Sequence[View], inactive: Sequence[int], remedy: str
) -> str:
    """Name the views Black-Litterman cannot take.

    Args:
        views: The views typed.
        inactive: Positions of the views not applied, which are not named.
        remedy: What the reader can do about it, without a full stop.

    Returns:
        One sentence.
    """
    positions = [
        index
        for index, view in enumerate(views)
        if index not in inactive and not black_litterman_allows([view])
    ]
    return (
        'Black-Litterman takes only return views that say "is", not '
        f"{named_views(positions)}: {remedy}."
    )


def refusal_words(views: Sequence[View], result: ViewResult, remedy: str) -> str:
    """Say in one sentence why there are no figures with the views applied.

    Args:
        views: The views the result was computed with.
        result: What applying them gave.
        remedy: What the reader can do when only Black-Litterman stops them.

    Returns:
        The sentence, naming the views concerned by their numbers, or an empty string
        when nothing was refused.
    """
    if result.refusal is None:
        return ""
    if result.refusal is ViewRefusal.NEEDS_ENTROPY_POOLING:
        return black_litterman_words(views, result.inactive, remedy)
    if result.refusal is ViewRefusal.FAILED:
        applied = len(views) > len(result.inactive)
        return _FAILED_VIEWS if applied else _FAILED_PLAIN
    named = named_views(result.unmet).capitalize()
    one = len(result.unmet) == 1
    if result.refusal is ViewRefusal.BEYOND_HISTORY:
        return (
            f"{named} {'goes' if one else 'go'} beyond anything in the history, so no "
            f"weighting of these days can meet {'it' if one else 'them'}."
        )
    return f"{named} cannot hold{'' if one else ' together'} with this history."
