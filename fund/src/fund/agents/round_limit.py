"""How an Ask turn's cap on model rounds maps to LangGraph's recursion limit."""

from __future__ import annotations

__all__ = ["recursion_limit", "rounds_within"]

# A model step and a tools step.
_STEPS_PER_ROUND = 2
_SPARE_STEPS = 1


def recursion_limit(rounds: int) -> int:
    """Return the recursion limit that lets a turn take ``rounds`` model rounds."""
    return rounds * _STEPS_PER_ROUND + _SPARE_STEPS


def rounds_within(limit: int) -> int:
    """Return the model rounds a recursion limit allows."""
    return (limit - _SPARE_STEPS) // _STEPS_PER_ROUND
