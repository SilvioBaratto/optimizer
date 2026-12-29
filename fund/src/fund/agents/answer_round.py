"""Makes the last model round of an Ask turn produce an answer.

A question about something the application does not hold can keep the agent searching
until LangGraph's recursion limit ends the turn, which throws away everything it read.
On the last round that limit allows, the model is told, as the newest message, to call
no tool and answer from what it has. The tools stay declared: removing them did not
stop the default model asking for one, and a provider may reject a history holding
tool calls without them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.config import get_config

from fund.agents.round_limit import rounds_within

__all__ = ["AnswerOnLastRound"]

_LAST_ROUND_NOTE = (
    "Note from the application, not from the user: this is your last step for this "
    "question, so do not call any tool. Answer from what you have already read: say "
    "what you found, what you looked for and did not find, and what the user could "
    "give you. Do not announce another search."
)


def _rounds_taken(messages: list[AnyMessage]) -> int:
    """Count the model replies since the newest question."""
    taken = 0
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        taken += isinstance(message, AIMessage)
    return taken


class AnswerOnLastRound(AgentMiddleware):
    """Ask for the answer on the last round a turn's recursion limit allows."""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Run the model call, asking for the answer when no further round would fit.

        Args:
            request: The pending model call.
            handler: Runs the call.

        Returns:
            The model's reply.
        """
        # The graph's step number is no use here: it keeps counting across a
        # conversation, while the limit applies to one question.
        rounds = rounds_within(get_config().get("recursion_limit", sys.maxsize))
        if _rounds_taken(request.state["messages"]) < rounds - 1:
            return handler(request)
        messages = [*request.messages, HumanMessage(_LAST_ROUND_NOTE)]
        return handler(request.override(messages=messages))
