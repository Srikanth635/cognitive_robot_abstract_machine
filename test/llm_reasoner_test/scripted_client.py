"""
A language model client that replays fixed answers, so that tests resolve queries
without a model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.clients.base import CompletionRequest, LanguageModelClient
from llm_reasoner.clients.conversation import (
    Conversation,
    ConversationMessage,
    ModelTurn,
    ToolCallingClient,
)
from llm_reasoner.exceptions import LLMReasonerError
from llm_reasoner.tools import ToolDefinition


# %% running out of answers
@dataclass(kw_only=True)
class ScriptExhausted(LLMReasonerError):
    """
    A scripted client was asked for more answers than it was given.
    """

    completions_requested: int
    """
    How many completions had been requested when the answers ran out.
    """

    def error_message(self) -> str:
        return (
            "the scripted client ran out of answers at completion "
            f"{self.completions_requested}"
        )

    def suggest_correction(self) -> str:
        return "give the scripted client one answer per completion the test causes"


# %% the client
@dataclass(kw_only=True)
class ScriptedClient(LanguageModelClient):
    """
    Replays fixed answers without a model, so that a resolution is repeatable offline.
    """

    answers: list[Any] = field(default_factory=list)
    """
    The answers returned in order, one per completion.
    """

    requests: list[CompletionRequest] = field(default_factory=list, init=False)
    """
    The requests received, in order.
    """

    def complete(self, *, request: CompletionRequest) -> Any:
        self.requests.append(request)
        if not self.answers:
            raise ScriptExhausted(completions_requested=len(self.requests))
        return self.answers.pop(0)


# %% the client of a model that calls tools
@dataclass(kw_only=True)
class ScriptedToolClient(ToolCallingClient):
    """
    Replays fixed turns of a model that calls tools, and keeps what it was shown before
    each turn.
    """

    turns: list[ModelTurn] = field(default_factory=list)
    """
    The turns returned in order, one per asking.
    """

    messages_seen: list[list[ConversationMessage]] = field(
        default_factory=list, init=False
    )
    """
    The messages of the conversation as they stood before each turn, in order.
    """

    tools_offered: list[list[ToolDefinition]] = field(default_factory=list, init=False)
    """
    The tools offered for each turn, in order.
    """

    def next_turn(
        self, *, conversation: Conversation, tools: list[ToolDefinition]
    ) -> ModelTurn:
        self.messages_seen.append(list(conversation.messages))
        self.tools_offered.append(list(tools))
        if not self.turns:
            raise ScriptExhausted(completions_requested=len(self.messages_seen))
        return self.turns.pop(0)
