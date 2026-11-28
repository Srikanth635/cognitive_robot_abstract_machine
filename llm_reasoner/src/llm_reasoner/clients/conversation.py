"""
A conversation with a language model that may call tools, and the interface of a client
that asks the model for its next turn.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from typing_extensions import Any

from llm_reasoner.clients.base import ModelClient
from llm_reasoner.tools import ToolCall, ToolDefinition, ToolRequest


# %% messages
@dataclass(frozen=True, kw_only=True)
class ConversationMessage(ABC):
    """
    One message of a conversation with a model.
    """


@dataclass(frozen=True, kw_only=True)
class UserMessage(ConversationMessage):
    """
    What the model is asked or told.
    """

    text: str
    """
    The message, as the model reads it.
    """


@dataclass(frozen=True, kw_only=True)
class ModelTurn(ConversationMessage):
    """
    One turn of the model: what it wrote and the tool calls it asks for.
    """

    text: str = ""
    """
    What the model wrote beside its calls, kept for whoever traces the conversation.
    """

    tool_requests: list[ToolRequest] = field(default_factory=list)
    """
    The calls the model asks for, in order; none when it only wrote.
    """

    provider_content: Any = field(default=None, compare=False, repr=False)
    """
    The turn as the model's provider gave it, which a client sends back unchanged;
    ``None`` for a turn no provider gave.
    """


@dataclass(frozen=True, kw_only=True)
class ToolResults(ConversationMessage):
    """
    What the calls of the model's latest turn returned.
    """

    calls: list[ToolCall]
    """
    The calls with their outcomes, in the order they were asked for.
    """


# %% the conversation
@dataclass(kw_only=True)
class Conversation:
    """
    A conversation with a model, kept whole so that the model remembers what it asked
    and was told.
    """

    system_prompt: str
    """
    The model's role and the rules it answers by.
    """

    messages: list[ConversationMessage] = field(default_factory=list)
    """
    The messages so far, in order.
    """

    def tool_calls(self) -> list[ToolCall]:
        """
        :return: Every tool call made in the conversation with its outcome, in order.
        """
        return [
            call
            for message in self.messages
            if isinstance(message, ToolResults)
            for call in message.calls
        ]


# %% the client
@dataclass(kw_only=True)
class ToolCallingClient(ModelClient):
    """
    Asks a language model for its next turn in a conversation in which it may call
    tools. Running the calls is left to whoever holds the conversation.
    """

    @abstractmethod
    def next_turn(
        self, *, conversation: Conversation, tools: list[ToolDefinition]
    ) -> ModelTurn:
        """
        :param conversation: The conversation so far.
        :param tools: The tools the model may call in its turn.
        :return: The model's next turn.
        """
