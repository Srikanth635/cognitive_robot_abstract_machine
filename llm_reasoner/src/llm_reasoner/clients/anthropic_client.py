"""
The client asking an Anthropic model for its next turn through the Messages API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum

import anthropic
from anthropic.types import Message
from typing_extensions import Any

from llm_reasoner.clients.conversation import (
    Conversation,
    ConversationMessage,
    ModelTurn,
    ToolCallingClient,
    ToolResults,
    UserMessage,
)
from llm_reasoner.clients.exceptions import ModelRefusedToAnswer, ModelTurnTruncated
from llm_reasoner.tools import ToolDefinition, ToolRequest


# %% the words of a request
class RequestKey(StrEnum):
    """
    The parameters of a request for a message.
    """

    MODEL = "model"
    """
    The model asked.
    """

    MAX_TOKENS = "max_tokens"
    """
    The most tokens the model may write in its turn.
    """

    SYSTEM = "system"
    """
    The model's role and the rules it answers by.
    """

    MESSAGES = "messages"
    """
    The conversation so far.
    """

    TOOLS = "tools"
    """
    The tools the model may call.
    """

    CACHE_CONTROL = "cache_control"
    """
    How the conversation so far is kept by the service for the next request.
    """

    OUTPUT_CONFIG = "output_config"
    """
    How the model writes, which holds its effort.
    """

    EFFORT = "effort"
    """
    How thoroughly the model works.
    """

    BETAS = "betas"
    """
    The features in preview the request uses.
    """

    FALLBACKS = "fallbacks"
    """
    Which model is asked when the first declines.
    """


class MessageKey(StrEnum):
    """
    The keys of a message and of the blocks it holds.
    """

    ROLE = "role"
    """
    Who the message is from.
    """

    CONTENT = "content"
    """
    What a message holds, or what a tool returned.
    """

    TYPE = "type"
    """
    The kind of a block, or of a cache.
    """

    TEXT = "text"
    """
    The text of a block of text.
    """

    ID = "id"
    """
    The identifier of a tool call.
    """

    NAME = "name"
    """
    The name of the tool called.
    """

    INPUT = "input"
    """
    The input of a tool call.
    """

    TOOL_USE_ID = "tool_use_id"
    """
    The identifier of the call a result answers.
    """

    IS_ERROR = "is_error"
    """
    Whether a call could not be answered.
    """

    CACHE_CONTROL = "cache_control"
    """
    How a block and everything before it is kept by the service.
    """


class ToolKey(StrEnum):
    """
    The keys of a tool as a request offers it.
    """

    NAME = "name"
    """
    The name the model calls the tool by.
    """

    DESCRIPTION = "description"
    """
    What the tool does and when to call it.
    """

    INPUT_SCHEMA = "input_schema"
    """
    The JSON schema of the input the tool takes.
    """


class MessageRole(StrEnum):
    """
    Who a message of a conversation is from.
    """

    USER = "user"
    """
    Whoever asks the model, which also returns the results of its calls.
    """

    ASSISTANT = "assistant"
    """
    The model.
    """


class ContentBlockType(StrEnum):
    """
    The kinds of block this client writes and reads.
    """

    TEXT = "text"
    """
    Text.
    """

    TOOL_USE = "tool_use"
    """
    A call of a tool by the model.
    """

    TOOL_RESULT = "tool_result"
    """
    What a call returned.
    """


class CacheType(StrEnum):
    """
    How long the service keeps a prefix of a request.
    """

    EPHEMERAL = "ephemeral"
    """
    For minutes, renewed by every read: long enough for the turns of a conversation.
    """


class StopReason(StrEnum):
    """
    The reasons a model stops for which its turn cannot be used.
    """

    REFUSAL = "refusal"
    """
    The model declined the request.
    """

    MAX_TOKENS = "max_tokens"
    """
    The model was cut off at the most tokens it was allowed.
    """


class ModelEffort(StrEnum):
    """
    How thoroughly a model works on a turn, the least first.
    """

    LOW = "low"
    """
    Briefly, for simple lookups.
    """

    MEDIUM = "medium"
    """
    With moderate care.
    """

    HIGH = "high"
    """
    Carefully.
    """

    EXTRA_HIGH = "xhigh"
    """
    Very carefully.
    """

    MAX = "max"
    """
    As carefully as the model can.
    """


class BetaFeature(StrEnum):
    """
    The features in preview this client asks for.
    """

    SERVER_SIDE_FALLBACK = "server-side-fallback-2026-07-01"
    """
    Asking another model, within the same request, when the first declines.
    """


class FallbackRouting(StrEnum):
    """
    How the model asked after a refusal is chosen.
    """

    DEFAULT = "default"
    """
    By the service, from what the first model declined.
    """


# %% what a turn cost
@dataclass(frozen=True, kw_only=True)
class TokenUsage:
    """
    The tokens of one turn, as the service bills them.
    """

    input_tokens: int
    """
    The tokens read at the full price.
    """

    output_tokens: int
    """
    The tokens written.
    """

    cache_read_input_tokens: int
    """
    The tokens read from what the service kept, at a fraction of the price.
    """

    cache_creation_input_tokens: int
    """
    The tokens the service newly kept, at a surcharge.
    """


# %% the client
@dataclass(kw_only=True)
class AnthropicClient(ToolCallingClient):
    """
    Asks an Anthropic model for its next turn: sends the whole conversation with the
    tools on offer and reads the model's text and tool calls from the response.

    .. note:: The system prompt and the tools are marked to be kept by the service, and
        so is the conversation so far, so the turns of one conversation reread most of
        their input at a fraction of the price.
    """

    model: str = "claude-opus-5-5"
    """
    The model asked.
    """

    max_tokens: int = 16000
    """
    The most tokens the model may write in one turn; a turn cut off there is refused.
    """

    effort: ModelEffort | None = None
    """
    How thoroughly the model works; the model's own default when left out.
    """

    falls_back_on_refusal: bool = True
    """
    Whether the service asks another model within the same request when the first
    declines. It is a feature in preview.
    """

    api: anthropic.Anthropic = field(default_factory=anthropic.Anthropic, repr=False)
    """
    The provider's own client, which finds the credentials in the environment.
    """

    usage_per_turn: list[TokenUsage] = field(default_factory=list, init=False)
    """
    The tokens of every turn asked for so far, in order.
    """

    @property
    def identity(self) -> str:
        """
        Unlike :attr:`ModelClient.identity`, the name of the model asked.
        """
        return self.model

    def next_turn(
        self, *, conversation: Conversation, tools: list[ToolDefinition]
    ) -> ModelTurn:
        """
        :raises ModelRefusedToAnswer: When the model declines the request.
        :raises ModelTurnTruncated: When the turn is cut off at :attr:`max_tokens`.
        """
        response = self._response(
            request=self.request(conversation=conversation, tools=tools)
        )
        self.usage_per_turn.append(self._usage(response=response))
        if response.stop_reason == StopReason.REFUSAL:
            raise ModelRefusedToAnswer(
                model=self.model,
                category=None
                if response.stop_details is None
                else response.stop_details.category,
                explanation=None
                if response.stop_details is None
                else response.stop_details.explanation,
            )
        if response.stop_reason == StopReason.MAX_TOKENS:
            raise ModelTurnTruncated(model=self.model, max_tokens=self.max_tokens)
        return ModelTurn(
            text="".join(
                block.text
                for block in response.content
                if block.type == ContentBlockType.TEXT
            ),
            tool_requests=[
                ToolRequest(
                    call_id=block.id, tool_name=block.name, arguments=dict(block.input)
                )
                for block in response.content
                if block.type == ContentBlockType.TOOL_USE
            ],
            provider_content=response.content,
        )

    # %% the request
    def request(
        self, *, conversation: Conversation, tools: list[ToolDefinition]
    ) -> dict[str, Any]:
        """
        :param conversation: The conversation so far.
        :param tools: The tools the model may call in its turn.
        :return: The parameters of the request for the model's next turn.
        """
        kept_for_minutes = {MessageKey.TYPE: CacheType.EPHEMERAL}
        request: dict[str, Any] = {
            RequestKey.MODEL: self.model,
            RequestKey.MAX_TOKENS: self.max_tokens,
            RequestKey.SYSTEM: [
                {
                    MessageKey.TYPE: ContentBlockType.TEXT,
                    MessageKey.TEXT: conversation.system_prompt,
                    MessageKey.CACHE_CONTROL: kept_for_minutes,
                }
            ],
            RequestKey.MESSAGES: [
                self._message(message=message) for message in conversation.messages
            ],
            RequestKey.TOOLS: [
                {
                    ToolKey.NAME: tool.name,
                    ToolKey.DESCRIPTION: tool.description.render(),
                    ToolKey.INPUT_SCHEMA: tool.input_schema,
                }
                for tool in tools
            ],
            RequestKey.CACHE_CONTROL: kept_for_minutes,
        }
        if self.effort is not None:
            request[RequestKey.OUTPUT_CONFIG] = {RequestKey.EFFORT: self.effort}
        return request

    def _message(self, *, message: ConversationMessage) -> dict[str, Any]:
        """
        :param message: One message of a conversation.
        :return: The message as the service takes it: a turn of the model as the
            service gave it, the results of calls each matched to its call.
        """
        if isinstance(message, UserMessage):
            return {
                MessageKey.ROLE: MessageRole.USER,
                MessageKey.CONTENT: message.text,
            }
        if isinstance(message, ToolResults):
            return {
                MessageKey.ROLE: MessageRole.USER,
                MessageKey.CONTENT: [
                    {
                        MessageKey.TYPE: ContentBlockType.TOOL_RESULT,
                        MessageKey.TOOL_USE_ID: call.request.call_id,
                        MessageKey.CONTENT: json.dumps(call.outcome.content),
                        MessageKey.IS_ERROR: call.outcome.is_error,
                    }
                    for call in message.calls
                ],
            }
        return {
            MessageKey.ROLE: MessageRole.ASSISTANT,
            MessageKey.CONTENT: self._turn_content(turn=message),
        }

    @staticmethod
    def _turn_content(*, turn: ModelTurn) -> Any:
        """
        :param turn: A turn of the model.
        :return: What the service gave for the turn, unchanged, so that the model reads
            its own turn as it wrote it; for a turn no service gave, its text and calls
            as blocks.
        """
        if turn.provider_content is not None:
            return turn.provider_content
        written = (
            [{MessageKey.TYPE: ContentBlockType.TEXT, MessageKey.TEXT: turn.text}]
            if turn.text
            else []
        )
        return [
            *written,
            *(
                {
                    MessageKey.TYPE: ContentBlockType.TOOL_USE,
                    MessageKey.ID: request.call_id,
                    MessageKey.NAME: request.tool_name,
                    MessageKey.INPUT: request.arguments,
                }
                for request in turn.tool_requests
            ),
        ]

    # %% the response
    def _response(self, *, request: dict[str, Any]) -> Message:
        """
        :param request: The parameters of a request for a message.
        :return: The service's response, asked for with a fallback on refusal when the
            client is set to fall back.
        """
        if not self.falls_back_on_refusal:
            return self.api.messages.create(**request)
        return self.api.beta.messages.create(
            **request,
            **{
                RequestKey.BETAS: [BetaFeature.SERVER_SIDE_FALLBACK],
                RequestKey.FALLBACKS: FallbackRouting.DEFAULT,
            },
        )

    @staticmethod
    def _usage(*, response: Message) -> TokenUsage:
        """
        :param response: A response of the service.
        :return: The tokens the response is billed by, a count the service leaves out
            taken as none.
        """
        usage = response.usage
        return TokenUsage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=usage.cache_read_input_tokens or 0,
            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
        )
