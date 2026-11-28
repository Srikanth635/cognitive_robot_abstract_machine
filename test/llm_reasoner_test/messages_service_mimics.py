"""
A messages service answering as scripted, standing where a provider's own client stands,
and the responses the tests script it with.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from anthropic.types import Message, RefusalStopDetails, TextBlock, ToolUseBlock, Usage
from typing_extensions import Any


# %% responses
def response(
    *blocks: TextBlock | ToolUseBlock,
    stop_reason: str = "tool_use",
    stop_details: RefusalStopDetails | None = None,
    usage: Usage | None = None,
) -> Message:
    """
    :return: A response of the service holding those blocks.
    """
    return Message(
        id="msg_1",
        content=list(blocks),
        model="a-model",
        role="assistant",
        stop_reason=stop_reason,
        stop_details=stop_details,
        stop_sequence=None,
        type="message",
        usage=usage or Usage(input_tokens=10, output_tokens=5),
    )


def text_block(text: str) -> TextBlock:
    """
    :return: A block of text the model wrote.
    """
    return TextBlock(type="text", text=text, citations=None)


def tool_use_block(call_id: str, tool_name: str, arguments: dict) -> ToolUseBlock:
    """
    :return: A block in which the model calls a tool.
    """
    return ToolUseBlock(type="tool_use", id=call_id, name=tool_name, input=arguments)


# %% the service
@dataclass(kw_only=True)
class MessagesAnsweredAsScripted:
    """
    Answers every request for a message with the next of the responses it was given, and
    keeps the requests.
    """

    responses: list[Message] = field(default_factory=list)
    """
    The responses returned in order, one per request.
    """

    requests: list[dict[str, Any]] = field(default_factory=list, init=False)
    """
    Every request made, as its keyword arguments, in order.
    """

    def create(self, **request: Any) -> Message:
        """
        :return: The next scripted response.
        """
        self.requests.append(request)
        return self.responses.pop(0)


@dataclass(kw_only=True)
class ServiceWithScriptedMessages:
    """
    A provider's client reduced to what a tool-calling client uses of it: its messages,
    and its messages with features in preview, each answering as scripted.
    """

    messages: MessagesAnsweredAsScripted = field(
        default_factory=MessagesAnsweredAsScripted
    )
    """
    Answers the requests made without features in preview.
    """

    beta: ServiceWithScriptedMessages | None = None
    """
    The same service with features in preview, when the test asks through it.
    """

    @classmethod
    def from_responses(cls, *responses: Message) -> ServiceWithScriptedMessages:
        """
        :return: A service answering with those responses, whether it is asked with or
            without features in preview, each way keeping its own requests.
        """
        return cls(
            messages=MessagesAnsweredAsScripted(responses=list(responses)),
            beta=cls(messages=MessagesAnsweredAsScripted(responses=list(responses))),
        )
