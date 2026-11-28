"""
Tests of the client asking an Anthropic model for its next turn: what it sends of a
conversation and its tools, and what it makes of the response.

The service is scripted; one test asks a live model and is skipped where no key is
given.
"""

from __future__ import annotations

import json
import os

import pytest
from anthropic.types import RefusalStopDetails, Usage

from llm_reasoner.agent import Agent
from llm_reasoner.clients.anthropic_client import (
    AnthropicClient,
    BetaFeature,
    CacheType,
    ContentBlockType,
    FallbackRouting,
    MessageKey,
    MessageRole,
    ModelEffort,
    RequestKey,
    StopReason,
    TokenUsage,
    ToolKey,
)
from llm_reasoner.clients.conversation import (
    Conversation,
    ModelTurn,
    ToolResults,
    UserMessage,
)
from llm_reasoner.clients.exceptions import ModelRefusedToAnswer, ModelTurnTruncated
from llm_reasoner.tools import ToolBox, ToolRequest

from .messages_service_mimics import (
    ServiceWithScriptedMessages,
    response,
    text_block,
    tool_use_block,
)
from .test_agent import answering, finding
from .tool_mimics import AddNumbersKey, ToolAddingNumbers


# %% helpers
def client_answered_with(*responses, **settings) -> AnthropicClient:
    """
    :return: A client whose service answers with those responses, asked without
        features in preview unless the settings say otherwise.
    """
    settings.setdefault("falls_back_on_refusal", False)
    return AnthropicClient(
        api=ServiceWithScriptedMessages.from_responses(*responses), **settings
    )


def adding_request() -> ToolRequest:
    """
    :return: A call of the adding tool as a model asks for it.
    """
    return ToolRequest(
        call_id="toolu_adding",
        tool_name=ToolAddingNumbers().definition.name,
        arguments={AddNumbersKey.FIRST: 2, AddNumbersKey.SECOND: 3},
    )


def conversation_with_one_call() -> Conversation:
    """
    :return: A conversation in which the model was asked, called the adding tool and
        was told the result.
    """
    request = adding_request()
    toolbox = ToolBox(tools=[ToolAddingNumbers()])
    return Conversation(
        system_prompt="You add numbers.",
        messages=[
            UserMessage(text="What is two and three?"),
            ModelTurn(text="I add them.", tool_requests=[request]),
            ToolResults(calls=[toolbox.call(request=request)]),
        ],
    )


def request_sent(client: AnthropicClient) -> dict:
    """
    :return: The one request the client's service was sent.
    """
    (request,) = client.api.messages.requests
    return request


# %% what is sent
class TestRequest:
    def test_the_model_and_its_limits_are_the_clients(self):
        client = client_answered_with(response(text_block("Five.")))
        client.next_turn(conversation=conversation_with_one_call(), tools=[])
        sent = request_sent(client)
        assert (sent[RequestKey.MODEL], sent[RequestKey.MAX_TOKENS]) == (
            client.model,
            client.max_tokens,
        )
        assert RequestKey.OUTPUT_CONFIG not in sent

    def test_an_effort_is_sent_only_when_one_is_set(self):
        client = client_answered_with(
            response(text_block("Five.")), effort=ModelEffort.LOW
        )
        client.next_turn(conversation=conversation_with_one_call(), tools=[])
        assert request_sent(client)[RequestKey.OUTPUT_CONFIG] == {
            RequestKey.EFFORT: ModelEffort.LOW
        }

    def test_the_system_prompt_is_sent_as_a_cached_block(self):
        client = client_answered_with(response(text_block("Five.")))
        conversation = conversation_with_one_call()
        client.next_turn(conversation=conversation, tools=[])
        cached = {MessageKey.TYPE: CacheType.EPHEMERAL}
        sent = request_sent(client)
        assert sent[RequestKey.SYSTEM] == [
            {
                MessageKey.TYPE: ContentBlockType.TEXT,
                MessageKey.TEXT: conversation.system_prompt,
                MessageKey.CACHE_CONTROL: cached,
            }
        ]
        assert sent[RequestKey.CACHE_CONTROL] == cached

    def test_a_tool_is_offered_by_its_name_description_and_schema(self):
        client = client_answered_with(response(text_block("Five.")))
        definition = ToolAddingNumbers().definition
        client.next_turn(conversation=conversation_with_one_call(), tools=[definition])
        assert request_sent(client)[RequestKey.TOOLS] == [
            {
                ToolKey.NAME: definition.name,
                ToolKey.DESCRIPTION: definition.description.render(),
                ToolKey.INPUT_SCHEMA: definition.input_schema,
            }
        ]

    def test_the_conversation_is_sent_whole_with_calls_matched_to_their_results(self):
        client = client_answered_with(response(text_block("Five.")))
        conversation = conversation_with_one_call()
        question, turn, results = conversation.messages
        (call,) = results.calls
        client.next_turn(conversation=conversation, tools=[])
        assert request_sent(client)[RequestKey.MESSAGES] == [
            {MessageKey.ROLE: MessageRole.USER, MessageKey.CONTENT: question.text},
            {
                MessageKey.ROLE: MessageRole.ASSISTANT,
                MessageKey.CONTENT: [
                    {
                        MessageKey.TYPE: ContentBlockType.TEXT,
                        MessageKey.TEXT: turn.text,
                    },
                    {
                        MessageKey.TYPE: ContentBlockType.TOOL_USE,
                        MessageKey.ID: call.request.call_id,
                        MessageKey.NAME: call.request.tool_name,
                        MessageKey.INPUT: call.request.arguments,
                    },
                ],
            },
            {
                MessageKey.ROLE: MessageRole.USER,
                MessageKey.CONTENT: [
                    {
                        MessageKey.TYPE: ContentBlockType.TOOL_RESULT,
                        MessageKey.TOOL_USE_ID: call.request.call_id,
                        MessageKey.CONTENT: json.dumps(call.outcome.content),
                        MessageKey.IS_ERROR: call.outcome.is_error,
                    }
                ],
            },
        ]

    def test_a_turn_the_model_wrote_is_sent_back_as_the_service_gave_it(self):
        first = response(tool_use_block("toolu_1", "add_numbers", {}))
        client = client_answered_with(first, response(text_block("Five.")))
        conversation = Conversation(
            system_prompt="You add numbers.", messages=[UserMessage(text="Add.")]
        )
        conversation.messages.append(
            client.next_turn(conversation=conversation, tools=[])
        )
        client.next_turn(conversation=conversation, tools=[])
        _, second_request = client.api.messages.requests
        assert second_request[RequestKey.MESSAGES][1] == {
            MessageKey.ROLE: MessageRole.ASSISTANT,
            MessageKey.CONTENT: first.content,
        }


# %% what comes back
class TestResponse:
    def test_the_models_text_and_calls_become_its_turn(self):
        arguments = {AddNumbersKey.FIRST: 2, AddNumbersKey.SECOND: 3}
        answered = response(
            text_block("I add "),
            text_block("them."),
            tool_use_block("toolu_1", "add_numbers", arguments),
        )
        client = client_answered_with(answered)
        turn = client.next_turn(conversation=conversation_with_one_call(), tools=[])
        assert turn == ModelTurn(
            text="I add them.",
            tool_requests=[
                ToolRequest(
                    call_id="toolu_1", tool_name="add_numbers", arguments=arguments
                )
            ],
        )
        assert turn.provider_content is answered.content

    def test_the_tokens_of_every_turn_are_kept(self):
        usage = Usage(
            input_tokens=7,
            output_tokens=3,
            cache_read_input_tokens=100,
            cache_creation_input_tokens=20,
        )
        client = client_answered_with(response(text_block("Five."), usage=usage))
        client.next_turn(conversation=conversation_with_one_call(), tools=[])
        assert client.usage_per_turn == [
            TokenUsage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens,
            )
        ]

    def test_a_refusal_is_raised_with_what_the_service_says_of_it(self):
        details = RefusalStopDetails(
            type="refusal", category="cyber", explanation="Declined."
        )
        client = client_answered_with(
            response(stop_reason=StopReason.REFUSAL, stop_details=details)
        )
        with pytest.raises(ModelRefusedToAnswer) as raised:
            client.next_turn(conversation=conversation_with_one_call(), tools=[])
        assert (
            raised.value.model,
            raised.value.category,
            raised.value.explanation,
        ) == (
            client.model,
            details.category,
            details.explanation,
        )

    def test_a_turn_cut_off_at_the_token_limit_is_raised(self):
        client = client_answered_with(
            response(text_block("Fi"), stop_reason=StopReason.MAX_TOKENS)
        )
        with pytest.raises(ModelTurnTruncated) as raised:
            client.next_turn(conversation=conversation_with_one_call(), tools=[])
        assert raised.value.max_tokens == client.max_tokens

    def test_the_client_is_known_by_its_model(self):
        client = client_answered_with()
        assert client.identity == client.model


# %% falling back when a model declines
class TestRefusalFallback:
    def test_a_fallback_is_asked_for_unless_it_is_turned_off(self):
        client = client_answered_with(
            response(text_block("Five.")), falls_back_on_refusal=True
        )
        client.next_turn(conversation=conversation_with_one_call(), tools=[])
        (request,) = client.api.beta.messages.requests
        assert request[RequestKey.BETAS] == [BetaFeature.SERVER_SIDE_FALLBACK]
        assert request[RequestKey.FALLBACKS] == FallbackRouting.DEFAULT
        assert client.api.messages.requests == []

    def test_no_fallback_is_asked_for_when_it_is_turned_off(self):
        client = client_answered_with(response(text_block("Five.")))
        client.next_turn(conversation=conversation_with_one_call(), tools=[])
        sent = request_sent(client)
        assert RequestKey.BETAS not in sent and RequestKey.FALLBACKS not in sent
        assert client.api.beta.messages.requests == []


# %% an agent asking through the client
def test_an_agent_answers_through_the_client():
    (request,) = answering(finding(5, call=1)).tool_requests
    client = client_answered_with(
        response(
            tool_use_block(
                "toolu_1",
                ToolAddingNumbers().definition.name,
                {AddNumbersKey.FIRST: 2, AddNumbersKey.SECOND: 3},
            )
        ),
        response(tool_use_block("toolu_2", request.tool_name, request.arguments)),
    )
    agent = Agent(role="You add numbers.", tools=[ToolAddingNumbers()], client=client)
    answer = agent.ask(question="What is two and three?")
    assert [found.value for found in answer.findings] == [5]


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="asks a live model, which needs a key",
)
def test_a_live_model_answers_from_what_its_tool_returns():
    agent = Agent(
        role="You add numbers with your tool.",
        tools=[ToolAddingNumbers()],
        client=AnthropicClient(model="claude-sonnet-5-5"),
    )
    answer = agent.ask(question="What is 20417 and 3968?")
    assert [found.value for found in answer.findings] == [20417 + 3968]
