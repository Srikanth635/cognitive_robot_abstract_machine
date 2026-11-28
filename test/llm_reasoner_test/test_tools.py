"""
Tests of the tools a model may call: what a model is told about a tool, how a call is
checked and run, and the conversation a scripted model has with them.
"""

from __future__ import annotations

import json

import pytest

from llm_reasoner.clients.conversation import (
    Conversation,
    ModelTurn,
    ToolResults,
    UserMessage,
)
from llm_reasoner.exceptions import ToolNameTaken
from llm_reasoner.tools import (
    ToolBox,
    ToolCall,
    ToolDefinition,
    ToolDefinitionKey,
    ToolDescription,
    ToolDescriptionKey,
    ToolErrorKey,
    ToolErrorKind,
    ToolOutcome,
    ToolRequest,
)

from .scripted_client import ScriptedToolClient, ScriptExhausted
from .tool_mimics import (
    AddNumbersKey,
    CountCallsKey,
    ToolAddingNumbers,
    ToolCountingItsCalls,
    ToolDefinitionFile,
)


# %% helpers
def request_to_add(first: object, second: object) -> ToolRequest:
    """
    :return: A call of the adding tool with those inputs.
    """
    return ToolRequest(
        call_id="call-1",
        tool_name=ToolAddingNumbers().definition.name,
        arguments={AddNumbersKey.FIRST: first, AddNumbersKey.SECOND: second},
    )


# %% what a model is told about a tool
class TestToolDefinition:
    def test_a_definition_is_read_from_its_file(self):
        stored = json.loads(ToolDefinitionFile.ADD_NUMBERS.path.read_text())
        definition = ToolDefinition.from_file(path=ToolDefinitionFile.ADD_NUMBERS.path)
        assert definition == ToolDefinition(
            name=stored[ToolDefinitionKey.NAME],
            description=ToolDescription.from_json(
                stored=stored[ToolDefinitionKey.DESCRIPTION]
            ),
            input_schema=stored[ToolDefinitionKey.INPUT_SCHEMA],
        )
        assert definition.name == ToolDefinitionFile.ADD_NUMBERS

    def test_a_description_states_each_of_its_parts_on_a_line_of_its_own(self):
        stored = json.loads(ToolDefinitionFile.ADD_NUMBERS.path.read_text())[
            ToolDefinitionKey.DESCRIPTION
        ]
        rendered = ToolDescription.from_json(stored=stored).render()
        assert rendered.splitlines() == [
            f"{key}: {stored[key]}" for key in ToolDescriptionKey
        ]

    def test_a_description_leaves_out_the_parts_it_was_not_given(self):
        description = ToolCountingItsCalls().definition.description
        assert (description.use_when, description.avoid) == (None, None)
        assert description.render().splitlines() == [
            f"{ToolDescriptionKey.PURPOSE}: {description.purpose}",
            f"{ToolDescriptionKey.RETURNS}: {description.returns}",
        ]


# %% calling tools
class TestToolBox:
    def test_the_definitions_are_those_of_the_tools_in_the_order_offered(self):
        tools = [ToolAddingNumbers(), ToolCountingItsCalls()]
        assert ToolBox(tools=tools).definitions() == [tool.definition for tool in tools]

    def test_a_call_whose_input_fits_is_run_and_kept_with_its_outcome(self):
        adding = ToolAddingNumbers()
        request = request_to_add(2, 3)
        call = ToolBox(tools=[adding]).call(request=request)
        assert call == ToolCall(
            request=request, outcome=ToolOutcome(content={AddNumbersKey.SUM: 5})
        )
        assert adding.inputs_run_with == [request.arguments]

    def test_a_call_of_a_tool_not_offered_is_answered_with_the_tools_there_are(self):
        counting = ToolCountingItsCalls()
        call = ToolBox(tools=[counting]).call(request=request_to_add(2, 3))
        assert call.outcome == ToolOutcome.from_error(
            kind=ToolErrorKind.UNKNOWN_TOOL,
            details={
                ToolErrorKey.TOOL: call.request.tool_name,
                ToolErrorKey.TOOLS: [counting.definition.name],
            },
        )
        assert counting.calls_made == 0

    def test_a_call_whose_input_breaks_the_schema_is_not_run(self):
        adding = ToolAddingNumbers()
        call = ToolBox(tools=[adding]).call(request=request_to_add(2, "three"))
        assert call.outcome.is_error
        assert call.outcome.content[ToolErrorKey.ERROR] == (
            ToolErrorKind.INPUT_BREAKS_SCHEMA
        )
        assert len(call.outcome.content[ToolErrorKey.PROBLEMS]) == 1
        assert adding.inputs_run_with == []

    def test_every_way_the_input_breaks_the_schema_is_named(self):
        request = ToolRequest(
            call_id="call-1",
            tool_name=ToolAddingNumbers().definition.name,
            arguments={AddNumbersKey.FIRST: "two", "third": 1},
        )
        call = ToolBox(tools=[ToolAddingNumbers()]).call(request=request)
        assert len(call.outcome.content[ToolErrorKey.PROBLEMS]) == 3

    def test_two_tools_of_one_name_cannot_be_offered_together(self):
        with pytest.raises(ToolNameTaken) as raised:
            ToolBox(tools=[ToolAddingNumbers(), ToolAddingNumbers()])
        assert raised.value.tool_name == ToolAddingNumbers().definition.name

    def test_an_error_is_returned_as_data_naming_what_went_wrong(self):
        details = {ToolErrorKey.TOOL: "some tool"}
        outcome = ToolOutcome.from_error(
            kind=ToolErrorKind.UNKNOWN_TOOL, details=details
        )
        assert outcome == ToolOutcome(
            content={ToolErrorKey.ERROR: ToolErrorKind.UNKNOWN_TOOL, **details},
            is_error=True,
        )

    def test_an_error_a_capability_would_raise_is_stated_with_its_correction(self):
        error = ToolNameTaken(tool_name="some tool")
        assert ToolOutcome.from_exception(error=error) == ToolOutcome(
            content={
                ToolErrorKey.ERROR: ToolNameTaken.__name__,
                ToolErrorKey.MESSAGE: error.error_message(),
                ToolErrorKey.CORRECTION: error.suggest_correction(),
            },
            is_error=True,
        )


# %% a conversation with a scripted model
class TestScriptedConversation:
    def test_the_turns_are_replayed_in_the_order_given(self):
        turns = [
            ModelTurn(tool_requests=[request_to_add(2, 3)]),
            ModelTurn(text="five"),
        ]
        client = ScriptedToolClient(turns=list(turns))
        conversation = Conversation(system_prompt="Add what you are asked to add.")
        replayed = [
            client.next_turn(conversation=conversation, tools=[]) for _ in turns
        ]
        assert replayed == turns

    def test_the_client_is_shown_the_conversation_and_the_tools_of_each_turn(self):
        client = ScriptedToolClient(turns=[ModelTurn(text="five")])
        question = UserMessage(text="What is two and three?")
        conversation = Conversation(
            system_prompt="Add what you are asked to add.", messages=[question]
        )
        definitions = ToolBox(tools=[ToolAddingNumbers()]).definitions()
        client.next_turn(conversation=conversation, tools=definitions)
        assert client.messages_seen == [[question]]
        assert client.tools_offered == [definitions]

    def test_a_turn_beyond_those_given_is_refused(self):
        client = ScriptedToolClient()
        with pytest.raises(ScriptExhausted):
            client.next_turn(
                conversation=Conversation(system_prompt="Answer."), tools=[]
            )

    def test_a_conversation_keeps_every_call_made_in_it_in_order(self):
        tools = ToolBox(tools=[ToolAddingNumbers(), ToolCountingItsCalls()])
        counting = ToolRequest(
            call_id="call-2",
            tool_name=ToolCountingItsCalls().definition.name,
            arguments={},
        )
        first = tools.call(request=request_to_add(2, 3))
        second = tools.call(request=counting)
        conversation = Conversation(
            system_prompt="Answer.",
            messages=[
                UserMessage(text="What is two and three, and how often did you count?"),
                ModelTurn(tool_requests=[first.request]),
                ToolResults(calls=[first]),
                ModelTurn(tool_requests=[second.request]),
                ToolResults(calls=[second]),
            ],
        )
        assert conversation.tool_calls() == [first, second]
        assert second.outcome.content == {CountCallsKey.CALLS: 1}
