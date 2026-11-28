"""
Tests of an agent: a model with a role and tools of its own, asked a question, calling
its tools and answering with what the answer rests on.
"""

from __future__ import annotations

import json

import pytest

from llm_reasoner.agent import (
    Agent,
    AgentAnswer,
    AgentPromptSection,
    AgentRuleName,
    AnswerGivenWithOtherCalls,
    AnswerKey,
    AnswerNotGiven,
    Finding,
    FindingCitesFailedCall,
    FindingCitesUnknownCall,
    FindingKey,
    FindingNotInResult,
    GiveAnswer,
    ToolResultKey,
)
from llm_reasoner.clients.conversation import ModelTurn, ToolResults, UserMessage
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.exceptions import AnswerRepairsExhausted, ToolTurnsExhausted
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import ToolErrorKey, ToolErrorKind, ToolRequest

from .prompt_sections import RenderedPrompt
from .scripted_client import ScriptedToolClient
from .tool_mimics import (
    AddNumbersKey,
    ToolAddingNumbers,
    ToolCountingItsCalls,
    ToolWeighingACup,
)


# %% scripted turns
def adding(first: object, second: object) -> ModelTurn:
    """
    :return: A turn in which the model calls the adding tool.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="adding",
                tool_name=ToolAddingNumbers().definition.name,
                arguments={AddNumbersKey.FIRST: first, AddNumbersKey.SECOND: second},
            )
        ]
    )


def weighing() -> ModelTurn:
    """
    :return: A turn in which the model calls the weighing tool.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="weighing",
                tool_name=ToolWeighingACup().definition.name,
                arguments={},
            )
        ]
    )


def finding(value: object, call: int) -> dict:
    """
    :return: A finding stating the value from the result of the call.
    """
    return {
        FindingKey.STATEMENT: f"the result of call {call} is {value}",
        FindingKey.VALUE: value,
        FindingKey.CALL: call,
    }


def answering(*findings: dict, unknown: tuple[str, ...] = ()) -> ModelTurn:
    """
    :return: A turn in which the model gives an answer resting on those findings.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="answering",
                tool_name=GiveAnswer().definition.name,
                arguments={
                    AnswerKey.ANSWER: "This is what the tools returned.",
                    AnswerKey.FINDINGS: list(findings),
                    AnswerKey.UNKNOWN: list(unknown),
                },
            )
        ]
    )


def agent_whose_model_takes(*turns: ModelTurn, **settings) -> Agent:
    """
    :return: An agent with the three tools of the tests whose model takes those turns.
    """
    return Agent(
        role="You add numbers and weigh the cup.",
        tools=[ToolAddingNumbers(), ToolCountingItsCalls(), ToolWeighingACup()],
        client=ScriptedToolClient(turns=list(turns)),
        **settings,
    )


def last_results(agent: Agent) -> ToolResults:
    """
    :return: What the model was last told its calls returned.
    """
    return [
        message
        for message in agent.conversation.messages
        if isinstance(message, ToolResults)
    ][-1]


# %% what the model is told
class TestWhatTheModelIsTold:
    def test_the_system_prompt_states_the_role_and_every_rule_once(self):
        agent = agent_whose_model_takes()
        prompt = RenderedPrompt(text=agent.conversation.system_prompt)
        (rules,) = prompt.bodies(section=AgentPromptSection.RULES)
        assert prompt.bodies(section=AgentPromptSection.ROLE) == [agent.role]
        assert rules.splitlines() == [rule.render() for rule in agent.rules()]
        assert [rule.name for rule in agent.rules()] == list(AgentRuleName)
        assert prompt.text_outside_sections() == ""

    def test_the_model_is_offered_the_agents_tools_and_the_answer_tool(self):
        agent = agent_whose_model_takes(adding(2, 3), answering(finding(5, call=1)))
        agent.ask(question="What is two and three?")
        offered = [definition.name for definition in agent.client.tools_offered[0]]
        assert offered == [
            *(tool.definition.name for tool in agent.tools),
            GiveAnswer().definition.name,
        ]

    def test_the_question_is_the_first_thing_the_model_reads(self):
        question = "What is two and three?"
        agent = agent_whose_model_takes(adding(2, 3), answering(finding(5, call=1)))
        agent.ask(question=question)
        assert agent.client.messages_seen[0] == [UserMessage(text=question)]

    def test_a_result_is_shown_under_the_number_of_its_call(self):
        agent = agent_whose_model_takes(
            adding(2, 3), adding(5, 5), answering(finding(10, call=2))
        )
        agent.ask(question="What is two and three, and that and five?")
        shown = [call.outcome.content for call in agent.conversation.tool_calls()[:2]]
        assert shown == [
            {ToolResultKey.CALL: 1, ToolResultKey.RESULT: {AddNumbersKey.SUM: 5}},
            {ToolResultKey.CALL: 2, ToolResultKey.RESULT: {AddNumbersKey.SUM: 10}},
        ]


# %% answers
class TestAnswers:
    def test_an_answer_resting_on_a_tool_result_is_accepted(self):
        agent = agent_whose_model_takes(adding(2, 3), answering(finding(5, call=1)))
        answer = agent.ask(question="What is two and three?")
        (stated,) = answering(finding(5, call=1)).tool_requests
        (first_call, _) = agent.conversation.tool_calls()
        assert answer == AgentAnswer(
            answer=stated.arguments[AnswerKey.ANSWER],
            findings=[
                Finding(
                    statement=finding(5, call=1)[FindingKey.STATEMENT],
                    value=5,
                    call=first_call,
                    grade=None,
                )
            ],
            unknown=[],
        )

    def test_a_finding_carries_the_grade_its_tool_states_the_value_with(self):
        weighing_tool = ToolWeighingACup()
        agent = agent_whose_model_takes(
            weighing(), answering(finding(weighing_tool.mass, call=1))
        )
        (found,) = agent.ask(question="How heavy is the cup?").findings
        assert found.grade is weighing_tool.grade

    def test_what_the_tools_do_not_tell_is_answered_as_unknown(self):
        unknown = ("the colour of the cup",)
        agent = agent_whose_model_takes(answering(unknown=unknown))
        answer = agent.ask(question="What colour is the cup?")
        assert (answer.findings, answer.unknown) == ([], list(unknown))

    def test_an_accepted_answer_is_told_to_the_model(self):
        agent = agent_whose_model_takes(adding(2, 3), answering(finding(5, call=1)))
        agent.ask(question="What is two and three?")
        (told,) = last_results(agent).calls
        assert told.outcome.content == {ToolResultKey.ACCEPTED: True}
        assert not told.outcome.is_error

    def test_an_answer_is_stated_as_data_with_the_grades_of_its_findings(self):
        weighing_tool = ToolWeighingACup()
        agent = agent_whose_model_takes(
            adding(2, 3),
            weighing(),
            answering(
                finding(5, call=1),
                finding(weighing_tool.mass, call=2),
                unknown=("the colour of the cup",),
            ),
        )
        answer = agent.ask(question="What is two and three, and how heavy is the cup?")
        assert answer.to_statement() == {
            AnswerKey.ANSWER: answer.answer,
            AnswerKey.FINDINGS: [
                {
                    FindingKey.STATEMENT: finding(5, call=1)[FindingKey.STATEMENT],
                    FindingKey.VALUE: 5,
                },
                {
                    FindingKey.STATEMENT: finding(weighing_tool.mass, call=2)[
                        FindingKey.STATEMENT
                    ],
                    FindingKey.VALUE: weighing_tool.mass,
                    GradedValueKey.GRADE: weighing_tool.grade,
                },
            ],
            AnswerKey.UNKNOWN: answer.unknown,
        }


# %% refused answers
class TestRefusedAnswers:
    @pytest.mark.parametrize(
        ("refused", "rejection"),
        [
            (
                answering(finding(5, call=2)),
                FindingCitesUnknownCall(call=2, calls_made=1),
            ),
            (answering(finding(6, call=1)), FindingNotInResult(call=1, value=6)),
        ],
    )
    def test_a_finding_no_tool_result_holds_is_sent_back_once_with_why(
        self, refused: ModelTurn, rejection: Rejection
    ):
        agent = agent_whose_model_takes(
            adding(2, 3), refused, answering(finding(5, call=1))
        )
        answer = agent.ask(question="What is two and three?")
        refusals = [
            call.outcome
            for call in agent.conversation.tool_calls()
            if call.outcome.is_error
        ]
        assert [found.value for found in answer.findings] == [5]
        assert [outcome.content for outcome in refusals] == [
            {ToolErrorKey.ERROR: type(rejection).__name__, **rejection.details()}
        ]

    def test_a_finding_citing_a_failed_call_is_refused(self):
        agent = agent_whose_model_takes(
            adding(2, "three"),
            answering(finding("three", call=1)),
            max_repairs=0,
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            agent.ask(question="What is two and three?")
        assert raised.value.last_rejection == FindingCitesFailedCall(call=1)

    def test_a_truth_value_is_not_taken_for_a_number(self):
        agent = agent_whose_model_takes(
            adding(0, 1), answering(finding(True, call=1)), max_repairs=0
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            agent.ask(question="What is nothing and one?")
        assert raised.value.last_rejection == FindingNotInResult(call=1, value=True)

    def test_the_number_of_a_call_is_not_something_its_result_states(self):
        agent = agent_whose_model_takes(
            adding(2, 3), answering(finding(1, call=1)), max_repairs=0
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            agent.ask(question="What is two and three?")
        assert raised.value.last_rejection == FindingNotInResult(call=1, value=1)

    def test_an_answer_refused_after_the_repairs_allowed_ends_the_question(self):
        refused = answering(finding(6, call=1))
        agent = agent_whose_model_takes(adding(2, 3), refused, refused)
        with pytest.raises(AnswerRepairsExhausted) as raised:
            agent.ask(question="What is two and three?")
        assert raised.value.repairs == agent.max_repairs
        assert raised.value.last_rejection == FindingNotInResult(call=1, value=6)

    def test_text_in_place_of_an_answer_is_refused_naming_the_answer_tool(self):
        agent = agent_whose_model_takes(
            ModelTurn(text="It is five."), adding(2, 3), answering(finding(5, call=1))
        )
        agent.ask(question="What is two and three?")
        rejection = AnswerNotGiven(answer_tool=GiveAnswer().definition.name)
        told = agent.conversation.messages[2]
        (body,) = RenderedPrompt(text=told.text).bodies(
            section=AgentPromptSection.REJECTION
        )
        assert isinstance(told, UserMessage)
        assert json.loads(body) == {type(rejection).__name__: rejection.details()}

    def test_an_answer_given_beside_other_calls_is_refused_and_the_calls_run(self):
        (adding_request,) = adding(2, 3).tool_requests
        (answer_request,) = answering(finding(5, call=1)).tool_requests
        agent = agent_whose_model_takes(
            ModelTurn(tool_requests=[adding_request, answer_request]),
            answering(finding(5, call=1)),
        )
        answer = agent.ask(question="What is two and three?")
        rejection = AnswerGivenWithOtherCalls(answer_tool=GiveAnswer().definition.name)
        (ran, refused) = agent.conversation.messages[2].calls
        assert ran.outcome.content[ToolResultKey.RESULT] == {AddNumbersKey.SUM: 5}
        assert refused.outcome.content == {
            ToolErrorKey.ERROR: type(rejection).__name__,
            **rejection.details(),
        }
        assert [found.value for found in answer.findings] == [5]

    def test_an_answer_missing_its_shape_is_told_like_any_call_breaking_its_schema(
        self,
    ):
        misshapen = ModelTurn(
            tool_requests=[
                ToolRequest(
                    call_id="answering",
                    tool_name=GiveAnswer().definition.name,
                    arguments={AnswerKey.ANSWER: "Five."},
                )
            ]
        )
        agent = agent_whose_model_takes(
            adding(2, 3), misshapen, answering(finding(5, call=1)), max_repairs=0
        )
        answer = agent.ask(question="What is two and three?")
        (told,) = agent.conversation.messages[4].calls
        assert told.outcome.content[ToolErrorKey.ERROR] == (
            ToolErrorKind.INPUT_BREAKS_SCHEMA
        )
        assert [found.value for found in answer.findings] == [5]

    def test_a_model_that_never_answers_is_stopped_after_the_turns_allowed(self):
        agent = agent_whose_model_takes(*[adding(2, 3)] * 3, max_turns=3)
        with pytest.raises(ToolTurnsExhausted) as raised:
            agent.ask(question="What is two and three?")
        assert raised.value.turns == agent.max_turns
        assert len(agent.conversation.tool_calls()) == agent.max_turns


# %% the conversation
class TestConversation:
    def test_a_later_question_is_asked_in_the_same_conversation(self):
        agent = agent_whose_model_takes(
            adding(2, 3), answering(finding(5, call=1)), answering(finding(5, call=1))
        )
        agent.ask(question="What is two and three?")
        messages_after_first = list(agent.conversation.messages)
        second = agent.ask(question="What was that sum again?")
        assert agent.client.messages_seen[2][: len(messages_after_first)] == (
            messages_after_first
        )
        assert [found.value for found in second.findings] == [5]

    def test_a_new_conversation_remembers_nothing_of_the_last(self):
        agent = agent_whose_model_takes(
            adding(2, 3),
            answering(finding(5, call=1)),
            answering(finding(5, call=1)),
            max_repairs=0,
        )
        agent.ask(question="What is two and three?")
        agent.start_conversation()
        with pytest.raises(AnswerRepairsExhausted) as raised:
            agent.ask(question="What was that sum again?")
        assert raised.value.last_rejection == FindingCitesUnknownCall(
            call=1, calls_made=0
        )
