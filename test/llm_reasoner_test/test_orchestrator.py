"""
Tests of the orchestrator: what its model is told of a query, how it asks its sub-
agents, and how the values it gives the open slots are checked and read.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import the, variable
from krrood.entity_query_language.query.match import Match

from llm_reasoner.attribute_docstrings import AttributeDocstrings
from llm_reasoner.agent import (
    AgentAnswer,
    AgentPromptSection,
    AgentRuleName,
    AnswerKey,
    Finding,
    FindingKey,
    FindingNotInResult,
    ToolResultKey,
)
from llm_reasoner.clients.conversation import ModelTurn, UserMessage
from llm_reasoner.exceptions import AnswerRepairsExhausted, OpenSlotsUnresolved
from llm_reasoner.orchestrator import (
    CitedAnswer,
    DescriptionValuesRejected,
    Orchestrator,
    OrchestratorAnswerKey,
    OrchestratorFile,
    OrchestratorRuleName,
    ProposalGivenTwice,
    ProposalJudgedNotToWork,
    SlotAnsweredTwice,
    SlotFindingKey,
    TooManyProposals,
)
from llm_reasoner.rejection import Rejection
from llm_reasoner.resolver.context import Task
from llm_reasoner.resolver.prompt_format import (
    AcceptedType,
    AcceptKey,
    CandidateReference,
    PromptSection,
    SlotKey,
)
from llm_reasoner.resolver.rejections import (
    MissingSlotInResponse,
    SlotValueRejected,
    UnknownSlotInResponse,
)
from llm_reasoner.resolver.slot_values import SlotValueProblem
from llm_reasoner.subagents import SubAgentInputKey, TriedValues
from llm_reasoner.tools import ToolCall, ToolDefinition, ToolOutcome, ToolRequest

from .orchestrator_mimics import (
    HoldForceCheck,
    HoldProblem,
    PlaceProblem,
    SubAgentAddingCandidates,
    SubAgentHavingTriedValues,
    SubAgentCarryingKnowledge,
    SubAgentCheckingHolds,
    SubAgentOverGivenBodies,
    SubAgentStatingPlaces,
)
from .prompt_sections import RenderedPrompt
from llm_reasoner.resolver.prompts import PromptBuilder
from llm_reasoner.resolver.reflection import SlotReflector
from .resolver_mimics import (
    ActionDocumentedInParagraphs,
    ActionHoldingABody,
    ActionInheritingItsPlan,
    ActionPassingAPlace,
    ActionToAPlace,
    ActionWithADefaultChoice,
    ActionWithBodyAndValueSlots,
    CandidateBody,
    HoldOnABody,
    Place,
    Side,
)
from .resolver_queries import (
    declared_field,
    defaulted_slots,
    reflected,
    slot_path,
    tilt_query,
)
from .scripted_client import ScriptedToolClient
from .test_agent import answering, finding, weighing
from .tool_mimics import (
    PlaceKey,
    ToolDefinitionFile,
    ToolLocatingAPlace,
    ToolWeighingACup,
)


# %% the slots of the queries resolved
def source_path() -> str:
    """
    :return: The path of the slot of a tilting action asking for a body.
    """
    return slot_path(ActionWithBodyAndValueSlots, "source")


def angle_path() -> str:
    """
    :return: The path of the slot of a tilting action asking for an angle.
    """
    return slot_path(ActionWithBodyAndValueSlots, "angle")


def query_for_a_body(*candidates: CandidateBody) -> Match:
    """
    :return: A query whose one open slot asks for a body among the candidates.
    """
    return the(ActionInheritingItsPlan)(
        source=variable(CandidateBody, list(candidates))
    )


# %% scripted turns
def listing() -> ModelTurn:
    """
    :return: A turn in which a sub-agent's model lists the bodies.
    """
    name = ToolDefinition.from_file(path=ToolDefinitionFile.LIST_BODIES.path).name
    return ModelTurn(
        tool_requests=[ToolRequest(call_id="listing", tool_name=name, arguments={})]
    )


def asking(
    subagent: SubAgentOverGivenBodies, question: str = "What is there?"
) -> ModelTurn:
    """
    :return: A turn in which the orchestrator's model asks the sub-agent the question.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="asking",
                tool_name=subagent.definition.name,
                arguments={SubAgentInputKey.QUESTION: question},
            )
        ]
    )


def slot_finding(slot: str, value: object, call: int = 1) -> dict:
    """
    :return: A finding giving the slot the value from the answer of the call.
    """
    return {SlotFindingKey.SLOT: slot, **finding(value, call=call)}


def proposing(*proposals: tuple[dict, ...], unknown: tuple[str, ...] = ()) -> ModelTurn:
    """
    :return: A turn in which the orchestrator's model proposes those values of the
        slots, best first, and leaves those listed unknown.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="proposing",
                tool_name=Orchestrator.answer_tool.definition.name,
                arguments={
                    AnswerKey.ANSWER: "This is what the sub-agents found.",
                    OrchestratorAnswerKey.PROPOSALS: [
                        {AnswerKey.FINDINGS: list(proposal)} for proposal in proposals
                    ],
                    AnswerKey.UNKNOWN: list(unknown),
                },
            )
        ]
    )


def giving(*slot_findings: dict, unknown: tuple[str, ...] = ()) -> ModelTurn:
    """
    :return: A turn in which the orchestrator's model proposes one set of values, those
        slots given those values, or none when it gives none, and leaves those listed
        unknown.
    """
    return proposing(
        *([slot_findings] if slot_findings else []),
        unknown=unknown,
    )


# %% an orchestrator over one sub-agent
def orchestrator_over(*bodies: CandidateBody, **settings) -> Orchestrator:
    """
    :return: An orchestrator whose one sub-agent knows those bodies, both with models
        that have no turns yet.
    """
    return Orchestrator(
        subagents=[SubAgentOverGivenBodies(bodies=list(bodies))],
        client=ScriptedToolClient(),
        **settings,
    )


def resolved(
    orchestrator: Orchestrator,
    query: Match,
    subagent_turns: list[ModelTurn],
    orchestrator_turns: list[ModelTurn],
    request: str = "Resolve the action.",
    task: Task | None = None,
) -> list[dict]:
    """
    :return: What the orchestrator resolves the query to when its model and its
        sub-agent's take those turns, told the task when one is given.
    """
    (subagent,) = orchestrator.subagents
    subagent.client.turns.extend(subagent_turns)
    orchestrator.client.turns.extend(orchestrator_turns)
    reflector = SlotReflector(stated_types=orchestrator.stated_types)
    return orchestrator.slot_assignments(
        request=request,
        slots=[
            *reflector.reflect(expression=query),
            *reflector.defaulted_slots(expression=query),
        ],
        task=task,
    )


def handle_of(orchestrator: Orchestrator, body: CandidateBody) -> str:
    """
    :return: The handle the orchestrator's sub-agent names the body by.
    """
    (subagent,) = orchestrator.subagents
    return subagent.handles.handle_of(individual=body)


def last_rejection_of(
    orchestrator: Orchestrator,
    query: Match,
    subagent_turns: list[ModelTurn],
    orchestrator_turns: list[ModelTurn],
) -> Rejection:
    """
    :return: Why the answer of the orchestrator's model was refused the last time.
    """
    with pytest.raises(AnswerRepairsExhausted) as raised:
        resolved(orchestrator, query, subagent_turns, orchestrator_turns)
    return raised.value.last_rejection


# %% what the model is told
class TestWhatTheModelIsTold:
    def test_its_role_is_the_one_its_file_states(self, jug):
        prompt = RenderedPrompt(text=orchestrator_over(jug).conversation.system_prompt)
        assert prompt.bodies(section=AgentPromptSection.ROLE) == [
            OrchestratorFile.ROLE.read_text().strip()
        ]

    def test_it_answers_by_every_agents_rules_and_then_its_own(self, jug):
        orchestrator = orchestrator_over(jug)
        assert [rule.name for rule in orchestrator.rules()] == [
            *AgentRuleName,
            *OrchestratorRuleName,
        ]

    def test_its_tools_are_its_subagents_and_the_tool_giving_slot_values(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        path = slot_path(ActionInheritingItsPlan, "source")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query_for_a_body(jug), [], [giving(unknown=(path,))])
        assert [tool.name for tool in orchestrator.client.tools_offered[0]] == [
            subagent.definition.name,
            Orchestrator.answer_tool.definition.name,
        ]

    def test_it_is_told_the_request_and_the_open_slots_but_no_candidate(self, jug):
        orchestrator = orchestrator_over(jug)
        request = "Tilt a body."
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
                request=request,
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        source, angle = asked.data(section=PromptSection.SLOTS)
        assert asked.bodies(section=PromptSection.REQUEST) == [request]
        assert source == {
            SlotKey.PATH: source_path(),
            SlotKey.TYPE: CandidateBody.__name__,
            SlotKey.MEANING: source[SlotKey.MEANING],
            SlotKey.ACCEPTS: [
                {
                    AcceptKey.TYPE: AcceptedType.STRING,
                    AcceptKey.HOLDS: CandidateReference.HANDLE,
                }
            ],
        }
        assert angle[SlotKey.ACCEPTS] == [{AcceptKey.TYPE: AcceptedType.NUMBER}]
        assert angle[SlotKey.DEFAULT] == (
            declared_field(ActionWithBodyAndValueSlots, "angle").default
        )
        assert asked.bodies(section=PromptSection.GIVEN) == []

    def test_the_task_the_action_serves_is_told_when_one_is_given(self, jug):
        orchestrator = orchestrator_over(jug)
        task = Task(goal="Empty the jug into the pot.", constraints="Spill nothing.")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
                task=task,
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.bodies(section=PromptSection.TASK) == [task.block().body]

    def test_no_task_is_told_when_none_is_given(self, jug):
        orchestrator = orchestrator_over(jug)
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.bodies(section=PromptSection.TASK) == []

    def test_an_individual_a_condition_names_is_told_by_its_handle(self, jug, pot):
        orchestrator = orchestrator_over(jug)
        reflector = SlotReflector(stated_types=orchestrator.stated_types)
        orchestrator.client.turns.append(giving(unknown=(source_path(), angle_path())))
        with pytest.raises(OpenSlotsUnresolved):
            orchestrator.slot_assignments(
                request="Resolve the action.",
                slots=reflector.reflect(expression=tilt_query(jug)),
                individuals_named_in_conditions=[jug, pot],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.data(section=PromptSection.NAMED_IN_CONDITIONS) == [
            handle_of(orchestrator, jug)
        ]

    def test_its_subagents_are_told_the_handles_the_request_fixes(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot)
        (subagent,) = orchestrator.subagents
        reflector = SlotReflector(stated_types=orchestrator.stated_types)
        orchestrator.client.turns.append(giving(unknown=(angle_path(),)))
        query = the(ActionWithBodyAndValueSlots)(source=jug, angle=...)
        with pytest.raises(OpenSlotsUnresolved):
            orchestrator.slot_assignments(
                request="Resolve the action.",
                slots=reflector.reflect(expression=query),
                individuals_named_in_conditions=[pot],
            )
        assert subagent.handles_request_fixes == [
            handle_of(orchestrator, jug),
            handle_of(orchestrator, pot),
        ]

    def test_its_subagents_are_told_the_trials_the_task_says_a_query_is_worth(
        self, jug
    ):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
                task=Task(goal="Empty the jug into the pot.", trials_worth=4),
            )
        assert subagent.trials_worth_of_request == 4

    def test_a_resolution_answers_the_slots_left_open_without_raising(self, jug):
        orchestrator = orchestrator_over(jug)
        reflector = SlotReflector(stated_types=orchestrator.stated_types)
        orchestrator.client.turns.append(giving(unknown=(source_path(), angle_path())))

        resolution = orchestrator.resolve(
            request="Resolve the action.",
            slots=reflector.reflect(expression=tilt_query(jug)),
        )

        assert resolution.slots_left_open == [source_path(), angle_path()]
        assert resolution.assignments == []
        assert orchestrator.resolutions == []

    def test_a_query_naming_no_individual_has_no_block_of_named_ones(self, jug):
        orchestrator = orchestrator_over(jug)
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.bodies(section=PromptSection.NAMED_IN_CONDITIONS) == []

    def test_a_given_individual_is_named_by_the_handle_of_the_subagent_holding_it(
        self, jug
    ):
        orchestrator = orchestrator_over(jug)
        query = the(ActionWithBodyAndValueSlots)(source=jug, angle=...)
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(angle_path(),))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.data(section=PromptSection.GIVEN) == [
            {SlotKey.PATH: source_path(), SlotKey.VALUE: handle_of(orchestrator, jug)}
        ]

    def test_a_given_individual_no_subagent_holds_is_named_by_its_kind(self, jug, pot):
        orchestrator = orchestrator_over(jug)
        query = the(ActionWithBodyAndValueSlots)(source=pot, angle=...)
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(angle_path(),))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.data(section=PromptSection.GIVEN) == [
            {SlotKey.PATH: source_path(), SlotKey.TYPE: CandidateBody.__name__}
        ]


def test_a_given_value_a_subagent_states_is_told_as_it_states_it(jug):
    subagent = SubAgentStatingPlaces(bodies=[jug])
    orchestrator = Orchestrator(subagents=[subagent], client=ScriptedToolClient())
    place = Place(x=1.2, y=2.3)
    speed = slot_path(ActionToAPlace, "speed")
    with pytest.raises(OpenSlotsUnresolved):
        resolved(
            orchestrator,
            the(ActionToAPlace)(destination=place, speed=...),
            [],
            [giving(unknown=(speed,))],
        )
    asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
    assert asked.data(section=PromptSection.GIVEN) == [
        {
            SlotKey.PATH: slot_path(ActionToAPlace, "destination"),
            SlotKey.VALUE: subagent.statement_form.state_value(value=place),
        }
    ]


def test_a_given_value_no_subagent_states_is_told_by_its_kind(jug):
    orchestrator = orchestrator_over(jug)
    speed = slot_path(ActionToAPlace, "speed")
    with pytest.raises(OpenSlotsUnresolved):
        resolved(
            orchestrator,
            the(ActionToAPlace)(destination=Place(x=1.2, y=2.3), speed=...),
            [],
            [giving(unknown=(speed,))],
        )
    asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
    assert asked.data(section=PromptSection.GIVEN) == [
        {
            SlotKey.PATH: slot_path(ActionToAPlace, "destination"),
            SlotKey.TYPE: Place.__name__,
        }
    ]


# %% what the model is told of the fields left to their defaults
class TestDefaultsTold:
    def test_the_fields_left_to_their_defaults_are_told_with_their_defaults(self, jug):
        orchestrator = orchestrator_over(jug)
        query = the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        source = slot_path(ActionWithADefaultChoice, "source")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(source,))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert [
            (entry[SlotKey.PATH], entry[SlotKey.DEFAULT])
            for entry in asked.data(section=PromptSection.DEFAULTS)
        ] == [
            (
                slot_path(ActionWithADefaultChoice, "side"),
                PromptBuilder.answer_form(value=Side.RIGHT),
            ),
            (slot_path(ActionWithADefaultChoice, "depth"), None),
        ]

    def test_a_default_is_told_by_its_path_type_meaning_and_default_only(self, jug):
        orchestrator = orchestrator_over(jug)
        query = the(ActionWithADefaultChoice)(
            source=variable(CandidateBody, [jug]), side=Side.LEFT
        )
        source = slot_path(ActionWithADefaultChoice, "source")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(source,))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        (depth,) = asked.data(section=PromptSection.DEFAULTS)
        assert depth == {
            SlotKey.PATH: slot_path(ActionWithADefaultChoice, "depth"),
            SlotKey.TYPE: float.__name__,
            SlotKey.MEANING: AttributeDocstrings(
                described_class=ActionWithADefaultChoice
            ).by_attribute_name()["depth"],
            SlotKey.DEFAULT: None,
        }

    def test_an_unstatable_default_is_told_among_the_fixed_fields(self, jug):
        orchestrator = orchestrator_over(jug)
        query = the(ActionWithADefaultChoice)(source=variable(CandidateBody, [jug]))
        source = slot_path(ActionWithADefaultChoice, "source")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(source,))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        (support,) = asked.data(section=PromptSection.FIXED)
        assert support == {
            SlotKey.PATH: slot_path(ActionWithADefaultChoice, "support"),
            SlotKey.TYPE: CandidateBody.__name__,
            SlotKey.MEANING: AttributeDocstrings(
                described_class=ActionWithADefaultChoice
            ).by_attribute_name()["support"],
            SlotKey.DEFAULT: None,
        }

    def test_an_inherited_field_is_told_among_the_fixed_fields(self, jug):
        orchestrator = orchestrator_over(jug)
        query = the(ActionDocumentedInParagraphs)(tilt=...)
        tilt = slot_path(ActionDocumentedInParagraphs, "tilt")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(orchestrator, query, [], [giving(unknown=(tilt,))])
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        (speed_limit,) = asked.data(section=PromptSection.FIXED)
        assert (
            asked.bodies(section=PromptSection.DEFAULTS),
            speed_limit,
        ) == (
            [],
            {
                SlotKey.PATH: slot_path(ActionDocumentedInParagraphs, "speed_limit"),
                SlotKey.TYPE: speed_limit[SlotKey.TYPE],
                SlotKey.MEANING: speed_limit[SlotKey.MEANING],
                SlotKey.DEFAULT: None,
            },
        )

    def test_a_query_naming_every_field_is_told_no_defaults(self, jug):
        orchestrator = orchestrator_over(jug)
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                tilt_query(jug),
                [],
                [giving(unknown=(source_path(), angle_path()))],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert (
            asked.bodies(section=PromptSection.DEFAULTS),
            asked.bodies(section=PromptSection.FIXED),
        ) == ([], [])


# %% asking sub-agents
class TestAskingSubAgents:
    def test_a_subagent_asked_as_a_tool_answers_with_its_findings_as_data(self, jug):
        subagent = SubAgentOverGivenBodies(bodies=[jug])
        handle = subagent.handles.handle_of(individual=jug)
        (stated,) = answering(finding(handle, call=1)).tool_requests
        subagent.client.turns.extend([listing(), answering(finding(handle, call=1))])
        outcome = subagent.run(arguments={SubAgentInputKey.QUESTION: "What is there?"})
        assert outcome == ToolOutcome(
            content={
                AnswerKey.ANSWER: stated.arguments[AnswerKey.ANSWER],
                AnswerKey.FINDINGS: [
                    {
                        FindingKey.STATEMENT: finding(handle, call=1)[
                            FindingKey.STATEMENT
                        ],
                        FindingKey.VALUE: handle,
                    }
                ],
                AnswerKey.UNKNOWN: [],
            }
        )

    def test_the_subagent_is_asked_the_question_in_the_models_words(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        question = "Which bodies are there?"
        resolved(
            orchestrator,
            query_for_a_body(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent, question),
                giving(
                    slot_finding(slot_path(ActionInheritingItsPlan, "source"), handle)
                ),
            ],
        )
        assert subagent.conversation.messages[0] == UserMessage(text=question)

    def test_an_answer_states_only_the_values_of_its_findings(self):
        weighing_tool = ToolWeighingACup()
        (request,) = weighing().tool_requests
        answer = AgentAnswer(
            answer="The cup weighs a quarter of a kilogram.",
            findings=[
                Finding(
                    statement="the mass of the cup",
                    value=weighing_tool.mass,
                    call=ToolCall(request=request, outcome=ToolOutcome(content={})),
                    grade=weighing_tool.grade,
                )
            ],
            unknown=["the colour of the cup"],
        )
        cited = CitedAnswer(
            call=ToolCall(
                request=request,
                outcome=ToolOutcome(
                    content={
                        ToolResultKey.CALL: 1,
                        ToolResultKey.RESULT: answer.to_statement(),
                    }
                ),
            )
        )
        assert cited.states(value=weighing_tool.mass)
        assert cited.grade_of(value=weighing_tool.mass) is weighing_tool.grade
        assert not cited.states(value=answer.answer)
        assert not cited.states(value=answer.unknown[0])
        assert not cited.states(value=answer.findings[0].statement)


# %% resolving
class TestResolution:
    def test_a_slot_is_given_the_individual_a_subagents_handle_names(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        path = slot_path(ActionInheritingItsPlan, "source")
        assignments = resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            [listing(), answering(finding(handle, call=1))],
            [asking(subagent), giving(slot_finding(path, handle))],
        )
        assert assignments == [{path: jug}]

    def test_a_resolution_is_recorded_with_what_the_subagents_worked_out(
        self, jug, pot
    ):
        worked_out = object()
        orchestrator = Orchestrator(
            subagents=[
                SubAgentCarryingKnowledge(bodies=[jug, pot], worked_out=[worked_out])
            ],
            client=ScriptedToolClient(),
        )
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        path = slot_path(ActionInheritingItsPlan, "source")
        request = "Pour from the jug."
        given = giving(slot_finding(path, handle))

        assignments = resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            [listing(), answering(finding(handle, call=1))],
            [asking(subagent), given],
            request=request,
        )

        (resolution,) = orchestrator.resolutions
        assert resolution.request == request
        assert resolution.assignments == assignments
        assert resolution.carried_knowledge == [worked_out]
        (stated,) = given.tool_requests
        assert resolution.explanation == stated.arguments[AnswerKey.ANSWER]

    def test_a_subagent_carries_nothing_along_unless_it_says_so(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        path = slot_path(ActionInheritingItsPlan, "source")

        resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            [listing(), answering(finding(handle, call=1))],
            [asking(subagent), giving(slot_finding(path, handle))],
        )

        (resolution,) = orchestrator.resolutions
        assert resolution.carried_knowledge == []

    def test_a_slot_asking_for_a_value_is_given_a_value_a_subagent_found(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        mass = ToolWeighingACup().mass
        assignments = resolved(
            orchestrator,
            tilt_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                giving(
                    slot_finding(source_path(), handle),
                    slot_finding(angle_path(), mass),
                ),
            ],
        )
        assert assignments == [{source_path(): jug, angle_path(): mass}]

    def test_a_slot_no_subagent_gives_a_value_for_is_left_open(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        turn = giving(slot_finding(source_path(), handle), unknown=(angle_path(),))
        with pytest.raises(OpenSlotsUnresolved) as raised:
            resolved(
                orchestrator,
                tilt_query(jug),
                [listing(), answering(finding(handle, call=1))],
                [asking(subagent), turn],
            )
        (stated,) = turn.tool_requests
        assert raised.value.slot_paths == [angle_path()]
        assert raised.value.explanation == stated.arguments[AnswerKey.ANSWER]
        assert raised.value.subagent_names == [subagent.name]

    def test_every_resolution_starts_new_conversations_and_keeps_the_handles(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        path = slot_path(ActionInheritingItsPlan, "source")
        questions = ["What is there?", "What is there now?"]
        resolutions = [
            resolved(
                orchestrator,
                query_for_a_body(jug),
                [listing(), answering(finding(handle, call=1))],
                [asking(subagent, question), giving(slot_finding(path, handle))],
            )
            for question in questions
        ]
        assert resolutions == [[{path: jug}]] * 2
        assert subagent.conversation.messages[0] == UserMessage(text=questions[1])
        assert len(orchestrator.conversation.tool_calls()) == 2


# %% several proposals
def proposals_of_both(
    orchestrator: Orchestrator, first: CandidateBody, second: CandidateBody
) -> tuple[list[ModelTurn], ModelTurn]:
    """
    :return: The turns of the orchestrator's sub-agent finding both bodies, and the
        orchestrator's turn asking it.
    """
    (subagent,) = orchestrator.subagents
    found = answering(
        finding(handle_of(orchestrator, first), call=1),
        finding(handle_of(orchestrator, second), call=1),
    )
    return [listing(), found], asking(subagent)


class TestProposals:
    def test_each_proposal_is_an_assignment_in_the_order_given(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot)
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        assignments = resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [
                asked,
                proposing(
                    (slot_finding(path, handle_of(orchestrator, pot)),),
                    (slot_finding(path, handle_of(orchestrator, jug)),),
                ),
            ],
        )
        assert assignments == [{path: pot}, {path: jug}]

    def test_more_proposals_than_the_limit_are_refused(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot, proposal_limit=1, max_repairs=0)
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        refused = last_rejection_of(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [
                asked,
                proposing(
                    (slot_finding(path, handle_of(orchestrator, pot)),),
                    (slot_finding(path, handle_of(orchestrator, jug)),),
                ),
            ],
        )
        assert refused == TooManyProposals(proposal_limit=1, proposal_count=2)

    def test_a_proposal_given_twice_is_refused(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot, max_repairs=0)
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        same = (slot_finding(path, handle_of(orchestrator, jug)),)
        refused = last_rejection_of(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [asked, proposing(same, same)],
        )
        assert refused == ProposalGivenTwice(proposal_number=2)

    def test_a_proposal_leaving_an_open_slot_out_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        mass = ToolWeighingACup().mass
        refused = last_rejection_of(
            orchestrator,
            tilt_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                proposing(
                    (
                        slot_finding(source_path(), handle),
                        slot_finding(angle_path(), mass),
                    ),
                    (slot_finding(source_path(), handle),),
                ),
            ],
        )
        assert refused == MissingSlotInResponse(slot_path=angle_path())


# %% candidates a sub-agent added while the query was resolved
class TestCandidatesAdded:
    def test_a_slot_takes_an_individual_a_subagent_added_to_its_candidates(
        self, jug, pot
    ):
        orchestrator = Orchestrator(
            subagents=[SubAgentAddingCandidates(bodies=[jug, pot], added_bodies=[pot])],
            client=ScriptedToolClient(),
        )
        (subagent,) = orchestrator.subagents
        pot_handle = handle_of(orchestrator, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        assignments = resolved(
            orchestrator,
            query_for_a_body(jug),
            [listing(), answering(finding(pot_handle, call=1))],
            [asking(subagent), giving(slot_finding(path, pot_handle))],
        )
        assert assignments == [{path: pot}]

    def test_an_individual_no_subagent_added_stays_refused(self, jug, pot):
        orchestrator = Orchestrator(
            subagents=[SubAgentAddingCandidates(bodies=[jug, pot], added_bodies=[])],
            client=ScriptedToolClient(),
            max_repairs=0,
        )
        (subagent,) = orchestrator.subagents
        pot_handle = handle_of(orchestrator, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        rejection = last_rejection_of(
            orchestrator,
            query_for_a_body(jug),
            [listing(), answering(finding(pot_handle, call=1))],
            [asking(subagent), giving(slot_finding(path, pot_handle))],
        )
        assert rejection == SlotValueRejected(
            slot_path=path, value=pot_handle, reason=SlotValueProblem.NOT_A_CANDIDATE
        )


# %% refused values
class TestRefusedValues:
    def test_a_value_that_is_no_finding_of_the_subagent_is_refused(self, jug, pot):
        orchestrator = orchestrator_over(jug, pot, max_repairs=0)
        (subagent,) = orchestrator.subagents
        jug_handle, pot_handle = (handle_of(orchestrator, body) for body in (jug, pot))
        path = slot_path(ActionInheritingItsPlan, "source")
        rejection = last_rejection_of(
            orchestrator,
            query_for_a_body(jug, pot),
            [listing(), answering(finding(jug_handle, call=1))],
            [asking(subagent), giving(slot_finding(path, pot_handle))],
        )
        assert rejection == FindingNotInResult(call=1, value=pot_handle)

    def test_an_individual_the_query_does_not_let_the_slot_take_is_refused(
        self, jug, pot
    ):
        orchestrator = orchestrator_over(jug, pot, max_repairs=0)
        (subagent,) = orchestrator.subagents
        pot_handle = handle_of(orchestrator, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        rejection = last_rejection_of(
            orchestrator,
            query_for_a_body(jug),
            [listing(), answering(finding(pot_handle, call=1))],
            [asking(subagent), giving(slot_finding(path, pot_handle))],
        )
        assert rejection == SlotValueRejected(
            slot_path=path, value=pot_handle, reason=SlotValueProblem.NOT_A_CANDIDATE
        )

    def test_a_value_of_another_type_than_the_slots_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        rejection = last_rejection_of(
            orchestrator,
            tilt_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(source_path(), handle),
                    slot_finding(angle_path(), handle),
                ),
            ],
        )
        assert rejection == SlotValueRejected(
            slot_path=angle_path(),
            value=handle,
            reason=SlotValueProblem.NOT_OF_THE_SLOTS_TYPE,
        )

    @pytest.mark.parametrize(
        ("slots_filled", "slots_unknown", "rejection"),
        [
            ([source_path()], [], MissingSlotInResponse(slot_path=angle_path())),
            (
                [source_path()],
                [source_path(), angle_path()],
                SlotAnsweredTwice(slot_path=source_path()),
            ),
            (
                [source_path()],
                [angle_path(), "Action.speed"],
                UnknownSlotInResponse(
                    slot_path="Action.speed",
                    known_paths=[source_path(), angle_path()],
                ),
            ),
        ],
    )
    def test_every_open_slot_is_to_be_accounted_for_exactly_once(
        self,
        jug,
        slots_filled: list[str],
        slots_unknown: list[str],
        rejection: Rejection,
    ):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        refused = last_rejection_of(
            orchestrator,
            tilt_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent),
                giving(
                    *(slot_finding(path, handle) for path in slots_filled),
                    unknown=tuple(slots_unknown),
                ),
            ],
        )
        assert refused == rejection


# %% defaults replaced by findings
def choice_query(*candidates: CandidateBody) -> Match:
    """
    :return: A query whose one open slot asks for a body, its side and depth left to
        their defaults.
    """
    return the(ActionWithADefaultChoice)(
        source=variable(CandidateBody, list(candidates))
    )


def choice_path(attribute_name: str) -> str:
    """
    :return: The path of a field of the action working on one side of a body.
    """
    return slot_path(ActionWithADefaultChoice, attribute_name)


class TestDefaultsReplaced:
    def test_a_default_is_replaced_by_a_value_a_subagent_found(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        mass = ToolWeighingACup().mass
        assignments = resolved(
            orchestrator,
            choice_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                giving(
                    slot_finding(choice_path("source"), handle),
                    slot_finding(choice_path("depth"), mass),
                ),
            ],
        )
        assert assignments == [{choice_path("source"): jug, choice_path("depth"): mass}]

    def test_a_default_the_answer_leaves_out_keeps_its_default(self, jug):
        orchestrator = orchestrator_over(jug)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        assignments = resolved(
            orchestrator,
            choice_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [asking(subagent), giving(slot_finding(choice_path("source"), handle))],
        )
        assert assignments == [{choice_path("source"): jug}]

    def test_a_default_given_a_value_of_another_type_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        rejection = last_rejection_of(
            orchestrator,
            choice_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(choice_path("source"), handle),
                    slot_finding(choice_path("depth"), handle),
                ),
            ],
        )
        assert rejection == SlotValueRejected(
            slot_path=choice_path("depth"),
            value=handle,
            reason=SlotValueProblem.NOT_OF_THE_SLOTS_TYPE,
        )

    def test_a_default_listed_as_unknown_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        rejection = last_rejection_of(
            orchestrator,
            choice_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(choice_path("source"), handle),
                    unknown=(choice_path("depth"),),
                ),
            ],
        )
        assert rejection == UnknownSlotInResponse(
            slot_path=choice_path("depth"), known_paths=[choice_path("source")]
        )

    def test_a_default_given_twice_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        mass = ToolWeighingACup().mass
        rejection = last_rejection_of(
            orchestrator,
            choice_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                giving(
                    slot_finding(choice_path("source"), handle),
                    slot_finding(choice_path("depth"), mass),
                    slot_finding(choice_path("depth"), mass),
                ),
            ],
        )
        assert rejection == SlotAnsweredTwice(slot_path=choice_path("depth"))

    def test_an_unstatable_default_given_a_value_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        support = choice_path("support")
        rejection = last_rejection_of(
            orchestrator,
            choice_query(jug),
            [listing(), answering(finding(handle, call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(choice_path("source"), handle),
                    slot_finding(support, handle),
                ),
            ],
        )
        assert rejection == UnknownSlotInResponse(
            slot_path=support,
            known_paths=[
                choice_path("source"),
                choice_path("side"),
                choice_path("depth"),
            ],
        )

    def test_an_inherited_field_given_a_value_is_refused(self, jug):
        orchestrator = orchestrator_over(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        mass = ToolWeighingACup().mass
        tilt = slot_path(ActionDocumentedInParagraphs, "tilt")
        speed_limit = slot_path(ActionDocumentedInParagraphs, "speed_limit")
        rejection = last_rejection_of(
            orchestrator,
            the(ActionDocumentedInParagraphs)(tilt=...),
            [weighing(), answering(finding(mass, call=1))],
            [
                asking(subagent),
                giving(slot_finding(tilt, mass), slot_finding(speed_limit, mass)),
            ],
        )
        assert rejection == UnknownSlotInResponse(
            slot_path=speed_limit, known_paths=[tilt]
        )


# %% values a sub-agent states in a form of its own
def locating() -> ModelTurn:
    """
    :return: A turn in which a sub-agent's model locates the place.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="locating",
                tool_name=ToolLocatingAPlace().definition.name,
                arguments={},
            )
        ]
    )


def located_place() -> dict:
    """
    :return: The place the locating tool answers, as it states it.
    """
    place = ToolLocatingAPlace()
    return {PlaceKey.X: place.x, PlaceKey.Y: place.y}


def orchestrator_stating_places(jug: CandidateBody, **settings) -> Orchestrator:
    """
    :return: An orchestrator whose one sub-agent states places, both with models that
        have no turns yet.
    """
    return Orchestrator(
        subagents=[SubAgentStatingPlaces(bodies=[jug])],
        client=ScriptedToolClient(),
        **settings,
    )


class TestStatedValues:
    def test_the_types_stated_are_those_the_subagents_state(self, jug):
        assert orchestrator_stating_places(jug).stated_types == (Place,)

    def test_a_stated_slot_is_told_to_take_an_object_in_its_types_form(self, jug):
        orchestrator = orchestrator_stating_places(jug)
        path = slot_path(ActionToAPlace, "destination")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                the(ActionToAPlace)(destination=...),
                [],
                [giving(unknown=(path,))],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.slot_entry(path=path)[SlotKey.ACCEPTS] == [
            {AcceptKey.TYPE: AcceptedType.OBJECT, AcceptKey.FORM: Place.__name__}
        ]

    def test_a_stated_slot_is_given_what_the_citing_subagent_reads(self, jug):
        orchestrator = orchestrator_stating_places(jug)
        (subagent,) = orchestrator.subagents
        path = slot_path(ActionToAPlace, "destination")
        ((place,),) = (
            assignment.values()
            for assignment in resolved(
                orchestrator,
                the(ActionToAPlace)(destination=...),
                [locating(), answering(finding(located_place(), call=1))],
                [asking(subagent), giving(slot_finding(path, located_place()))],
            )
        )
        assert subagent.statement_form.state_value(value=place) == located_place()

    def test_a_slot_choosing_among_values_of_a_stated_type_takes_a_handle(self):
        near, far = Place(x=1.0, y=0.0), Place(x=4.0, y=0.0)
        orchestrator = Orchestrator(
            subagents=[SubAgentStatingPlaces(bodies=[near, far])],
            client=ScriptedToolClient(),
        )
        path = slot_path(ActionToAPlace, "destination")
        with pytest.raises(OpenSlotsUnresolved):
            resolved(
                orchestrator,
                the(ActionToAPlace)(destination=variable(Place, [near, far])),
                [],
                [giving(unknown=(path,))],
            )
        asked = RenderedPrompt(text=orchestrator.conversation.messages[0].text)
        assert asked.slot_entry(path=path)[SlotKey.ACCEPTS] == [
            {
                AcceptKey.TYPE: AcceptedType.STRING,
                AcceptKey.HOLDS: CandidateReference.HANDLE,
            }
        ]

    def test_a_slot_choosing_among_values_of_a_stated_type_is_given_the_one_named(
        self,
    ):
        near, far = Place(x=1.0, y=0.0), Place(x=4.0, y=0.0)
        orchestrator = Orchestrator(
            subagents=[SubAgentStatingPlaces(bodies=[near, far])],
            client=ScriptedToolClient(),
        )
        (subagent,) = orchestrator.subagents
        handle = subagent.handles.handle_of(individual=far)
        path = slot_path(ActionToAPlace, "destination")
        (assignment,) = resolved(
            orchestrator,
            the(ActionToAPlace)(destination=variable(Place, [near, far])),
            [listing(), answering(finding(handle, call=1))],
            [asking(subagent), giving(slot_finding(path, handle))],
        )
        assert assignment[path] is far

    def test_a_stated_default_is_replaced_by_what_the_citing_subagent_reads(self, jug):
        orchestrator = orchestrator_stating_places(jug)
        (subagent,) = orchestrator.subagents
        destination = slot_path(ActionPassingAPlace, "destination")
        waypoint = slot_path(ActionPassingAPlace, "waypoint")
        (assignment,) = resolved(
            orchestrator,
            the(ActionPassingAPlace)(destination=...),
            [locating(), answering(finding(located_place(), call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(destination, located_place()),
                    slot_finding(waypoint, located_place()),
                ),
            ],
        )
        assert (
            subagent.statement_form.state_value(value=assignment[waypoint])
            == located_place()
        )

    def test_a_statement_the_citing_subagent_cannot_read_is_refused(self, jug):
        orchestrator = orchestrator_stating_places(jug, max_repairs=0)
        (subagent,) = orchestrator.subagents
        path = slot_path(ActionToAPlace, "destination")
        mass = ToolWeighingACup().mass
        rejection = last_rejection_of(
            orchestrator,
            the(ActionToAPlace)(destination=...),
            [weighing(), answering(finding(mass, call=1))],
            [asking(subagent), giving(slot_finding(path, mass))],
        )
        assert rejection == SlotValueRejected(
            slot_path=path, value=mass, reason=PlaceProblem.NOT_A_PLACE
        )

    def test_a_statement_of_a_subagent_stating_no_such_type_is_refused(self, jug):
        orchestrator = Orchestrator(
            subagents=[SubAgentOverGivenBodies(bodies=[jug])],
            client=ScriptedToolClient(),
            max_repairs=0,
        )
        (subagent,) = orchestrator.subagents
        path = slot_path(ActionToAPlace, "destination")
        mass = ToolWeighingACup().mass
        query = the(ActionToAPlace)(destination=...)
        subagent.client.turns.extend([weighing(), answering(finding(mass, call=1))])
        orchestrator.client.turns.extend(
            [asking(subagent), giving(slot_finding(path, mass))]
        )
        (destination,) = SlotReflector(stated_types=(Place,)).reflect(expression=query)
        with pytest.raises(AnswerRepairsExhausted) as raised:
            orchestrator.slot_assignments(request="Go.", slots=[destination])
        assert raised.value.last_rejection == SlotValueRejected(
            slot_path=path, value=mass, reason=SlotValueProblem.NOT_OF_THE_SLOTS_TYPE
        )


# %% the values of a nested description checked together
def hold_query(*candidates: CandidateBody) -> Match:
    """
    :return: A query for holding one of the bodies, how firmly left open.
    """
    return the(ActionHoldingABody)(
        hold=the(HoldOnABody)(body=variable(CandidateBody, list(candidates)), force=...)
    )


def orchestrator_checking_holds(
    jug: CandidateBody, force_limit: float, **settings
) -> Orchestrator:
    """
    :return: An orchestrator whose one sub-agent bears holding the jug only up to the
        force limit.
    """
    return Orchestrator(
        subagents=[
            SubAgentCheckingHolds(
                bodies=[jug],
                check=HoldForceCheck(
                    fragile_body_name=jug.name, force_limit=force_limit
                ),
            )
        ],
        client=ScriptedToolClient(),
        **settings,
    )


class TestDescriptionsChecked:
    def test_values_a_subagent_finds_wrong_together_are_refused(self, jug):
        mass = ToolWeighingACup().mass
        orchestrator = orchestrator_checking_holds(
            jug, force_limit=mass / 2, max_repairs=0
        )
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        rejection = last_rejection_of(
            orchestrator,
            hold_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                giving(
                    slot_finding(slot_path(ActionHoldingABody, "hold", "body"), handle),
                    slot_finding(slot_path(ActionHoldingABody, "hold", "force"), mass),
                ),
            ],
        )
        assert rejection == DescriptionValuesRejected(
            description_path=slot_path(ActionHoldingABody, "hold"),
            reason=HoldProblem.TOO_FIRM,
        )

    def test_values_no_subagent_finds_wrong_together_are_kept(self, jug):
        mass = ToolWeighingACup().mass
        orchestrator = orchestrator_checking_holds(jug, force_limit=mass * 2)
        (subagent,) = orchestrator.subagents
        handle = handle_of(orchestrator, jug)
        body = slot_path(ActionHoldingABody, "hold", "body")
        force = slot_path(ActionHoldingABody, "hold", "force")
        assignments = resolved(
            orchestrator,
            hold_query(jug),
            [
                listing(),
                weighing(),
                answering(finding(handle, call=1), finding(mass, call=2)),
            ],
            [
                asking(subagent),
                giving(slot_finding(body, handle), slot_finding(force, mass)),
            ],
        )
        assert assignments == [{body: jug, force: mass}]

    def test_a_given_value_is_checked_with_the_values_found(self, jug):
        mass = ToolWeighingACup().mass
        orchestrator = orchestrator_checking_holds(
            jug, force_limit=mass / 2, max_repairs=0
        )
        (subagent,) = orchestrator.subagents
        rejection = last_rejection_of(
            orchestrator,
            the(ActionHoldingABody)(hold=the(HoldOnABody)(body=jug, force=...)),
            [weighing(), answering(finding(mass, call=1))],
            [
                asking(subagent),
                giving(
                    slot_finding(slot_path(ActionHoldingABody, "hold", "force"), mass)
                ),
            ],
        )
        assert rejection == DescriptionValuesRejected(
            description_path=slot_path(ActionHoldingABody, "hold"),
            reason=HoldProblem.TOO_FIRM,
        )


# %% proposals bound by how trials were judged
def trial_of_a_source(
    source: CandidateBody, *, number: int, did_what_was_asked: bool
) -> TriedValues:
    """
    :return: A trial of the action asking for a body, tried with that body.
    """
    return TriedValues(
        described_type=ActionInheritingItsPlan,
        values_by_attribute={"source": source},
        trial_number=number,
        did_what_was_asked=did_what_was_asked,
    )


def orchestrator_whose_subagent_tried(
    jug: CandidateBody, pot: CandidateBody, *trials: TriedValues
) -> Orchestrator:
    """
    :return: An orchestrator over a sub-agent knowing both bodies that ran those
        trials.
    """
    return Orchestrator(
        subagents=[
            SubAgentHavingTriedValues(bodies=[jug, pot], values_it_tried=list(trials))
        ],
        client=ScriptedToolClient(),
        max_repairs=0,
    )


class TestProposalsBoundByJudgedTrials:
    def test_a_proposal_every_trial_of_which_failed_is_refused(self, jug, pot):
        orchestrator = orchestrator_whose_subagent_tried(
            jug,
            pot,
            trial_of_a_source(pot, number=1, did_what_was_asked=False),
            trial_of_a_source(pot, number=2, did_what_was_asked=False),
        )
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        refused = last_rejection_of(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [asked, giving(slot_finding(path, handle_of(orchestrator, pot)))],
        )
        assert refused == ProposalJudgedNotToWork(
            proposal_number=1, trial_numbers=[1, 2]
        )

    def test_a_proposal_one_trial_of_which_worked_is_taken(self, jug, pot):
        orchestrator = orchestrator_whose_subagent_tried(
            jug,
            pot,
            trial_of_a_source(pot, number=1, did_what_was_asked=False),
            trial_of_a_source(pot, number=2, did_what_was_asked=True),
        )
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        assignments = resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [asked, giving(slot_finding(path, handle_of(orchestrator, pot)))],
        )
        assert assignments == [{path: pot}]

    def test_a_proposal_no_trial_tried_is_taken(self, jug, pot):
        orchestrator = orchestrator_whose_subagent_tried(
            jug, pot, trial_of_a_source(pot, number=1, did_what_was_asked=False)
        )
        subagent_turns, asked = proposals_of_both(orchestrator, jug, pot)
        path = slot_path(ActionInheritingItsPlan, "source")
        assignments = resolved(
            orchestrator,
            query_for_a_body(jug, pot),
            subagent_turns,
            [asked, giving(slot_finding(path, handle_of(orchestrator, jug)))],
        )
        assert assignments == [{path: jug}]
