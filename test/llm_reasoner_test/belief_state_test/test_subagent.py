"""
Tests of the belief state's sub-agent on the pouring scene: the agent it is, the
questions in words it answers from the world, the tool an orchestrator asks it by, and
queries resolved through it from end to end.
"""

from __future__ import annotations

import os

import pytest
from krrood.entity_query_language.factories import the, variable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Container,
    PouringCup,
)
from semantic_digital_twin.world import World

from llm_reasoner.agent import (
    AgentPromptSection,
    AgentRuleName,
    FindingNotInResult,
    ToolResultKey,
)
from llm_reasoner.belief_state.subagent import (
    BeliefStateSubAgentFile,
    BeliefStateRuleName,
    BeliefStateSubAgent,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    BeliefStateToolFile,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.exceptions import AnswerRepairsExhausted, OpenSlotsUnresolved
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import SlotValueProblem
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.subagents import SubAgentInputKey, SubAgentName

from llm_reasoner.tools import ToolRequest

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup
from ..prompt_sections import RenderedPrompt
from ..resolver_queries import slot_path
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding
from ..test_orchestrator import giving, slot_finding
from .action_mimics import (
    ActionOnAContainer,
    ActionOnACupAndABowl,
)


# %% helpers
def subagent_whose_model_takes(
    scene: PouringScene, *turns: ModelTurn, **settings
) -> BeliefStateSubAgent:
    """
    :return: The sub-agent of a belief state over the scene, whose model takes those
        turns.
    """
    return BeliefStateSubAgent(
        belief_state=BeliefState(world=scene.world),
        client=ScriptedToolClient(turns=list(turns)),
        **settings,
    )


def calling(tool_file: BeliefStateToolFile, arguments: dict) -> ModelTurn:
    """
    :return: A turn in which the model calls the tool the file defines.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=tool_file.stem, tool_name=tool_file.stem, arguments=arguments
            )
        ]
    )


# %% fixtures
@pytest.fixture
def subagent(pouring_scene: PouringScene) -> BeliefStateSubAgent:
    return subagent_whose_model_takes(pouring_scene)


@pytest.fixture
def backend(subagent: BeliefStateSubAgent) -> LanguageModelBackend:
    """
    :return: A backend whose orchestrator asks the belief state of the pouring scene,
        both with models that have no turns yet.
    """
    return LanguageModelBackend(
        orchestrator=Orchestrator(subagents=[subagent], client=ScriptedToolClient())
    )


@pytest.fixture
def other_scene(pr2_apartment_world: World) -> PouringScene:
    """
    :return: A second pouring scene living beside the one the belief state is over.
    """
    return PouringSceneSetup().build_scene(apartment=pr2_apartment_world)


# %% the agent the sub-agent is
class TestAgentOfItsOwn:
    def test_its_tools_are_the_belief_states_catalogue_over_its_own_world(
        self, subagent
    ):
        assert [tool.definition_file for tool in subagent.tools] == list(
            BeliefStateToolFile
        )
        assert all(
            tool.belief_state is subagent.belief_state for tool in subagent.tools
        )

    def test_its_role_is_the_one_its_file_states(self, subagent):
        prompt = RenderedPrompt(text=subagent.conversation.system_prompt)
        assert prompt.bodies(section=AgentPromptSection.ROLE) == [
            BeliefStateSubAgentFile.ROLE.read_text().strip()
        ]

    def test_it_answers_by_every_agents_rules_and_then_its_own(self, subagent):
        prompt = RenderedPrompt(text=subagent.conversation.system_prompt)
        (rules,) = prompt.bodies(section=AgentPromptSection.RULES)
        assert [rule.name for rule in subagent.rules()] == [
            *AgentRuleName,
            *BeliefStateRuleName,
        ]
        assert rules.splitlines() == [rule.render() for rule in subagent.rules()]

    def test_it_is_told_to_give_a_grasp_pose_as_one_whole_finding(self, subagent):
        (whole_values,) = [
            rule
            for rule in subagent.rules()
            if rule.name is BeliefStateRuleName.WHOLE_VALUES
        ]
        assert BeliefStateResultKey.GRASP_POSE in whole_values.text

    def test_its_role_and_tools_are_not_the_callers_to_give(self, pouring_scene):
        with pytest.raises(TypeError):
            subagent_whose_model_takes(pouring_scene, role="You guess.")
        with pytest.raises(TypeError):
            subagent_whose_model_takes(pouring_scene, tools=[])


# %% questions in words
class TestAskedInWords:
    def test_the_model_plans_its_lookups_and_answers_with_individuals_of_the_world(
        self, pouring_scene
    ):
        handles_given = BeliefState(world=pouring_scene.world).handles
        cup_handle = handles_given.handle_of(individual=pouring_scene.cup)
        bowl_handle = handles_given.handle_of(individual=pouring_scene.bowl)
        subagent = subagent_whose_model_takes(
            pouring_scene,
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: PouringCup.__name__},
            ),
            calling(
                BeliefStateToolFile.LIST_POUR_DESTINATIONS,
                {BeliefStateInputKey.HANDLE: cup_handle},
            ),
            answering(finding(cup_handle, call=1), finding(bowl_handle, call=2)),
        )
        answer = subagent.ask(question="Where can the cup be poured into?")
        assert [
            subagent.belief_state.handles.individual_of(handle=found.value)
            for found in answer.findings
        ] == [pouring_scene.cup, pouring_scene.bowl]

    def test_a_finding_about_an_individual_may_cite_the_call_asked_about_it(
        self, pouring_scene
    ):
        robot_handle = BeliefState(world=pouring_scene.world).handles.handle_of(
            individual=pouring_scene.robot
        )
        subagent = subagent_whose_model_takes(
            pouring_scene,
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: type(pouring_scene.robot).__name__},
            ),
            calling(
                BeliefStateToolFile.LIST_THINGS_HELD_BY_ROBOT,
                {BeliefStateInputKey.HANDLE: robot_handle},
            ),
            answering(finding(robot_handle, call=2)),
            max_repairs=0,
        )
        answer = subagent.ask(question="Does the robot hold anything?")
        (held_nothing,) = answer.findings
        assert held_nothing.value == robot_handle
        assert held_nothing.call.outcome.content[ToolResultKey.RESULT] == {
            BeliefStateResultKey.INDIVIDUALS: []
        }

    def test_what_a_call_was_asked_with_is_no_finding_unless_it_is_a_handle(
        self, pouring_scene
    ):
        kind_name = Container.__name__
        subagent = subagent_whose_model_takes(
            pouring_scene,
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: kind_name},
            ),
            answering(finding(kind_name, call=1)),
            max_repairs=0,
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            subagent.ask(question="Which containers are there?")
        assert raised.value.last_rejection == FindingNotInResult(
            call=1, value=kind_name
        )

    def test_a_handle_the_model_makes_up_is_refused(self, pouring_scene):
        made_up = f"{Bowl.__name__}#7"
        subagent = subagent_whose_model_takes(
            pouring_scene,
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: Bowl.__name__},
            ),
            answering(finding(made_up, call=1)),
            max_repairs=0,
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            subagent.ask(question="Which bowl is there?")
        assert raised.value.last_rejection == FindingNotInResult(call=1, value=made_up)


# %% the tool an orchestrator asks it by
class TestAskedByAnOrchestrator:
    def test_the_subagent_speaks_for_the_belief_state(self, subagent):
        assert subagent.name is SubAgentName.BELIEF_STATE
        assert subagent.definition.name == BeliefStateSubAgentFile.DEFINITION.stem

    def test_it_takes_a_question_in_words(self, subagent):
        schema = subagent.definition.input_schema
        assert schema["required"] == [SubAgentInputKey.QUESTION]

    def test_it_names_individuals_as_its_belief_state_does(self, subagent):
        assert subagent.handles is subagent.belief_state.handles

    def test_it_answers_about_the_individuals_of_its_own_world_only(
        self, pouring_scene, other_scene, subagent
    ):
        assert subagent.answers_about(individual=pouring_scene.cup)
        assert not subagent.answers_about(individual=other_scene.cup)


# %% queries resolved through the sub-agent
def asking_the_belief_state(backend: LanguageModelBackend, question: str) -> ModelTurn:
    """
    :return: A turn in which the orchestrator's model asks the belief state.
    """
    (subagent,) = backend.orchestrator.subagents
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id="asking",
                tool_name=subagent.definition.name,
                arguments={SubAgentInputKey.QUESTION: question},
            )
        ]
    )


def scripted_to_find_the_cup_and_the_bowl(
    backend: LanguageModelBackend, scene: PouringScene
) -> list[str]:
    """
    Scripts the belief state's model to look up the scene's cup and bowl and answer with
    their handles, and the orchestrator's model to ask it once.

    :return: The handles of the cup and of the bowl.
    """
    (subagent,) = backend.orchestrator.subagents
    handles = [
        subagent.handles.handle_of(individual=thing)
        for thing in (scene.cup, scene.bowl)
    ]
    subagent.client.turns.extend(
        [
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: PouringCup.__name__},
            ),
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS,
                {BeliefStateInputKey.KIND: Bowl.__name__},
            ),
            answering(finding(handles[0], call=1), finding(handles[1], call=2)),
        ]
    )
    backend.orchestrator.client.turns.append(
        asking_the_belief_state(backend, "Which cups and bowls are there?")
    )
    return handles


def query_for_a_cup_and_a_bowl():
    """
    :return: A query leaving open the cup an action pours from and the bowl it pours
        into.
    """
    return the(ActionOnACupAndABowl)(
        source=variable(PouringCup), destination=variable(Bowl)
    )


class TestResolution:
    def test_slots_are_given_the_individuals_the_belief_state_finds(
        self, pouring_scene, backend
    ):
        cup_handle, bowl_handle = scripted_to_find_the_cup_and_the_bowl(
            backend, pouring_scene
        )
        backend.orchestrator.client.turns.append(
            giving(
                slot_finding(slot_path(ActionOnACupAndABowl, "source"), cup_handle),
                slot_finding(
                    slot_path(ActionOnACupAndABowl, "destination"), bowl_handle
                ),
            )
        )
        (action,) = query_for_a_cup_and_a_bowl().evaluate(backend=backend)
        assert action.source is pouring_scene.cup
        assert action.destination is pouring_scene.bowl

    def test_an_individual_of_another_kind_than_the_slots_is_refused(
        self, pouring_scene, backend
    ):
        backend.orchestrator.max_repairs = 0
        _, bowl_handle = scripted_to_find_the_cup_and_the_bowl(backend, pouring_scene)
        source_path = slot_path(ActionOnACupAndABowl, "source")
        backend.orchestrator.client.turns.append(
            giving(
                slot_finding(source_path, bowl_handle),
                slot_finding(
                    slot_path(ActionOnACupAndABowl, "destination"), bowl_handle
                ),
            )
        )
        with pytest.raises(AnswerRepairsExhausted) as raised:
            list(query_for_a_cup_and_a_bowl().evaluate(backend=backend))
        assert raised.value.last_rejection == SlotValueRejected(
            slot_path=source_path,
            value=bowl_handle,
            reason=SlotValueProblem.NOT_A_CANDIDATE,
        )

    def test_a_slot_the_belief_state_cannot_decide_stays_open(
        self, pouring_scene, backend
    ):
        container_path = slot_path(ActionOnAContainer, "container")
        scripted_to_find_the_cup_and_the_bowl(backend, pouring_scene)
        backend.orchestrator.client.turns.append(giving(unknown=(container_path,)))
        query = the(ActionOnAContainer)(container=variable(Container))
        with pytest.raises(OpenSlotsUnresolved) as raised:
            list(query.evaluate(backend=backend))
        assert raised.value.slot_paths == [container_path]

    def test_the_resolved_action_meets_the_querys_condition(
        self, pouring_scene, backend
    ):
        cup_handle, bowl_handle = scripted_to_find_the_cup_and_the_bowl(
            backend, pouring_scene
        )
        backend.orchestrator.client.turns.append(
            giving(
                slot_finding(slot_path(ActionOnACupAndABowl, "source"), cup_handle),
                slot_finding(
                    slot_path(ActionOnACupAndABowl, "destination"), bowl_handle
                ),
            )
        )
        query = query_for_a_cup_and_a_bowl()
        query.where(query._variable_.source == pouring_scene.bowl)
        assert list(query.evaluate(backend=backend)) == []


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="asks a live model, which needs a key",
)
def test_live_models_resolve_a_cup_and_a_bowl_from_the_world(pouring_scene):
    model = "claude-sonnet-5-5"
    subagent = BeliefStateSubAgent(
        belief_state=BeliefState(world=pouring_scene.world),
        client=AnthropicClient(model=model),
    )
    backend = LanguageModelBackend(
        orchestrator=Orchestrator(
            subagents=[subagent], client=AnthropicClient(model=model)
        )
    )
    (action,) = query_for_a_cup_and_a_bowl().evaluate(backend=backend)
    assert action.source is pouring_scene.cup
    assert action.destination is pouring_scene.bowl
