"""
Tests of a query resolved by an orchestrator asking two sub-agents: the general
knowledge for what the action needs, the belief state for what the scene holds.
"""

from __future__ import annotations

import os

import pytest
from krrood.entity_query_language.factories import the, variable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    PouringCup,
)

from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.tools import BeliefStateInputKey, BeliefStateToolFile
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.anthropic_client import AnthropicClient
from llm_reasoner.clients.conversation import ModelTurn, ToolCallingClient
from llm_reasoner.general_knowledge.description.assessment import StereotypeSuite
from llm_reasoner.general_knowledge.description.designator import (
    ComprehensiveDesignator,
)
from llm_reasoner.general_knowledge.description.specialisation import Specialisations
from llm_reasoner.general_knowledge.description.views import DescriptionViews
from llm_reasoner.general_knowledge.description_tools import SpecialisationInputKey
from llm_reasoner.general_knowledge.designator_tools import DesignatorToolFile
from llm_reasoner.general_knowledge.profiles import ActionProfiles
from llm_reasoner.general_knowledge.subagent import GeneralKnowledgeSubAgent
from llm_reasoner.general_knowledge.tools import (
    GeneralKnowledgeInputKey,
    GeneralKnowledgeToolFile,
)
from llm_reasoner.ontology.files import OntologyRegistry
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.subagents import SubAgent, SubAgentInputKey
from llm_reasoner.tools import ToolRequest

from ..development_world.pouring_scene import PouringScene
from ..general_knowledge_test.pouring_causal_for_kinds import narrow_causal_statement
from ..general_knowledge_test.pouring_causal_model import causal_statement
from ..general_knowledge_test.pouring_frame import frame_statement
from ..general_knowledge_test.pouring_frame_for_kinds import narrow_frame_statement
from ..general_knowledge_test.test_specialisation import specialisations_stating
from ..general_knowledge_test.tested_slices import RoleName
from ..resolver_queries import slot_path
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding
from ..test_orchestrator import giving, slot_finding
from .action_mimics import PouringAction


# %% helpers
def backend_over(
    scene: PouringScene,
    clients: list[ToolCallingClient],
    specialisations: Specialisations | None = None,
) -> LanguageModelBackend:
    """
    :param specialisations: What the general knowledge specialises descriptions
        with; ``None`` for one answering only what the ontologies state.
    :return: A backend whose orchestrator asks the general knowledge and the belief
        state of the scene, the three agents asking those clients in that order.
    """
    orchestrator_client, general_knowledge_client, belief_state_client = clients
    return LanguageModelBackend(
        orchestrator=Orchestrator(
            subagents=[
                GeneralKnowledgeSubAgent(
                    profiles=ActionProfiles(
                        registry=OntologyRegistry.from_shipped_files()
                    ),
                    client=general_knowledge_client,
                    specialisations=specialisations,
                ),
                BeliefStateSubAgent(
                    belief_state=BeliefState(world=scene.world),
                    client=belief_state_client,
                ),
            ],
            client=orchestrator_client,
        )
    )


def calling(tool_name: str, arguments: dict) -> ModelTurn:
    """
    :return: A turn in which a model calls the tool of that name.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(call_id=tool_name, tool_name=tool_name, arguments=arguments)
        ]
    )


def asking(subagent: SubAgent, question: str) -> ModelTurn:
    """
    :return: A turn in which the orchestrator's model asks the sub-agent.
    """
    return calling(subagent.definition.name, {SubAgentInputKey.QUESTION: question})


def query_for_a_pouring():
    """
    :return: A query for a pouring whose two containers are left open.
    """
    return the(PouringAction)(
        source_container=variable(PouringCup), target_container=variable(Bowl)
    )


# %% two sub-agents asked in turn
def test_the_action_is_understood_from_the_profile_and_grounded_in_the_scene(
    pouring_scene,
):
    backend = backend_over(
        pouring_scene,
        [ScriptedToolClient(), ScriptedToolClient(), ScriptedToolClient()],
    )
    general_knowledge, belief_state = backend.orchestrator.subagents
    cup_handle, bowl_handle = (
        belief_state.handles.handle_of(individual=thing)
        for thing in (pouring_scene.cup, pouring_scene.bowl)
    )
    general_knowledge.client.turns.extend(
        [
            calling(
                GeneralKnowledgeToolFile.LIST_ACTION_ROLES.stem,
                {GeneralKnowledgeInputKey.ACTION: PouringAction.__name__},
            ),
            answering(
                finding("source_container", call=1),
                finding("target_container", call=1),
            ),
        ]
    )
    belief_state.client.turns.extend(
        [
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS.stem,
                {BeliefStateInputKey.KIND: PouringCup.__name__},
            ),
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS.stem,
                {BeliefStateInputKey.KIND: Bowl.__name__},
            ),
            answering(finding(cup_handle, call=1), finding(bowl_handle, call=2)),
        ]
    )
    backend.orchestrator.client.turns.extend(
        [
            asking(general_knowledge, "Which roles does a PouringAction have?"),
            asking(belief_state, "Which pouring cups and bowls are there?"),
            giving(
                slot_finding(
                    slot_path(PouringAction, "source_container"), cup_handle, call=2
                ),
                slot_finding(
                    slot_path(PouringAction, "target_container"), bowl_handle, call=2
                ),
            ),
        ]
    )
    (action,) = query_for_a_pouring().evaluate(backend=backend)
    assert action.source_container is pouring_scene.cup
    assert action.target_container is pouring_scene.bowl
    assert [tool.name for tool in backend.orchestrator.client.tools_offered[0]] == [
        general_knowledge.definition.name,
        belief_state.definition.name,
        Orchestrator.answer_tool.definition.name,
    ]


def test_a_resolution_records_the_designator_the_general_knowledge_gave(
    pouring_scene, tmp_path
):
    profiles = ActionProfiles(registry=OntologyRegistry.from_shipped_files())
    kinds = {RoleName.DESTINATION.value: Bowl.__name__}
    backend = backend_over(
        pouring_scene,
        [ScriptedToolClient(), ScriptedToolClient(), ScriptedToolClient()],
        specialisations=specialisations_stating(
            tmp_path,
            profiles,
            StereotypeSuite.from_vocabulary(vocabulary=profiles.queries.vocabulary),
            [
                frame_statement(),
                causal_statement(),
                narrow_frame_statement(),
                narrow_causal_statement(),
            ],
            general_views=(DescriptionViews.frame, DescriptionViews.causal_model),
        ),
    )
    general_knowledge, belief_state = backend.orchestrator.subagents
    cup_handle, bowl_handle = (
        belief_state.handles.handle_of(individual=thing)
        for thing in (pouring_scene.cup, pouring_scene.bowl)
    )
    general_knowledge.client.turns.extend(
        [
            calling(
                DesignatorToolFile.DESCRIBE_ACTION_DESIGNATOR.stem,
                {
                    GeneralKnowledgeInputKey.ACTION: PouringAction.__name__,
                    SpecialisationInputKey.KINDS: kinds,
                },
            ),
            answering(finding("target_container", call=1)),
        ]
    )
    belief_state.client.turns.extend(
        [
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS.stem,
                {BeliefStateInputKey.KIND: PouringCup.__name__},
            ),
            calling(
                BeliefStateToolFile.LIST_INDIVIDUALS.stem,
                {BeliefStateInputKey.KIND: Bowl.__name__},
            ),
            answering(finding(cup_handle, call=1), finding(bowl_handle, call=2)),
        ]
    )
    source_path, target_path = (
        slot_path(PouringAction, field_name)
        for field_name in ("source_container", "target_container")
    )
    backend.orchestrator.client.turns.extend(
        [
            asking(general_knowledge, "Give the designator of pouring into a bowl."),
            asking(belief_state, "Which pouring cups and bowls are there?"),
            giving(
                slot_finding(source_path, cup_handle, call=2),
                slot_finding(target_path, bowl_handle, call=2),
            ),
        ]
    )

    (action,) = query_for_a_pouring().evaluate(backend=backend)

    (resolution,) = backend.orchestrator.resolutions
    assert resolution.assignments == [
        {source_path: action.source_container, target_path: action.target_container}
    ]
    (designator,) = resolution.carried_knowledge
    assert isinstance(designator, ComprehensiveDesignator)
    assert designator is general_knowledge.designator_tool.given[0]
    assert dict(designator.requested_kinds.kind_by_role) == kinds
    assert [
        stated.python_field_name for stated in designator.fields_given_a_kind()
    ] == ["target_container"]


@pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="asks a live model, which needs a key",
)
def test_live_models_resolve_a_pouring_with_both_subagents(pouring_scene):
    model = "claude-sonnet-5-5"
    backend = backend_over(
        pouring_scene, [AnthropicClient(model=model) for _ in range(3)]
    )
    (action,) = query_for_a_pouring().evaluate(backend=backend)
    assert action.source_container is pouring_scene.cup
    assert action.target_container is pouring_scene.bowl
