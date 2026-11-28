"""
Tests of the belief state's sub-agent on the pouring scene: the individuals it finds for
the orchestrator, and queries resolved through it from end to end.
"""

from __future__ import annotations

import pytest
from krrood.entity_query_language.factories import the, variable
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Container,
    PouringCup,
)
from semantic_digital_twin.world import World

from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.exceptions import OpenSlotsUnresolved
from llm_reasoner.orchestrator import Orchestrator
from llm_reasoner.questions import IndividualsOfKind, NamedIndividual
from llm_reasoner.resolver.backend import LanguageModelBackend
from llm_reasoner.subagents import SubAgentName

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup
from ..resolver_queries import reflected, slot_path
from .action_mimics import (
    ActionOnAContainer,
    ActionOnACupAndABowl,
    ActionOnACupWithAnAngle,
)


# %% fixtures
@pytest.fixture
def subagent(pouring_scene: PouringScene) -> BeliefStateSubAgent:
    return BeliefStateSubAgent(belief_state=BeliefState(world=pouring_scene.world))


@pytest.fixture
def backend(subagent: BeliefStateSubAgent) -> LanguageModelBackend:
    """
    :return: A backend whose orchestrator asks the belief state of the pouring scene.
    """
    return LanguageModelBackend(orchestrator=Orchestrator(subagents=[subagent]))


@pytest.fixture
def other_scene(pr2_apartment_world: World) -> PouringScene:
    """
    :return: A second pouring scene living beside the one the belief state is over.
    """
    return PouringSceneSetup().build_scene(apartment=pr2_apartment_world)


# %% what the sub-agent answers
class TestIndividualsFound:
    def test_the_subagent_speaks_for_the_belief_state(self, subagent):
        assert subagent.name is SubAgentName.BELIEF_STATE

    def test_the_individuals_of_a_kind_are_found_with_their_handles(
        self, pouring_scene, subagent
    ):
        found = subagent.find_individuals(question=IndividualsOfKind(kind=Container))
        handles = subagent.belief_state.handles
        assert found.individuals == [
            NamedIndividual(
                individual=container, handle=handles.handle_of(individual=container)
            )
            for container in (pouring_scene.cup, pouring_scene.bowl)
        ]

    def test_a_kind_the_world_has_none_of_finds_nothing(self, subagent):
        found = subagent.find_individuals(
            question=IndividualsOfKind(kind=ActionOnAContainer)
        )
        assert found.individuals == []


# %% queries resolved through the sub-agent
class TestResolution:
    def test_slots_with_one_individual_of_their_kind_in_the_world_are_resolved(
        self, pouring_scene, backend
    ):
        query = the(ActionOnACupAndABowl)(
            source=variable(PouringCup), destination=variable(Bowl)
        )
        (action,) = query.evaluate(backend=backend)
        assert action.source is pouring_scene.cup
        assert action.destination is pouring_scene.bowl

    def test_individuals_of_another_world_are_no_candidates(
        self, pouring_scene, other_scene, backend
    ):
        query = the(ActionOnACupAndABowl)(
            source=variable(PouringCup), destination=variable(Bowl)
        )
        (source, _) = reflected(query)
        (action,) = query.evaluate(backend=backend)
        assert any(candidate is other_scene.cup for candidate in source.candidates)
        assert action.source is pouring_scene.cup

    def test_a_slot_several_individuals_of_the_world_fit_stays_open_naming_them(
        self, pouring_scene, subagent, backend
    ):
        query = the(ActionOnAContainer)(container=variable(Container))
        with pytest.raises(OpenSlotsUnresolved) as raised:
            list(query.evaluate(backend=backend))
        assert raised.value.remaining_candidates == {
            slot_path(ActionOnAContainer, "container"): [
                subagent.belief_state.handles.handle_of(individual=container)
                for container in (pouring_scene.cup, pouring_scene.bowl)
            ]
        }

    def test_a_slot_asking_for_a_value_is_left_to_another_subagent(self, backend):
        query = the(ActionOnACupWithAnAngle)(source=variable(PouringCup), angle=...)
        with pytest.raises(OpenSlotsUnresolved) as raised:
            list(query.evaluate(backend=backend))
        assert raised.value.remaining_candidates == {
            slot_path(ActionOnACupWithAnAngle, "angle"): []
        }

    def test_the_resolved_action_meets_the_querys_condition(
        self, pouring_scene, backend
    ):
        query = the(ActionOnACupAndABowl)(
            source=variable(PouringCup), destination=variable(Bowl)
        )
        query.where(query._variable_.source == pouring_scene.bowl)
        assert list(query.evaluate(backend=backend)) == []
