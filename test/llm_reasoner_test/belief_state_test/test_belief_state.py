"""
Tests of the belief state on the pouring scene: which individuals it finds in the world
it is given, and the handles it names them by.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import Arm, EndEffector
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Container,
    Milk,
    PouringCup,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body, WorldEntity

from llm_reasoner.belief_state.world import BeliefState

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup


# %% fixtures
@pytest.fixture
def belief_state(pouring_scene: PouringScene) -> BeliefState:
    return BeliefState(world=pouring_scene.world)


# %% the individuals of the world
class TestIndividualsByKind:
    def test_the_robot_is_found_by_its_kind(self, pouring_scene, belief_state):
        assert belief_state.source.individuals_of(kind=PR2) == [pouring_scene.robot]

    @pytest.mark.parametrize("part_kind", [Arm, EndEffector])
    def test_the_robots_parts_are_found_by_their_kind(
        self, pouring_scene, belief_state, part_kind: type
    ):
        parts = pouring_scene.world.get_semantic_annotations_by_type(part_kind)
        assert belief_state.source.individuals_of(kind=part_kind) == parts
        assert len(parts) == 2

    @pytest.mark.parametrize(
        ("kind", "object_name"),
        [(Milk, "milk"), (Cereal, "cereal"), (PouringCup, "cup"), (Bowl, "bowl")],
    )
    def test_every_object_is_found_by_its_kind(
        self, pouring_scene, belief_state, kind: type, object_name: str
    ):
        assert belief_state.source.individuals_of(kind=kind) == [
            vars(pouring_scene)[object_name]
        ]

    def test_a_kind_gives_the_individuals_of_the_kinds_specialising_it(
        self, pouring_scene, belief_state
    ):
        rooted = belief_state.source.individuals_of(kind=HasRootBody)
        assert all(
            any(found is scene_object for found in rooted)
            for scene_object in pouring_scene.objects
        )

    def test_the_bodies_of_the_world_are_individuals_too(
        self, pouring_scene, belief_state
    ):
        assert belief_state.source.individuals_of(kind=Body) == list(
            pouring_scene.world.bodies
        )
        assert pouring_scene.counter in pouring_scene.world.bodies

    def test_individuals_of_another_world_are_left_out(
        self, pouring_scene, belief_state, pr2_apartment_world: World
    ):
        other_scene = PouringSceneSetup().build_scene(apartment=pr2_apartment_world)
        assert other_scene.cup is not pouring_scene.cup
        assert belief_state.source.individuals_of(kind=PouringCup) == [
            pouring_scene.cup
        ]

    def test_the_individuals_of_a_kind_are_found_by_the_kinds_name(self, belief_state):
        by_kind_name = belief_state.source.individuals_by_kind_name()
        for kind in (Container, Body, PouringCup, HasRootBody):
            assert by_kind_name[kind.__name__] == belief_state.source.individuals_of(
                kind=kind
            )

    def test_a_kind_every_individual_is_of_tells_none_apart(self, belief_state):
        source = belief_state.source
        assert len(source.individuals_of(kind=WorldEntity)) == len(source.individuals())
        assert WorldEntity.__name__ not in source.individuals_by_kind_name()


# %% handles
class TestHandles:
    def test_the_individuals_of_a_kind_are_named_by_handle(
        self, pouring_scene, belief_state
    ):
        (handle,) = belief_state.handles_of(kind=PouringCup)
        assert handle == (
            f"{PouringCup.__name__}{belief_state.handles.kind_separator}1"
        )
        assert belief_state.handles.individual_of(handle=handle) is pouring_scene.cup

    def test_handles_stay_the_same_across_questions(self, belief_state):
        first = belief_state.handles_of(kind=Arm)
        belief_state.handles_of(kind=EndEffector)
        assert belief_state.handles_of(kind=Arm) == first
        assert len(set(first)) == len(first)


# %% the revision of the world
class TestRevision:
    def test_the_revision_stays_while_the_world_does(self, belief_state):
        assert belief_state.source.revision() == belief_state.source.revision()

    def test_the_revision_changes_when_an_object_is_moved(
        self, pouring_scene, belief_state
    ):
        before = belief_state.source.revision()
        raised = pouring_scene.cup.root.global_transform.to_np()
        raised[2, 3] += 0.1
        pouring_scene.cup.root.parent_connection.origin = (
            HomogeneousTransformationMatrix(
                raised, reference_frame=pouring_scene.world.root
            )
        )
        assert belief_state.source.revision() != before

    def test_reading_the_world_leaves_its_revision_as_it_was(self, belief_state):
        before = belief_state.source.revision()
        belief_state.handles_of(kind=Body)
        assert belief_state.source.revision() == before
