"""
Tests of the physical facts the belief state reads off the pouring scene: the surface,
pose and mass of its things, the gripper holding one, and what the scene states.
"""

from __future__ import annotations

import pytest

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.world.exceptions import FactNotKnown
from llm_reasoner.world.facts import WorldFact
from llm_reasoner.world.statements import ContainedMaterial, SceneStatements

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup


# %% fixtures
@pytest.fixture
def belief_state(pouring_scene: PouringScene) -> BeliefState:
    return BeliefState(world=pouring_scene.world)


@pytest.fixture
def cup_handle(pouring_scene: PouringScene, belief_state: BeliefState) -> str:
    return belief_state.handles.handle_of(individual=pouring_scene.cup)


# %% facts the world holds
class TestFactsOfABody:
    def test_the_mass_is_the_one_the_bodys_inertial_properties_state(
        self, belief_state, cup_handle
    ):
        described = belief_state.facts.describe(handle=cup_handle)
        assert described.mass.value == PouringSceneSetup().cup_mass
        assert described.mass.grade is EvidenceGrade.OBSERVED
        assert described.mass.setup.method == belief_state.facts.physical.methods.mass

    def test_the_pose_is_where_the_scene_puts_the_thing(self, belief_state, cup_handle):
        placed = PouringSceneSetup().cup
        pose = belief_state.facts.pose(handle=cup_handle)
        assert (pose.position.x, pose.position.y, pose.position.z) == pytest.approx(
            (placed.x, placed.y, placed.z)
        )
        assert pose.rotation.measure_tilt() == pytest.approx(0.0, abs=1e-6)

    def test_the_extent_is_the_reach_of_the_bodys_visual_mesh(
        self, pouring_scene, belief_state, cup_handle
    ):
        lowest, highest = pouring_scene.cup.root.visual.combined_mesh.bounds
        extent = belief_state.facts.describe(handle=cup_handle).extent.value
        assert (extent.along_x, extent.along_y, extent.along_z) == pytest.approx(
            tuple(highest - lowest)
        )

    def test_a_thing_has_the_facts_of_the_body_it_stands_on(
        self, pouring_scene, belief_state, cup_handle
    ):
        body_handle = belief_state.handles.handle_of(individual=pouring_scene.cup.root)
        of_the_thing = belief_state.facts.describe(handle=cup_handle)
        of_its_body = belief_state.facts.describe(handle=body_handle)
        assert of_the_thing.pose == of_its_body.pose
        assert of_the_thing.shape_digest == of_its_body.shape_digest

    def test_things_of_the_same_mesh_have_the_same_shape_digest(
        self, pouring_scene, belief_state, cup_handle, pr2_apartment_world
    ):
        other_scene = PouringSceneSetup().build_scene(apartment=pr2_apartment_world)
        other = BeliefState(world=other_scene.world)
        other_cup = other.handles.handle_of(individual=other_scene.cup)
        bowl = belief_state.handles.handle_of(individual=pouring_scene.bowl)
        cup_digest = belief_state.facts.describe(handle=cup_handle).shape_digest
        assert other.facts.describe(handle=other_cup).shape_digest == cup_digest
        assert belief_state.facts.describe(handle=bowl).shape_digest != cup_digest

    def test_an_individual_that_is_no_body_has_no_physical_fact(
        self, pouring_scene, belief_state
    ):
        degree_of_freedom = pouring_scene.world.degrees_of_freedom[0]
        handle = belief_state.handles.handle_of(individual=degree_of_freedom)
        assert belief_state.facts.describe(handle=handle).missing == list(WorldFact)


# %% the gripper holding a thing
class TestHeldAt:
    def test_a_thing_on_the_counter_is_held_nowhere(self, belief_state, cup_handle):
        with pytest.raises(FactNotKnown) as raised:
            belief_state.facts.held_at(handle=cup_handle)
        assert raised.value.fact is WorldFact.HELD_AT
        assert (
            WorldFact.HELD_AT in belief_state.facts.describe(handle=cup_handle).missing
        )

    def test_a_held_thing_is_held_at_the_tool_frame_of_its_gripper(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        belief_state = BeliefState(world=scene.world)
        tool_frame = scene.robot.right_arm.end_effector.tool_frame
        held_at = belief_state.facts.held_at(
            handle=belief_state.handles.handle_of(individual=scene.cup)
        )
        assert held_at == belief_state.facts.pose(
            handle=belief_state.handles.handle_of(individual=tool_frame)
        )


# %% what the scene states
class TestStatedContents:
    def test_the_contents_the_scene_states_are_graded_stated(self, pouring_scene):
        milk_in_cup = ContainedMaterial(
            about=pouring_scene.cup, material="milk", fill_share=0.5
        )
        belief_state = BeliefState(
            world=pouring_scene.world,
            statements=SceneStatements(contents=[milk_in_cup]),
        )
        described = belief_state.facts.describe(
            handle=belief_state.handles.handle_of(individual=pouring_scene.cup)
        )
        assert (described.material.value, described.fill_share.value) == (
            milk_in_cup.material,
            milk_in_cup.fill_share,
        )
        assert described.material.grade is EvidenceGrade.STATED
        assert described.fill_share.grade is EvidenceGrade.STATED

    def test_a_belief_state_given_no_statements_knows_no_contents(
        self, belief_state, cup_handle
    ):
        described = belief_state.facts.describe(handle=cup_handle)
        assert (described.material, described.fill_share) == (None, None)
        assert described.missing == [WorldFact.CONTENTS, WorldFact.HELD_AT]
