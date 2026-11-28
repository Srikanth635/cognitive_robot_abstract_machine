"""
Tests of the quantities the belief state derives on the pouring scene from the shape,
pose and stated contents of its things.
"""

from __future__ import annotations

import math

import pytest

from llm_reasoner.belief_state.basin_geometry import ContainerBasin, ContainerTilt
from llm_reasoner.belief_state.derived_quantities import DerivedQuantities
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.units import Unit
from llm_reasoner.world.exceptions import FactNotKnown
from llm_reasoner.world.facts import WorldFact
from llm_reasoner.world.statements import ContainedMaterial, SceneStatements

from ..development_world.pouring_scene import PouringScene, PouringSceneSetup


# %% helpers
def belief_state_of(scene: PouringScene, fill_share: float = 0.5) -> BeliefState:
    """
    :return: A belief state over the scene whose cup is stated to hold milk to the
        share.
    """
    return BeliefState(
        world=scene.world,
        statements=SceneStatements(
            contents=[
                ContainedMaterial(
                    about=scene.cup, material="milk", fill_share=fill_share
                )
            ]
        ),
    )


def coarsely_derived(belief_state: BeliefState) -> DerivedQuantities:
    """
    :return: The derived quantities of the belief state on voxels of two millimetres,
        which the tests of tilts are quick on.
    """
    return DerivedQuantities(facts=belief_state.facts, voxel_pitch=0.002)


@pytest.fixture
def belief_state(pouring_scene: PouringScene) -> BeliefState:
    return belief_state_of(pouring_scene)


@pytest.fixture
def derived(belief_state: BeliefState) -> DerivedQuantities:
    return coarsely_derived(belief_state)


@pytest.fixture
def cup_handle(pouring_scene: PouringScene, belief_state: BeliefState) -> str:
    return belief_state.handles.handle_of(individual=pouring_scene.cup)


# %% capacity and contents
class TestCapacityAndContents:
    def test_the_capacity_is_what_the_cups_mesh_holds_upright(
        self, pouring_scene, derived, cup_handle
    ):
        capacity = derived.container_capacity(handle=cup_handle)
        basin = ContainerBasin(
            mesh=pouring_scene.cup.root.visual.combined_mesh,
            pitch=derived.voxel_pitch,
        )
        assert capacity.value == pytest.approx(basin.capacity(tilt=ContainerTilt()))
        assert capacity.value > 0

    def test_a_derived_quantity_is_graded_derived_and_names_its_surface(
        self, belief_state, derived, cup_handle
    ):
        capacity = derived.container_capacity(handle=cup_handle)
        shape = belief_state.facts.shape(handle=cup_handle)
        assert (capacity.grade, capacity.unit) == (
            EvidenceGrade.DERIVED,
            Unit.CUBIC_METRE,
        )
        assert capacity.setup.sources == (shape.digest_iri,)

    def test_the_fill_volume_is_the_stated_share_of_the_capacity(
        self, belief_state, derived, cup_handle
    ):
        share = belief_state.facts.contents(handle=cup_handle).fill_share
        capacity = derived.container_capacity(handle=cup_handle)
        fill = derived.fill_volume(handle=cup_handle)
        assert fill.value == share * capacity.value

    def test_a_container_whose_contents_are_not_stated_has_no_fill_volume(
        self, pouring_scene, belief_state, derived
    ):
        bowl = belief_state.handles.handle_of(individual=pouring_scene.bowl)
        with pytest.raises(FactNotKnown) as raised:
            derived.fill_volume(handle=bowl)
        assert raised.value.fact is WorldFact.CONTENTS


# %% heights and distances
class TestHeightsAndDistances:
    def test_the_height_is_the_reach_of_the_mesh_along_its_up_axis(
        self, belief_state, cup_handle
    ):
        height = belief_state.derived.container_height(handle=cup_handle)
        extent = belief_state.facts.describe(handle=cup_handle).extent.value
        assert height.value == pytest.approx(extent.along_z)
        assert height.unit is Unit.METRE

    def test_the_reach_distance_is_measured_on_the_floor_from_the_robot(
        self, pouring_scene, belief_state, derived, cup_handle
    ):
        robot_handle = belief_state.handles.handle_of(individual=pouring_scene.robot)
        cup = belief_state.facts.pose(handle=cup_handle).position
        robot = belief_state.facts.pose(handle=robot_handle).position
        distance = derived.reach_distance(handle=cup_handle, agent_handle=robot_handle)
        assert distance.value == pytest.approx(
            math.hypot(cup.x - robot.x, cup.y - robot.y), abs=1e-3
        )

    def test_the_mouth_of_a_held_cup_lies_its_height_above_where_it_is_mounted(
        self, pouring_scene_with_held_cup
    ):
        scene = pouring_scene_with_held_cup
        belief_state = belief_state_of(scene)
        cup_handle = belief_state.handles.handle_of(individual=scene.cup)
        derived = coarsely_derived(belief_state)
        height = derived.container_height(handle=cup_handle)
        mouth_height = derived.mouth_height_above_hand(handle=cup_handle)
        assert mouth_height.value == pytest.approx(
            PouringSceneSetup().held_cup_height + height.value, abs=1e-6
        )

    def test_a_cup_nothing_holds_has_no_mouth_height_above_a_hand(
        self, derived, cup_handle
    ):
        with pytest.raises(FactNotKnown) as raised:
            derived.mouth_height_above_hand(handle=cup_handle)
        assert raised.value.fact is WorldFact.HELD_AT


# %% flow
class TestFlowOnset:
    def test_a_half_full_cup_lets_its_contents_out_before_it_lies_on_its_side(
        self, derived, cup_handle
    ):
        onset = derived.flow_onset_tilt(handle=cup_handle, gravity_azimuth=0.0)
        assert 0 < onset.value < math.pi / 2
        assert (onset.unit, onset.grade) == (Unit.RADIAN, EvidenceGrade.DERIVED)

    def test_a_fuller_cup_lets_its_contents_out_at_a_smaller_tilt(self, pouring_scene):
        onsets = []
        for fill_share in (0.25, 0.75):
            belief_state = belief_state_of(pouring_scene, fill_share=fill_share)
            cup_handle = belief_state.handles.handle_of(individual=pouring_scene.cup)
            onsets.append(
                coarsely_derived(belief_state)
                .flow_onset_tilt(handle=cup_handle, gravity_azimuth=0.0)
                .value
            )
        assert onsets[1] < onsets[0]

    def test_an_empty_cup_lets_nothing_out(self, pouring_scene):
        belief_state = belief_state_of(pouring_scene, fill_share=0.0)
        cup_handle = belief_state.handles.handle_of(individual=pouring_scene.cup)
        assert (
            coarsely_derived(belief_state).flow_onset_tilt(
                handle=cup_handle, gravity_azimuth=0.0
            )
            is None
        )


# %% what a held container weighs
def test_a_held_container_is_weighed_from_its_mass_and_its_stated_contents(
    derived, cup_handle
):
    density = 1030.0
    held = derived.held_container(handle=cup_handle, material_density=density)
    fill = derived.fill_volume(handle=cup_handle)
    assert (held.empty_mass, held.fill_volume, held.material_density) == (
        PouringSceneSetup().cup_mass,
        fill.value,
        density,
    )
