"""
The grasps the graspable things of the believed world offer, kept by the belief state so
that each grasp stays one object across questions.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
    Plate,
)

from llm_reasoner.belief_state.grasps import (
    GraspsOfferedByTheKind,
    PinchesAroundTheWallTop,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    ListGraspCandidates,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithBowlAndCup,
    Pr2InApartmentWithTableware,
    WorldBodyName,
)


# %% the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with the milk.
    """
    return BeliefState(world=Pr2InApartmentWithBowlAndCup().create_world())


@pytest.fixture(scope="module")
def milk(belief_state: BeliefState) -> Milk:
    """
    :return: The milk of the believed world.
    """
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    return milk


# %% the grasps kept
def test_a_things_grasps_are_taken_once(belief_state: BeliefState, milk: Milk) -> None:
    first = belief_state.grasps.grasps_of(graspable=milk)
    second = belief_state.grasps.grasps_of(graspable=milk)
    assert all(
        first_grasp is second_grasp
        for first_grasp, second_grasp in zip(first, second, strict=True)
    )


def test_the_grasps_kept_are_those_the_thing_offers(
    belief_state: BeliefState, milk: Milk
) -> None:
    kept = belief_state.grasps.grasps_of(graspable=milk)
    offered = milk.grasp_candidates()
    assert [grasp.graspable for grasp in kept] == [grasp.graspable for grasp in offered]
    np.testing.assert_allclose(
        [grasp.grasp_pose.to_np() for grasp in kept],
        [grasp.grasp_pose.to_np() for grasp in offered],
    )


# %% a plate, which no grasp at its middle from the side takes
@pytest.fixture(scope="module")
def belief_state_with_tableware() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with its tableware.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state_with_tableware: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state_with_tableware.world.get_semantic_annotations_by_type(
            Plate
        )
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


def test_a_plate_is_pinched_at_the_top_of_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    source = belief_state_with_tableware.grasps.grasp_source(graspable=plate)
    assert isinstance(source, PinchesAroundTheWallTop)


def test_a_thing_of_another_kind_is_taken_as_its_kind_offers(
    belief_state: BeliefState, milk: Milk
) -> None:
    source = belief_state.grasps.grasp_source(graspable=milk)
    assert isinstance(source, GraspsOfferedByTheKind)


def test_a_plate_offers_as_many_pinches_as_it_counts_grasps(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    assert len(pinches) == plate.grasp_candidate_count


def test_every_pinch_of_a_plate_comes_from_straight_above(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    approaches = [pinch.grasp_pose.to_np()[:3, 0] for pinch in pinches]
    np.testing.assert_allclose(approaches, [[0.0, 0.0, -1.0]] * len(pinches), atol=1e-9)


def test_the_pinches_of_a_plate_lie_evenly_around_it(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    positions = np.array([pinch.grasp_pose.to_np()[:3, 3] for pinch in pinches])
    angles = np.unwrap(np.arctan2(positions[:, 1], positions[:, 0]))
    np.testing.assert_allclose(np.diff(angles), 2 * np.pi / len(pinches))


def test_every_pinch_of_a_plate_closes_across_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    pinches = belief_state_with_tableware.grasps.grasps_of(graspable=plate)
    positions = np.array([pinch.grasp_pose.to_np()[:3, 3] for pinch in pinches])
    closing = np.array([pinch.grasp_pose.to_np()[:3, 1] for pinch in pinches])
    outward = positions[:, :2] / np.linalg.norm(positions[:, :2], axis=1)[:, None]
    np.testing.assert_allclose(closing[:, :2], outward, atol=1e-9)


def test_every_pinch_of_a_plate_lies_in_the_top_of_its_wall(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    grasps = belief_state_with_tableware.grasps
    pinches = grasps.grasps_of(graspable=plate)
    lowest, highest = plate.grasp_surface().bounds
    heights = np.array([pinch.grasp_pose.to_np()[2, 3] for pinch in pinches])
    radii = np.array(
        [np.linalg.norm(pinch.grasp_pose.to_np()[:2, 3]) for pinch in pinches]
    )
    rim_depth = grasps.grasp_source(graspable=plate).strategy.rim_depth
    assert np.all(heights > highest[2] - rim_depth)
    assert np.all(heights < highest[2])
    assert np.all(radii < highest[0])


# %% what a model is told of how the grasps were taken
def test_the_grasps_of_a_plate_are_told_with_how_its_pinches_are_taken(
    belief_state_with_tableware: BeliefState, plate: Plate
) -> None:
    source = belief_state_with_tableware.grasps.grasp_source(graspable=plate)
    outcome = ListGraspCandidates(belief_state=belief_state_with_tableware).run(
        arguments={
            BeliefStateInputKey.HANDLE: belief_state_with_tableware.handles.handle_of(
                individual=plate
            )
        }
    )
    told = [
        grasp[BeliefStateResultKey.GRASP_POSE]
        for grasp in outcome.content[BeliefStateResultKey.GRASPS]
    ]
    assert {each[GradedValueKey.GRADE] for each in told} == {source.grade}
    assert {each[GradedValueKey.METHOD] for each in told} == {source.method}
    assert source.method != GraspsOfferedByTheKind().method
