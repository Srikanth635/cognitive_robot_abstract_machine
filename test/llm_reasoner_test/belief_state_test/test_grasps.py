"""
The grasps the graspable things of the believed world offer, kept by the belief state so
that each grasp stays one object across questions.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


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
