"""
A trajectory read by the degrees of freedom of the PR2 in the apartment.
"""

from __future__ import annotations

import numpy as np
import pytest
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.exceptions import DegreeOfFreedomNotRecorded
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from .scene_names import JointName


# %% reading a trajectory
@pytest.fixture(scope="module")
def world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


def test_the_positions_of_a_degree_of_freedom_are_read_by_the_degree_of_freedom(
    world: World,
) -> None:
    torso = world.get_connection_by_name(JointName.TORSO).dof
    finger = world.get_connection_by_name(JointName.FINGER_TIP).dof
    trajectory = Trajectory(
        times=np.array([0.0, 0.1]),
        degree_of_freedom_ids=[finger.id, torso.id],
        positions=np.array([[0.5, 0.01], [0.6, 0.02]]),
    )

    assert trajectory.degree_of_freedom_positions(degree_of_freedom=torso).tolist() == [
        0.01,
        0.02,
    ]


def test_a_degree_of_freedom_a_trajectory_does_not_hold_is_reported(
    world: World,
) -> None:
    torso = world.get_connection_by_name(JointName.TORSO).dof
    finger = world.get_connection_by_name(JointName.FINGER_TIP).dof
    trajectory = Trajectory(
        times=np.array([0.0]),
        degree_of_freedom_ids=[finger.id],
        positions=np.array([[0.5]]),
    )

    with pytest.raises(DegreeOfFreedomNotRecorded):
        trajectory.degree_of_freedom_positions(degree_of_freedom=torso)
