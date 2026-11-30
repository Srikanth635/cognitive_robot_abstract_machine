"""
How MuJoCo steps the hypothetical worlds: the PR2's joints, its light passive gripper
parts among them, stay within their limits while its arms move.
"""

from __future__ import annotations

import pytest
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies


# %% parking the arms of the lone robot
@pytest.fixture
def parking_the_arms(lone_robot: PR2, lone_robot_mirror: PhysicsMirror) -> TriedAction:
    """
    :return: How parking both arms of the lone robot went in a hypothetical world.
    """
    with lone_robot_mirror.hypothetical_world() as hypothetical:
        return ActionTrial(
            hypothetical=hypothetical,
            robot=lone_robot,
            watched=WatchedBodies(bodies=[]),
        ).try_action(action=ParkArmsAction(arms=lone_robot.all_arms))


def test_every_joint_stays_within_its_limits_while_the_arms_park(
    parking_the_arms, pr2_world_copy: World
):
    # MuJoCo holds a joint at its limit by a soft constraint, which yields a little
    limit_tolerance = 0.01
    trajectory = parking_the_arms.trajectory
    beyond_limits = {}
    for degree_of_freedom in pr2_world_copy.degrees_of_freedom:
        lower = degree_of_freedom.limits.lower.position
        upper = degree_of_freedom.limits.upper.position
        if lower is None or upper is None:
            continue
        positions = trajectory.degree_of_freedom_positions(
            name=str(degree_of_freedom.name)
        )
        if (
            positions.min() < lower - limit_tolerance
            or positions.max() > upper + limit_tolerance
        ):
            beyond_limits[str(degree_of_freedom.name)] = (
                float(positions.min()),
                float(positions.max()),
            )

    assert beyond_limits == {}
