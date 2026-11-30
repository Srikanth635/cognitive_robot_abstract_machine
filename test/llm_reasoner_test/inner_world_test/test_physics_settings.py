"""
How MuJoCo steps the hypothetical worlds: the PR2's joints, its light passive gripper
parts among them, stay within their limits while its arms move, and those no servo
drives stay put.
"""

from __future__ import annotations

import pytest
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.action_trials import ActionTrial, TriedAction
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies

from .joint_limits import ranges_beyond_limits
from .unservoed_joints import unservoed_joint_travel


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
    assert (
        ranges_beyond_limits(
            trajectory=parking_the_arms.trajectory,
            world=pr2_world_copy,
            tolerance=0.01,
        )
        == {}
    )


def test_the_joints_no_servo_drives_stay_put_while_the_arms_park(
    parking_the_arms, pr2_world_copy: World
):
    travel = unservoed_joint_travel(
        trajectory=parking_the_arms.trajectory, world=pr2_world_copy
    )

    # MuJoCo's dry friction is a soft constraint: the gripper's motor screws, which have
    # next to no inertia, creep 0.013 rad under it however large the friction is
    assert travel == pytest.approx(dict.fromkeys(travel, 0.0), abs=0.02)
