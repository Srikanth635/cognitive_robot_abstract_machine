"""
What a failed action leaves to tell why it failed: the PR2 raising its torso below a
slab in its way, and a collision avoidance reported as violated.
"""

from __future__ import annotations

import numpy as np
import pytest
from coraplex.plans.failures import (
    MotionMadeNoProgress,
    MotionViolatedCollisionAvoidance,
)
from giskardpy.motion_statechart.exceptions import CollisionViolatedError
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.collision_checking.collision_variable_managers import (
    ViolatedCollision,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.action_trials import TriedAction
from llm_reasoner.inner_world.failure_evidence import BodyClearance, FailureEvidence
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import WatchedBodies

from .scene_names import RobotBodyName
from .test_action_trials import (
    torso_targets,
    try_raising_the_torso,
)


# %% a motion held back by what is in its way
@pytest.fixture
def stalled_below_the_slab(
    pr2_world_copy: World, lone_robot: PR2, slab_above_the_lone_robot: Body
) -> tuple[TriedAction, dict[str, float]]:
    """
    :return: How raising the torso went below the slab, and where the torso's joints
        were when it stalled.
    """
    mirror = PhysicsMirror(believed_world=pr2_world_copy)
    stalled = try_raising_the_torso(
        mirror=mirror, robot=lone_robot, watched=WatchedBodies(bodies=[])
    )
    mirror.stop()
    return stalled


def test_the_kind_of_failure_is_told(stalled_below_the_slab):
    tried, _ = stalled_below_the_slab

    assert tried.evidence.failure_kind == MotionMadeNoProgress.__name__
    assert tried.evidence.message == tried.failure.error_message()


def test_a_stalled_task_is_told_with_the_error_it_was_left_with(
    stalled_below_the_slab, lone_robot
):
    """
    The task raising the torso is left as far from its goal as the joint furthest from
    its raised position.
    """
    tried, at_the_stall = stalled_below_the_slab
    targets = torso_targets(robot=lone_robot, state=TorsoState.HIGH)

    (stalled,) = tried.evidence.stalled_tasks

    assert stalled.error == pytest.approx(
        max(abs(targets[name] - at_the_stall[name]) for name in targets), abs=1e-3
    )
    assert stalled.error > stalled.threshold


def test_what_held_the_robot_back_is_told_with_how_close_it_came(
    stalled_below_the_slab, slab_above_the_lone_robot
):
    tried, _ = stalled_below_the_slab
    close_bodies = tried.evidence.close_bodies

    assert {clearance.other_body for clearance in close_bodies} == {
        str(slab_above_the_lone_robot.name)
    }
    assert [
        clearance.distance < clearance.required_distance for clearance in close_bodies
    ] == [True] * len(close_bodies)


def test_a_stall_violates_no_collision_and_meets_no_joint_limit(
    stalled_below_the_slab,
):
    tried, _ = stalled_below_the_slab

    assert (
        tried.evidence.violated_collisions,
        tried.evidence.blocked_joint_limits,
    ) == ([], [])


# %% an action that succeeded
def test_an_action_that_succeeded_leaves_no_evidence(
    pr2_world_copy, lone_robot, lone_robot_mirror
):
    tried, _ = try_raising_the_torso(
        mirror=lone_robot_mirror, robot=lone_robot, watched=WatchedBodies(bodies=[])
    )

    assert tried.evidence is None


# %% a violated collision avoidance
def test_a_violated_collision_is_told_with_the_robot_body_first(
    pr2_world_copy, lone_robot, slab_above_the_lone_robot
):
    """
    The world's collisions are checked, as they are while an action is tried.
    """
    pr2_world_copy.collision_manager.update_collision_matrix()
    palm = pr2_world_copy.get_body_by_name(RobotBodyName.RIGHT_PALM)
    failure = MotionViolatedCollisionAvoidance(
        violation=CollisionViolatedError(
            violated_collisions=[
                ViolatedCollision(
                    closest_points=ClosestPoints(
                        body_a=slab_above_the_lone_robot,
                        body_b=palm,
                        distance=0.01,
                        root_P_point_on_body_a=np.zeros(4),
                        root_P_point_on_body_b=np.zeros(4),
                        root_V_contact_normal_from_b_to_a=np.zeros(4),
                    ),
                    violated_distance=0.05,
                )
            ]
        )
    )

    evidence = FailureEvidence.from_failure(
        failure=failure, robot=lone_robot, world=pr2_world_copy
    )

    assert evidence.violated_collisions == [
        BodyClearance(
            body=str(palm.name),
            other_body=str(slab_above_the_lone_robot.name),
            distance=0.01,
            required_distance=0.05,
        )
    ]
