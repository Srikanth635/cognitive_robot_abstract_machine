"""
Gets a hand free that touches something after a step has failed.

Coraplex begins nothing while the robot touches what it should not, so one failure would
make every later step fail as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from krrood_spatial_math.spatial_types import Pose3Dimensional
from scipy.spatial.transform import Rotation
from semantic_digital_twin.collision_checking.collision_matrix import (
    CollisionCheck,
    CollisionMatrix,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(kw_only=True)
class BackingOff:
    """
    Takes a hand back the way it points away from, which is how it got there.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    distance: float = 0.1
    """
    How far the hand goes back, in metres.
    """

    def steps(self) -> list[MoveManipulatorAction]:
        """
        :return: Taking back every hand that touches something.
        """
        return [
            MoveManipulatorAction(
                arm=arm, goal_pose=self._behind(arm=arm), allow_gripper_collision=True
            )
            for arm in self.robot.all_arms
            if self.is_touching(arm=arm)
        ]

    def is_touching(self, *, arm: Arm) -> bool:
        """
        :return: Whether a hand is in something that is neither the robot nor held.
        """
        hand = arm.end_effector.bodies_with_collision
        own = {*self.robot.bodies}
        for each in self.robot.all_arms:
            own.update(self._carried_by(body=each.end_effector.tool_frame))
        checks = {
            CollisionCheck.create_and_validate(body_a=one, body_b=other, distance=0.0)
            for one in hand
            for other in self.robot._world.bodies_with_collision
            if other not in own
        }
        found = self.robot._world.collision_manager.collision_detector.check_collisions(
            collision_matrix=CollisionMatrix(collision_checks=checks)
        )
        return any(contact.distance < 0 for contact in found.contacts)

    def _carried_by(self, *, body: Body) -> list[Body]:
        """
        :return: Everything that hangs from a body.
        """
        children = body.child_kinematic_structure_entities
        return [
            each
            for child in children
            for each in (child, *self._carried_by(body=child))
        ]

    def _behind(self, *, arm: Arm) -> Pose3Dimensional:
        """
        :return: Where the hand goes, turned as it is.
        """
        hand = arm.end_effector
        world_T_hand = hand.tool_frame.global_transform.to_np().copy()
        points_to = world_T_hand[:3, :3] @ hand.approach_axis.to_np()[:3]
        points_to /= np.linalg.norm(points_to)
        world_T_hand[:3, 3] -= self.distance * points_to
        x, y, z = map(float, world_T_hand[:3, 3])
        turned = Rotation.from_matrix(world_T_hand[:3, :3]).as_quat()
        quat_x, quat_y, quat_z, quat_w = map(float, turned)
        return Pose3Dimensional.from_xyz_quaternion(
            pos_x=x,
            pos_y=y,
            pos_z=z,
            quat_x=quat_x,
            quat_y=quat_y,
            quat_z=quat_z,
            quat_w=quat_w,
            reference_frame=self.robot._world.root,
        )
