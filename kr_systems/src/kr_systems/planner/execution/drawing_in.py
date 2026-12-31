"""
Pulls the arms in without tilting what they hold.

Coraplex parks an arm by its joints, and that turns the hand. So the arm that had to keep
something upright stayed where it was after picking up, stretched out over the counter or
into the drawer, and the robot found no way out of there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.align_planes import KeepHeldBodyUpright
from giskardpy.motion_statechart.tasks.cartesian_tasks import DistanceAlongAxis
from coraplex.robot_plans.actions.base import ParallelAction
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.robot_parts import Arm


@dataclass(eq=False, repr=False, kw_only=True)
class DrawInArmsAction(ParallelAction):
    """
    Brings each hand over the spot of the floor that it is over when its arm is parked,
    while what it holds stays upright.

    How high the hand is there is left to the robot, and also how it is turned about the
    vertical, since not every way of holding something allows the height of the parked
    hand.
    """

    arms: list[Arm]
    """
    The arms that are pulled in, whether they hold something or not.
    """

    threshold: float = 0.05
    """
    How far off the hand may be in the end, in m. Only the room that the robot takes up
    matters.
    """

    def create_steps(self) -> list[StatechartNode]:
        return [step for arm in self.arms for step in self._draw_in(arm=arm)]

    def _draw_in(self, *, arm: Arm) -> list[StatechartNode]:
        """
        :return: What pulls one arm in.
        """
        base, hand = self.robot.root, arm.end_effector
        x, y, _ = self._parked(arm=arm)
        over_the_spot = [
            DistanceAlongAxis(
                root_link=base,
                tip_point=Point3Dimensional(reference_frame=hand.tool_frame),
                reference_point=Point3Dimensional(reference_frame=base),
                axis=axis,
                distance=float(distance),
                threshold=self.threshold,
            )
            for axis, distance in (
                (Vector3Dimensional.X(reference_frame=base), x),
                (Vector3Dimensional.Y(reference_frame=base), y),
            )
        ]
        upright = KeepHeldBodyUpright(root_link=self.world.root, end_effector=hand)
        return [*over_the_spot, upright]

    def _parked(self, *, arm: Arm) -> np.ndarray:
        """
        :return: Where the hand is when the arm is parked, seen from the base.
        """
        parked = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        with self.world.reset_state_context():
            for joint, position in zip(parked.connections, parked.target_values):
                joint.position = position
            self.world.notify_state_change()
            base_T_hand = self.world.compute_forward_kinematics(
                root=self.robot.root, tip=arm.end_effector.tool_frame
            )
        return base_T_hand.to_np()[:3, 3]
