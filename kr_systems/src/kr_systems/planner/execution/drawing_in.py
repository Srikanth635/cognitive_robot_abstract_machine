"""
Pulls the arms in without tilting what they hold.

Coraplex parks an arm by its joints, and that turns the hand. So the arm that had to
keep something upright stayed where it was after picking up, stretched out over the
counter or into the drawer, and the robot found no way out of there.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from kr_systems.cram_interface.actions import ParallelAction
from kr_systems.cram_interface.motions import (
    DistanceAlongAxis,
    KeepHeldBodyUpright,
    Stalled,
)
from kr_systems.cram_interface.robots import Arm, StaticJointState
from kr_systems.cram_interface.statecharts import Parallel, StatechartNode
from krrood_spatial_math.spatial_types import Point3Dimensional, Vector3Dimensional


@dataclass(eq=False, repr=False, kw_only=True)
class DrawInArmsAction(ParallelAction):
    """
    Brings each hand over the spot of the floor that it is over when its arm is parked,
    or as close as the joints allow, while what it holds stays upright.

    How high the hand is there, and how it is turned about the vertical, is left open.
    """

    arms: list[Arm]
    """
    The arms that are pulled in, whether they hold something or not.
    """

    threshold: float = 0.05
    """
    How far off the hand may be in the end, in m.

    Only the room that the robot takes up matters.
    """

    seconds_without_progress: float = 2.0
    """
    After how long a hand that comes no closer counts as close enough, in simulated
    time.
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
            self._come_as_close_as_possible(
                task=DistanceAlongAxis(
                    root_link=base,
                    tip_point=Point3Dimensional(reference_frame=hand.tool_frame),
                    reference_point=Point3Dimensional(reference_frame=base),
                    axis=axis,
                    distance=float(distance),
                    threshold=self.threshold,
                )
            )
            for axis, distance in (
                (Vector3Dimensional.X(reference_frame=base), x),
                (Vector3Dimensional.Y(reference_frame=base), y),
            )
        ]
        upright = KeepHeldBodyUpright(root_link=self.world.root, end_effector=hand)
        return [*over_the_spot, upright]

    def _come_as_close_as_possible(self, *, task: DistanceAlongAxis) -> Parallel:
        """
        :return: What is done once the task is, or once it gets no further.
        """
        timeout = timedelta(seconds=self.seconds_without_progress)
        return Parallel(
            nodes=[task, Stalled(monitored_node=task, timeout=timeout)],
            minimum_success=1,
        )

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
