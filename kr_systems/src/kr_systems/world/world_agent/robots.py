"""
What a robot can do, by what the digital twin says of its parts.

No robot is known by name here, so each question fits every robot that CRAM can load.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Pose3Dimensional

from kr_systems import (
    CanChangeUnnoticed,
    StaysWhileThingsMove,
    DOES_NOT_APPLY,
    NOT_KNOWN,
    DoesNotApply,
    NotKnown,
    ValueOf,
    YesOrNo,
)
from kr_systems.cram_interface.robots import (
    AbstractRobot,
    Arm,
    Camera,
    EndEffector,
    HasMobileBase,
    HasTwoFingers,
    is_gripper_holding_something,
)
from kr_systems.cram_interface.things import HasRootBody, IsGraspable
from kr_systems.cram_interface.world import Body
from kr_systems.world.world_agent.grasps import Approach, open_hand_of
from kr_systems.world.world_agent.in_hand import IsInHand
from kr_systems.world.world_agent.reach import reach_from_anywhere_of
from kr_systems.world.world_agent.things import body_of

# %% its hands


@dataclass(eq=False, kw_only=True)
class HandsOf(StaysWhileThingsMove, ValueOf):
    """
    The hands of a robot, in the order of its arms.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "robot"

    def __call__(self) -> list[EndEffector]:
        return [each.end_effector for each in self.robot.all_arms]


@dataclass(eq=False, kw_only=True)
class IsFree(YesOrNo):
    """
    Whether a hand holds nothing.
    """

    hand: EndEffector
    """
    The hand.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "hand"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        return not (
            is_gripper_holding_something(self.hand)
            or any(
                IsInHand(thing=each, hand=self.hand).said
                for each in self.hand._world.get_semantic_annotations_by_type(
                    semantic_annotation_type=IsGraspable
                )
            )
        )


@dataclass(eq=False, kw_only=True)
class HeldBy(ValueOf):
    """
    The arm that has something in its hand, or None if none has.

    Any robot in the world counts, and :class:`IsInHand` tells.
    """

    thing: HasRootBody | Body
    """
    What may be held, or its body.
    """

    def __call__(self) -> Arm | None:
        body = body_of(self.thing)
        robots = body._world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        return next(
            (
                arm
                for robot in robots
                for arm in robot.all_arms
                if IsInHand(hand=arm.end_effector, thing=body).said
            ),
            None,
        )


@dataclass(eq=False, kw_only=True)
class OpeningWidthOf(StaysWhileThingsMove, ValueOf):
    """
    How far apart the fingers of an open hand are, in metres.

    It is not known for a hand without two fingers, since CRAM does not measure such a
    hand.
    """

    hand: EndEffector
    """
    The hand.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "hand"

    def __call__(self) -> float | NotKnown:
        if not isinstance(self.hand, HasTwoFingers):
            return NOT_KNOWN
        return open_hand_of(self.hand).opening


# %% how it gets somewhere


@dataclass(eq=False, kw_only=True)
class CanDrive(StaysWhileThingsMove, YesOrNo):
    """
    Whether a robot gets from one place to another.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "robot"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        return isinstance(self.robot, HasMobileBase)


@dataclass(eq=False, kw_only=True)
class DrivesWhileReaching(CanChangeUnnoticed, YesOrNo):
    """
    Whether the base of a robot moves along while its arm does.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "robot"

    @property
    def said(self) -> bool:
        """
        Yes or no, which is no for a robot that does not drive at all.
        """
        return (
            isinstance(self.robot, HasMobileBase)
            and self.robot.mobile_base.full_body_controlled
        )


@dataclass(eq=False, kw_only=True)
class HighestReachOf(StaysWhileThingsMove, ValueOf):
    """
    How high above the floor an arm can hold something at most, in metres, if its hand
    comes from some direction.

    It is not known for a hand without two fingers, and does not apply to a robot that
    does not drive, whose reach differs from place to place.
    """

    arm: Arm
    """
    The arm.
    """

    approach: Approach
    """
    Where the hand comes from.
    """

    step: float = 0.05
    """
    How far apart the heights are that are tried, in metres.
    """

    up_to: float = 3.0
    """
    The height up to which it is tried, in metres.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "arm"

    def __call__(self) -> float | NotKnown | DoesNotApply:
        if not isinstance(self.arm._robot, HasMobileBase):
            return DOES_NOT_APPLY
        if not isinstance(self.arm.end_effector, HasTwoFingers):
            return NOT_KNOWN
        heights = np.arange(0.0, self.up_to + self.step / 2, self.step)
        reach = reach_from_anywhere_of(self.arm).reach
        stands = reach.robot.root.global_transform.to_np()
        reached = reach.which_get_along(
            ways=[[self._world_T_tool(height=each, stands=stands)] for each in heights],
            stands=stands,
        )
        if not any(reached):
            return DOES_NOT_APPLY
        return round(float(heights[reached].max()), 3)

    def _world_T_tool(self, *, height: float, stands: np.ndarray) -> np.ndarray:
        """
        :param height: How high the thing in the hand is above the floor that the robot
            stands on.
        :param stands: Where the robot stands.
        :return: Where the frame of the tool is then.
        """
        grasp = Pose3Dimensional.from_xyz_rpy(
            x=stands[0, 3],
            y=stands[1, 3],
            z=stands[2, 3] + height,
            pitch=np.radians(self.approach.steepness),
            reference_frame=self.arm._world.root,
        )
        goal = self.arm.end_effector.tool_frame_goal_for_grasp(grasp_pose=grasp)
        return goal.reference_frame.global_transform.to_np() @ goal.to_np()


# %% what it sees with


@dataclass(eq=False, kw_only=True)
class HasCamera(StaysWhileThingsMove, YesOrNo):
    """
    Whether a robot has a camera.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "robot"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        return any(isinstance(each, Camera) for each in self.robot.all_sensors)
