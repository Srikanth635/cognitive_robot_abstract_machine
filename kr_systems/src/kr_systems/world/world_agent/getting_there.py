"""
Whether the robot gets to a place and can stand there.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

from kr_systems import NOT_KNOWN, NotKnown, YesOrNo
from kr_systems.cram_interface.robots import AbstractRobot, is_pose_free_for_robot
from kr_systems.world.world_agent.ways_for_the_robot import WaysForTheRobot


@dataclass(eq=False, kw_only=True)
class CanStandAt(YesOrNo):
    """
    Whether a robot gets to a place and touches nothing there.

    If nobody can tell where its way begins, only the box around its base is looked at,
    as CRAM does. That has corners that the base does not have.
    """

    position: Pose2Dimensional
    """
    Where the robot would stand.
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
        return "position"

    @property
    def said(self) -> bool:
        """
        Yes or no.
        """
        has_way = HasWayTo(position=self.position, robot=self.robot).said
        if has_way is not NOT_KNOWN:
            return has_way
        return is_pose_free_for_robot(robot=self.robot, pose=self.position.pose)


@dataclass(eq=False, kw_only=True)
class HasWayTo(YesOrNo):
    """
    Whether the whole robot, with its arms and what it holds, gets to a place.
    """

    position: Pose2Dimensional
    """
    Where the robot would stand.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    clearance: float = 0.0
    """
    How far it stays away from everything on the way, in metres.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "position"

    @property
    def said(self) -> bool | NotKnown:
        """
        Yes or no, or not known if the robot stands so tight that nothing can be said of
        where its way begins.
        """
        ways = WaysForTheRobot.now(robot=self.robot, clearance=self.clearance)
        return ways.leads(to=self.position) if ways.begins else NOT_KNOWN
