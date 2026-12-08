"""
Where the robot of the believed world could stand to reach a place with one of its
arms.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import islice

from coraplex.locations.locations import ReachabilityLocation
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from cramph.context import StatechartContext
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from semantic_digital_twin.world import World


# %% how standing poses are taken
class StandingPoseMethod(StrEnum):
    """
    How standing poses are taken, in the words a model is told.
    """

    SAMPLED_AT_THE_REACH_OF_THE_ARM = (
        "sampled on the floor where the robot's base is clear of the surroundings, "
        "around the distance the arm reaches from what is to be reached, and facing "
        "it; none was tried"
    )
    """
    Poses sampled from a map of the free floor at the arm's reach, none of them tried.
    """


# %% the standing poses
@dataclass(kw_only=True)
class StandingPoses:
    """
    Offers poses on the floor from which the robot could reach a place with an arm,
    sampled and not tried.
    """

    world: World
    """
    The world the robot stands in.
    """

    poses_offered: int = 5
    """
    How many poses are given at most.
    """

    sampling_seed: int = 0
    """
    The seed the poses are sampled with, so that every asking gives the same ones.
    """

    def reaching(self, *, target_pose: Pose, arm: Arm) -> list[Pose2D]:
        """
        :param target_pose: What the arm is to reach; given relative to a body, it is
            where that body is now.
        :param arm: The arm to reach it with.
        :return: Where the robot of the arm could stand, in the frame of the world,
            in the order they were sampled.
        """
        (robot,) = [
            robot
            for robot in self.world.get_semantic_annotations_by_type(AbstractRobot)
            if any(arm is own for own in robot.all_arms)
        ]
        context = StatechartContext.with_extensions(
            world=self.world,
            extensions=[
                RobotAccess(robot=robot),
                StatementGrounding(sampling_seed=self.sampling_seed),
            ],
        )
        return list(
            islice(
                ReachabilityLocation(target_pose=target_pose, arm=arm, context=context),
                self.poses_offered,
            )
        )
