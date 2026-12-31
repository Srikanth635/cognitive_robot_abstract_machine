"""
How far the robot stays away from furniture and walls while it drives.

The number comes from what our systems say. Where the robot can stand is up to Coraplex,
and the digital twin says how much room there is on the way.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.actions.core.exceptions import (
    NavigationGoalOutsideFreeSpace,
)
from cramph.context import StatechartContext
from krrood.entity_query_language.factories import a, variable_from
from krrood.entity_query_language.predicate import (
    RenderedFields,
    SymbolicFunction,
    symbolic_function,
)
from krrood.entity_query_language.query.match import Match
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.reasoning.robot_predicates import is_pose_free_for_robot

from kr_systems.coordinator.cram.reaching.ways_for_the_robot import WaysForTheRobot


@dataclass(eq=False, repr=False, kw_only=True)
class NavigateWithArmsAction(PathPlanningNavigateAction):
    """
    Drives as Coraplex does, along a way that the whole robot fits through.

    Coraplex plans the way for a circle around the base. Arms reach further out than
    that, and a base that drives sideways gets through where the circle does not. If it
    is too tight already where the robot stands, the way of Coraplex is tried.
    """

    def _path(self) -> list[Pose2Dimensional]:
        ways = WaysForTheRobot.now(robot=self.robot, clearance=self.obstacle_clearance)
        if not ways.begins:
            return super()._path()
        way = ways.to(goal=self.planar_goal_pose)
        if way is None:
            raise NavigationGoalOutsideFreeSpace(goal=self.planar_goal_pose)
        return way


@dataclass(kw_only=True, eq=False)
class ObstacleClearance:
    """
    The clearance that was decided for a drive, and how much of it there is room for.

    Without room for all of it, the robot drives with less of it rather than not at all.
    """

    context: StatechartContext
    """
    What knows the world and the robot.
    """

    decided: float = 0.0
    """
    How far the robot is to stay away, in m.
    """

    shares: tuple[float, ...] = (1.0, 0.5)
    """
    How much of it is tried, the most first.

    If there is no room for the last one either, nothing is left of it.
    """

    def clearance_at(self, *, position: Pose2Dimensional) -> float:
        """
        :param position: Where the robot is to stand in the end.
        :return: The most of the decided clearance with which there is a way there, in m.
        """
        tried = (self.decided * each for each in self.shares if self.decided > 0)
        return next(
            (each for each in tried if self.has_way(to=position, clearance=each)), 0.0
        )

    def sort_by_room(
        self, *, positions: list[Pose2Dimensional]
    ) -> list[Pose2Dimensional]:
        """
        :return: The positions with those first that leave the most clearance, and
            otherwise in the order that they came in.
        """
        return sorted(
            positions, key=lambda each: self.clearance_at(position=each), reverse=True
        )

    def has_way(self, *, to: Pose2Dimensional, clearance: float = 0.0) -> bool:
        """
        :return: Whether the robot, with its arms and what it holds, gets there with the
            clearance.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        ways = WaysForTheRobot.now(robot=robot, clearance=clearance)
        if not ways.begins:
            # with less clearance there may be more to say, and without any a try tells
            return clearance == 0
        return ways.leads(to=to)


@symbolic_function
def is_there_a_way(clearance: ObstacleClearance, position: Pose2Dimensional) -> bool:
    """
    :return: Whether the robot can drive to a position at all, which it cannot if that
        is behind a wall or inside of furniture.
    """
    return clearance.has_way(to=position)


@symbolic_function
def has_room_for_the_base(
    clearance: ObstacleClearance, position: Pose2Dimensional
) -> bool:
    """
    Where there is a way to a position, the exact shape of the whole robot was looked at
    there already. The box around its base has corners that the base does not have, which
    are in the way beside an open drawer.

    :param position: A position that there is a way to, as far as that is known.
    :return: Whether the base touches nothing there.
    """
    robot = clearance.context.require_extension(extension_type=RobotAccess).robot
    if WaysForTheRobot.now(robot=robot).begins:
        return True
    return is_pose_free_for_robot(robot=robot, pose=position.pose)


@dataclass(kw_only=True, eq=False)
class ClearanceOnTheWay(SymbolicFunction):
    """
    How much of the decided clearance there is room for on the way to a position.
    """

    position: Pose2Dimensional
    """
    Where the robot stands in the end.
    """

    clearance: ObstacleClearance
    """
    What was decided.
    """

    def __call__(self) -> list[float]:
        return [self.clearance.clearance_at(position=self.position)]

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["position"], function_class=cls
        )


def driving(
    position: Pose2Dimensional, clearance: ObstacleClearance
) -> Match[NavigateWithArmsAction]:
    """
    With Coraplex's path planning the robot goes around walls and furniture, and a
    position without a way to it is passed over. The digital twin has to know a floor
    for that.

    :param position: The variable for where the robot stands in the end.
    :param clearance: How far it is to stay away from obstacles.
    :return: The step that drives there.
    """
    kept = ClearanceOnTheWay(position=position, clearance=clearance)
    return a(NavigateWithArmsAction)(
        planar_goal_pose=position, obstacle_clearance=variable_from(kept)
    )
