"""
What a failed action leaves to tell why it failed: the motions that stopped short of
their goal and by how much, the joint limits they ran into, and the bodies collision
avoidance kept the robot from or found too close, all read where the motion stopped.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.plans.failures import (
    MotionMadeNoProgress,
    MotionViolatedCollisionAvoidance,
    PlanFailure,
)
from giskardpy.motion_statechart.exceptions import PositionLimitBlockedError
from giskardpy.motion_statechart.graph_node import ConvergingTask
from semantic_digital_twin.collision_checking.collision_detector import ClosestPoints
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.degree_of_freedom import (
    PositionLimitSide,
)
from typing_extensions import Self


# %% the parts of the evidence
@dataclass(frozen=True, kw_only=True)
class StalledTask:
    """
    A task of a motion that stopped approaching its goal.
    """

    name: str
    """
    The unique name of the task in its motion.
    """

    error: float
    """
    How far the task was left from its goal, in the task's own unit.
    """

    threshold: float
    """
    The error within which the task counts as having reached its goal.
    """

    @classmethod
    def from_task(cls, *, task: ConvergingTask) -> Self:
        """
        :return: The task, with the error it has in its world as that world stands.
        """
        return cls(
            name=task.unique_name,
            error=task.error_signal.evaluate().item(),
            threshold=task.threshold,
        )


@dataclass(frozen=True, kw_only=True)
class BlockedJointLimit:
    """
    A position limit a degree of freedom lay at while a stalled task needed it to move
    past.
    """

    degree_of_freedom: str
    """
    The name of the degree of freedom.
    """

    side: PositionLimitSide
    """
    Which of its two limits it lay at.
    """

    task: str
    """
    The unique name of the task the limit blocked.
    """


@dataclass(frozen=True, kw_only=True)
class BodyClearance:
    """
    How far apart two bodies were, beside the distance they had to keep.
    """

    body: str
    """
    The name of the first body, the robot's when one of the two is.
    """

    other_body: str
    """
    The name of the second body.
    """

    distance: float
    """
    The distance between the two bodies, in metres.
    """

    required_distance: float
    """
    The distance, in metres, the two bodies had to keep.
    """

    @classmethod
    def from_closest_points(
        cls,
        *,
        closest_points: ClosestPoints,
        required_distance: float,
        robot: AbstractRobot,
    ) -> Self:
        """
        :param robot: The robot whose body is named first.
        :return: The clearance of the two bodies the closest points lie on.
        """
        robot_bodies = set(robot.bodies)
        ordered = (
            closest_points.reverse()
            if closest_points.body_a not in robot_bodies
            and closest_points.body_b in robot_bodies
            else closest_points
        )
        return cls(
            body=str(ordered.body_a.name),
            other_body=str(ordered.body_b.name),
            distance=ordered.distance,
            required_distance=required_distance,
        )


# %% the evidence
@dataclass(frozen=True, kw_only=True)
class FailureEvidence:
    """
    What tells why an action of a robot failed, read where its motion stopped.
    """

    failure_kind: str
    """
    The name of the class of the failure.
    """

    message: str
    """
    The failure's own wording of what went wrong.
    """

    stalled_tasks: list[StalledTask]
    """
    The tasks that stopped approaching their goal.
    """

    blocked_joint_limits: list[BlockedJointLimit]
    """
    The joint limits that kept stalled tasks from their goal.
    """

    violated_collisions: list[BodyClearance]
    """
    The bodies that came closer than collision avoidance allows, each beside the
    distance below which they count as colliding.
    """

    close_bodies: list[BodyClearance]
    """
    The bodies the robot's collision avoidance found near each other where the motion
    stopped, nearest first, each beside the buffer it keeps them apart by.
    """

    @classmethod
    def from_failure(
        cls, *, failure: PlanFailure, robot: AbstractRobot, world: World
    ) -> Self:
        """
        :param failure: Why the action failed.
        :param robot: The robot that performed it, of :paramref:`world`.
        :param world: The world the action failed in, as the failure left it.
        :return: The evidence of the failure.
        """
        return cls(
            failure_kind=type(failure).__name__,
            message=failure.error_message(),
            stalled_tasks=cls._stalled_tasks(failure=failure),
            blocked_joint_limits=cls._blocked_joint_limits(failure=failure),
            violated_collisions=cls._violated_collisions(failure=failure, robot=robot),
            close_bodies=cls._close_bodies(world=world, robot=robot),
        )

    @staticmethod
    def _stalled_tasks(*, failure: PlanFailure) -> list[StalledTask]:
        """
        :return: The tasks a stalled motion names, none for another failure.
        """
        if not isinstance(failure, MotionMadeNoProgress):
            return []
        return [
            StalledTask.from_task(task=task)
            for task in failure.no_progress.stalled_tasks
        ]

    @staticmethod
    def _blocked_joint_limits(*, failure: PlanFailure) -> list[BlockedJointLimit]:
        """
        :return: The joint limits a stalled motion names, none for another failure.
        """
        if not isinstance(failure, MotionMadeNoProgress) or not isinstance(
            failure.no_progress, PositionLimitBlockedError
        ):
            return []
        return [
            BlockedJointLimit(
                degree_of_freedom=str(blocked.degree_of_freedom.name),
                side=blocked.side,
                task=blocked.task.unique_name,
            )
            for blocked in failure.no_progress.blocked_position_limits
        ]

    @staticmethod
    def _violated_collisions(
        *, failure: PlanFailure, robot: AbstractRobot
    ) -> list[BodyClearance]:
        """
        :return: The collisions a violation names, none for another failure.
        """
        if not isinstance(failure, MotionViolatedCollisionAvoidance):
            return []
        return [
            BodyClearance.from_closest_points(
                closest_points=violated.closest_points,
                required_distance=violated.violated_distance,
                robot=robot,
            )
            for violated in failure.violation.violated_collisions
        ]

    @staticmethod
    def _close_bodies(*, world: World, robot: AbstractRobot) -> list[BodyClearance]:
        """
        :return: The bodies the world's collision checking finds near each other, under
            the collision rules in force.
        """
        manager = world.collision_manager
        return [
            BodyClearance.from_closest_points(
                closest_points=contact,
                required_distance=manager.get_buffer_zone_distance(
                    contact.body_a, contact.body_b
                ),
                robot=robot,
            )
            for contact in sorted(
                manager.compute_collisions().contacts,
                key=lambda contact: contact.distance,
            )
        ]
