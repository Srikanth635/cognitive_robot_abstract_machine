"""
Where the hand goes in an action, asked before the robot chooses where it stands.

Coraplex samples standing positions by their distance from one point. Whether the arm
gets from there to everything that the action does with the hand depends on much more:
how high it is, from where the hand comes, and how far something is moved along its
joint. All of that is known once the action has its grasp and its arm, wherever the robot
is going to stand. So it is written out as Coraplex does it, whatever action it is, and
the joints say from which positions it can be done.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.failures import PlanFailure
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.base import Action
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood.entity_query_language.predicate import symbolic_function
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any

from kr_systems.coordinator.cram.reaching.reach_before_trying import (
    BackOffPastTheHandle,
    ReachBeforeTrying,
    Stop,
    WhereTheHandGoes,
)
from kr_systems.coordinator.cram.reaching.reach_of_an_arm import ReachOfAnArm
from kr_systems.coordinator.cram.reaching.room_for_the_base import RoomForTheBase


def _key(*, arm: Arm, grasp: GraspCandidate) -> tuple[str, bytes]:
    """
    :return: What tells one way of taking hold from another one.
    """
    pose = grasp.grasp_pose
    return f"{arm.name} {pose.reference_frame.id}", pose.to_np().round(4).tobytes()


@dataclass(kw_only=True, eq=False)
class HandOnItsWay:
    """
    Tells where an action brings the hand with a grasp and an arm, and from where the
    joints allow it.
    """

    context: StatechartContext
    """
    What knows the world and the robot.
    """

    action: type[Action]
    """
    What is done.
    """

    grasp_field: str
    """
    The field of the action that says how something is grasped.
    """

    stated: dict[str, Any] = field(default_factory=dict)
    """
    What else is known of the action, by the field.
    """

    look: ReachBeforeTrying = field(default_factory=ReachBeforeTrying)
    """
    What tells whether the hand has room at a pose.
    """

    steps: int = 30
    """
    How many steps the search for the joints takes at most. A hand that is not there by
    then does not get there with twice as many.
    """

    room: RoomForTheBase = field(init=False, repr=False)
    """
    What tells how much room the base has where the robot stands.
    """

    _seen_at: tuple[int, int] | None = field(default=None, init=False, repr=False)
    """
    The state of the world that the ways are known for.
    """

    _ways: dict[tuple, list[Stop] | None] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The way of the hand for an arm and a grasp; none if there is none.
    """

    _reached: dict[tuple, bool] = field(default_factory=dict, init=False, repr=False)
    """
    For a way and a standing position, whether the hand gets along.
    """

    _reaches: dict[str, ReachOfAnArm] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The reach of each arm.
    """

    def __post_init__(self) -> None:
        """
        Has the room looked at in the same world.
        """
        self.room = RoomForTheBase(context=self.context)

    # %% where the hand goes

    def ways(self, *, arm: Arm, grasps: list[GraspCandidate]) -> list[list[Stop]]:
        """
        :return: The way of the hand for each of the grasps that can be done at all. What
            Coraplex cannot write out has none.
        """
        self._forget_what_changed()
        for each in grasps:
            key = _key(arm=arm, grasp=each)
            if key not in self._ways:
                self._ways[key] = self._way(arm=arm, grasp=each)
        # to write it out moves the hand for a moment, and then it is as before
        self._seen_at = self._now
        found = (self._ways[_key(arm=arm, grasp=each)] for each in grasps)
        return [each for each in found if each]

    @property
    def _now(self) -> tuple[int, int]:
        """
        The versions of what there is in the world and of where it is.
        """
        world = self.context.world
        return world.get_world_model_manager().version, world.state.version

    def _forget_what_changed(self) -> None:
        """
        Starts anew once something in the world has moved.
        """
        if self._seen_at != self._now:
            self._ways, self._reached, self._reaches = {}, {}, {}

    def _way(self, *, arm: Arm, grasp: GraspCandidate) -> list[Stop] | None:
        """
        :return: The poses of the hand, or none if it has no room at one of them or gets
            there from nowhere.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        context = StatechartContext.with_extensions(
            world=self.context.world,
            extensions=[
                RobotAccess(robot=robot),
                PlanRewriting(transformations=[BackOffPastTheHandle()]),
            ],
        )
        values = {**self.stated, "arm": arm, self.grasp_field: grasp}
        try:
            action = self.action(**values)
            Statechart(context=context).add_node(node=action)
            stops = [*WhereTheHandGoes(robot=robot).of(action=action)]
            self.look.look_for_room(
                stops=stops, robot=robot, taken=[grasp.graspable]
            )
        except PlanFailure:
            return None
        return stops if self._is_reached_from_somewhere(arm=arm, stops=stops) else None

    def _is_reached_from_somewhere(self, *, arm: Arm, stops: list[Stop]) -> bool:
        """
        :return: Whether there is any position from which the arm gets to each of the
            poses, one by one. If not, as for something too high up to take it from
            above, there is no need to look for one.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        reach = ReachOfAnArm(robot=robot, arm=arm, is_base_free=True)
        for stop in stops:
            below = robot.root.global_transform.to_np().copy()
            below[:2, 3] = stop.world_T_hand[:2, 3]
            if not all(reach.which_get_along(ways=[[stop.world_T_hand]], stands=below)):
                return False
        return True

    # %% from where it gets there

    def in_reach(
        self, *, arm: Arm, grasps: list[GraspCandidate], standing: Pose2Dimensional
    ) -> list[GraspCandidate]:
        """
        :return: The grasps with which the arm gets along the whole way of the hand from
            a standing position.
        """
        self.ways(arm=arm, grasps=grasps)
        world = self.context.world
        stands = world.transform(
            spatial_object=standing.pose, target_frame=world.root
        ).to_np()
        keys = [_key(arm=arm, grasp=each) for each in grasps]
        at = stands.round(4).tobytes()
        unknown = [
            key for key in keys if self._ways[key] and (key, at) not in self._reached
        ]
        if unknown and self.room.at(stands=stands) <= 0:
            self._reached |= {(key, at): False for key in unknown}
        elif unknown:
            answers = self._reach_of(arm=arm).which_get_along(
                ways=[[x.world_T_hand for x in self._ways[key]] for key in unknown],
                stands=stands,
            )
            self._reached |= {
                (key, at): answer
                and self._stays_beside(stops=self._ways[key], stands=stands)
                for key, answer in zip(unknown, answers, strict=True)
            }
        return [
            each
            for each, key in zip(grasps, keys, strict=True)
            if self._reached.get((key, at), False)
        ]

    def _stays_beside(self, *, stops: list[Stop], stands: np.ndarray) -> bool:
        """
        :param stands: Where the robot stands.
        :return: Whether the base is out of the way of everything that the hand moves
            along its joint, such as a drawer that comes out. One that drives while the
            arm moves gets out of the way itself.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        if getattr(robot.mobile_base, "full_body_controlled", False):
            return True
        stands_T_world = np.linalg.inv(stands)
        looked_at = set()
        for stop in stops:
            for body in self._moved_by(stop=stop):
                at = stands_T_world @ stop.pose_of(body=body)
                if (body, at.round(4).tobytes()) in looked_at:
                    continue
                looked_at.add((body, at.round(4).tobytes()))
                if self.room.beside(body=body, at=at) <= 0:
                    return False
        return True

    def _moved_by(self, *, stop: Stop) -> list[Body]:
        """
        :return: Everything that hangs on a joint that the hand has moved by then.
        """
        world = self.context.world
        return [
            body
            for joint in stop.moved
            for body in world.get_kinematic_structure_entities_of_branch(
                root=joint.child
            )
            if isinstance(body, Body) and body.has_collision()
        ]

    def _reach_of(self, *, arm: Arm) -> ReachOfAnArm:
        """
        :return: What the joints of an arm allow.
        """
        if arm.name not in self._reaches:
            robot = self.context.require_extension(extension_type=RobotAccess).robot
            self._reaches[arm.name] = ReachOfAnArm(
                robot=robot, arm=arm, steps=self.steps
            )
        return self._reaches[arm.name]


@symbolic_function
def does_arm_get_along(
    hand: HandOnItsWay,
    arm: Arm,
    grasps: tuple[GraspCandidate, ...],
    position: Pose2Dimensional,
) -> bool:
    """
    :return: Whether an arm can do an action from a position with one of the grasps.
    """
    return bool(hand.in_reach(arm=arm, grasps=[*grasps], standing=position))
