"""
Looks along the way that the base is to drive, with the arms as they are and whatever
the hands hold.

Coraplex plans the way for the base alone, and a trial puts the base from point to
point. So nobody sees an arm, or the thing in the hand, sweep along a cupboard.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
import trimesh
from coraplex.datastructures.enums import InsertionPosition
from coraplex.plans.executors import PlanExecutor
from coraplex.plans.plan_transformation import PlanRewriting, SequentialInsertion
from coraplex.robot_plans.actions.core.navigation import DrivesBase
from cramph.data_types import ObservationStateValue
from cramph.node import (
    FailsOnObservingFalse,
    StatechartNode,
    SucceedsOnObservingTrue,
)
from giskardpy.motion_statechart.cruise_velocities import DefaultCruiseVelocity
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import SetOdometry
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Floor
from semantic_digital_twin.world_description.world_entity import Body
from trimesh.collision import CollisionManager
from typing_extensions import Self

# %% the way


@dataclass(frozen=True, kw_only=True)
class BasePlacement:
    """
    Where the base is on the floor.
    """

    x: float
    """
    Along the first axis of the world, in m.
    """

    y: float
    """
    Along the second axis of the world, in m.
    """

    yaw: float
    """
    How far it is turned, in rad.
    """

    @classmethod
    def from_matrix(cls, *, world_T_base: np.ndarray) -> Self:
        """
        :param world_T_base: The transformation of the base.
        :return: The same on the floor.
        """
        return cls(
            x=float(world_T_base[0, 3]),
            y=float(world_T_base[1, 3]),
            yaw=float(math.atan2(world_T_base[1, 0], world_T_base[0, 0])),
        )

    def to_matrix(self, *, height: float) -> np.ndarray:
        """
        :param height: How high the base is, in m.
        :return: The transformation of the base.
        """
        cosine, sine = math.cos(self.yaw), math.sin(self.yaw)
        return np.array(
            [
                [cosine, -sine, 0.0, self.x],
                [sine, cosine, 0.0, self.y],
                [0.0, 0.0, 1.0, height],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )


@dataclass(frozen=True, kw_only=True)
class DrivingStyle:
    """
    How Giskard gets a base from one point of the way to the next.

    It turns, and drives along both axes of the floor, all at the same time, and each of
    them ends by itself. So the base takes no straight line, and an arm swings out while
    it still turns.
    """

    speed: float = DefaultCruiseVelocity.TRANSLATION
    """
    How fast it drives, in m/s.
    """

    turning_speed: float = DefaultCruiseVelocity.ROTATION
    """
    How fast it turns, in rad/s.
    """

    step: float = 0.02
    """
    How far the base drives between two looks, in m.
    """

    turning_step: float = 0.04
    """
    How far it turns between two looks, in rad.
    """

    @classmethod
    def from_robot(cls, *, robot: AbstractRobot) -> Self:
        """
        :return: How Giskard drives a robot: at its own speeds, but no faster than the
            base may be.
        """
        limits = robot.mobile_base.drive_velocity_limits
        return cls(
            speed=min(cls.speed, limits.translation),
            turning_speed=min(cls.turning_speed, limits.rotation),
        )

    def between(
        self, *, start: BasePlacement, goal: BasePlacement
    ) -> list[BasePlacement]:
        """
        :return: Where the base is on its way, with the goal and without the start.
        """
        left = np.array([goal.x - start.x, goal.y - start.y], dtype=float)
        turn = math.remainder(goal.yaw - start.yaw, math.tau)
        seconds = min(self.step / self.speed, self.turning_step / self.turning_speed)
        found = []
        while np.any(left) or turn:
            goes_on = np.count_nonzero(left)
            most = self.speed * seconds / math.sqrt(goes_on or 1)
            left -= np.clip(left, -most, most)
            most_turn = self.turning_speed * seconds
            turn -= max(-most_turn, min(most_turn, turn))
            found.append(
                BasePlacement(
                    x=goal.x - left[0], y=goal.y - left[1], yaw=goal.yaw - turn
                )
            )
        return found


@dataclass(frozen=True, kw_only=True)
class TouchOnTheWay:
    """
    Something that would be touched on the way.
    """

    moving: Body
    """
    The part of the robot, or what it holds.
    """

    other: Body
    """
    What stands in the way.
    """

    placement: BasePlacement
    """
    Where the base is then.
    """

    def __str__(self) -> str:
        """
        :return: The touch in words.
        """
        moving, other = self.moving.name.name, self.other.name.name
        return (
            f"{moving} would touch {other} on the way, with the base at "
            f"({self.placement.x:.2f}, {self.placement.y:.2f})"
        )


@dataclass(kw_only=True, eq=False)
class AlongTheWay:
    """
    What the arms, and what they hold, come to on a way of the base.
    """

    robot: AbstractRobot
    """
    The robot that drives.
    """

    margin: float = 0.01
    """
    How close it may come to something, in m.

    The base does not keep exactly to its way.
    """

    style: DrivingStyle | None = None
    """
    How it drives; none if it is as fast as the robot may be at most.
    """

    def __post_init__(self) -> None:
        """
        Finds out how fast the robot may drive and turn.
        """
        if self.style is None:
            self.style = DrivingStyle.from_robot(robot=self.robot)

    @functools.cached_property
    def held(self) -> list[Body]:
        """
        What hangs on a hand, or touches one and can be grasped, as in a physics that
        holds things by nothing but contact.
        """
        world, attached = self.robot._world, self._attached
        loose = [
            each.root
            for each in world.get_semantic_annotations_by_type(
                semantic_annotation_type=IsGraspable
            )
            if each.root.has_collision()
            and each.root not in attached
            and self._is_held_by_contact(body=each.root)
        ]
        return [*dict.fromkeys([*attached, *loose])]

    @functools.cached_property
    def moving(self) -> list[Body]:
        """
        What moves with the base, without the base itself, for which the way is planned.
        """
        base = {*self.robot.mobile_base.bodies, self.robot.root}
        parts = [each for each in self.robot.bodies_with_collision if each not in base]
        return [*dict.fromkeys([*parts, *self.held])]

    @functools.cached_property
    def others(self) -> list[Body]:
        """
        What stands around, without the floor.
        """
        world = self.robot._world
        own = {*self.robot.bodies, *self.moving}
        floors = {
            body
            for each in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Floor
            )
            for body in each.kinematic_structure_entities
        }
        return [
            each
            for each in world.bodies_with_collision
            if each not in own and each not in floors
        ]

    @property
    def sticks_out(self) -> bool:
        """
        Whether anything that moves with the base reaches further than the base itself,
        for which Coraplex keeps the way free.
        """
        base = self.robot.mobile_base
        root_T_world = np.linalg.inv(self.robot.root.global_transform.to_np())
        for each in self.moving:
            corners = trimesh.bounds.corners(each.combined_mesh.bounds)
            root_T_part = root_T_world @ each.global_transform.to_np()
            there = trimesh.transform_points(corners, root_T_part)
            if np.linalg.norm(there[:, :2], axis=1).max() > base.base_radius:
                return True
        return False

    def first_touch(self, *, goals: list[Pose3Dimensional]) -> TouchOnTheWay | None:
        """
        What is that close already before the robot drives counts for nothing, such as
        the table that the hand has just taken something from.

        :param goals: Where the base drives to, one after the other.
        :return: What would be touched first; none if nothing is.
        """
        around, moving = self._around, self._moved
        root = self.robot.root.global_transform.to_np()
        here = BasePlacement.from_matrix(world_T_base=root)
        base_T_world = np.linalg.inv(root)
        base_T_part = {
            each.name: base_T_world @ each.global_transform.to_np()
            for each in self.moving
        }
        parts = {str(number): each for number, each in enumerate(self.moving)}
        others = {str(number): each for number, each in enumerate(self.others)}
        close_already = self._close_pairs(around=around, moving=moving)
        for goal in goals:
            there = BasePlacement.from_matrix(world_T_base=self._in_world(pose=goal))
            for placement in self.style.between(start=here, goal=there):
                world_T_base = placement.to_matrix(height=root[2, 3])
                for name, part in parts.items():
                    moving.set_transform(name, world_T_base @ base_T_part[part.name])
                found = self._close_pairs(around=around, moving=moving) - close_already
                if found:
                    part, other = min(found)
                    return TouchOnTheWay(
                        moving=parts[part], other=others[other], placement=placement
                    )
            here = there
        return None

    def _in_world(self, *, pose: Pose3Dimensional) -> np.ndarray:
        """
        :return: A pose of the base as a transformation in the world.
        """
        world = self.robot._world
        return world.transform(spatial_object=pose, target_frame=world.root).to_np()

    def _close_pairs(
        self, *, around: CollisionManager, moving: CollisionManager
    ) -> set[tuple[str, str]]:
        """
        :return: Which parts are closer to which others than the margin allows.
        """
        _, names = moving.in_collision_other(around, return_names=True)
        if names:
            return names
        distance, pair = moving.min_distance_other(around, return_names=True)
        return {pair} if distance < self.margin else set()

    @functools.cached_property
    def _around(self) -> CollisionManager:
        """
        The shapes of what stands around, where it stands now.
        """
        return self._shapes_of(bodies=self.others)

    @functools.cached_property
    def _moved(self) -> CollisionManager:
        """
        The shapes of what moves, where it is now.
        """
        return self._shapes_of(bodies=self.moving)

    @staticmethod
    def _shapes_of(*, bodies: list[Body]) -> CollisionManager:
        """
        :return: The shapes of bodies, each under its number.
        """
        manager = CollisionManager()
        for number, each in enumerate(bodies):
            manager.add_object(
                name=str(number),
                mesh=each.combined_mesh,
                transform=each.global_transform.to_np(),
            )
        return manager

    @functools.cached_property
    def _attached(self) -> list[Body]:
        """
        What hangs on a hand and is none of its fingers.
        """
        return [
            body
            for arm in self.robot.all_arms
            for body in arm.end_effector.held_bodies
            if all(body not in each.bodies for each in arm.end_effector.fingers)
        ]

    @functools.cached_property
    def _hands(self) -> set[Body]:
        """
        The bodies of all hands, without what hangs on them.
        """
        return {
            body
            for arm in self.robot.all_arms
            for body in arm.end_effector.bodies_with_collision
        } - {*self._attached}

    def _is_held_by_contact(self, *, body: Body) -> bool:
        """
        :return: Whether a body touches a hand from two sides at least.
        """
        hand = self._shapes_of(bodies=[*self._hands])
        _, names = hand.in_collision_single(
            body.combined_mesh, body.global_transform.to_np(), return_names=True
        )
        return len(names) > 1


# %% putting it into a plan


@dataclass(eq=False, repr=False, kw_only=True)
class NothingOnTheWay(SucceedsOnObservingTrue, FailsOnObservingFalse, StatechartNode):
    """
    Looks along the way of a drive before it begins, and fails if the arms, or what they
    hold, would touch something.
    """

    robot: AbstractRobot
    """
    The robot that drives.
    """

    goals: list[Pose3Dimensional]
    """
    Where the base drives to, one after the other.
    """

    margin: float
    """
    How close anything may come to something else, in m.
    """

    report: list[TouchOnTheWay]
    """
    Where a touch is put down.
    """

    why_it_failed: str | None = field(default=None, init=False)
    """
    What would be touched, in words.
    """

    def on_tick(self) -> ObservationStateValue:
        """
        :return: Whether the way is free.
        """
        look = AlongTheWay(robot=self.robot, margin=self.margin)
        touch = look.first_touch(goals=self.goals) if look.sticks_out else None
        if touch is None:
            return ObservationStateValue.TRUE
        self.report.append(touch)
        names = touch.moving.name.name, touch.other.name.name
        self.why_it_failed = f"On the way, {names} touch."
        return ObservationStateValue.FALSE


@dataclass(kw_only=True)
class LookAlongTheWay(SequentialInsertion[DrivesBase]):
    """
    Has every drive that is only tried out looked at before, so that a candidate whose
    way is not free is passed over. A robot that really drives goes such a way.
    """

    margin: float = AlongTheWay.margin
    """
    How close anything may come to something else, in m.
    """

    report: list[TouchOnTheWay] = field(default_factory=list)
    """
    What would have been touched so far.
    """

    def __deepcopy__(self, memo: dict) -> Self:
        """
        Trials share it with the plan, so that the report stays in one place.
        """
        return self

    def join(self, *, executor: PlanExecutor) -> None:
        """
        Has the drives of a plan looked at, once each, however many actions of the plan
        ask for it.
        """
        supplied = executor.supplied_context_extensions
        found = [each for each in supplied if isinstance(each, PlanRewriting)]
        rewriting = executor.context.get_extension(extension_type=PlanRewriting)
        for each in (rewriting, *found):
            if each is not None and all(
                other is not self for other in each.transformations
            ):
                each.transformations.append(self)

    @property
    def position(self) -> InsertionPosition:
        return InsertionPosition.BEFORE

    def is_applicable(self, *, plan_node: DrivesBase) -> bool:
        return issubclass(plan_node.base_goal_type, SetOdometry)

    def anchor(self, *, plan_node: DrivesBase) -> StatechartNode:
        return plan_node

    def nodes_to_insert(self, *, plan_node: DrivesBase) -> list[StatechartNode]:
        goals = [
            each.base_pose.pose
            for each in plan_node.descendants
            if isinstance(each, SetOdometry)
        ]
        look = NothingOnTheWay(
            robot=plan_node.robot, goals=goals, margin=self.margin, report=self.report
        )
        return [look]
