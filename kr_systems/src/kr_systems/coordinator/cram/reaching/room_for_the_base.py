"""
How much room the base of the robot has where it stands.

CRAM keeps the base away from everything, and pushes it away where it stands closer than
it likes. Then an action that turns the base to something, or keeps it still, never gets
done. So the robot stands where it is left alone, if there is such a place.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import numpy as np
import trimesh
from coraplex.plans.context_extensions import RobotAccess
from cramph.context import StatechartContext
from krrood.entity_query_language.predicate import symbolic_function
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import Body

from kr_systems.coordinator.cram.reaching.reach_before_trying import is_below
from kr_systems.coordinator.cram.reaching.ways_for_the_robot import WaysForTheRobot


def _stays_with_the_base(*, robot: AbstractRobot) -> list[Body]:
    """
    :return: The parts of a robot that stay where they are while its arms reach, such as
        the wheels, but not what a joint on the way to a hand moves.
    """
    world = robot._world
    first_joints = {
        next(
            each
            for each in world.compute_chain_of_connections(
                root=robot.root, tip=arm.end_effector.tool_frame
            )
            if isinstance(each, ActiveConnection1DOF)
        ).child
        for arm in robot.all_arms
    }
    return [
        each
        for each in robot.bodies_with_collision
        if not any(is_below(frame=each, top=top) for top in first_joints)
    ]


@dataclass(frozen=True, kw_only=True, eq=False)
class PartOfTheBase:
    """
    A part of the base of a robot, seen from where that stands.
    """

    manager: trimesh.collision.CollisionManager
    """
    What measures distances to it.
    """

    low: np.ndarray
    """
    The lowest corner of the box around it.
    """

    high: np.ndarray
    """
    The highest corner.
    """


@dataclass(kw_only=True, eq=False)
class RoomForTheBase:
    """
    Measures how far the base is from what is around, wherever the robot would stand.
    """

    context: StatechartContext
    """
    What knows the world and the robot.
    """

    farthest_that_counts: float = 0.3
    """
    What is further away from the base than this is not looked at, in m.
    """

    room_to_stay: float = 0.9
    """
    The least room, as :meth:`where` counts it, with which the base stays where it is.
    What is missing is less than the 1 cm that CRAM lets it be off.
    """

    leeway: float = 0.005
    """
    How much further away the base stays than CRAM asks for, since it does not stop
    exactly where it is to be, in m.
    """

    _seen_at: tuple[int, int] | None = field(default=None, init=False, repr=False)
    """
    The state of the world that the rooms are known for.
    """

    _shapes: dict[Body, trimesh.collision.CollisionManager] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    What measures distances to a body.
    """

    _rooms: dict[bytes, float] = field(default_factory=dict, init=False, repr=False)
    """
    For a standing position, how much room the base has there.
    """

    _others: list[Body] | None = field(default=None, init=False, repr=False)
    """
    Everything that does not move with the robot, without the floors.
    """

    def where(self, *, standing: Pose2Dimensional) -> float:
        """
        :return: How much of the distance that CRAM likes the base to keep there is room
            for: 0 where it is as close to something as is allowed, and 1 where nothing
            is near.
        """
        world = self.context.world
        stands = world.transform(
            spatial_object=standing.pose, target_frame=world.root
        ).to_np()
        return self.at(stands=stands)

    def at(self, *, stands: np.ndarray) -> float:
        """
        :param stands: Where the robot stands.
        :return: As :meth:`where`.
        """
        now = self.context.world
        now = now.get_world_model_manager().version, now.state.version
        if self._seen_at != now:
            self._seen_at, self._others, self._rooms = now, None, {}
            self._have_the_rules_ready()
        key = stands.round(4).tobytes()
        if key not in self._rooms:
            if self._others is None:
                robot = self.context.require_extension(
                    extension_type=RobotAccess
                ).robot
                self._others = WaysForTheRobot.now(robot=robot).others
            stands_T_world, room = np.linalg.inv(stands), 1.0
            for each in self._others:
                at = stands_T_world @ each.global_transform.to_np()
                room = min(room, self.beside(body=each, at=at))
                if room <= 0:
                    break
            self._rooms[key] = room
        return self._rooms[key]

    def _have_the_rules_ready(self) -> None:
        """
        A rule of CRAM finds out which bodies it is for when a motion begins. Asked
        before the first one, it would keep nothing apart.
        """
        world = self.context.world
        for rule in world.collision_manager.rules:
            rule.update(world=world)

    def beside(self, *, body: Body, at: np.ndarray) -> float:
        """
        :param at: Where something is, seen from where the robot stands.
        :return: How much of the distance that CRAM likes there is between it and the
            base, counted from the least that is allowed; less than 0 if it is closer.
        """
        manager = self.context.world.collision_manager
        corners = trimesh.transform_points(
            trimesh.bounds.corners(body.combined_mesh.bounds), at
        )
        low, high = corners.min(axis=0), corners.max(axis=0)
        room = 1.0
        for part, shape in self._base.items():
            gap = np.maximum(low - shape.high, shape.low - high)
            away = np.linalg.norm(np.maximum(gap, 0))
            if away >= self.farthest_that_counts:
                continue
            pair = {"body_a": part, "body_b": body}
            try:
                least = manager.get_violated_distance(**pair) + self.leeway
                usual = manager.get_buffer_zone_distance(**pair)
            except ValueError:
                continue  # no rule keeps them apart
            if away >= usual:
                continue
            other = self._shape_of(body=body)
            other.set_transform("part", at)
            away = shape.manager.min_distance_other(other)
            room = min(room, (away - least) / max(usual - least, self.leeway))
        return float(room)

    def _shape_of(self, *, body: Body) -> trimesh.collision.CollisionManager:
        """
        :return: What measures distances to a body, which takes long to make.
        """
        if body not in self._shapes:
            self._shapes[body] = trimesh.collision.CollisionManager()
            self._shapes[body].add_object("part", body.combined_mesh)
        return self._shapes[body]

    @functools.cached_property
    def _base(self) -> dict[Body, PartOfTheBase]:
        """
        The parts of the base, seen from where the robot stands.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        robot_T_world = np.linalg.inv(robot.root.global_transform.to_np())
        parts = {}
        for each in _stays_with_the_base(robot=robot):
            shape = each.combined_mesh.copy()
            shape.apply_transform(robot_T_world @ each.global_transform.to_np())
            manager = trimesh.collision.CollisionManager()
            manager.add_object("part", shape)
            low, high = shape.bounds
            parts[each] = PartOfTheBase(manager=manager, low=low, high=high)
        return parts


@symbolic_function
def does_the_base_stay(room: RoomForTheBase, position: Pose2Dimensional) -> bool:
    """
    :return: Whether the base stays at a position and is not pushed away from it.
    """
    return room.where(standing=position) >= room.room_to_stay
