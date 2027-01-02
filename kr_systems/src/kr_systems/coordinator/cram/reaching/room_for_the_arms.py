"""
Whether the whole robot, and not only its base, gets along a way.

Coraplex plans a way for the base. Arms reach further out, also when they are pulled in,
and a way that is wide enough for the base can lead them into a wall.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import trimesh
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.things import Floor
from kr_systems.cram_interface.world import Body
from kr_systems.world.world_agent import ThingsInHands
from trimesh.collision import CollisionManager
from typing_extensions import Iterable, Sequence


@dataclass(kw_only=True, eq=False)
class RoomForTheArms:
    """
    What the robot would touch on its way, with its arms and with what it holds as they
    are now.

    It holds for one state of the world only.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    step: float = 0.1
    """
    How far apart the places on the way are that are looked at, in m.
    """

    def is_enough(self, *, way: Sequence[Point2Dimensional]) -> bool:
        """
        :param way: The points that the base drives through, the first one being where
            it stands.
        :return: Whether nothing is touched between them. Where the robot stands already
            does not count, and neither does the end, where it turns to its work.
        """
        return all(self._is_free(place) for place in self._places(way=way))

    def _places(
        self, *, way: Sequence[Point2Dimensional]
    ) -> Iterable[tuple[float, float, float]]:
        """
        Coraplex has the robot face the next point at each one, so it turns on the way
        between them.

        :return: Where the base is on the way, each with how it is turned.
        """
        points = [self._in_world(point=each) for each in way]
        pose = self.robot.root.global_transform.to_np()
        turned = [float(np.arctan2(pose[1, 0], pose[0, 0]))]
        turned += [
            float(np.arctan2(after[1] - here[1], after[0] - here[0]))
            for here, after in zip(points[1:], points[2:])
        ]
        for number, (start, end) in enumerate(zip(points[:-2], points[1:-1])):
            turn = turned[number + 1] - turned[number]
            turn = (turn + np.pi) % (2 * np.pi) - np.pi
            amount = max(
                1, round(np.hypot(end[0] - start[0], end[1] - start[1]) / self.step)
            )
            for part in np.arange(1, amount + 1) / amount:
                yield (
                    round(start[0] + part * (end[0] - start[0]), 2),
                    round(start[1] + part * (end[1] - start[1]), 2),
                    round(turned[number] + part * turn, 1),
                )

    def _in_world(self, *, point: Point2Dimensional) -> tuple[float, float]:
        """
        :return: Where a point is, seen from the root of the world.
        """
        frame = point.reference_frame
        if frame is None:
            return float(point.x), float(point.y)
        there = frame.global_transform.to_np() @ [float(point.x), float(point.y), 0, 1]
        return float(there[0]), float(there[1])

    @functools.cached_property
    def _found(self) -> dict[tuple[float, float, float], bool]:
        """
        The places that were looked at already, since many ways have a part in common.
        """
        return {}

    def _is_free(self, place: tuple[float, float, float]) -> bool:
        """
        :param place: Where the base is, and how it is turned.
        :return: Whether the robot touches nothing there.
        """
        if place not in self._found:
            x, y, yaw = place
            there = np.eye(4)
            there[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
            there[:2, 3] = x, y
            there[2, 3] = self.robot.root.global_transform.to_np()[2, 3]
            around = self._around
            self._found[place] = not any(
                around.in_collision_single(mesh, transform=there @ root_T_part)
                for mesh, root_T_part in self._parts
            )
        return self._found[place]

    @functools.cached_property
    def beyond_the_base(self) -> float:
        """
        How much further anything of the robot, or what it holds, reaches than the
        radius that ways are planned for, in m.
        """
        farthest = max(
            np.linalg.norm(
                trimesh.transform_points(mesh.vertices, root_T_part)[:, :2], axis=1
            ).max()
            for mesh, root_T_part in self._parts
        )
        return max(0.0, float(farthest) - self.robot.mobile_base.base_radius)

    @functools.cached_property
    def _moving(self) -> list[Body]:
        """
        Everything that moves with the base, also what is in a hand.
        """
        world = self.robot._world
        branch = world.get_kinematic_structure_entities_of_branch(root=self.robot.root)
        held = ThingsInHands(robot=self.robot)()
        return [
            each for each in dict.fromkeys([*branch, *held]) if isinstance(each, Body)
        ]

    @functools.cached_property
    def _parts(self) -> list[tuple[object, np.ndarray]]:
        """
        The shape of each of these, and where it is, seen from the base.
        """
        root_T_world = np.linalg.inv(self.robot.root.global_transform.to_np())
        return [
            (mesh.convex_hull, root_T_world @ each.global_transform.to_np())
            for each in self._moving
            if (mesh := _shape_of(each)) is not None
        ]

    @functools.cached_property
    def _around(self) -> CollisionManager:
        """
        Everything else but the floor.
        """
        world = self.robot._world
        moving = set(self._moving)
        floors = {
            each
            for floor in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Floor
            )
            for each in floor.kinematic_structure_entities
        }
        around = CollisionManager()
        for number, each in enumerate(world.bodies_with_collision):
            if each in moving or each in floors:
                continue
            mesh = _shape_of(each)
            if mesh is not None:
                pose = each.global_transform.to_np()
                around.add_object(str(number), mesh, transform=pose)
        return around


def _shape_of(body: Body):
    """
    :return: What a body collides with, or None if it is only there in name.
    """
    mesh = body.collision.combined_mesh if body.has_collision() else None
    return None if mesh is None or mesh.is_empty else mesh
