"""
How high something has to be lifted to come out of what it stands in.

A thing in a drawer, a box or a basin has a wall between it and the robot. CRAM lifts
everything by the same distance, so that the thing would hit a tall wall when the robot
drives off.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import trimesh
from kr_systems.knowledge_core import ValueOf
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(kw_only=True, eq=False)
class WallsAround:
    """
    What stands around a thing, and how far up it reaches.
    """

    body: Body
    """
    The thing that is lifted.
    """

    robot: AbstractRobot
    """
    The robot that lifts it, which is no wall.
    """

    widest: float = 0.8
    """
    How far away a wall is at most that still counts, in m.
    """

    at: Pose3Dimensional | None = None
    """
    Where the thing is looked at, standing up, if not where it is now.
    """

    clearance: float = 0.03
    """
    How far above the wall the thing is in the end, in m.
    """

    step: float = 0.02
    """
    How far apart the heights are that are looked at, in m.
    """

    lines: int = 5
    """
    How many lines are looked along, side by side over the width of the thing.
    """

    def height_to_lift(self, *, towards: Pose2Dimensional) -> float:
        """
        :param towards: Where the robot stands.
        :return: How far up the thing is clear of the walls on the way to the robot, in
            m; 0 if there are none, or if something above it leaves no room for that.
        """
        if self._surroundings is None:
            return 0.0
        low, high = self._box
        middle = (low + high) / 2
        world = self.robot._world
        world_T_robot = world.transform(
            spatial_object=towards.pose, target_frame=world.root
        )
        robot = world_T_robot.to_np()[:2, 3] - middle[:2]
        distance = float(np.linalg.norm(robot))
        if distance == 0:
            return 0.0
        ahead = np.array([*(robot / distance), 0.0])
        half_width = float(np.linalg.norm(high[:2] - low[:2])) / 2 + self.clearance
        beside = np.outer(
            np.linspace(-half_width, half_width, self.lines), [-ahead[1], ahead[0], 0]
        )
        heights = np.arange(self.step / 2, self.widest, self.step)
        starts = np.array([[*middle[:2], low[2] + each] for each in heights])
        origins = (starts[:, None] + beside[None]).reshape(-1, 3)
        far = self._distances(
            origins=origins, directions=np.tile(ahead, (len(origins), 1))
        ).reshape(len(heights), self.lines)
        reach = min(self.widest, distance)
        is_wall = far < reach
        # nobody lifts a thing over what is as high as the room
        has_wall = is_wall[:, ~is_wall[-1]].any(axis=1)
        if not has_wall.any():
            return 0.0
        top = float(heights[np.flatnonzero(has_wall).max()]) + self.step / 2
        needed = top + self.clearance
        return needed if needed < self._room_above else 0.0

    @functools.cached_property
    def _box(self) -> np.ndarray:
        """
        The lowest and the highest corner of the thing in the world.
        """
        box = self._in_world(body=self.body).bounds
        if self.at is None:
            return box
        world = self.robot._world
        there = world.transform(spatial_object=self.at, target_frame=world.root)
        return box + (there.to_np() - self.body.global_transform.to_np())[:3, 3]

    @property
    def bottom(self) -> float:
        """
        How high up the thing begins, in m.
        """
        return float(self._box[0, 2])

    def height_from_any_side(self, *, sides: int = 8) -> float:
        """
        :param sides: From how many sides it is looked at.
        :return: How far up the thing is clear of the walls all around, in m. What is as
            high as the room does not count, since nobody comes from there.
        """
        x, y = self._box.mean(axis=0)[:2]
        root = self.robot._world.root
        around = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        return max(
            self.height_to_lift(
                towards=Pose2Dimensional.from_xy_yaw(
                    x=x + self.widest * np.cos(each),
                    y=y + self.widest * np.sin(each),
                    reference_frame=root,
                )
            )
            for each in around
        )

    @property
    def _room_above(self) -> float:
        """
        How far up the thing can go before something is above it, in m.
        """
        low, high = self._box
        above = [[*((low + high) / 2)[:2], high[2]]]
        found = self._distances(origins=above, directions=[[0.0, 0.0, 1.0]])
        return float(min(found[0], self.widest))

    @functools.cached_property
    def _surroundings(self) -> trimesh.Trimesh | None:
        """
        The shapes nearby of what stays where it is, or None if there are none.
        """
        world = self.robot._world
        left_out = {self.body, *self.robot.bodies}
        low, high = self._box
        shapes = []
        for each in world.bodies_with_collision:
            if each in left_out:
                continue
            shape = self._in_world(body=each)
            is_low = shape.bounds[0] < high + self.widest
            is_high = shape.bounds[1] > low - self.widest
            if (is_low & is_high).all():
                shapes.append(shape)
        return trimesh.util.concatenate(shapes) if shapes else None

    @staticmethod
    def _in_world(*, body: Body) -> trimesh.Trimesh:
        """
        :return: The shape of a body where it is in the world.
        """
        shape = body.combined_mesh.copy()
        shape.apply_transform(body.global_transform.to_np())
        return shape

    def _distances(
        self, *, origins: np.ndarray | list, directions: np.ndarray | list
    ) -> np.ndarray:
        """
        :return: How far it is to the first thing in each direction.
        """
        origins, directions = np.asarray(origins), np.asarray(directions)
        distances = np.full(len(origins), np.inf)
        places, rays, _ = self._surroundings.ray.intersects_location(
            ray_origins=origins, ray_directions=directions, multiple_hits=True
        )
        far = np.linalg.norm(places - origins[rays], axis=1)
        np.minimum.at(distances, rays, far)
        return distances


@dataclass(kw_only=True, eq=False)
class HighEnough(ValueOf):
    """
    How far something is lifted so that nothing is in its way to the robot, and none of
    the walls around the place that it goes to next.
    """

    standing_position: Pose2Dimensional
    """
    Where the robot stands.
    """

    walls: WallsAround
    """
    What stands around it.
    """

    usual: float
    """
    How far CRAM lifts, in m, which is the least.
    """

    @classproperty
    def about(cls) -> str:
        """
        The field that says what it is asked about.
        """
        return "standing_position"

    next_place: Pose3Dimensional | None = None
    """
    Where the thing goes next, if that is known.
    """

    def __call__(self) -> list[float]:
        """
        :return: The heights to try, in m. An arm may not get up as far as the next place
            asks for, so what it takes to come out of here is the second one.
        """
        needed = self.walls.height_to_lift(towards=self.standing_position)
        least = max(self.usual, needed)
        above = self._above_the_next_place
        return [above, least] if above > least + self.walls.step else [least]

    @functools.cached_property
    def _above_the_next_place(self) -> float:
        """
        How far up the thing is clear of everything around the next place, in m; 0 if
        there is no room above it for that.
        """
        if self.next_place is None:
            return 0.0
        there = WallsAround(
            body=self.walls.body, robot=self.walls.robot, at=self.next_place
        )
        over_the_walls = max(there.height_from_any_side(), there.clearance)
        needed = there.bottom + over_the_walls - self.walls.bottom
        return needed if needed < self.walls._room_above else 0.0
