"""
Ways that the whole robot fits along, and not only its base.

Coraplex plans a way for a circle around the base. Arms reach further out, also when
they are pulled in, and the circle is too large for a robot that is deep and not wide.
Here a place counts with how the robot is turned: its shape is held against everything
around, in layers of height. One look at the room tells the way to every place.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import ClassVar, Iterable

import numpy as np
import trimesh
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from scipy.signal import fftconvolve
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull
from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.things import Floor
from kr_systems.cram_interface.world import Body, OmniDrive
from kr_systems.world.world_agent.in_hand import ThingsInHands

Placement = tuple[float, float, float]
"""
Where the base is in the world, in m, and how it is turned, in radians.
"""

_WAYS: dict[tuple, WaysForTheRobot] = {}
"""
What was worked out last.
"""

_CELLS: dict[tuple, np.ndarray] = {}
"""
The cells that a body is in where it stands, since most of a room never moves.
"""


@dataclass(kw_only=True, eq=False)
class WaysForTheRobot:
    """
    Where the robot can get to, with its arms and what it holds as they are now.

    It holds for one state of the world only.
    """

    robot: AbstractRobot
    """
    The robot.
    """

    cell: float = 0.05
    """
    How fine the floor is looked at, in m.
    """

    layer: float = 0.1
    """
    How high a layer is, in m.
    """

    turns: int = 24
    """
    How many ways of being turned are looked at.
    """

    clearance: float = 0.0
    """
    How far the whole robot stays away from everything, in m.
    """

    slack: float = 0.2
    """
    How far the first and the last place may be from one with room, in m, since the robot
    works close to furniture there.
    """

    way_over_furniture: float = 1.0
    """
    How far away the place with room may be if the robot stands with an arm over a
    table, in m. The layers are too thick to tell that nothing is touched there, so the
    straight line from one to the other is looked at with the exact shapes.
    """

    cost_of_turning: float = 0.1
    """
    How much way a turn by one step is worth, in m, so that it turns no more than needed.
    """

    # %% asking

    @classmethod
    def now(cls, *, robot: AbstractRobot, clearance: float = 0.0) -> WaysForTheRobot:
        """
        Trials ask for the same again and again, each in a copy of the world. What was
        worked out holds for all of them as long as nothing has moved.

        :return: The ways as things are at the moment.
        """
        made = cls(robot=robot, clearance=round(clearance, 3))
        key = made._situation
        if key in _WAYS:
            # what was found stays, and it is asked about the world of today
            known = _WAYS.pop(key)
            for name in cls._KEPT:
                if name in vars(known):
                    vars(made)[name] = vars(known)[name]
        _WAYS[key] = made
        while len(_WAYS) > 8:
            del _WAYS[next(iter(_WAYS))]
        return made

    def to(self, *, goal: Pose2Dimensional) -> list[Pose2Dimensional] | None:
        """
        :param goal: Where the robot stands in the end.
        :return: The places to drive to, one after the other, the goal being the last;
            None if the robot does not fit through to there.
        """
        end = self._last_place(goal=goal)
        if end is None:
            return None
        places = [self._place_of(node=each) for each in self._nodes_to(node=end)]
        return [*map(self._pose_of, self._corners(places=places)[1:]), goal]

    def leads(self, *, to: Pose2Dimensional) -> bool:
        """
        :return: Whether the whole robot fits through to a place.
        """
        return self._last_place(goal=to) is not None

    @property
    def begins(self) -> bool:
        """
        Whether there is room to leave from where the robot stands. If not, nothing can
        be said about any way.
        """
        return self._found[2] is not None

    # %% the room as a grid

    @functools.cached_property
    def _moving(self) -> list[Body]:
        """
        Everything that moves with the base, also what is in a hand.
        """
        world = self.robot._world
        branch = world.get_kinematic_structure_entities_of_branch(root=self.robot.root)
        held = ThingsInHands(robot=self.robot)()
        return [
            each
            for each in dict.fromkeys([*branch, *held])
            if isinstance(each, Body) and each.has_collision()
        ]

    @functools.cached_property
    def others(self) -> list[Body]:
        """
        Everything else, without the floors.
        """
        world, moving = self.robot._world, {*self._moving}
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
            if each not in moving and each not in floors
        ]

    @functools.cached_property
    def _around(self) -> np.ndarray:
        """
        The cells that something stands in, each with its layer, counted from the root
        of the world and the height of the base.
        """
        found = np.vstack([self._cells_of(body=each) for each in self.others])
        height = (found[:, 2] + 0.5) * self.layer - self._height
        return found[(height > 0) & (height < self._top)]

    def _cells_of(self, *, body: Body) -> np.ndarray:
        """
        :return: The cells of the world that the surface of a body is in.
        """
        pose = body.global_transform.to_np().round(3)
        key = body.name, len(body.combined_mesh.faces), pose.tobytes(), self.cell
        if key not in _CELLS:
            points = self._points_on(shape=body.combined_mesh, apart=self.cell)
            points = trimesh.transform_points(points, pose)
            points = points[points[:, 2] > self._height + 0.02]
            size = np.array([self.cell, self.cell, self.layer])
            cells = np.column_stack(
                [np.round(points[:, :2] / size[:2]), np.floor(points[:, 2] / size[2])]
            )
            if len(_CELLS) > 5000:
                _CELLS.clear()
            _CELLS[key] = np.unique(cells.astype(np.int32), axis=0)
        return _CELLS[key]

    @functools.cached_property
    def _first(self) -> np.ndarray:
        """
        The cell of the world that is the corner of the grid.
        """
        return np.vstack([self._around[:, :2], *self._floors]).min(axis=0) - 2

    @functools.cached_property
    def _origin(self) -> np.ndarray:
        """
        Where that corner is, in m.
        """
        return self._first * self.cell

    @functools.cached_property
    def _shape(self) -> tuple[int, int]:
        """
        How many cells the grid has along both axes.
        """
        last = np.vstack([self._around[:, :2], *self._floors]).max(axis=0)
        return tuple(last - self._first + 3)

    @functools.cached_property
    def _floors(self) -> list[np.ndarray]:
        """
        The lowest and the highest cell of each floor.
        """
        found = []
        for each in self.robot._world.get_semantic_annotations_by_type(
            semantic_annotation_type=Floor
        ):
            shape = each.root.combined_mesh.copy()
            shape.apply_transform(each.root.global_transform.to_np())
            found.append(np.round(shape.bounds[:, :2] / self.cell).astype(int))
        return found

    @staticmethod
    def _points_on(*, shape: trimesh.Trimesh, apart: float) -> np.ndarray:
        """
        :return: Points on every face of a shape, none further from the next than asked.
        """
        vertices, faces = trimesh.remesh.subdivide_to_size(
            shape.vertices, shape.faces, max_edge=apart, max_iter=20
        )
        return np.vstack([vertices, vertices[faces].mean(axis=1)])

    @functools.cached_property
    def _height(self) -> float:
        """
        How high the base stands, in m.
        """
        return float(self.robot.root.global_transform.to_np()[2, 3])

    @functools.cached_property
    def _parts(self) -> list[np.ndarray]:
        """
        Points on each part of the robot and on what it holds, seen from the base.
        """
        root_T_world = np.linalg.inv(self.robot.root.global_transform.to_np())
        return [
            trimesh.transform_points(
                self._points_on(shape=each.combined_mesh, apart=self.layer / 2),
                root_T_world @ each.global_transform.to_np(),
            )
            for each in self._moving
        ]

    @functools.cached_property
    def _kept_away(self) -> list[float]:
        """
        How far each part of the robot has to stay away from everything, in m, as the
        rules of the digital twin say. A try stops as soon as one comes closer.
        """
        world = self.robot._world
        manager, found = world.collision_manager, []
        for rule in manager.default_rules:
            rule.update(world=world)
        for each in self._moving:
            try:
                other = self.others[0]
                found.append(manager.get_violated_distance(body_a=each, body_b=other))
            except ValueError:  # no rule is about it, such as a thing in a hand
                found.append(0.0)
        return found

    @functools.cached_property
    def _top(self) -> float:
        """
        How high the robot is with what it holds, in m.
        """
        return max(float(each[:, 2].max()) for each in self._parts) + self.layer

    def _layer_of(self, heights: np.ndarray) -> np.ndarray:
        """
        :return: The number of the layer that heights above the base are in.
        """
        return np.floor((heights + self._height) / self.layer).astype(int)

    @functools.cached_property
    def _occupied(self) -> dict[int, np.ndarray]:
        """
        Which cells something stands in, for each layer.
        """
        cells, layers = self._around[:, :2] - self._first, self._around[:, 2]
        found = {}
        for number in np.unique(layers):
            grid = np.zeros(self._shape, dtype=bool)
            grid[tuple(cells[layers == number].T)] = True
            found[int(number)] = grid
        return found

    @functools.cached_property
    def _outlines(self) -> dict[int, list[np.ndarray]]:
        """
        What the robot covers in each layer, with the distance that has to be kept: for
        each of its parts the lines around it, each with the direction out of it and how
        far it is from the base.
        """
        found = {}
        for points, away in zip(self._parts, self._kept_away, strict=True):
            layers = self._layer_of(points[:, 2])
            for number in np.unique(layers):
                here = points[layers == number][:, :2]
                # a point or a line gets a width, so that there is something around it
                tiny = 0.001 * np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
                here = (here[:, None] + tiny[None]).reshape(-1, 2)
                lines = ConvexHull(here).equations
                lines[:, 2] -= away
                found.setdefault(int(number), []).append(lines)
        return found

    def _covered(self, *, layer: int, turned: float) -> np.ndarray:
        """
        :return: Which cells around the base the robot covers in a layer, if it is
            turned like this.
        """
        most = self._reach + self.clearance + max(self._kept_away)
        half = int(np.ceil(most / self.cell)) + 2
        ticks = np.arange(-half, half + 1) * self.cell
        x, y = np.meshgrid(ticks, ticks, indexing="ij")
        # seen from the base
        own_x = math.cos(turned) * x + math.sin(turned) * y
        own_y = -math.sin(turned) * x + math.cos(turned) * y
        covered = np.zeros(x.shape, dtype=bool)
        own = np.stack([own_x, own_y], axis=-1)
        for lines in self._outlines[layer]:
            outside = own @ lines[:, :2].T + lines[:, 2]
            covered |= (outside <= self.clearance + 0.7 * self.cell).all(axis=-1)
        return covered

    @functools.cached_property
    def free(self) -> np.ndarray:
        """
        For each way of being turned, and each cell, whether the robot fits there.
        """
        return np.stack([self._fits(turned=[each]) for each in self._angles])

    @functools.cached_property
    def turns_freely(self) -> np.ndarray:
        """
        For each way of being turned, and each cell, whether the robot can turn to the
        next one there. Something long sweeps over a lot of room in one such step.
        """
        step = 2 * math.pi / self.turns
        amount = max(2, math.ceil(self._reach * step / self.cell) + 1)
        return np.stack(
            [
                self._fits(turned=each + np.linspace(0, step, amount))
                for each in self._angles
            ]
        )

    def _fits(self, *, turned: Iterable[float]) -> np.ndarray:
        """
        :param turned: How the robot is turned, in radians, one after the other.
        :return: For each cell, whether the robot touches nothing there in any of them.
        """
        free = self._has_floor.copy()
        turned = [*turned]
        for layer in self._outlines.keys() & self._occupied.keys():
            covered = np.any(
                [self._covered(layer=layer, turned=each) for each in turned], axis=0
            )
            # what the robot covers, laid over all that stands around
            touched = fftconvolve(
                self._occupied[layer].astype(np.float32),
                covered[::-1, ::-1].astype(np.float32),
                mode="same",
            )
            free &= touched < 0.5
        return free

    @functools.cached_property
    def _reach(self) -> float:
        """
        How far anything of the robot is from the middle of its base, in m.
        """
        return max(
            float(np.linalg.norm(each[:, :2], axis=1).max()) for each in self._parts
        )

    @property
    def _angles(self) -> list[float]:
        """
        Every way of being turned that is looked at, in radians.
        """
        return [self._angle(number=each) for each in range(self.turns)]

    @property
    def _has_floor(self) -> np.ndarray:
        """
        For each cell, whether there is a floor below. Without any floor in the world
        there is one everywhere.
        """
        there = np.zeros(self._shape, dtype=bool)
        for floor in self._floors:
            low, high = floor - self._first
            there[low[0] : high[0] + 1, low[1] : high[1] + 1] = True
        return there if self._floors else ~there

    def _angle(self, *, number: int) -> float:
        """
        :return: How the robot is turned, in radians.
        """
        return 2 * math.pi * number / self.turns

    _KEPT: ClassVar[tuple[str, ...]] = (
        "free",
        "turns_freely",
        "_found",
        "_ends",
        "_whole",
        "_obstacles",
        "_first",
        "_origin",
        "_shape",
    )
    """
    What holds for every world in which everything is at the same place.
    """

    @property
    def _situation(self) -> tuple:
        """
        Where everything is, and how the robot holds its arms.
        """
        root = self.robot.root.global_transform.to_np()
        root_T_world = np.linalg.inv(root)
        others = [each.global_transform.to_np()[:3] for each in self.others]
        own = [
            (root_T_world @ each.global_transform.to_np())[:3] for each in self._moving
        ]
        names = tuple(each.name for each in (*self.others, *self._moving))
        poses = np.stack([*others, *own, root[:3]]).round(3) + 0.0
        return hash(names), poses.tobytes(), self.clearance

    # %% the ways

    @property
    def _drives_sideways(self) -> bool:
        """
        Whether the base goes any way without turning first.
        """
        return isinstance(self.robot.drive, OmniDrive)

    @functools.cached_property
    def _found(self) -> tuple[np.ndarray, np.ndarray, int | None]:
        """
        How far it is to each place, the place before it, and where the robot begins.
        """
        amount = self.free.size
        numbers = np.arange(amount).reshape(self.free.shape)
        rows, columns, costs = [], [], []

        def add(before, after, cost, possible):
            rows.append(numbers[before][possible])
            columns.append(numbers[after][possible])
            costs.append(np.full(int(possible.sum()), cost))

        for number in range(self.turns):
            for x, y in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if not self._may_go(number=number, x=x, y=y):
                    continue
                before = (number, slice(None, -x or None), slice(None, -y or None))
                after = (number, slice(x, None), slice(y, None))
                if y < 0:
                    before = (number, slice(None, -x), slice(-y, None))
                    after = (number, slice(x, None), slice(None, y))
                both = self.free[before] & self.free[after]
                add(before, after, self.cell * math.hypot(x, y), both)
            following = (number + 1) % self.turns
            both = self.free[number] & self.free[following] & self.turns_freely[number]
            add(number, following, self.cost_of_turning, both)
        ways = coo_matrix(
            (np.concatenate(costs), (np.concatenate(rows), np.concatenate(columns))),
            shape=(amount, amount),
        ).tocsr()
        start = self._start(ways=ways)
        if start is None:
            return np.full(amount, np.inf), np.full(amount, -9999), None
        far, before = dijkstra(
            ways, directed=False, indices=start, return_predecessors=True
        )
        return far, before, start

    def _start(self, *, ways: csr_matrix) -> int | None:
        """
        With an arm over a table there can be a few places with room close by that lead
        nowhere, while the robot can go straight back to where it gets everywhere.

        :param ways: Which places are next to each other.
        :return: Where the robot begins: a place that most others are reached from if
            there is one, or else the closest with room.
        """
        _, parts = connected_components(ways, directed=False)
        is_free = self.free.ravel()
        if not is_free.any():
            return None
        largest = np.bincount(parts[is_free]).argmax()
        leads_on = (is_free & (parts == largest)).reshape(self.free.shape)
        for among in (leads_on, self.free):
            start = self._nearest_free(place=self._here, among=among)
            if start is None:
                start = self._free_on_a_line(place=self._here, may_be=among)
            if start is not None:
                return start
        return None

    def _may_go(self, *, number: int, x: int, y: int) -> bool:
        """
        :return: Whether the base can go this way while it is turned like that.
        """
        if self._drives_sideways:
            return True
        off = self._angle(number=number) - math.atan2(y, x)
        return abs(math.sin(off)) < math.sin(math.pi / self.turns) + 1e-6

    @property
    def _here(self) -> Placement:
        """
        Where the robot stands.
        """
        pose = self.robot.root.global_transform.to_np()
        turned = math.atan2(pose[1, 0], pose[0, 0])
        return float(pose[0, 3]), float(pose[1, 3]), turned

    def _nearest_free(self, *, place: Placement, among: np.ndarray) -> int | None:
        """
        :param among: For each way of being turned, and each cell, whether it counts.
        :return: The closest place where the robot fits, or None if none is close.
        """
        x, y, turned = place
        middle = (np.array([x, y]) - self._origin) / self.cell
        reach = int(self.slack / self.cell) + 1
        around = np.arange(-reach, reach + 1)
        cells = np.round(middle).astype(int)[:, None] + around
        step = turned / (2 * math.pi) * self.turns
        best = None
        for part in (-1, 0, 1):
            number = (round(step) + part) % self.turns
            off = abs((step - number + self.turns / 2) % self.turns - self.turns / 2)
            for one in cells[0][(cells[0] >= 0) & (cells[0] < self._shape[0])]:
                for two in cells[1][(cells[1] >= 0) & (cells[1] < self._shape[1])]:
                    away = math.hypot(one - middle[0], two - middle[1]) * self.cell
                    if away > self.slack or not among[number, one, two]:
                        continue
                    node = int(
                        np.ravel_multi_index((number, one, two), self.free.shape)
                    )
                    cost = away + off * self.cost_of_turning
                    if best is None or cost < best[0]:
                        best = cost, node
        return None if best is None else best[1]

    def _end_at(self, *, place: Placement) -> int | None:
        """
        :return: The place with room from which the robot gets to another one without
            touching anything. The grid alone does not tell for the last bit, since the
            robot works close to furniture.
        """
        may_be = np.isfinite(self._found[0]).reshape(self.free.shape)
        end = self._nearest_free(place=place, among=may_be)
        if end is not None:
            x, y, _ = self._place_of(node=end)
            way = np.array([x - place[0], y - place[1]])
            if self._touches_nothing(start=place, way=way):
                return end
        return self._free_on_a_line(place=place, may_be=may_be)

    @functools.cached_property
    def _ends(self) -> dict[Placement, int | None]:
        """
        What was found for each place that was asked about.
        """
        return {}

    def _free_on_a_line(self, *, place: Placement, may_be: np.ndarray) -> int | None:
        """
        :param may_be: For each way of being turned, and each cell, whether it counts.
        :return: The closest cell with room from which the robot goes straight to the
            place without touching anything, turned as it is there.
        """
        x, y, turned = place
        number = round(turned / (2 * math.pi) * self.turns) % self.turns
        cells = np.argwhere(may_be[number])
        ways = cells * self.cell + self._origin - (x, y)
        far = np.hypot(*ways.T)
        directions = np.arctan2(ways[:, 1], ways[:, 0])
        near = far <= self.way_over_furniture
        if not self._drives_sideways:
            near &= np.abs(np.sin(directions - turned)) < math.sin(math.pi / self.turns)
        sectors = np.round(directions / (2 * math.pi) * self.turns) % self.turns
        closest = []
        for each in np.unique(sectors[near]):
            inside = np.flatnonzero(near & (sectors == each))
            closest.append(inside[np.argmin(far[inside])])
        for each in sorted(closest, key=lambda one: far[one]):
            if self._touches_nothing(start=place, way=ways[each]):
                return int(np.ravel_multi_index((number, *cells[each]), may_be.shape))
        return None

    # %% with the exact shapes

    @functools.cached_property
    def _whole(self) -> trimesh.collision.CollisionManager:
        """
        The robot with what it holds as one shape, seen from the middle of its base.
        """
        root_T_world = np.linalg.inv(self.robot.root.global_transform.to_np())
        shapes = []
        for each in self._moving:
            shape = each.combined_mesh.copy()
            shape.apply_transform(root_T_world @ each.global_transform.to_np())
            shapes.append(trimesh.Trimesh(shape.vertices, shape.faces, process=False))
        found = trimesh.collision.CollisionManager()
        found.add_object("robot", trimesh.util.concatenate(shapes))
        return found

    @functools.cached_property
    def _obstacles(self) -> trimesh.collision.CollisionManager:
        """
        Everything else, each where it stands.
        """
        found = trimesh.collision.CollisionManager()
        for number, each in enumerate(self.others):
            pose = each.global_transform.to_np()
            found.add_object(str(number), each.combined_mesh, transform=pose)
        return found

    def _touches_nothing(self, *, start: Placement, way: np.ndarray) -> bool:
        """
        :param way: How far the robot goes along both axes of the world, in m.
        :return: Whether it touches nothing on that straight way, without turning.
        """
        x, y, turned = start
        steps = max(1, math.ceil(float(np.hypot(*way)) / (self.cell / 2)))
        for part in np.linspace(0, 1, steps + 1):
            pose = trimesh.transformations.rotation_matrix(turned, (0, 0, 1))
            pose[:3, 3] = x + part * way[0], y + part * way[1], self._height
            self._whole.set_transform("robot", pose)
            if self._obstacles.in_collision_other(self._whole):
                return False
        return True

    def _last_place(self, *, goal: Pose2Dimensional) -> int | None:
        """
        :return: The place next to a goal that the robot fits through to.
        """
        world = self.robot._world
        pose = world.transform(spatial_object=goal.pose, target_frame=world.root)
        there = pose.to_np()
        turned = math.atan2(there[1, 0], there[0, 0])
        place = float(there[0, 3]), float(there[1, 3]), turned
        if not self.begins:
            return None
        known = tuple(round(each, 3) for each in place)
        if known not in self._ends:
            self._ends[known] = self._end_at(place=place)
        end = self._ends[known]
        return end

    def _nodes_to(self, *, node: int) -> list[int]:
        """
        :return: The places on the way to one, that one being the last.
        """
        _, before, start = self._found
        nodes = [node]
        while nodes[-1] != start:
            nodes.append(int(before[nodes[-1]]))
        return nodes[::-1]

    def _place_of(self, *, node: int) -> Placement:
        """
        :return: Where a place of the grid is in the world.
        """
        number, x, y = np.unravel_index(node, self.free.shape)
        there = self._origin + np.array([x, y]) * self.cell
        return float(there[0]), float(there[1]), self._angle(number=int(number))

    # %% from many small steps to a few

    def _corners(self, *, places: list[Placement]) -> list[Placement]:
        """
        :return: Only the places between which the robot fits on a straight line.
        """
        kept, here = [places[0]], 0
        while here < len(places) - 1:
            low, high = here + 1, len(places) - 1
            while low < high:
                middle = (low + high + 1) // 2
                if self._fits_between(start=places[here], end=places[middle]):
                    low = middle
                else:
                    high = middle - 1
            here = low
            kept.append(places[here])
        return kept

    def _fits_between(self, *, start: Placement, end: Placement) -> bool:
        """
        :return: Whether the robot fits everywhere on a straight line, on which it turns
            evenly. A base that cannot go sideways turns only where it stands.
        """
        way = np.subtract(end[:2], start[:2])
        length = float(np.hypot(*way))
        turn = (end[2] - start[2] + math.pi) % (2 * math.pi) - math.pi
        if not self._drives_sideways and length > 0:
            off = math.sin(math.atan2(way[1], way[0]) - start[2])
            if abs(turn) > 1e-6 or abs(off) > math.sin(math.pi / self.turns):
                return False
        steps = max(
            math.ceil(length / self.cell),
            math.ceil(abs(turn) / (2 * math.pi) * self.turns * 2),
            1,
        )
        parts = np.linspace(0, 1, steps + 1)
        cells = np.round(
            (np.asarray(start[:2]) + parts[:, None] * way - self._origin) / self.cell
        ).astype(int)
        steps = ((start[2] + parts * turn) / (2 * math.pi) * self.turns).round(6)
        between = np.floor(steps).astype(int)
        x, y = cells.T
        is_free = self.free[between % self.turns, x, y]
        is_turning = steps > between
        turns_freely = self.turns_freely[between % self.turns, x, y]
        return bool(np.where(is_turning, turns_freely, is_free).all())

    def _pose_of(self, place: Placement) -> Pose2Dimensional:
        """
        :return: A place as a pose of the base.
        """
        x, y, turned = place
        root = self.robot._world.root
        pose = Pose3Dimensional.from_xyz_rpy(x=x, y=y, yaw=turned, reference_frame=root)
        return Pose2Dimensional.from_pose(pose=pose)
