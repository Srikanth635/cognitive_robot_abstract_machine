"""
Where on a surface there is room for an object.  Coraplex does not check that a goal lies on anything, so this is what
keeps an object from being let go of in mid-air or inside something else.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import ShelfLayer
from semantic_digital_twin.spatial_computations.raytracer import RayTracer
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

LEVEL = 0.005
"""In m.  How far the ground under an object may be from flat."""

CEILING = 3.0
"""In m.  How far above a shelf to look for the top of the furniture that it is in."""


@dataclass(frozen=True, kw_only=True)
class Footprint:
    """How much room an object takes that stands upright, however it is turned."""

    radius: float
    height: float
    below_origin: float
    """How far its lowest point is below its origin."""

    @classmethod
    def of(cls, thing: HasRootBody) -> Footprint:
        corners = thing.root.combined_mesh.vertices
        return cls(
            radius=float(np.linalg.norm(corners[:, :2], axis=1).max()),
            height=float(np.ptp(corners[:, 2])),
            below_origin=float(-corners[:, 2].min()),
        )


@dataclass(kw_only=True)
class FreePlaces:
    """
    Looks down on a surface along a grid of rays, and finds where nothing stands.  It changes nothing in the world.
    """

    world: World
    resolution: float = 0.03
    """In m.  Anything thinner than this can be missed."""
    margin: float = 0.03
    """In m.  How much room to leave around the object."""
    spacing: float = 0.3
    """In m.  How far apart the places are."""
    headroom: float = 0.15
    """In m.  How much room above the object a gripper needs to let go of it inside of furniture."""

    def on(
        self,
        surface: HasRootBody,
        thing: HasRootBody,
        near: np.ndarray,
        ignored: set[Body],
        is_inside: bool = False,
    ) -> Iterator[np.ndarray]:
        """
        :param near: the point that the closest places are wanted to.
        :param ignored: what does not count as being in the way, such as the robot.
        :param is_inside: whether things go into it, below its top, as with a cupboard.
        :return: where the origin of the thing would be, the closest place first.
        """
        footprint = Footprint.of(thing)
        shelves = self.world.get_semantic_annotations_by_type(semantic_annotation_type=ShelfLayer)
        levels = [surface.root, *(s.root for s in shelves if s.root.parent_kinematic_structure_entity is surface.root)]
        found = self._free_spots(levels, footprint, ignored | {thing.root}, is_inside)
        taken: list[np.ndarray] = []
        for spot in sorted(found, key=lambda spot: float(np.linalg.norm(spot - near))):
            if all(np.linalg.norm(spot - other) >= self.spacing for other in taken):
                taken.append(spot)
                yield spot + [0.0, 0.0, footprint.below_origin]

    def _free_spots(
        self, levels: list[Body], footprint: Footprint, ignored: set[Body], is_inside: bool
    ) -> Iterator[np.ndarray]:
        """The points of the grid with room around and above them, as high as the ground is there."""
        low, high = _box_around(levels)
        axes = [np.arange(low[i], high[i] + self.resolution, self.resolution) for i in (0, 1)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
        above = CEILING if is_inside else footprint.height
        start = np.column_stack([grid, np.full(len(grid), high[2] + above)])
        end = np.column_stack([grid, np.full(len(grid), low[2] - LEVEL)])
        hits = RayTracer(world=self.world).ray_test(origin_points=start, target_points=end, multiple_hits=True)
        met: dict[int, list[tuple[float, Body]]] = {}
        for point, ray, body in zip(hits.hit_points, hits.ray_indices, hits.bodies):
            if body not in ignored:
                met.setdefault(int(ray), []).append((float(point[2]), body))

        room = footprint.height + (self.headroom if is_inside else 0.0)
        ground = [(ray, z) for ray, on_ray in met.items() for z in self._tops(on_ray, levels, room, is_inside)]
        reach = footprint.radius + self.margin
        for heights in _storeys(ground):
            yield from self._with_room_around(grid, heights, reach, low, high)

    @staticmethod
    def _tops(met: list[tuple[float, Body]], levels: list[Body], room: float, is_inside: bool) -> Iterator[float]:
        """How high one can put something on one ray, given all that this meets."""
        for level in levels:
            own = _distinct(sorted((z for z, body in met if body is level), reverse=True))
            for top in own[::2]:  # a ray goes into a board, and out of it again
                if any(abs(z - top) <= LEVEL and body not in levels for z, body in met):
                    continue  # something stands there
                above = min((z for z, _ in met if z > top + LEVEL), default=np.inf)
                if above - top >= room and (np.isfinite(above) or not is_inside):
                    yield top

    @staticmethod
    def _with_room_around(
        grid: np.ndarray, heights: dict[int, float], reach: float, low: np.ndarray, high: np.ndarray
    ) -> Iterator[np.ndarray]:
        ground = np.full(len(grid), np.nan)
        ground[list(heights)] = list(heights.values())
        for index in heights:
            spot = grid[index]
            if np.any(spot - reach < low[:2]) or np.any(spot + reach > high[:2]):
                continue
            around = ground[np.linalg.norm(grid - spot, axis=1) <= reach]
            if not np.isnan(around).any() and np.ptp(around) <= LEVEL:
                yield np.array([*spot, ground[index]])


def box_of(body: Body) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and the highest corner of the box around a body, in the world."""
    world_T_body = body.global_transform.to_np()
    corners = body.combined_mesh.vertices @ world_T_body[:3, :3].T + world_T_body[:3, 3]
    return corners.min(axis=0), corners.max(axis=0)


def _box_around(bodies: list[Body]) -> tuple[np.ndarray, np.ndarray]:
    lows, highs = zip(*map(box_of, bodies))
    return np.min(lows, axis=0), np.max(highs, axis=0)


def _distinct(heights: list[float]) -> list[float]:
    """A ray through the edge between two triangles meets both."""
    return [z for i, z in enumerate(heights) if i == 0 or heights[i - 1] - z > 1e-4]


def _storeys(ground: list[tuple[int, float]]) -> Iterator[dict[int, float]]:
    """The points by which board they are on, with their heights."""
    storey: dict[int, float] = {}
    last = None
    for ray, z in sorted(ground, key=lambda found: found[1]):
        if last is not None and z - last > 4 * LEVEL:
            yield storey
            storey = {}
        storey[ray], last = z, z
    if storey:
        yield storey
