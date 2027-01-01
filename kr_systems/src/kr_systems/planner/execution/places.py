"""
Where exactly in an area a thing is put down.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from krrood.entity_query_language.factories import variable
from krrood.entity_query_language.predicate import RenderedFields, SymbolicFunction
from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.vocabulary.parts_of_speech import (
    FunctionVerbalizationTemplates,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.helper import (
    uniform_measure_of_event,
)
from krrood.random_events.product_algebra import Event
from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from kr_systems.cram_interface.things import (
    HasRootBody,
    HasSupportingSurface,
    IsGraspable,
)
from kr_systems.cram_interface.world import (
    KinematicStructureEntity,
    SpatialVariables,
    VolumetricBoundingBox,
)
from kr_systems.world.world_agent import FreePlacesOn, HasWholeFootOn, ShelvesOf

from kr_systems.planner.goals.aims import GoalInWorld
from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.goals.needs import SpotOn


@dataclass(frozen=True, kw_only=True)
class Place:
    """
    One point on the table, with every way that a thing may be turned there.
    """

    poses: tuple[Pose3Dimensional, ...]
    """
    Where the thing is in the end, once for each way.
    """

    @property
    def first_pose(self) -> Pose3Dimensional:
        """
        The pose for the first way.
        """
        return self.poses[0]


@dataclass(kw_only=True)
class PlacesInSpot:
    """
    Turns a spot into places that Coraplex can bring a thing to.
    """

    comparison: Comparison
    """
    The table, and what stands there.
    """

    lift: float = 0.002
    """
    How far above the table a thing is let go, in metres.
    """

    least_gap: float = 0.03
    """
    How far a thing stays away from everything else on the table, in metres.
    """

    comfortable_distance: float = 0.2
    """
    How far two things have to be apart, middle to middle, for a gripper to reach one of
    them easily, in metres.
    """

    step: float = 0.01
    """
    How far apart the points are that are looked at in the spot of a seat, in metres.
    """

    sampled_points: int = 100
    """
    How many free points in the middle of the table are looked at.
    """

    tried_points: int = 3
    """
    How many of them are offered at most.
    """

    degrees_between: int = 15
    """
    How far apart the angles are that something other than cutlery may be turned by.
    """

    long_from: float = 3.0
    """
    How many times longer than wide something is that lies in one direction.
    """

    def places(self, *, thing: IsGraspable, spot: NamedSpot) -> list[Place]:
        """
        :return: Where the thing can go, the best place first.

            Empty if there is no room.
        """
        if spot is self.comparison.layout.shared_spot:
            points = self._free_points(thing=thing)
        else:
            points = [self._free_point_in(thing=thing, spot=spot)]
        return [self.place_at(thing=thing, spot=spot, x=x, y=y) for x, y in points]

    def place_at(
        self, *, thing: IsGraspable, spot: NamedSpot, x: float = 0.0, y: float = 0.0
    ) -> Place:
        """
        :param x: How far from the middle of the spot, in metres.
        :param y: The same across.
        :return: One place in a spot.
        """
        return Place(
            poses=tuple(
                self._standing_pose(thing=thing, x=x, y=y, yaw=yaw, frame=spot.root)
                for yaw in self._yaws(thing=thing)
            )
        )

    def _yaws(self, *, thing: IsGraspable) -> list[float]:
        """
        :return: How a thing may be turned.

            What is long and narrow, such as cutlery, points from the chair to the
            middle of the table, and everything else may be turned freely.
        """
        first = self._yaw_that_points_away(thing=thing)
        if self._is_long(thing=thing):
            return [first]
        return [
            first + np.radians(angle) for angle in range(0, 360, self.degrees_between)
        ]

    def _is_long(self, *, thing: IsGraspable) -> bool:
        """
        :return: Whether a thing is so much longer than wide that people lay it down in
            one direction.
        """
        box = self._own_box(thing=thing)
        sides = sorted((float(box.max_x - box.min_x), float(box.max_y - box.min_y)))
        return sides[1] > self.long_from * sides[0]

    @staticmethod
    def _own_box(*, thing: IsGraspable) -> VolumetricBoundingBox:
        """
        :return: The extents of a thing in its own frame.
        """
        boxes = thing.root.collision.bounding_box_collection_in_frame(
            reference_frame=thing.root
        )
        return boxes.bounding_box()

    def _yaw_that_points_away(self, *, thing: IsGraspable) -> float:
        """
        :return: How a thing is turned so that its longer side points from the chair to
            the middle of the table.
        """
        box = self._own_box(thing=thing)
        if box.max_y - box.min_y > box.max_x - box.min_x:
            return np.pi / 2
        return 0.0

    def _standing_pose(
        self,
        *,
        thing: IsGraspable,
        x: float,
        y: float,
        yaw: float,
        frame: KinematicStructureEntity,
    ) -> Pose3Dimensional:
        """
        :return: The pose that puts the middle of a thing above a point of an area, with
            its lowest side on the table.
        """
        box = self._own_box(thing=thing)
        middle_x = float(box.min_x + box.max_x) / 2
        middle_y = float(box.min_y + box.max_y) / 2
        return Pose3Dimensional.from_xyz_rpy(
            x=x - np.cos(yaw) * middle_x + np.sin(yaw) * middle_y,
            y=y - np.sin(yaw) * middle_x - np.cos(yaw) * middle_y,
            z=self.lift - float(box.min_z),
            yaw=yaw,
            reference_frame=frame,
        )

    # %% at a seat

    def _free_point_in(
        self, *, thing: IsGraspable, spot: NamedSpot
    ) -> tuple[float, float]:
        """
        :return: The point closest to the middle of a spot at which a thing keeps away
            from what already stands around it and from where something is still to
            come, or the one with the most room if it can not keep far enough away
            anywhere in the spot.
        """
        area = spot.root.area.bounding_box_collection_in_frame(
            reference_frame=spot.root
        ).bounding_box()
        yaw = self._yaw_that_points_away(thing=thing)
        own = self._own_box(thing=thing)
        size = np.array([own.max_x - own.min_x, own.max_y - own.min_y], dtype=float)
        half_size = (size[::-1] if yaw else size) / 2
        low = np.array([area.min_x, area.min_y], dtype=float) + half_size
        high = np.array([area.max_x, area.max_y], dtype=float) - half_size
        sides = [
            np.arange(0, max(end, 0) + 1e-9, self.step)
            for end in np.maximum(high, -low)
        ]
        points = np.array(
            [
                (x, y)
                for x in np.unique([*-sides[0], *sides[0]])
                for y in np.unique([*-sides[1], *sides[1]])
            ]
        )
        boxes = [
            box
            for box in self._obstacles(thing=thing, frame=spot.root)
            if box.max_z > area.min_z
        ]
        boxes += self._still_to_come(spot=spot)
        gaps = np.full(len(points), np.inf)
        for box in boxes:
            beside = np.maximum(
                np.array([box.min_x, box.min_y], dtype=float) - points - half_size,
                points - half_size - np.array([box.max_x, box.max_y], dtype=float),
            )
            gaps = np.minimum(gaps, np.hypot(*np.maximum(beside, 0).T))
        enough = gaps >= min(self.least_gap, gaps.max())
        x, y = min(points[enough], key=lambda point: float(np.hypot(*point)))
        return float(x), float(y)

    def _still_to_come(self, *, spot: NamedSpot) -> list[VolumetricBoundingBox]:
        """
        A knife that is as long as its spot can not make room for a glass that already
        stands right at the end of it.

        :return: The other spots at the seats that are still empty, in the frame of this
            one.
        """
        return [
            want.spot.root.area.bounding_box_collection_in_frame(
                reference_frame=spot.root
            ).bounding_box()
            for want in self.comparison.missing()
            if want.seat is not None and want.spot.root.name != spot.root.name
        ]

    # %% the middle of the table

    def _free_points(self, *, thing: IsGraspable) -> list[tuple[float, float]]:
        """
        :return: Points that the seats leave free and that have room for a gripper: the
            one closest to the middle first, and then some near an edge, which an arm
            reaches more easily.
        """
        box = self._own_box(thing=thing)
        half_size = max(float(box.max_x - box.min_x), float(box.max_y - box.min_y)) / 2
        obstacles = self._obstacles(thing=thing)
        events = (
            self._free_event(
                half_size=half_size, obstacles=obstacles, gap_to_seats=each
            )
            for each in (self.least_gap, 0.0)
        )
        free = next((each for each in events if not each.is_empty()), None)
        if free is None:
            return []
        points = uniform_measure_of_event(free).sample(amount=self.sampled_points)
        top = self.comparison.layout.top
        middle = np.array(
            [float(top.min_x + top.max_x) / 2, float(top.min_y + top.max_y) / 2]
        )
        roomy_first = sorted(
            points, key=lambda point: -self._room(point=point, obstacles=obstacles)
        )
        roomy = roomy_first[: self.sampled_points // 4]
        in_the_middle = min(roomy, key=lambda point: np.hypot(*(point - middle)))
        chosen = [in_the_middle]
        near_the_edge = sorted(
            roomy, key=lambda point: self._distance_to_edge(point=point)
        )
        for point in near_the_edge:
            is_apart = all(
                np.hypot(*(point - other)) > self.comfortable_distance
                for other in chosen
            )
            if is_apart and len(chosen) < self.tried_points:
                chosen.append(point)
        return [(float(x), float(y)) for x, y in chosen]

    def _distance_to_edge(self, *, point: np.ndarray) -> float:
        """
        :return: How far a point is from the nearest edge of the table.
        """
        top, (x, y) = self.comparison.layout.top, point
        sides = [x - top.min_x, top.max_x - x, y - top.min_y, top.max_y - y]
        return min(float(each) for each in sides)

    def _free_event(
        self,
        *,
        half_size: float,
        obstacles: list[VolumetricBoundingBox],
        gap_to_seats: float,
    ) -> Event:
        """
        :param gap_to_seats: How far the thing stays away from what belongs to the
            seats, in metres, so that what comes there has room in its whole spot.
        :return: Where the middle of a thing can be.
        """
        free = self.comparison.layout.shared_area(clearance=half_size + gap_to_seats)
        for obstacle in obstacles:
            enlarged = obstacle.bloat(
                x_amount=half_size + self.least_gap,
                y_amount=half_size + self.least_gap,
            )
            taken = enlarged.simple_event.as_composite_set()
            free = free - taken.marginal(variables=SpatialVariables.xy)
        return free

    def _obstacles(
        self, *, thing: IsGraspable, frame: KinematicStructureEntity | None = None
    ) -> list[VolumetricBoundingBox]:
        """
        :param frame: Whose frame they are given in, which is that of the table if none.
        :return: The extents of everything else on the table.
        """
        on_table = self.comparison.things_on_table()
        return [
            each.root.collision.bounding_box_collection_in_frame(
                reference_frame=frame or self.comparison.goal.table.root
            ).bounding_box()
            for each in on_table
            if each is not thing
        ]

    def _room(
        self, *, point: np.ndarray, obstacles: list[VolumetricBoundingBox]
    ) -> float:
        """
        :return: How far a point is from the middle of the nearest obstacle, where more
            than what is comfortable counts for nothing.
        """
        distances = [
            float(
                np.hypot(
                    point[0] - (box.min_x + box.max_x) / 2,
                    point[1] - (box.min_y + box.max_y) / 2,
                )
            )
            for box in obstacles
        ]
        return min([*distances, self.comfortable_distance])


# %% anywhere


@dataclass(eq=False)
class TopOf(HasSupportingSurface):
    """
    The top of furniture that the digital twin does not count as a surface.
    """


@dataclass(kw_only=True)
class Places:
    """
    Finds where a thing can stand for a goal: in a spot that the goal knows, or anywhere
    on a surface where there is room.
    """

    goal: GoalInWorld
    """
    The goal.
    """

    tried_points: int = 6
    """
    How many places on a surface are offered at most.
    """

    lift: float = PlacesInSpot.lift
    """
    How far above the surface a thing is let go, in metres.
    """

    def of(
        self, *, thing: IsGraspable, destination: SpotOn | NamedSpot | HasRootBody
    ) -> list[Place]:
        """
        :return: The places as the world is now, the best place first.
        """
        if isinstance(destination, SpotOn):
            destination = destination.spot
        if isinstance(destination, NamedSpot):
            in_spot = PlacesInSpot(comparison=self.goal)
            if isinstance(self.goal, Comparison):
                return in_spot.places(thing=thing, spot=destination)
            return [in_spot.place_at(thing=thing, spot=destination)]
        return self._on_surface(thing=thing, surface=destination)

    def function(
        self, *, thing: IsGraspable, destination: SpotOn | NamedSpot | HasRootBody
    ) -> PlacesFor:
        """
        :return: The same as an expression that is worked out once the robot has got
            there in the plan.
        """
        self._work_out_surfaces(destination=destination)
        return PlacesFor(
            thing=variable(type(thing), domain=[thing]),
            destination=destination,
            places=self,
        )

    @staticmethod
    def _work_out_surfaces(*, destination: SpotOn | NamedSpot | HasRootBody) -> None:
        """
        Have CRAM work out where the top of a surface and of its shelves is, if nobody
        has yet, since it only finds places on tops that it knows.
        """
        if not isinstance(destination, HasRootBody):
            return
        levels = [destination, *ShelvesOf(furniture=destination)()]
        unknown = [
            each
            for each in levels
            if isinstance(each, HasSupportingSurface)
            and each.supporting_surface is None
        ]
        if not unknown:
            return
        with destination.root._world.modify_world():
            for each in unknown:
                each.calculate_supporting_surface()

    @staticmethod
    def _with_top(*, furniture: HasRootBody) -> HasRootBody:
        """
        :return: The furniture, or if the digital twin has no top for such furniture, as
            for a sink, one that is worked out from its shape in the same way.
        """
        if isinstance(furniture, HasSupportingSurface):
            return furniture
        world = furniture.root._world
        known = world.get_semantic_annotations_by_type(semantic_annotation_type=TopOf)
        for each in known:
            if each.root is furniture.root:
                return each
        top = TopOf(root=furniture.root)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=top)
        return top

    def _on_surface(self, *, thing: IsGraspable, surface: HasRootBody) -> list[Place]:
        """
        :return: Free places on a surface, with a thing turned each way that has room for
            its whole foot.
        """
        surface = self._with_top(furniture=surface)
        self._work_out_surfaces(destination=surface)
        levels = [surface, *ShelvesOf(furniture=surface)()]
        points = FreePlacesOn(thing=thing, furniture=surface)()
        if len(levels) == 1:
            points = self._easy_to_reach_first(
                points=points, thing=thing, surface=surface
            )
        places = [
            self._standing_at(thing=thing, point=point, levels=levels)
            for point in points[: self.tried_points]
        ]
        return [each for each in places if each.poses]

    def _standing_at(
        self,
        *,
        thing: IsGraspable,
        point: Point3Dimensional,
        levels: list[HasRootBody],
    ) -> Place:
        """
        :param point: Where the middle of the thing is to be, as CRAM gives it.
        :param levels: What it can stand on there.
        :return: The place, with every way of turning that leaves the whole foot on it.
        """
        half_height = float(thing.root.combined_mesh.extents[2]) / 2
        bottom = float(PlacesInSpot._own_box(thing=thing).min_z)
        poses = [
            Pose3Dimensional.from_xyz_rpy(
                x=float(point.x),
                y=float(point.y),
                z=float(point.z) - half_height - bottom + self.lift,
                yaw=np.radians(angle),
                reference_frame=thing.root._world.root,
            )
            for angle in range(0, 360, PlacesInSpot.degrees_between)
        ]
        return Place(
            poses=tuple(
                pose
                for pose in poses
                if any(
                    HasWholeFootOn(thing=thing, furniture=each, at=pose.to_np())()
                    for each in levels
                )
            )
        )

    @staticmethod
    def _easy_to_reach_first(
        *,
        points: list[Point3Dimensional],
        thing: IsGraspable,
        surface: HasRootBody,
    ) -> list[Point3Dimensional]:
        """
        :return: The points near an edge first, which an arm reaches more easily, but
            those last where the thing would almost stick out.
        """
        mesh = surface.root.combined_mesh
        low, high = mesh.bounds[:, :2]
        surface_T_world = np.linalg.inv(surface.root.global_transform.to_np())
        half_size = float(max(thing.root.combined_mesh.extents[:2])) / 2

        def order(point: Point3Dimensional) -> tuple[bool, float]:
            x, y = (surface_T_world @ point.to_np())[:2]
            room = min(x - low[0], high[0] - x, y - low[1], high[1] - y) - half_size
            return room < PlacesInSpot.least_gap, abs(float(room))

        return sorted(points, key=order)


@dataclass(eq=False, kw_only=True)
class PlacesFor(SymbolicFunction):
    """
    Where a thing can stand, the best place first.
    """

    thing: IsGraspable
    """
    The thing.
    """

    destination: SpotOn | NamedSpot | HasRootBody
    """
    The spot, or the surface.
    """

    places: Places
    """
    Finds the places.
    """

    def __call__(self) -> list[Place]:
        return self.places.of(thing=self.thing, destination=self.destination)

    @classmethod
    def _verbalization_fragment_(
        cls, *, fields: RenderedFields
    ) -> VerbalizationFragment:
        return FunctionVerbalizationTemplates.possessive(
            fields["thing"], function_class=cls
        )
