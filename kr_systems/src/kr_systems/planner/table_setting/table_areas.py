"""
Turns words such as "seat 1, right" into areas of a table that the digital twin knows.

An area only says where something counts as being in its place. How the robot gets it
there is up to Coraplex.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from krrood.entity_query_language.factories import entity, variable
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.knowledge_systems.frames.digital_twin import NamedSpot
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    RegionSpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.world_description.geometry import (
    Scale,
    VolumetricBoundingBox,
)

from kr_systems.planner.exceptions import TableDoesNotSuit
from kr_systems.planner.table_setting.goals import SetTable
from kr_systems.planner.table_setting.settings import Column, Position, Row, SettingItem, TableSetting

# %% one seat


@dataclass(frozen=True, kw_only=True)
class Rectangle:
    """
    An area at a seat.

    Its x-axis points from the chair to the middle of the table, and its y-axis to the
    left.
    """

    min_x: float
    """
    Where it begins, seen from the edge of the table.
    """

    max_x: float
    """
    Where it ends towards the middle of the table.
    """

    min_y: float
    """
    Its right end.
    """

    max_y: float
    """
    Its left end.
    """


@dataclass(frozen=True, kw_only=True)
class SeatAreas:
    """
    How the table in front of one person is divided.

    Each column is as wide as what usually lies there, and the back row begins where the
    front row of the same side ends.
    """

    setting: TableSetting
    """
    What belongs at the seat.
    """

    gap: float = 0.08
    """
    How much wider a column is than what lies in it, in metres.

    A gripper has to fit between two things.
    """

    @property
    def width(self) -> float:
        """
        How much of the edge of the table one person takes.
        """
        return 2 * max(
            abs(side)
            for area in self.areas.values()
            for side in (area.min_y, area.max_y)
        )

    @property
    def depth(self) -> float:
        """
        How far the areas reach towards the middle of the table.
        """
        return max(area.max_x for area in self.areas.values())

    @cached_property
    def areas(self) -> dict[Position, Rectangle]:
        """
        The area of each position that something belongs to.
        """
        return {
            item.position: self._area(item=item) for item in self.setting.at_each_seat
        }

    @cached_property
    def taken(self) -> tuple[Rectangle, ...]:
        """
        What nobody else uses: the whole front row, and each area behind it.
        """
        behind = [
            area for position, area in self.areas.items() if position.row is Row.BACK
        ]
        front = Rectangle(
            min_x=0.0,
            max_x=max(
                area.max_x
                for position, area in self.areas.items()
                if position.row is Row.FRONT
            ),
            min_y=-self.width / 2,
            max_y=self.width / 2,
        )
        return (front, *behind)

    def _items_in(self, *, row: Row) -> dict[Column, SettingItem]:
        """
        :return: By its column, everything in a row.
        """
        return {
            item.position.column: item
            for item in self.setting.at_each_seat
            if item.position.row is row
        }

    def _area(self, *, item: SettingItem) -> Rectangle:
        """
        :return: The area of one thing.
        """
        column = item.position.column
        in_front = self._in_front_of(item=item)
        width = max(
            item.width + self.gap, sum(each.width + self.gap for each in in_front)
        )
        start = max((each.length for each in in_front), default=0.0)
        if column is Column.MIDDLE:
            right = -width / 2
        elif column > Column.MIDDLE:
            right = -self._edge_for(item=item) - width
        else:
            right = self._edge_for(item=item)
        return Rectangle(
            min_x=start, max_x=start + item.length, min_y=right, max_y=right + width
        )

    def _in_front_of(self, *, item: SettingItem) -> list[SettingItem]:
        """
        :return: What stands between a thing in the back row and the chair: everything on
            its side, or only what is in its own column if the row has more on that side.
        """
        if item.position.row is Row.FRONT:
            return []
        column = item.position.column
        beside = [
            place
            for place in self._items_in(row=Row.BACK)
            if place != column and place * column > 0
        ]
        return [
            each
            for place, each in self._items_in(row=Row.FRONT).items()
            if place == column or (not beside and place * column > 0)
        ]

    def _edge_for(self, *, item: SettingItem) -> float:
        """
        :return: How far from the middle of the seat a thing that is not in the middle
            begins, so that it is beside whatever is nearer to the middle in its row.
        """
        column = item.position.column
        edge = self._inner_edge(column=column)
        if item.position.row is Row.FRONT:
            return edge
        nearer = [
            self._area(item=each)
            for place, each in self._items_in(row=Row.BACK).items()
            if abs(place) < abs(column) and place * column >= 0
        ]
        return max([edge, *(max(abs(each.min_y), abs(each.max_y)) for each in nearer)])

    def _inner_edge(self, *, column: Column) -> float:
        """
        :return: How far from the middle of the seat a column begins.
        """
        front = self._items_in(row=Row.FRONT)
        middle = front.get(Column.MIDDLE)
        edge = 0.0 if middle is None else (middle.width + self.gap) / 2
        between = [
            each
            for place, each in front.items()
            if place * column > 0 and abs(place) < abs(column)
        ]
        return edge + sum(each.width + self.gap for each in between)


# %% the whole table


@dataclass(kw_only=True)
class TableLayout:
    """
    The seats and the shared middle of a table that is set for a meal.

    The seats lie along the two longer sides and face each other. The table is taken to
    be a rectangle.
    """

    goal: SetTable
    """
    Which table is set, and for how many people.
    """

    setting: TableSetting
    """
    What belongs to the meal.
    """

    edge_margin: float = 0.02
    """
    How far from the edge of the table everything stays, in metres.
    """

    height: float = 0.3
    """
    How far above the table something still counts as being in an area, in metres.
    """

    sinking: float = 0.01
    """
    How far the areas reach into the table, in metres, so that what stands there is
    wholly inside.
    """

    @cached_property
    def seat_areas(self) -> SeatAreas:
        """
        How every seat is divided.
        """
        return SeatAreas(setting=self.setting)

    @cached_property
    def top(self) -> VolumetricBoundingBox | None:
        """
        The top of the table in the frame of the table.

        None if it has no flat top.
        """
        table = self.goal.table
        surface = table.supporting_surface
        if surface is None:
            with table._world.modify_world():
                surface = table.calculate_supporting_surface()
        if surface is None:
            return None
        boxes = surface.area.bounding_box_collection_in_frame(
            reference_frame=table.root
        )
        return boxes.bounding_box()

    # %% does it fit

    def has_room(self) -> bool:
        """
        :return: Whether every seat fits, and something is left for everybody.
        """
        if self.top is None:
            return False
        long_side, short_side = sorted(
            (
                self._extent_x - 2 * self.edge_margin,
                self._extent_y - 2 * self.edge_margin,
            ),
            reverse=True,
        )
        used_sides = min(self.goal.people, 2)
        return (
            self._seats_on_side(side=0) * self.seat_areas.width <= long_side
            and used_sides * self.seat_areas.depth <= short_side
            and not self.shared_area(
                clearance=self._largest_shared_width / 2
            ).is_empty()
        )

    @property
    def _largest_shared_width(self) -> float:
        """
        How much room the largest thing that everybody shares needs, in metres.
        """
        return max(
            (min(item.width, item.length) for item in self.setting.shared), default=0.0
        )

    @property
    def _extent_x(self) -> float:
        """
        How far the top reaches along the x-axis of the table.
        """
        return float(self.top.max_x - self.top.min_x)

    @property
    def _extent_y(self) -> float:
        """
        How far the top reaches along the y-axis of the table.
        """
        return float(self.top.max_y - self.top.min_y)

    def _seats_on_side(self, *, side: int) -> int:
        """
        :param side: 0 for the side that is filled first, and 1 for the other one.
        :return: How many people sit there.
        """
        return (self.goal.people + 1 - side) // 2

    # %% where the seats are

    def seat_pose(self, *, seat: int) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :param seat: The number of the seat, from 1.
        :return: The middle of its edge in the frame of the table, with the x-axis
            pointing from the chair to the middle of the table.
        """
        side, place = (seat - 1) % 2, (seat - 1) // 2
        share = (place + 0.5) / self._seats_on_side(side=side)
        top = self.top
        if self._extent_x >= self._extent_y:
            x = float(top.min_x) + share * self._extent_x
            y = float(top.max_y) - self.edge_margin
            if side == 0:
                y = float(top.min_y) + self.edge_margin
            yaw = np.pi / 2 - side * np.pi
        else:
            y = float(top.min_y) + share * self._extent_y
            x = float(top.max_x) - self.edge_margin
            if side == 0:
                x = float(top.min_x) + self.edge_margin
            yaw = side * np.pi
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=y, z=float(top.max_z), yaw=yaw
        )

    def shared_area(self, *, clearance: float = 0.0) -> Event:
        """
        :param clearance: How far to stay away from the edge and the seats, in metres.
        :return: What the seats leave free, in the frame of the table and seen from
            above.
        """
        margin = self.edge_margin + clearance
        top = self.top
        free = self._rectangle_event(
            low=(float(top.min_x) + margin, float(top.min_y) + margin),
            high=(float(top.max_x) - margin, float(top.max_y) - margin),
        )
        for seat in range(1, self.goal.people + 1):
            for area in self.seat_areas.taken:
                free = free - self._taken_event(
                    seat=seat, area=area, clearance=clearance
                )
        return free

    def _taken_event(self, *, seat: int, area: Rectangle, clearance: float) -> Event:
        """
        :return: An area of a seat in the frame of the table, made larger by the
            clearance.
        """
        corners = np.array(
            [
                [area.min_x - clearance, area.min_y - clearance, 0, 1],
                [area.max_x + clearance, area.max_y + clearance, 0, 1],
            ]
        )
        on_table = (self.seat_pose(seat=seat).to_np() @ corners.T).T[:, :2]
        return self._rectangle_event(
            low=tuple(on_table.min(axis=0)), high=tuple(on_table.max(axis=0))
        )

    @staticmethod
    def _rectangle_event(
        *, low: tuple[float, float], high: tuple[float, float]
    ) -> Event:
        """
        :return: The rectangle between two corners, or nothing if there is no room
            between them.
        """
        if low[0] >= high[0] or low[1] >= high[1]:
            return Event()
        x, y = SpatialVariables.x.value, SpatialVariables.y.value
        sides = {x: closed(low[0], high[0]), y: closed(low[1], high[1])}
        return SimpleEvent.from_data(sides).as_composite_set()

    # %% the areas in the digital twin

    @cached_property
    def spots_at_seats(self) -> dict[tuple[int, Position], NamedSpot]:
        """
        The spot of each position at each seat, by the number of the seat.

        :raises TableDoesNotSuit: If the table has no room for the goal.
        """
        if not self.has_room():
            raise TableDoesNotSuit(goal=self.goal)
        return {
            (seat, position): self._spot_at_seat(
                seat=seat, position=position, area=area
            )
            for seat in range(1, self.goal.people + 1)
            for position, area in self.seat_areas.areas.items()
        }

    @cached_property
    def shared_spot(self) -> NamedSpot:
        """
        The spot for what everybody shares.

        :raises TableDoesNotSuit: If the table has no room for the goal.
        """
        if not self.has_room():
            raise TableDoesNotSuit(goal=self.goal)
        label = "middle of the table"
        area = self.shared_area()
        area.fill_missing_variables(variables=[SpatialVariables.z.value])
        heights = SimpleEvent.from_data(
            {SpatialVariables.z.value: closed(-self.sinking, self.height)}
        ).as_composite_set()
        heights.fill_missing_variables(variables=SpatialVariables.xy)
        return self._spot(
            label=label,
            region=RegionSpecification.from_event(
                name=self._region_name(label=label), event=area & heights
            ),
            table_T_spot=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=float(self.top.max_z)
            ),
        )

    @cached_property
    def spots(self) -> tuple[NamedSpot, ...]:
        """
        All spots of the table.
        """
        return (*self.spots_at_seats.values(), self.shared_spot)

    def metres_in(self, *, spot: NamedSpot) -> float:
        """
        :return: How far in from the edge of the table a spot begins, seen from the chair
            that it belongs to. The shared middle begins behind all seats.
        """
        for (_, position), each in self.spots_at_seats.items():
            if each is spot:
                return self.seat_areas.areas[position].min_x
        return self.seat_areas.depth

    def _spot_at_seat(
        self, *, seat: int, position: Position, area: Rectangle
    ) -> NamedSpot:
        """
        :return: The spot for one position at one seat.
        """
        label = f"seat {seat}, {position.words}"
        middle = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=(area.min_x + area.max_x) / 2, y=(area.min_y + area.max_y) / 2
        )
        scale = Scale(
            x=area.max_x - area.min_x,
            y=area.max_y - area.min_y,
            z=self.height + self.sinking,
        )
        region = RegionSpecification.box(
            name=self._region_name(label=label),
            scale=scale,
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                z=scale.z / 2 - self.sinking
            ),
        )
        return self._spot(
            label=label,
            region=region,
            table_T_spot=self.seat_pose(seat=seat) @ middle,
        )

    def _region_name(self, *, label: str) -> str:
        """
        :return: A name for a region that differs between tables, meals and numbers of
            people.
        """
        goal = self.goal
        return f"{goal.table.root.name.name}, {goal.meal} for {goal.people}, {label}"

    def _spot(
        self,
        *,
        label: str,
        region: RegionSpecification,
        table_T_spot: HomogeneousTransformationMatrix3Dimensional,
    ) -> NamedSpot:
        """
        :return: The spot in the world, which is made if it is not there yet and which
            moves with the table.
        """
        world = self.goal.table._world
        spot = variable(NamedSpot, domain=world.semantic_annotations)
        known = entity(spot).where(spot.root.name.name == region.name).tolist()
        if known:
            return known[0]
        return SemanticAnnotationWithRootSpecification(
            name=region.name,
            semantic_annotation_type=NamedSpot,
            root_specification=region,
            annotation_kwargs={"label": label},
        ).spawn(world=world, parent=self.goal.table.root, parent_T_self=table_T_spot)
