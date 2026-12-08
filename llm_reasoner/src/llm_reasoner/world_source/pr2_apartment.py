"""
The PR2 in the apartment: the robot on its drive, the apartment with a floor and its
objects, given a bowl and a cup and then tableware, and the robot in an apartment.

.. note:: The descriptions are read from the ROS packages ``iai_pr2_description``,
    ``iai_apartment`` and ``iai_objects`` installed on the machine; those of the
    tableware are kept in ``objects`` beside this module, from Multiverse-Assets.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath

from krrood.patterns.path_enumeration import PathEnumeration
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.mesh import MeshParser
from semantic_digital_twin.adapters.package_resolver import FileUriResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import (
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_part_mixins import TGenericMobileBase
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    DiningTable,
    Door,
    Drawer,
    Floor,
    Fork,
    Handle,
    Knife,
    Milk,
    Plate,
    PouringCup,
    SemanticEnvironmentAnnotation,
    Spoon,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import (
    Color,
    Mesh,
    Scale,
    Shape,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_source import WorldSource

from llm_reasoner.world_source.evenly_filled_solid import EvenlyFilledSolid
from llm_reasoner.world_source.seat import Seat


# %% names
class DescriptionFile(StrEnum):
    """
    The files the apartment and its objects are read from, as ROS package paths.
    """

    APARTMENT = "package://iai_apartment/urdf/apartment.urdf"
    """
    The apartment with its furniture, drawers and doors.
    """

    MILK = "package://iai_objects/objects/milk.stl"
    """
    The mesh of the milk carton.
    """

    CEREAL = "package://iai_objects/objects/breakfast_cereal.stl"
    """
    The mesh of the cereal box.
    """

    SPOON = "package://iai_objects/objects/spoon.stl"
    """
    The mesh of the spoon.
    """

    BOWL = "package://iai_objects/objects/bowl.stl"
    """
    The mesh of the bowl.
    """

    CUP = "package://iai_objects/objects/jeroen_cup.stl"
    """
    The mesh of the cup.
    """


class TablewareDescription(PathEnumeration):
    """
    The descriptions of tableware kept beside this module, each stating the shapes of
    one object and what it weighs.
    """

    PLATE = Path(__file__).parent / "objects" / "medium_plate" / "medium_plate.urdf"
    """
    A plate 22 centimetres wide.
    """

    FORK = Path(__file__).parent / "objects" / "fork" / "fork.urdf"
    """
    A fork.
    """

    KNIFE = Path(__file__).parent / "objects" / "table_knife" / "table_knife.urdf"
    """
    A table knife.
    """

    SPOON = Path(__file__).parent / "objects" / "teaspoon" / "teaspoon.urdf"
    """
    A teaspoon.
    """


class WorldBodyName(StrEnum):
    """
    The bodies the sources add by name or refer to by the name a description gives them.
    """

    MAP = "map"
    """
    The body the robot is localised in, the root of its world.
    """

    FLOOR = "apartment_floor"
    """
    The floor laid under the apartment.
    """

    SPOON_DRAWER = "cabinet10_drawer_top"
    """
    The apartment's drawer the spoon lies in.
    """

    SPOON_DRAWER_HANDLE = "handle_cab10_t"
    """
    The handle of :attr:`SPOON_DRAWER`.
    """

    PLATE_ON_THE_ISLAND = "plate_1"
    """
    The plate on the counter of the kitchen island.
    """

    PLATE_ALONG_THE_WALL = "plate_2"
    """
    The plate on the counter along the wall.
    """

    CUP_ALONG_THE_WALL = "cup_1"
    """
    The cup on the counter along the wall.
    """

    FORK_ON_THE_ISLAND = "fork_1"
    """
    The fork on the counter of the kitchen island.
    """

    KNIFE_ON_THE_ISLAND = "knife_1"
    """
    The knife on the counter of the kitchen island.
    """

    SPOON_ON_THE_ISLAND = "spoon_1"
    """
    The spoon on the counter of the kitchen island.
    """

    PLATE_DRAWER = "cabinet9_drawer_top"
    """
    The apartment's drawer a plate lies in.
    """

    PLATE_DRAWER_HANDLE = "handle_cab9_t"
    """
    The handle of :attr:`PLATE_DRAWER`.
    """

    CUP_DRAWER = "cabinet9_drawer_middle"
    """
    The apartment's drawer a cup stands in.
    """

    CUP_DRAWER_HANDLE = "handle_cab9_m"
    """
    The handle of :attr:`CUP_DRAWER`.
    """

    PLATE_IN_ITS_DRAWER = "plate_3"
    """
    The plate lying in :attr:`PLATE_DRAWER`.
    """

    CUP_IN_ITS_DRAWER = "cup_2"
    """
    The cup standing in :attr:`CUP_DRAWER`.
    """

    FORK_IN_THE_SPOON_DRAWER = "fork_2"
    """
    The fork lying in :attr:`SPOON_DRAWER`.
    """

    KNIFE_IN_THE_SPOON_DRAWER = "knife_2"
    """
    The knife lying in :attr:`SPOON_DRAWER`.
    """

    SPOON_FREE_IN_THE_SPOON_DRAWER = "spoon_2"
    """
    The spoon lying free in :attr:`SPOON_DRAWER`.
    """

    CUPBOARD = "cabinet1"
    """
    The apartment's cabinet whose cupboard above the oven a cup and a bowl stand in.
    """

    CUPBOARD_DOOR = "cabinet1_door_top_left"
    """
    The door of the cupboard of :attr:`CUPBOARD`.
    """

    CUPBOARD_DOOR_HANDLE = "handle_cab1_top_door"
    """
    The handle of :attr:`CUPBOARD_DOOR`.
    """

    CUP_IN_THE_CUPBOARD = "cup_3"
    """
    The cup standing in the cupboard of :attr:`CUPBOARD`.
    """

    BOWL_IN_THE_CUPBOARD = "bowl_1"
    """
    The bowl standing in the cupboard of :attr:`CUPBOARD`.
    """

    DINING_TABLE = "table_area_main"
    """
    The apartment's dining table.
    """

    SEAT_TOWARDS_THE_KITCHEN = "seat_1"
    """
    The seat at the long side of :attr:`DINING_TABLE` nearer to the kitchen.
    """

    SEAT_AWAY_FROM_THE_KITCHEN = "seat_2"
    """
    The seat at the long side of :attr:`DINING_TABLE` farther from the kitchen.
    """


class ThinWallPanelName(StrEnum):
    """
    The bodies of the apartment that are wall panels three millimetres thick and
    several metres long.
    """

    ALONG_THE_ROOM = "wall_coloksu_wall1"
    """
    The panel along the long side of the room.
    """

    BEHIND_THE_KITCHEN = "wall_coloksu_wall2"
    """
    The panel along the short side of the room, behind the kitchen's cabinets.
    """


class FurniturePart(StrEnum):
    """
    The parts of the apartment's furniture that are given a color, each by what the
    names of its bodies contain.
    """

    TAP = "tap"
    """
    The tap with its handles.
    """

    SINK = "sink"
    """
    The sink.
    """

    DISHWASHER = "dishwasher"
    """
    What the dishwasher pulls out.
    """

    COOKTOP = "cooktop"
    """
    The cooktop.
    """

    HANDLE = "handle"
    """
    A handle of a drawer or a door.
    """

    COUNTERTOP = "countertop"
    """
    A counter's top.
    """

    ISLAND_SIDE = "island_waterfall"
    """
    A side of the island its top runs down.
    """

    ISLAND_BACK = "island_back"
    """
    The back of the island.
    """

    SIDE_PANEL = "side_A"
    """
    A panel closing a row of cabinets.
    """

    PLINTH = "underbar"
    """
    The board between the cabinets and the floor.
    """

    DRAWER = "drawer"
    """
    A drawer.
    """

    DOOR = "door"
    """
    A door of a cabinet.
    """

    SHELF = "coloksu"
    """
    A shelf inside a cabinet.
    """

    CABINET = "cabinet"
    """
    A cabinet without its drawers, doors and shelves.
    """


# %% objects placed in a world
@dataclass(frozen=True, kw_only=True)
class PlacedObject(ABC):
    """
    An object of one body read from a file, and where it is put relative to the body
    it is placed in.
    """

    x: float
    """
    Where the object is along the x axis of the body it is placed in, in metres.
    """

    y: float
    """
    Where the object is along the y axis of the body it is placed in, in metres.
    """

    z: float
    """
    Where the object is along the z axis of the body it is placed in, in metres.
    """

    given_name: str | None = None
    """
    The name the object's body is given; ``None`` leaves it :attr:`name_from_file`.
    """

    color: Color | None = None
    """
    The one color the object is drawn in; ``None`` to draw it as its file states.
    """

    placed_in: WorldBodyName | None = None
    """
    The body the object is placed in; ``None`` for the root of the world it is added to.
    """

    @property
    @abstractmethod
    def name_from_file(self) -> str:
        """
        The name the object's body takes from its file.
        """

    @abstractmethod
    def _read_file(self) -> World:
        """
        :return: A world holding nothing but the object's body, as its file states it.
        """

    @property
    def body_name(self) -> str:
        """
        The name of the object's body.
        """
        return self.name_from_file if self.given_name is None else self.given_name

    def read_alone(self) -> World:
        """
        :return: A world holding nothing but the object's body, named
            :attr:`body_name` and drawn in :attr:`color`.
        """
        world = self._read_file()
        world.root.name = PrefixedName(str(self.body_name))
        if self.color is not None:
            world.root.visual.dye_shapes(self.color)
        return world

    def add_as_free_object(self, *, world: World) -> None:
        """
        Add the object to the world, free to move below the body it is placed in.
        """
        object_world = self.read_alone()
        added = object_world.root
        parent = (
            world.root
            if self.placed_in is None
            else world.get_body_by_name(self.placed_in)
        )
        with world.modify_world():
            world.merge_world(
                object_world,
                Connection6DoF.create_with_dofs(
                    parent=parent, child=added, world=world
                ),
            )
        added.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
            self.x, self.y, self.z, reference_frame=parent, child_frame=added
        )


@dataclass(frozen=True, kw_only=True)
class MeshObject(PlacedObject):
    """
    An object whose body is shaped by one mesh.
    """

    mesh_file: DescriptionFile
    """
    The mesh of the object.
    """

    mass: float | None = None
    """
    What the object weighs, in kilograms, spread evenly over its shape; ``None`` when
    that is not known.
    """

    @property
    def name_from_file(self) -> str:
        return PurePosixPath(self.mesh_file).name

    def _read_file(self) -> World:
        world = MeshParser(str(self.mesh_file)).create_world()
        if self.mass is not None:
            world.root.inertial = EvenlyFilledSolid(
                body=world.root
            ).compute_inertial_from_mass(mass=self.mass)
        return world


@dataclass(frozen=True, kw_only=True)
class URDFObject(PlacedObject):
    """
    An object read from a description of its own, which states the shapes of its body
    and what it weighs.
    """

    description: TablewareDescription
    """
    The description of the object.
    """

    @property
    def name_from_file(self) -> str:
        return self.description.stem

    def _read_file(self) -> World:
        return URDFParser.from_file(
            file_path=str(self.description),
            path_resolver=FileUriResolver(base_directory=str(self.description.parent)),
        ).create_world()


@dataclass(frozen=True, kw_only=True)
class PartWithHandle:
    """
    A drawer or a door of the apartment and its handle, by the names of their bodies.
    """

    kind: type[Drawer] | type[Door]
    """
    What the part is annotated as.
    """

    part: WorldBodyName
    """
    The body of the drawer or the door.
    """

    handle: WorldBodyName
    """
    The body of its handle.
    """

    def annotate(self, *, world: World) -> None:
        """
        Annotate the part with its handle in the world, which is being modified.
        """
        world.add_semantic_annotation_recursively(
            self.kind(
                root=world.get_body_by_name(self.part),
                handle=Handle(root=world.get_body_by_name(self.handle)),
            )
        )


@dataclass(frozen=True, kw_only=True)
class MarkedSeat:
    """
    A seat marked at a table: where it is in the root of the world it is added to, and
    which way a person sitting there faces.
    """

    name: WorldBodyName
    """
    The name of the seat's region.
    """

    x: float
    """
    Where the seat is along the x axis of the world's root, in metres.
    """

    y: float
    """
    Where the seat is along the y axis of the world's root, in metres.
    """

    z: float
    """
    Where the seat is along the z axis of the world's root, in metres.
    """

    facing_yaw: float
    """
    The angle about the vertical axis, in radians, of the way a person at the seat
    faces, counted from the x axis of the world's root.
    """

    def mark(self, *, world: World) -> None:
        """
        Mark the seat in the world, which is being modified.
        """
        Seat.create_with_new_region_in_world(
            name=str(self.name),
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                self.x,
                self.y,
                self.z,
                yaw=self.facing_yaw,
                reference_frame=world.root,
            ),
        )


# %% the colors of the furniture
@dataclass(frozen=True, kw_only=True)
class PartColor:
    """
    The color a part of the furniture is drawn in.
    """

    part: FurniturePart
    """
    The part.
    """

    color: Color
    """
    Its color.
    """


@dataclass(kw_only=True)
class FurnitureColors:
    """
    The colors the furniture of the apartment is drawn in where its shapes state no
    look of their own.
    """

    part_colors: list[PartColor] = field(
        default_factory=lambda: [
            PartColor(
                part=FurniturePart.TAP,
                color=Color.from_rgba(red=0.72, green=0.74, blue=0.77),
            ),
            PartColor(
                part=FurniturePart.SINK,
                color=Color.from_rgba(red=0.72, green=0.74, blue=0.77),
            ),
            PartColor(
                part=FurniturePart.DISHWASHER,
                color=Color.from_rgba(red=0.72, green=0.74, blue=0.77),
            ),
            PartColor(
                part=FurniturePart.COOKTOP,
                color=Color.from_rgba(red=0.08, green=0.08, blue=0.09),
            ),
            PartColor(
                part=FurniturePart.HANDLE,
                color=Color.from_rgba(red=0.2, green=0.2, blue=0.22),
            ),
            PartColor(
                part=FurniturePart.COUNTERTOP,
                color=Color.from_rgba(red=0.25, green=0.26, blue=0.28),
            ),
            PartColor(
                part=FurniturePart.ISLAND_SIDE,
                color=Color.from_rgba(red=0.25, green=0.26, blue=0.28),
            ),
            PartColor(
                part=FurniturePart.ISLAND_BACK,
                color=Color.from_rgba(red=0.92, green=0.9, blue=0.85),
            ),
            PartColor(
                part=FurniturePart.SIDE_PANEL,
                color=Color.from_rgba(red=0.92, green=0.9, blue=0.85),
            ),
            PartColor(
                part=FurniturePart.PLINTH,
                color=Color.from_rgba(red=0.3, green=0.3, blue=0.32),
            ),
            PartColor(
                part=FurniturePart.DRAWER,
                color=Color.from_rgba(red=0.78, green=0.62, blue=0.42),
            ),
            PartColor(
                part=FurniturePart.DOOR,
                color=Color.from_rgba(red=0.78, green=0.62, blue=0.42),
            ),
            PartColor(
                part=FurniturePart.SHELF,
                color=Color.from_rgba(red=0.85, green=0.8, blue=0.7),
            ),
            PartColor(
                part=FurniturePart.CABINET,
                color=Color.from_rgba(red=0.92, green=0.9, blue=0.85),
            ),
        ]
    )
    """
    The color of each part; a body belongs to the first part its name contains.
    """

    def dye_furniture(self, *, world: World) -> None:
        """
        Give every shape the furniture of the world is drawn with the color of its part,
        unless the shape states what it looks like itself.
        """
        for body in world.bodies:
            stated = [
                part_color.color
                for part_color in self.part_colors
                if part_color.part in body.name.name
            ]
            if not stated:
                continue
            for shape in body.visual:
                if not self._states_its_look(shape=shape):
                    shape.color = stated[0]

    @staticmethod
    def _states_its_look(*, shape: Shape) -> bool:
        """
        :return: Whether the shape has a color other than the white a shape starts
            with, or is a mesh whose file paints it.
        """
        return shape.color != Color() or (isinstance(shape, Mesh) and shape.is_textured)


# %% the robot
@dataclass(kw_only=True)
class Pr2OnItsDrive(WorldSource):
    """
    The PR2 alone, as its description states it, driving below the body its odometry is
    reported relative to, which moves freely on :attr:`WorldBodyName.MAP`.
    """

    def create_world(self) -> World:
        world = URDFParser.from_file(
            file_path=PR2.get_ros_file_path(),
            use_visual_as_collision_backup=PR2.uses_visual_as_collision_backup,
        ).create_world()
        PR2.from_world(world)
        mobile_base = PR2.get_type_of_generic_parameter(parameter=TGenericMobileBase)
        with world.modify_world():
            robot_root = world.root
            odometry_body = Body(name=PrefixedName(mobile_base.odometry_body_name))
            world.add_connection(
                Connection6DoF.create_with_dofs(
                    world=world,
                    parent=Body(name=PrefixedName(WorldBodyName.MAP)),
                    child=odometry_body,
                )
            )
            drive = mobile_base.get_drive_connection_type().create_with_dofs(
                parent=odometry_body, child=robot_root, world=world
            )
            world.add_connection(drive)
            world.set_dofs_has_hardware_interface(drive.active_dofs, True)
        return world


# %% the apartment
@dataclass(kw_only=True)
class FurnishedApartment(WorldSource):
    """
    The apartment with a floor under it, a milk carton and a cereal box free to move
    on its counter, and a spoon lying in a drawer.
    """

    milk: MeshObject = field(
        default_factory=lambda: MeshObject(
            mesh_file=DescriptionFile.MILK, x=2.37, y=2.0, z=1.05, mass=0.55
        )
    )
    """
    The milk carton, placed in the apartment's root.
    """

    cereal: MeshObject = field(
        default_factory=lambda: MeshObject(
            mesh_file=DescriptionFile.CEREAL, x=2.37, y=2.5, z=1.05, mass=0.40
        )
    )
    """
    The cereal box, placed in the apartment's root.
    """

    spoon: MeshObject = field(
        default_factory=lambda: MeshObject(
            mesh_file=DescriptionFile.SPOON, x=-0.05, y=-0.05, z=-0.02
        )
    )
    """
    The spoon, placed in :attr:`WorldBodyName.SPOON_DRAWER`, which it moves with.
    """

    floor_thickness: float = 0.01
    """
    How thick the floor laid under the apartment is, in metres.
    """

    def create_world(self) -> World:
        world = URDFParser.from_file(DescriptionFile.APARTMENT).create_world()
        self._put_objects_in(world=world)
        with world.modify_world():
            self._lay_floor_under(world=world)
            self._annotate(world=world)
        return world

    def _put_objects_in(self, *, world: World) -> None:
        """
        Add the milk carton and the cereal box where they stand, free to move, and the
        spoon fixed to its drawer.
        """
        self.milk.add_as_free_object(world=world)
        self.cereal.add_as_free_object(world=world)
        spoon_world = self.spoon.read_alone()
        world.merge_world(
            spoon_world,
            FixedConnection(
                parent=world.get_body_by_name(WorldBodyName.SPOON_DRAWER),
                child=spoon_world.root,
                parent_T_connection_expression=(
                    HomogeneousTransformationMatrix.from_xyz_rpy(
                        self.spoon.x, self.spoon.y, self.spoon.z
                    )
                ),
            ),
        )

    def _lay_floor_under(self, *, world: World) -> None:
        """
        Add a floor as wide and deep as everything in the world, its top at the height
        of the world's root.
        """
        footprint = (
            SemanticEnvironmentAnnotation(root=world.root, _world=world)
            .as_bounding_box_collection_at_origin(
                HomogeneousTransformationMatrix(reference_frame=world.root)
            )
            .bounding_box()
        )
        Floor.create_with_new_body_in_world(
            name=WorldBodyName.FLOOR,
            world=world,
            scale=Scale(footprint.depth, footprint.width, self.floor_thickness),
            world_root_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
                float(footprint.center.x),
                float(footprint.center.y),
                -self.floor_thickness / 2,
                reference_frame=world.root,
            ),
        )

    def _annotate(self, *, world: World) -> None:
        """
        Annotate the milk carton, the spoon and the spoon's drawer with its handle.
        """
        world.add_semantic_annotations(
            [
                Milk(root=world.get_body_by_name(self.milk.body_name)),
                Spoon(root=world.get_body_by_name(self.spoon.body_name)),
            ]
        )
        PartWithHandle(
            kind=Drawer,
            part=WorldBodyName.SPOON_DRAWER,
            handle=WorldBodyName.SPOON_DRAWER_HANDLE,
        ).annotate(world=world)


@dataclass(kw_only=True)
class ApartmentWithBowlAndCup(WorldSource):
    """
    The furnished apartment with a bowl to pour into and a cup to pour from, free to
    move on its counter beside the milk carton and the cereal box; the cereal box is
    annotated, the objects and the furniture are drawn in colors, and the thin wall
    panels collide with nothing.
    """

    apartment: FurnishedApartment = field(
        default_factory=lambda: FurnishedApartment(
            milk=MeshObject(
                mesh_file=DescriptionFile.MILK,
                x=2.37,
                y=2.0,
                z=1.0358,
                color=Color.from_rgba(red=0.25, green=0.5, blue=0.9),
                mass=0.55,
            ),
            cereal=MeshObject(
                mesh_file=DescriptionFile.CEREAL,
                x=2.37,
                y=2.5,
                z=1.05,
                color=Color.from_rgba(red=0.95, green=0.7, blue=0.15),
                mass=0.40,
            ),
        )
    )
    """
    Creates the apartment the bowl is added to.
    """

    furniture_colors: FurnitureColors = field(default_factory=FurnitureColors)
    """
    The colors the furniture is drawn in.
    """

    bowl: MeshObject = field(
        default_factory=lambda: MeshObject(
            mesh_file=DescriptionFile.BOWL,
            x=2.37,
            y=1.24,
            z=0.98062,
            color=Color.from_rgba(red=0.75, green=0.15, blue=0.15),
            mass=0.30,
        )
    )
    """
    The bowl, placed in the apartment's root, on the counter clear of the cooktop.
    """

    cup: MeshObject = field(
        default_factory=lambda: MeshObject(
            mesh_file=DescriptionFile.CUP,
            x=2.34,
            y=1.5,
            z=0.9481,
            color=Color.from_rgba(red=0.2, green=0.65, blue=0.35),
            mass=0.30,
        )
    )
    """
    The cup, placed in the apartment's root, on the counter clear of the cooktop.
    """

    def create_world(self) -> World:
        world = self.apartment.create_world()
        self.furniture_colors.dye_furniture(world=world)
        self._let_everything_pass_the_thin_wall_panels(world=world)
        self.bowl.add_as_free_object(world=world)
        self.cup.add_as_free_object(world=world)
        with world.modify_world():
            world.add_semantic_annotations(
                [
                    Cereal(
                        root=world.get_body_by_name(self.apartment.cereal.body_name)
                    ),
                    Bowl(root=world.get_body_by_name(self.bowl.body_name)),
                    PouringCup(root=world.get_body_by_name(self.cup.body_name)),
                ]
            )
        return world

    @staticmethod
    def _let_everything_pass_the_thin_wall_panels(*, world: World) -> None:
        """
        Take the collision shapes off the bodies of :class:`ThinWallPanelName`.

        .. note:: Isaac Sim's PhysX reports bodies that stand a metre and more away
            from these panels as deep inside them, and pushes them away.
        """
        with world.modify_world():
            for name in ThinWallPanelName:
                panel = world.get_body_by_name(name)
                panel.collision = ShapeCollection([], reference_frame=panel)


@dataclass(kw_only=True)
class ApartmentWithTableware(WorldSource):
    """
    The apartment with the bowl and the cup, given tableware free to move on its two
    counters, in three of its drawers and in a cupboard, each body with a name of its
    own, its dining table annotated and two seats marked at it.
    """

    apartment: ApartmentWithBowlAndCup = field(default_factory=ApartmentWithBowlAndCup)
    """
    Creates the apartment the tableware is added to.
    """

    plates: list[URDFObject] = field(
        default_factory=lambda: [
            URDFObject(
                description=TablewareDescription.PLATE,
                given_name=WorldBodyName.PLATE_ON_THE_ISLAND,
                x=2.45,
                y=2.80,
                z=0.9603,
            ),
            URDFObject(
                description=TablewareDescription.PLATE,
                given_name=WorldBodyName.PLATE_ALONG_THE_WALL,
                x=0.45,
                y=2.95,
                z=0.9343,
            ),
            URDFObject(
                description=TablewareDescription.PLATE,
                given_name=WorldBodyName.PLATE_IN_ITS_DRAWER,
                placed_in=WorldBodyName.PLATE_DRAWER,
                x=0.04,
                y=0.0,
                z=-0.0066,
            ),
        ]
    )
    """
    The plates: one on the counter of the kitchen island, one on the counter along the
    wall, one in a drawer.
    """

    cups: list[MeshObject] = field(
        default_factory=lambda: [
            MeshObject(
                mesh_file=DescriptionFile.CUP,
                given_name=WorldBodyName.CUP_ALONG_THE_WALL,
                x=0.47,
                y=3.22,
                z=0.9221,
                color=Color.from_rgba(red=0.55, green=0.3, blue=0.7),
                mass=0.30,
            ),
            MeshObject(
                mesh_file=DescriptionFile.CUP,
                given_name=WorldBodyName.CUP_IN_ITS_DRAWER,
                placed_in=WorldBodyName.CUP_DRAWER,
                x=0.03,
                y=0.0,
                z=-0.0630,
                color=Color.from_rgba(red=0.9, green=0.9, blue=0.85),
                mass=0.30,
            ),
            MeshObject(
                mesh_file=DescriptionFile.CUP,
                given_name=WorldBodyName.CUP_IN_THE_CUPBOARD,
                x=0.42,
                y=1.32,
                z=1.3901,
                color=Color.from_rgba(red=0.9, green=0.8, blue=0.2),
                mass=0.30,
            ),
        ]
    )
    """
    The cups besides the one of :attr:`apartment`: one on the counter along the wall,
    one in a drawer, one in the cupboard.
    """

    bowls: list[MeshObject] = field(
        default_factory=lambda: [
            MeshObject(
                mesh_file=DescriptionFile.BOWL,
                given_name=WorldBodyName.BOWL_IN_THE_CUPBOARD,
                x=0.42,
                y=1.58,
                z=1.4227,
                color=Color.from_rgba(red=0.2, green=0.35, blue=0.75),
                mass=0.30,
            )
        ]
    )
    """
    The bowls besides the one of :attr:`apartment`, in the cupboard.
    """

    forks: list[URDFObject] = field(
        default_factory=lambda: [
            URDFObject(
                description=TablewareDescription.FORK,
                given_name=WorldBodyName.FORK_ON_THE_ISLAND,
                x=2.47,
                y=3.72,
                z=0.9591,
            ),
            URDFObject(
                description=TablewareDescription.FORK,
                given_name=WorldBodyName.FORK_IN_THE_SPOON_DRAWER,
                placed_in=WorldBodyName.SPOON_DRAWER,
                x=0.04,
                y=-0.11,
                z=-0.0098,
            ),
        ]
    )
    """
    The forks: one on the counter of the kitchen island beyond the sink, one in the
    drawer of the spoon.
    """

    knives: list[URDFObject] = field(
        default_factory=lambda: [
            URDFObject(
                description=TablewareDescription.KNIFE,
                given_name=WorldBodyName.KNIFE_ON_THE_ISLAND,
                x=2.47,
                y=3.86,
                z=0.9541,
            ),
            URDFObject(
                description=TablewareDescription.KNIFE,
                given_name=WorldBodyName.KNIFE_IN_THE_SPOON_DRAWER,
                placed_in=WorldBodyName.SPOON_DRAWER,
                x=0.04,
                y=0.09,
                z=-0.0148,
            ),
        ]
    )
    """
    The knives: one on the counter of the kitchen island beyond the sink, one in the
    drawer of the spoon.
    """

    spoons: list[URDFObject] = field(
        default_factory=lambda: [
            URDFObject(
                description=TablewareDescription.SPOON,
                given_name=WorldBodyName.SPOON_ON_THE_ISLAND,
                x=2.47,
                y=4.00,
                z=0.9580,
            ),
            URDFObject(
                description=TablewareDescription.SPOON,
                given_name=WorldBodyName.SPOON_FREE_IN_THE_SPOON_DRAWER,
                placed_in=WorldBodyName.SPOON_DRAWER,
                x=0.04,
                y=0.02,
                z=-0.0109,
            ),
        ]
    )
    """
    The spoons besides the one fixed in the drawer of :attr:`apartment`: one on the
    counter of the kitchen island beyond the sink, one free in that drawer.
    """

    parts_with_handles: list[PartWithHandle] = field(
        default_factory=lambda: [
            PartWithHandle(
                kind=Drawer,
                part=WorldBodyName.PLATE_DRAWER,
                handle=WorldBodyName.PLATE_DRAWER_HANDLE,
            ),
            PartWithHandle(
                kind=Drawer,
                part=WorldBodyName.CUP_DRAWER,
                handle=WorldBodyName.CUP_DRAWER_HANDLE,
            ),
            PartWithHandle(
                kind=Door,
                part=WorldBodyName.CUPBOARD_DOOR,
                handle=WorldBodyName.CUPBOARD_DOOR_HANDLE,
            ),
        ]
    )
    """
    The drawers tableware lies in and the door it stands behind, besides the drawer of
    the spoon, which :attr:`apartment` annotates.
    """

    seats: list[MarkedSeat] = field(
        default_factory=lambda: [
            MarkedSeat(
                name=WorldBodyName.SEAT_TOWARDS_THE_KITCHEN,
                x=4.597,
                y=4.0,
                z=0.723,
                facing_yaw=0.0,
            ),
            MarkedSeat(
                name=WorldBodyName.SEAT_AWAY_FROM_THE_KITCHEN,
                x=5.403,
                y=4.0,
                z=0.723,
                facing_yaw=math.pi,
            ),
        ]
    )
    """
    The seats at the dining table, one at the middle of each long side of its top,
    facing each other.
    """

    @property
    def tableware(self) -> list[PlacedObject]:
        """
        Every object this adds to the apartment.
        """
        return [
            *self.plates,
            *self.cups,
            *self.bowls,
            *self.forks,
            *self.knives,
            *self.spoons,
        ]

    def create_world(self) -> World:
        world = self.apartment.create_world()
        for placed in self.tableware:
            placed.add_as_free_object(world=world)
        with world.modify_world():
            for part in self.parts_with_handles:
                part.annotate(world=world)
            world.add_semantic_annotation(
                DiningTable(root=world.get_body_by_name(WorldBodyName.DINING_TABLE))
            )
            for seat in self.seats:
                seat.mark(world=world)
            world.add_semantic_annotations(
                [
                    kind(root=world.get_body_by_name(placed.body_name))
                    for kind, pieces in (
                        (Plate, self.plates),
                        (PouringCup, self.cups),
                        (Bowl, self.bowls),
                        (Fork, self.forks),
                        (Knife, self.knives),
                        (Spoon, self.spoons),
                    )
                    for placed in pieces
                ]
            )
        return world


# %% the robot in the apartment
@dataclass(kw_only=True)
class Pr2InApartment(WorldSource):
    """
    The PR2 standing in an apartment, the apartment attached to the root of the robot's
    world, and free to touch the apartment's floor in every copy of that world.
    """

    robot: Pr2OnItsDrive = field(default_factory=Pr2OnItsDrive)
    """
    Creates the robot on its drive.
    """

    apartment: WorldSource = field(default_factory=FurnishedApartment)
    """
    Creates the apartment the robot stands in, with its objects.
    """

    robot_x: float = 1.3
    """
    Where the robot stands along the x axis of the body it drives below, in metres.
    """

    robot_y: float = 2.0
    """
    Where the robot stands along the y axis of the body it drives below, in metres.
    """

    torso_state: TorsoState | None = None
    """
    The height the robot's torso starts at; ``None`` leaves it where its description
    puts it.
    """

    arms_parked: bool = False
    """
    Whether the robot starts with every arm in its park position.
    """

    def create_world(self) -> World:
        world = self.robot.create_world()
        world.merge_world(self.apartment.create_world())
        (robot,) = world.get_semantic_annotations_by_type(PR2)
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix.from_xyz_rpy(self.robot_x, self.robot_y, 0)
        )
        for state in self._starting_joint_states(robot=robot):
            for connection, position in state.items():
                connection.position = position
        with world.modify_world():
            world.collision_manager.add_default_rule(
                AllowCollisionBetweenGroups(
                    body_group_a=robot.bodies_with_collision,
                    body_group_b=[
                        floor.root
                        for floor in world.get_semantic_annotations_by_type(Floor)
                    ],
                )
            )
        return world

    def _starting_joint_states(self, *, robot: PR2) -> list[JointState]:
        """
        :return: The joint states the robot is put into before it starts: its torso at
            :attr:`torso_state` and its arms parked, as far as they are asked for.
        """
        states = []
        if self.torso_state is not None:
            states.append(robot.get_torso().get_joint_state_by_type(self.torso_state))
        if self.arms_parked:
            states.extend(
                arm.get_joint_state_by_type(StaticJointState.PARK)
                for arm in robot.all_arms
            )
        return states


@dataclass(kw_only=True)
class Pr2InApartmentWithBowlAndCup(Pr2InApartment):
    """
    The PR2 standing in the apartment with the bowl and the cup, clear of the
    furniture, its torso raised and its arms parked: where :class:`Pr2InApartment`
    stands it, its left gripper starts inside the handle of a drawer.
    """

    apartment: WorldSource = field(default_factory=ApartmentWithBowlAndCup)
    """
    Creates the apartment with the bowl and the cup.
    """

    robot_x: float = 1.2
    """
    Where the robot stands along the x axis of the body it drives below, in metres.
    """

    torso_state: TorsoState | None = TorsoState.HIGH
    """
    The height the robot's torso starts at, raised so that it reaches the counter.
    """

    arms_parked: bool = True
    """
    Whether the robot starts with every arm in its park position, folded clear of the
    furniture it drives along.
    """


@dataclass(kw_only=True)
class Pr2InApartmentWithTableware(Pr2InApartmentWithBowlAndCup):
    """
    The PR2 standing in the apartment given tableware, as
    :class:`Pr2InApartmentWithBowlAndCup` stands it.
    """

    apartment: WorldSource = field(default_factory=ApartmentWithTableware)
    """
    Creates the apartment with the tableware.
    """
