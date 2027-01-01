"""
What CRAM offers to draw a test from: two kitchens, things with their real shapes, and
two robots.

Left out are milk, fridges, and what the earlier tests used: the cup, the plate, the
table spoon, the knife, the table for two and the row on the island.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import coraplex
import numpy as np
import trimesh
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.package_resolver import CompositePathResolver
from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.semantic_annotations import semantic_annotations
from semantic_digital_twin.semantic_annotations.mixins import (
    HasMovableJoint,
    HasRootBody,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    CoffeeTable,
    CounterTop,
    Desk,
    Drawer,
    Floor,
    Handle,
    SideTable,
    Table,
)
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.semantic_annotations import (
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

logging.disable(logging.WARNING)
OBJECTS = Path(CompositePathResolver().resolve(uri="package://iai_objects/objects"))
KITCHENS = {
    "apartment": "package://iai_apartment/urdf/apartment.urdf",
    "pr2_kitchen": str(
        Path(coraplex.__file__).parents[2] / "resources" / "worlds" / "kitchen.urdf"
    ),
}
ROBOTS = {"PR2": PR2, "HSRB": HSRB}


@dataclass(frozen=True, kw_only=True)
class Shape:
    """
    A mesh of CRAM, or a box where it has none, with the kind that a camera would name.
    """

    kind: str
    mesh: str | None = None
    box: tuple[float, float, float] | None = None
    lies: bool = False

    @lru_cache
    def loaded(self) -> trimesh.Trimesh:
        """
        :return: The shape with its middle at the origin, as it stands or lies.
        """
        if self.box:
            return trimesh.creation.box(extents=self.box)
        mesh = trimesh.load(OBJECTS / self.mesh, force="mesh")
        if self.lies:
            flattest = int(np.argmin(mesh.extents))
            if flattest != 2:
                axis = [0, 0, 0]
                axis[1 - flattest] = 1
                turn = trimesh.transformations.rotation_matrix(np.pi / 2, axis)
                mesh.apply_transform(turn)
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        return mesh


THINGS = {
    "bowl": Shape(kind="Bowl", mesh="bowl.stl"),
    "cereal": Shape(kind="Cereal", mesh="breakfast_cereal.stl"),
    "cola_bottle": Shape(kind="Bottle", mesh="Static_CokeBottle.stl"),
    "chips": Shape(kind="Pringles", mesh="chips_stacked_can_original/textured.obj"),
    "crackers": Shape(
        kind="CheezeIt", mesh="cracker_cheezit_box_original/textured.obj"
    ),
    "mayonnaise": Shape(kind="Bottle", mesh="mayonnaise_remia_bottle/textured.obj"),
    "muesli": Shape(kind="Cereal", mesh="muesli_vitalis_box_nutmix/textured.obj"),
    "mustard": Shape(kind="MustardBottle", mesh="mustard_frenchs_bottle/textured.obj"),
    "sugar": Shape(kind="Food", mesh="sugar_domino_box/textured.obj"),
    "tomato_soup": Shape(
        kind="TomatoSoup", mesh="tomatosoup_campbelli_can/textured.obj"
    ),
    "bread": Shape(kind="Bread", mesh="bread.stl"),
}
"""
Things to bring and to put away.
"""

TOOL_TASKS = {
    "clean": ("sponge", None),
    "cut": ("big_knife", ("bread", "apple", "cucumber")),
    "stirred": ("whisk", ("bowl",)),
}
"""
States that a tool brings about for which CRAM has an action: the tool, and what they
can be asked of.

None stands for what carries things.
"""

TOOLS = {
    "sponge": Shape(kind="Sponge", box=(0.1, 0.06, 0.04)),
    "big_knife": Shape(kind="CuttingKnife", mesh="big-knife.stl", lies=True),
    "whisk": Shape(kind="Whisk", mesh="whisk.stl", lies=True),
}

NO_ACTION = {
    "peeled": ("orange", "banana"),
    "toasted": ("bread",),
    "folded": ("shirt",),
    "cooked": ("egg", "potato"),
    "hot": ("tomato_soup",),
    "squeezed": ("orange",),
    "shaken": ("cola_bottle", "mustard"),
    "locked": (None,),
}
"""
States for which CRAM has no action, and what they can be asked of.

None stands for a piece of furniture with a door.
"""

ONLY_FOR_STATES = {
    "apple": Shape(kind="Apple", box=(0.07, 0.07, 0.07)),
    "cucumber": Shape(kind="Cucumber", box=(0.2, 0.045, 0.045)),
    "orange": Shape(kind="Orange", box=(0.075, 0.075, 0.075)),
    "banana": Shape(kind="Banana", box=(0.18, 0.035, 0.035)),
    "egg": Shape(kind="Egg", box=(0.045, 0.045, 0.055)),
    "potato": Shape(kind="Potato", box=(0.09, 0.06, 0.05)),
    "shirt": Shape(kind="Cloth", box=(0.25, 0.2, 0.03)),
}
"""
CRAM knows these kinds and has no mesh for them, so they are boxes of a usual size.
"""

EVERYTHING = {**THINGS, **TOOLS, **ONLY_FOR_STATES}
SURFACES = (Table, CounterTop, CoffeeTable, SideTable, Desk)


@dataclass(kw_only=True)
class Room:
    """
    One of CRAM's kitchens.
    """

    kitchen: str
    world: World
    meshes: Path
    robot: AbstractRobot | None = None
    _boxes: list[tuple[str, np.ndarray]] = field(default_factory=list)
    _still: dict = field(default_factory=dict)

    @classmethod
    def of(cls, *, kitchen: str, meshes: Path) -> Room:
        world = WorldSpecification.from_urdf(file_path=KITCHENS[kitchen]).create_world()
        with world.modify_world():
            WorldReasoner(world=world).reason()
        return cls(kitchen=kitchen, world=world, meshes=meshes)

    # %% furniture

    def opening_furniture(self) -> dict[str, HasMovableJoint]:
        """
        :return: Doors and drawers with a handle, but none of a fridge.
        """
        return {
            each.root.name.name: each
            for each in self.world.semantic_annotations
            if isinstance(each, HasMovableJoint)
            and getattr(each, "handle", None) is not None
            and "fridge" not in each.root.name.name
        }

    def surfaces(self) -> dict[str, HasRootBody]:
        """
        :return: Tables and worktops.
        """
        return {
            each.root.name.name: each
            for each in self.world.semantic_annotations
            if isinstance(each, SURFACES) and self.is_new(name=each.root.name.name)
        }

    def is_new(self, *, name: str) -> bool:
        """
        :return: Whether it is no place that the earlier tests used.
        """
        return self.kitchen != "apartment" or name != "table_area_main"

    def mesh_in_world(self, *, body) -> trimesh.Trimesh:
        """
        :return: Its shape while nobody has moved anything.
        """
        if body.name.name not in self._still:
            mesh = body.collision.combined_mesh.copy()
            mesh.apply_transform(body.global_transform.to_np())
            self._still[body.name.name] = mesh
        return self._still[body.name.name]

    def fixed_boxes(self) -> list[tuple[str, np.ndarray]]:
        """
        :return: The bounds of every shape of the furniture, in the world.
        """
        if not self._boxes:
            own = set(self.robot.bodies) if self.robot else set()
            for body in self.world.bodies_with_collision:
                if body in own or body.name.name == "floor":
                    continue
                for shape in body.collision:
                    mesh = shape.mesh.copy()
                    mesh.apply_transform(
                        body.global_transform.to_np() @ shape.origin.to_np()
                    )
                    self._boxes.append((body.name.name, mesh.bounds))
        return self._boxes

    # %% filling it

    def lay_floor(self) -> None:
        """
        Coraplex plans the ways of the robot on a floor, and the kitchens have none.
        """
        bounds = np.array([each for _, each in self.fixed_boxes()])
        low, high = bounds[:, 0, :2].min(axis=0), bounds[:, 1, :2].max(axis=0)
        size, middle = high - low, (high + low) / 2
        floor = SemanticAnnotationWithRootSpecification(
            name="floor",
            semantic_annotation_type=Floor,
            root_specification=BodySpecification.box(
                name="floor", scale=Scale(x=float(size[0]), y=float(size[1]), z=0.02)
            ),
        ).spawn(
            world=self.world,
            parent=self.world.root,
            parent_T_self=pose(
                float(middle[0]),
                float(middle[1]),
                floor_height_below(robot_type=type(self.robot)),
            ),
        )
        floor.navigable_space(robot=self.robot, margin=0.0)

    def add_robot(self, *, name: str, x: float, y: float, yaw: float) -> None:
        RobotSpecification(
            semantic_annotation_type=ROBOTS[name],
            localization_pose=pose(x, y, 0.0, yaw),
        ).spawn(world=self.world)
        (self.robot,) = self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=ROBOTS[name]
        )
        self.lay_floor()

    def add(
        self, *, name: str, x: float, y: float, bottom: float, yaw: float, inside: str
    ) -> HasRootBody:
        """
        :param inside: The name of the body that it moves with, or nothing.
        """
        shape = EVERYTHING[name]
        mesh = shape.loaded()
        height = float(mesh.extents[2])
        at = pose(x, y, bottom + height / 2 + 0.001, yaw)
        path = self.meshes / f"{name}.stl"
        mesh.export(path)
        parent = self.world.root
        if inside:
            parent = self.world.get_body_by_name(name=inside)
            at = HomogeneousTransformationMatrix3Dimensional(
                np.linalg.inv(parent.global_transform.to_np()) @ at.to_np()
            )
        kind = getattr(semantic_annotations, shape.kind)
        body = BodySpecification.mesh(
            name=name,
            filename=str(path),
            connection_specification=Connection6DoFSpecification(),
        )
        SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=kind,
            root_specification=body,
        ).spawn(world=self.world, parent=parent, parent_T_self=at)
        (made,) = [
            each
            for each in self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=kind
            )
            if each.root.name.name == name
        ]
        return made


def floor_height_below(*, robot_type: type[AbstractRobot]) -> float:
    """
    The base of the HSR is 1 cm over the floor and the collision avoidance of Coraplex
    wants 3, so its floor is told lower than it is, for both sides.

    :return: Where the middle of the floor is, in metres.
    """
    return -0.035 if issubclass(robot_type, HSRB) else -0.012


def pose(
    x: float, y: float, z: float = 0.0, yaw: float = 0.0
) -> HomogeneousTransformationMatrix3Dimensional:
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=x, y=y, z=z, yaw=yaw
    )


def is_drawer(part: HasMovableJoint) -> bool:
    return isinstance(part, Drawer)


__all__ = [name for name in dir() if not name.startswith("_")] + ["Handle"]
