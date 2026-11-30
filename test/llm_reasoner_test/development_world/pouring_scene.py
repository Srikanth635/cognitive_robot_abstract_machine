"""
The pouring scene: the PR2 in the apartment, with a cup and a bowl put on the counter
beside the apartment's milk and cereal.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import PurePosixPath

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Bowl,
    Cereal,
    Milk,
    PouringCup,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import Body

from .mass_distribution import spread_mass_evenly


# %% names
class ObjectMesh(StrEnum):
    """
    The meshes of the objects the scene puts on the counter.
    """

    CUP = "package://iai_objects/objects/jeroen_cup.stl"
    """
    The cup poured from.
    """

    BOWL = "package://iai_objects/objects/bowl.stl"
    """
    The bowl poured into.
    """


class ApartmentBodyName(StrEnum):
    """
    The bodies of the apartment the scene refers to by name.
    """

    COUNTER = "island_countertop"
    """
    The counter the scene's objects stand on.
    """

    MILK = "milk.stl"
    """
    The apartment's milk carton.
    """

    CEREAL = "breakfast_cereal.stl"
    """
    The apartment's cereal box.
    """


# %% objects on the counter
@dataclass(frozen=True, kw_only=True)
class CounterObject:
    """
    An object the scene puts on the apartment's counter.
    """

    mesh: ObjectMesh
    """
    The object's mesh, whose file name also names the object's body.
    """

    x: float
    """
    Where the mesh's origin stands along the world's x axis, in metres.
    """

    y: float
    """
    Where the mesh's origin stands along the world's y axis, in metres.
    """

    z: float
    """
    The height of the mesh's origin, in metres, at which the object rests on the counter.
    """

    @property
    def body_name(self) -> str:
        """
        The name of the object's body, which is the file name of its mesh.
        """
        return PurePosixPath(self.mesh).name

    def place_in(self, *, world: World) -> Body:
        """
        :return: The object's body, added to the world where it stands.
        """
        world.merge_world_at_pose(
            STLParser(str(self.mesh)).create_world(),
            HomogeneousTransformationMatrix.from_xyz_rpy(
                self.x, self.y, self.z, reference_frame=world.root
            ),
        )
        return world.get_body_by_name(self.body_name)


# %% the built scene
@dataclass(frozen=True, kw_only=True)
class PouringScene:
    """
    A built pouring scene: its world, as a caller would give it to the package, and the
    things in it the tests refer to.
    """

    world: World
    """
    The world holding the robot, the apartment and the objects.
    """

    robot: PR2
    """
    The robot standing at the counter.
    """

    counter: Body
    """
    The counter the objects stand on.
    """

    milk: Milk
    """
    The apartment's milk carton.
    """

    cereal: Cereal
    """
    The apartment's cereal box.
    """

    cup: PouringCup
    """
    The cup poured from.
    """

    bowl: Bowl
    """
    The bowl poured into.
    """

    @property
    def objects(self) -> list[HasRootBody]:
        """
        The objects on the counter: the milk, the cereal, the cup and the bowl.
        """
        return [self.milk, self.cereal, self.cup, self.bowl]


# %% building the scene
@dataclass(frozen=True, kw_only=True)
class PouringSceneSetup:
    """
    What the pouring scene adds to the PR2 in the apartment, and how it is built.
    """

    cup: CounterObject = field(
        default_factory=lambda: CounterObject(
            mesh=ObjectMesh.CUP, x=2.37, y=2.2, z=0.94775
        )
    )
    """
    The cup, between the milk and the cereal.
    """

    bowl: CounterObject = field(
        default_factory=lambda: CounterObject(
            mesh=ObjectMesh.BOWL, x=2.4, y=2.75, z=0.98062
        )
    )
    """
    The bowl, past the cereal.
    """

    milk_drop: float = 0.0165
    """
    How far the scene lowers the apartment's milk, in metres, so that it rests on the
    counter; the apartment stands it above the counter.
    """

    cereal_shift: float = 0.0
    """
    How far the scene moves the apartment's cereal box back along the counter, along the
    world's x axis and away from the robot, in metres.
    """

    cup_mass: float = 0.25
    """
    The mass of the cup, in kilograms, which its mesh does not state.
    """

    robot_x: float = 1.2
    """
    Where the robot's base stands along the world's x axis, in metres, facing along it,
    with its grippers clear of the kitchen island.
    """

    robot_y: float = 2.0
    """
    Where the robot's base stands along the world's y axis, in metres, in front of the
    counter.
    """

    held_cup_height: float = -0.08
    """
    Where the origin of the held cup sits along the z axis of the gripper's tool frame, in
    metres, as the pouring demo of the experiments mounts it.
    """

    def build_scene(self, *, apartment: World) -> PouringScene:
        """
        :param apartment: The PR2 in the apartment, which is left unchanged.
        :return: The pouring scene in a copy of the apartment, with the robot standing
            at :attr:`robot_x` and :attr:`robot_y`.
        """
        world = deepcopy(apartment)
        milk_body = world.get_body_by_name(ApartmentBodyName.MILK)
        self._move_body(world=world, body=milk_body, z=-self.milk_drop)
        cereal_body = world.get_body_by_name(ApartmentBodyName.CEREAL)
        self._move_body(world=world, body=cereal_body, x=self.cereal_shift)
        cup_body = self.cup.place_in(world=world)
        spread_mass_evenly(body=cup_body, mass=self.cup_mass)
        bowl_body = self.bowl.place_in(world=world)
        (robot,) = world.get_semantic_annotations_by_type(PR2)
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix.from_xyz_rpy(
                self.robot_x, self.robot_y, 0.0, reference_frame=world.root
            )
        )
        return PouringScene(
            world=world,
            robot=robot,
            counter=world.get_body_by_name(ApartmentBodyName.COUNTER),
            milk=self._annotation(world=world, kind=Milk, body=milk_body),
            cereal=self._annotation(world=world, kind=Cereal, body=cereal_body),
            cup=self._annotation(world=world, kind=PouringCup, body=cup_body),
            bowl=self._annotation(world=world, kind=Bowl, body=bowl_body),
        )

    def take_cup_into_right_gripper(self, *, scene: PouringScene) -> None:
        """
        Takes the cup of a scene from the counter into the robot's right gripper.

        :param scene: The scene, whose world is changed.
        """
        tool_frame = scene.robot.right_arm.end_effector.tool_frame
        with scene.world.modify_world():
            scene.world.remove_connection(scene.cup.root.parent_connection)
            scene.world.add_connection(
                FixedConnection(
                    parent=tool_frame,
                    child=scene.cup.root,
                    parent_T_connection_expression=(
                        HomogeneousTransformationMatrix.from_xyz_rpy(
                            reference_frame=tool_frame, z=self.held_cup_height
                        )
                    ),
                )
            )

    @staticmethod
    def _move_body(*, world: World, body: Body, x: float = 0.0, z: float = 0.0) -> None:
        """
        Moves a body of the world by the distances along the world's axes, in metres.
        """
        moved = body.global_transform.to_np()
        moved[0, 3] += x
        moved[2, 3] += z
        body.parent_connection.origin = HomogeneousTransformationMatrix(
            moved, reference_frame=world.root
        )

    @staticmethod
    def _annotation(
        *, world: World, kind: type[HasRootBody], body: Body
    ) -> HasRootBody:
        """
        :return: The world's annotation of the kind whose root is the body, added to the
            world when the world has none.
        """
        annotated = [
            annotation
            for annotation in world.get_semantic_annotations_by_type(kind)
            if annotation.root is body
        ]
        if annotated:
            return annotated[0]
        annotation = kind(root=body)
        with world.modify_world():
            world.add_semantic_annotation(annotation)
        return annotation
