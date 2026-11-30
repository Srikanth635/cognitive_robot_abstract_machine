"""
Small worlds of boxes, to which a bowl can be added, the inner world is tested on.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Self

from ..development_world.mass_distribution import spread_mass_evenly
from ..development_world.pouring_scene import CounterObject, ObjectMesh


# %% a world of boxes
@dataclass(kw_only=True)
class BoxOnATable:
    """
    A box of 1 kg, free to move, standing on a table.
    """

    world: World
    """
    The world.
    """

    table: Body
    """
    The table, 0.1 m thick, its top at 0.05 m.
    """

    box: Body
    """
    The box, with an edge of 0.1 m.
    """

    standing_height: float = 0.1
    """
    Where the middle of the box is when it stands on the table, in metres.
    """

    table_top_height: float = 0.05
    """
    How high the top of the table is, in metres.
    """

    @classmethod
    def build(cls) -> Self:
        """
        :return: The box standing on the table, in a world of their own.
        """
        world = World(name="box_on_a_table")
        table = cls.body_of(
            name="table", shapes=[Box(scale=Scale(x=1.0, y=1.0, z=0.1))]
        )
        box = cls.body_of(
            name="box", shapes=[Box(scale=Scale(x=0.1, y=0.1, z=0.1))], mass=1.0
        )
        with world.modify_world():
            root = Body(name=PrefixedName("root"))
            world.add_connection(FixedConnection(parent=root, child=table))
            world.add_connection(
                Connection6DoF.create_with_dofs(world=world, parent=root, child=box)
            )
        built = cls(world=world, table=table, box=box)
        built.put_box(z=built.standing_height)
        return built

    @staticmethod
    def body_of(*, name: str, shapes: list[Box], mass: float | None = None) -> Body:
        """
        :param mass: The mass of the body, in kilograms, ``None`` for a body at rest.
        :return: A body seen and touched by the shapes, its mass spread evenly through
            them.
        """
        body = Body(
            name=PrefixedName(name),
            visual=ShapeCollection(shapes),
            collision=ShapeCollection(shapes),
        )
        if mass is not None:
            spread_mass_evenly(body=body, mass=mass)
        return body

    def put_box(self, *, x: float = 0.0, z: float, pitch: float = 0.0) -> None:
        """
        Puts the middle of the box at the place, leaning by the pitch from upright.

        :param pitch: The angle, in radians, the box is turned by about the y axis.
        """
        put_body(body=self.box, x=x, z=z, pitch=pitch)

    def add_bin(self) -> Body:
        """
        :return: A bin added beside the box, at 0.3 m on the table, open at its top and
            wide enough for the box.
        """
        wall = 0.02
        shapes = [
            Box(scale=Scale(x=0.2, y=0.2, z=wall)),
            *(
                Box(
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(x=side, z=0.1),
                    scale=Scale(x=wall, y=0.2, z=0.2),
                )
                for side in (-0.11, 0.11)
            ),
            *(
                Box(
                    origin=HomogeneousTransformationMatrix.from_xyz_rpy(y=side, z=0.1),
                    scale=Scale(x=0.2, y=wall, z=0.2),
                )
                for side in (-0.11, 0.11)
            ),
        ]
        bin_body = self.body_of(name="bin", shapes=shapes)
        with self.world.modify_world():
            self.world.add_connection(
                FixedConnection(
                    parent=self.world.root,
                    child=bin_body,
                    parent_T_connection_expression=(
                        HomogeneousTransformationMatrix.from_xyz_rpy(
                            x=0.3, z=0.06, reference_frame=self.world.root
                        )
                    ),
                )
            )
        return bin_body

    def add_bowl(self) -> Bowl:
        """
        :return: The pouring scene's bowl, free to move, added beside the box: standing
            on the table at 0.3 m.
        """
        bowl_body = CounterObject(mesh=ObjectMesh.BOWL, x=0.0, y=0.0, z=0.0).place_in(
            world=self.world
        )
        (shape,) = bowl_body.visual
        lowest, _ = shape.mesh.bounds
        put_body(body=bowl_body, x=0.3, z=self.table_top_height - float(lowest[2]))
        bowl = Bowl(root=bowl_body)
        with self.world.modify_world():
            self.world.add_semantic_annotation(bowl)
        return bowl


# %% placing
def put_body(*, body: Body, x: float = 0.0, z: float, pitch: float = 0.0) -> None:
    """
    Puts a body that moves freely at the place in its parent's frame, leaning by the
    pitch from upright.

    :param pitch: The angle, in radians, the body is turned by about the y axis.
    """
    body.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=x, z=z, pitch=pitch, reference_frame=body.parent_connection.parent
    )
