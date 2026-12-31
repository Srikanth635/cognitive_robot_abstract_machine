"""
A small world with a mug, a vase, and a book of paper on a table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel, HasRootBody
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Mug,
    Table,
    Vase,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body


@dataclass(eq=False, kw_only=True)
class MugWithLevel(Mug, HasFillLevel):
    """
    A mug whose level can be measured.
    """


@dataclass(eq=False, kw_only=True)
class MaterialNote(HasRootBody):
    """
    What somebody wrote down of a thing.
    """

    material: str = field(hash=False)
    """
    What it is made of.
    """


@dataclass(kw_only=True)
class SmallWorld:
    """
    The world and the things in it.
    """

    world: World = field(default_factory=World)
    table: Table = field(init=False)
    mug: MugWithLevel = field(init=False)
    vase: Vase = field(init=False)
    fallen_vase: Vase = field(init=False)

    def __post_init__(self) -> None:
        with self.world.modify_world():
            room = Body(name=PrefixedName(name="room"))
            self.world.add_body(body=room)
            self.table = Table(
                root=self._add(name="table", size=(0.8, 1.2, 0.04), at=(0, 0, 0.7))
            )
            self.mug = MugWithLevel(
                root=self._add(name="mug", size=(0.07, 0.07, 0.1), at=(0, 0, 0.77))
            )
            self.vase = Vase(
                root=self._add(name="vase", size=(0.08, 0.1, 0.2), at=(0, 0.4, 0.82))
            )
            self.fallen_vase = Vase(
                root=self._add(
                    name="fallen vase",
                    size=(0.08, 0.08, 0.2),
                    at=(0, -0.4, 0.76),
                    pitch=1.5708,
                )
            )
            for each in (self.table, self.mug, self.vase, self.fallen_vase):
                self.world.add_semantic_annotation(semantic_annotation=each)

    def _add(self, *, name: str, size: tuple, at: tuple, pitch: float = 0.0) -> Body:
        width, depth, height = size
        visual, collision = (
            ShapeCollection(shapes=[Box(scale=Scale(x=width, y=depth, z=height))])
            for _ in range(2)
        )
        body = Body(name=PrefixedName(name=name), visual=visual, collision=collision)
        room = self.world.root
        pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=at[0], y=at[1], z=at[2], pitch=pitch, reference_frame=room
        )
        self.world.add_connection(
            connection=FixedConnection(
                parent=room, child=body, parent_T_connection_expression=pose
            )
        )
        return body

    def note(self, *, thing: HasRootBody, material: str) -> None:
        """
        Writes down what a thing is made of.
        """
        with self.world.modify_world():
            self.world.add_semantic_annotation(
                semantic_annotation=MaterialNote(root=thing.root, material=material)
            )
