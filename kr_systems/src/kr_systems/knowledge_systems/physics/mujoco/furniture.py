"""
Furniture that stays as it is in MuJoCo.

MuJoCo takes a cabinet for solid, so it pushes every drawer out that is inside of one.
"""

from __future__ import annotations

from dataclasses import dataclass

from kr_systems.cram_interface.robots import AbstractRobot
from kr_systems.cram_interface.simulation import ContactCategories, MujocoGeom
from kr_systems.cram_interface.world import (
    ActiveConnection1DOF,
    Body,
    Connection6DoF,
    World,
)


@dataclass(kw_only=True, eq=False)
class FurnitureThatStaysShut:
    """
    The furniture of a world, whose drawers and doors move only if something else pushes
    or pulls them.
    """

    world: World
    """
    The world that the furniture is in.
    """

    joint_friction: float = 5.0
    """
    What it takes to move a drawer, in newtons, or a door, in newton metres.

    It is our estimate. Without any, a door swings open at the slightest touch.
    """

    @property
    def parts(self) -> list[Body]:
        """
        Everything that is fastened to the room, other than robots.
        """
        loose = {
            body
            for each in self.world.connections
            if isinstance(each, Connection6DoF)
            for body in self._branch_of(body=each.child)
        }
        for robot in self.world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        ):
            loose.update(self._branch_of(body=robot.root))
        return [each for each in self.world.bodies if each not in loose]

    def _branch_of(self, *, body: Body) -> list[Body]:
        """
        :return: A body and everything that moves with it.
        """
        return self.world.get_kinematic_structure_entities_of_branch(root=body)

    def keep_shut(self) -> None:
        """
        Keep the parts from pushing each other, and give the joints friction.

        Robots and loose things still touch them. It has to be called before a
        simulation is made of the world.
        """
        parts = {*self.parts}
        for shape in (shape for each in parts for shape in each.collision):
            shape.simulator_additional_properties.append(
                MujocoGeom(contact_type=ContactCategories.NONE)
            )
        for each in self.world.connections:
            if isinstance(each, ActiveConnection1DOF) and each.child in parts:
                each.dynamics.dry_friction = self.joint_friction
