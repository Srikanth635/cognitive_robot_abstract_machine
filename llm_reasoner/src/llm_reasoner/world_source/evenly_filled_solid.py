"""
What a body weighs and how it resists turning when one material fills its collision
shapes evenly.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.world_description.inertial_properties import (
    InertiaTensor,
    Inertial,
)
from semantic_digital_twin.world_description.world_entity import Body


# %% the solid
@dataclass(kw_only=True)
class EvenlyFilledSolid:
    """
    The solid the collision shapes of a body enclose, filled evenly with one material.
    """

    body: Body
    """
    The body whose collision shapes enclose the solid.
    """

    def compute_inertial_from_density(self, *, density: float) -> Inertial:
        """
        :param density: The density of the material, in kilograms per cubic metre.
        :return: The mass, the centre of mass and the inertia of the solid.
        """
        solid = self.body.collision.combined_mesh
        inertia = solid.moment_inertia * density
        x, y, z = map(float, solid.center_mass)
        return Inertial(
            mass=density * solid.volume,
            center_of_mass=Point3(x, y, z),
            inertia=InertiaTensor.from_values(
                ixx=inertia[0, 0],
                iyy=inertia[1, 1],
                izz=inertia[2, 2],
                ixy=inertia[0, 1],
                ixz=inertia[0, 2],
                iyz=inertia[1, 2],
            ),
        )

    def compute_inertial_from_mass(self, *, mass: float) -> Inertial:
        """
        :param mass: What the whole solid weighs, in kilograms.
        :return: The mass, the centre of mass and the inertia of the solid.
        """
        return self.compute_inertial_from_density(
            density=mass / self.body.collision.combined_mesh.volume
        )
