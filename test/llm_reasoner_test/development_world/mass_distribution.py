"""
How the mass of a body of a development world is distributed: spread evenly through the
solid its collision shapes enclose, so it falls and turns as a real thing of that shape.
"""

from __future__ import annotations

from krrood_spatial_math.spatial_types import Point3
from semantic_digital_twin.world_description.inertial_properties import (
    InertiaTensor,
    Inertial,
)
from semantic_digital_twin.world_description.world_entity import Body


# %% spreading the mass
def spread_mass_evenly(*, body: Body, mass: float) -> None:
    """
    Gives the body the mass, with the centre of mass and the inertia of a solid of even
    density filling its collision shapes.

    :param body: The body, whose collision shapes together enclose a closed solid.
    :param mass: The mass, in kilograms.
    """
    solid = body.collision.combined_mesh
    inertia = solid.moment_inertia * mass / solid.volume
    x, y, z = (float(coordinate) for coordinate in solid.center_mass)
    body.inertial = Inertial(
        mass=mass,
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
