"""Small worlds of the semantic digital twin to test with."""

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale


def world_with(*things: tuple[type, str, float, float, tuple[float, float, float]]) -> World:
    """
    :param things: for each the annotation, its name, how far along y and how high it is, and its size, in metres.
    """
    world = World.create_with_root_body(root_body_name="root")
    for annotation, name, y, z, size in things:
        annotation.create_with_new_body_in_world(
            name=name,
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(y=y, z=z),
            scale=Scale(x=size[0], y=size[1], z=size[2]),
        )
    return world
