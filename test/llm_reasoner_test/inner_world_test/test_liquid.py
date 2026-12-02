"""
Where a liquid starts in a container and which points a container holds, on an open box
of five walls.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.inner_world.liquid import ContainerGeometry, Liquid


# %% an open box
@pytest.fixture(scope="module")
def open_box() -> Body:
    """
    :return: A box open at the top, 10 cm wide and high with walls 1 cm thick, standing
        1 m along x from the root of its world.
    """
    world = World()
    box = Body(name=PrefixedName("open_box"))
    walls = [
        (Scale(0.1, 0.1, 0.01), (0.0, 0.0, 0.005)),
        (Scale(0.01, 0.1, 0.1), (0.045, 0.0, 0.05)),
        (Scale(0.01, 0.1, 0.1), (-0.045, 0.0, 0.05)),
        (Scale(0.1, 0.01, 0.1), (0.0, 0.045, 0.05)),
        (Scale(0.1, 0.01, 0.1), (0.0, -0.045, 0.05)),
    ]
    box.collision = ShapeCollection(
        [
            Box(
                origin=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=x, y=y, z=z, reference_frame=box
                ),
                scale=scale,
            )
            for scale, (x, y, z) in walls
        ],
        reference_frame=box,
    )
    with world.modify_world():
        world.add_kinematic_structure_entity(Body(name=PrefixedName("root")))
        world.add_connection(
            FixedConnection(
                parent=world.root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix.from_xyz_rpy(
                    x=1.0, reference_frame=world.root
                ),
            )
        )
    return box


@pytest.fixture(scope="module")
def liquid() -> Liquid:
    """
    :return: A liquid of particles 5 mm apart, coarse enough to keep the tests quick.
    """
    return Liquid(particle_spacing=0.005)


# %% where a liquid starts
def test_a_liquid_starts_inside_the_container_clear_of_its_walls(
    open_box: Body, liquid: Liquid
) -> None:
    positions = ContainerGeometry(body=open_box).fill_positions(
        fill_share=1.0, liquid=liquid
    )

    inner_half_width = 0.04 - liquid.wall_clearance
    assert np.abs(positions[:, :2]).max() <= inner_half_width
    assert positions[:, 2].min() >= 0.01 + liquid.wall_clearance


def test_a_container_filled_to_half_holds_half_the_liquid_it_holds_full(
    open_box: Body, liquid: Liquid
) -> None:
    geometry = ContainerGeometry(body=open_box)

    half = geometry.fill_positions(fill_share=0.5, liquid=liquid)
    full = geometry.fill_positions(fill_share=1.0, liquid=liquid)

    layers = len(np.unique(np.round(full[:, 2], 6)))
    assert len(half) / len(full) == pytest.approx(0.5, abs=1 / layers)


# %% what a container holds
def test_a_container_holds_the_points_inside_it_where_the_world_has_it(
    open_box: Body,
) -> None:
    points_in_world = np.array([[1.0, 0.0, 0.05], [1.2, 0.0, 0.05], [0.0, 0.0, 0.05]])

    held = ContainerGeometry(body=open_box).holds(points_in_world=points_in_world)

    assert held.tolist() == [True, False, False]
