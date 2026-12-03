"""
Objects of the apartment the inner world's tests place elsewhere than the apartment
stands them, put back after each test.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Iterator

from llm_reasoner.world_source.pr2_apartment import ApartmentWithBowlAndCup


# %% the milk above the counter
@pytest.fixture
def lifted_milk(
    believed_world: World, apartment: ApartmentWithBowlAndCup
) -> Iterator[Body]:
    """
    :return: The milk carton of the believed world, lifted 1.42 cm above the counter it
        stands on, put back after the test.
    """
    milk = believed_world.get_body_by_name(apartment.apartment.milk.body_name)
    standing = milk.parent_connection.origin
    milk.parent_connection.origin = HomogeneousTransformationMatrix.from_xyz_rpy(
        x=apartment.apartment.milk.x,
        y=apartment.apartment.milk.y,
        z=apartment.apartment.milk.z + 0.0142,
        reference_frame=milk.parent_connection.parent,
    )
    yield milk
    milk.parent_connection.origin = standing
