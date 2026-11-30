"""
Tests of how the mass of a body of a development world is spread through its solid.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import HomogeneousTransformationMatrix
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from .mass_distribution import spread_mass_evenly
from .pouring_scene import PouringScene, PouringSceneSetup


# %% a solid box
def test_a_solid_box_turns_as_its_textbook_inertia_states():
    """
    A box of 2 kg, 0.1 by 0.2 by 0.3 m, whose shape is shifted by 0.5 m along x.
    """
    width, depth, height, mass = 0.1, 0.2, 0.3, 2.0
    shapes = ShapeCollection(
        [
            Box(
                origin=HomogeneousTransformationMatrix.from_xyz_rpy(x=0.5),
                scale=Scale(x=width, y=depth, z=height),
            )
        ]
    )
    body = Body(name=PrefixedName("solid_box"), collision=shapes)

    spread_mass_evenly(body=body, mass=mass)

    assert body.inertial.mass == mass
    assert body.inertial.center_of_mass.to_np()[:3] == pytest.approx([0.5, 0.0, 0.0])
    assert body.inertial.inertia.data == pytest.approx(
        np.diag(
            [
                mass * (depth**2 + height**2) / 12,
                mass * (width**2 + height**2) / 12,
                mass * (width**2 + depth**2) / 12,
            ]
        )
    )


# %% the cup of the pouring scene
def test_the_mass_of_the_cup_sits_in_its_walls(pouring_scene: PouringScene):
    cup = pouring_scene.cup.root
    walls = cup.collision.combined_mesh

    assert cup.inertial.mass == PouringSceneSetup().cup_mass
    assert cup.inertial.center_of_mass.to_np()[:3] == pytest.approx(walls.center_mass)
    assert cup.inertial.inertia.data == pytest.approx(
        walls.moment_inertia * PouringSceneSetup().cup_mass / walls.volume
    )
