"""
Fixtures giving the tests a built development world.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.world import World

from .pouring_scene import PouringScene, PouringSceneSetup


# %% the pouring scene
@pytest.fixture
def pouring_scene(pr2_apartment_world: World) -> PouringScene:
    """
    :return: The pouring scene with its defaults, built anew for each test.
    """
    return PouringSceneSetup().build_scene(apartment=pr2_apartment_world)
