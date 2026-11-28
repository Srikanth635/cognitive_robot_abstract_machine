"""
Fixtures shared by the tests of llm_reasoner.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.world import World

from .development_world.pouring_scene import PouringScene, PouringSceneSetup
from .resolver_mimics import CandidateBody


# %% bodies a query chooses among
@pytest.fixture
def jug() -> CandidateBody:
    return CandidateBody(name="jug")


@pytest.fixture
def pot() -> CandidateBody:
    return CandidateBody(name="pot")


# %% the development world
@pytest.fixture
def pouring_scene(pr2_apartment_world: World) -> PouringScene:
    """
    :return: The pouring scene with its defaults, built anew for each test.
    """
    return PouringSceneSetup().build_scene(apartment=pr2_apartment_world)


@pytest.fixture
def pouring_scene_with_held_cup(pouring_scene: PouringScene) -> PouringScene:
    """
    :return: The pouring scene with its cup taken into the robot's right gripper.
    """
    PouringSceneSetup().take_cup_into_right_gripper(scene=pouring_scene)
    return pouring_scene
