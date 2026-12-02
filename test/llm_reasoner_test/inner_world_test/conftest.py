"""
The believed world of the PR2 in the apartment, its mirror and a process of hypothetical
worlds, for the tests that run actions in hypothetical worlds.
"""

from __future__ import annotations

import pytest
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.inner_world.hypothetical_world_process import (
    HypotheticalWorldProcess,
    IsaacInterpreter,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


# %% the believed world, its mirror and the process
@pytest.fixture(scope="module")
def believed_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture(scope="module")
def believed_robot(believed_world: World) -> PR2:
    """
    :return: The robot of the believed world.
    """
    (robot,) = believed_world.get_semantic_annotations_by_type(PR2)
    return robot


@pytest.fixture(scope="module")
def mirror(
    believed_world: World, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[IsaacMirror]:
    """
    :return: The mirror of the believed world, stopped after the tests.
    """
    mirror = IsaacMirror(
        believed_world=believed_world,
        scene_directory=tmp_path_factory.mktemp("isaac_mirror"),
    )
    yield mirror
    mirror.stop()


@pytest.fixture(scope="module")
def process() -> Iterator[HypotheticalWorldProcess]:
    """
    :return: The process of hypothetical worlds, ready and stopped after the tests.
    """
    process = HypotheticalWorldProcess.launch(
        interpreter=IsaacInterpreter.from_environment()
    )
    process.wait_until_ready()
    yield process
    process.stop()
