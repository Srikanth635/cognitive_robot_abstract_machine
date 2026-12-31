from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from kr_systems.knowledge_systems.frames.digital_twin import Frames
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    DiningTable,
    Knife,
    SideTable,
    Spoon,
    Table,
)
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World

from kr_systems.planner.table_setting.comparison import Comparison
from kr_systems.planner.table_setting.goals import BreakfastTable
from kr_systems.planner.table_setting.settings import SettingsFromFrames

from .scene import Scene


@pytest.fixture(scope="session")
def settings() -> SettingsFromFrames:
    """
    What the frames say about a table that is set.
    """
    return SettingsFromFrames(frames=Frames())


@pytest.fixture
def scene() -> Scene:
    """
    A room with a dining table and a side table that is too small to eat at.
    """
    scene = Scene(world=World.create_with_root_body(root_body_name="root"))
    scene.add_table(name="nightstand", annotation_type=SideTable, size=(0.3, 0.3), x=3)
    scene.add_table(name="dining table", annotation_type=DiningTable, size=(0.8, 1.6))
    return scene


@pytest.fixture
def dining_table(scene) -> DiningTable:
    """
    The large table of the room.
    """
    (table,) = scene.world.get_semantic_annotations_by_type(
        semantic_annotation_type=DiningTable
    )
    return table


@pytest.fixture
def breakfast(settings, dining_table) -> Callable[[int], Comparison]:
    """
    Compares the dining table with a breakfast table for a number of people.
    """

    def compare(people: int) -> Comparison:
        goal = BreakfastTable(people=people, table=dining_table)
        return Comparison(goal=goal, settings=settings)

    return compare


@pytest.fixture
def robot(scene) -> PR2:
    """
    A PR2 between the dining table and a sideboard with a spoon and a knife.
    """
    scene.add_table(
        name="sideboard", annotation_type=Table, size=(0.5, 0.5), x=2.4, height=0.8
    )
    scene.add_floor()
    scene.add_thing(name="spoon", annotation_type=Spoon, x=2.3, y=0.1)
    scene.add_thing(name="knife", annotation_type=Knife, x=2.3, y=-0.1)
    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=1.2, yaw=np.pi / 2
    )
    return RobotSpecification(
        semantic_annotation_type=PR2, localization_pose=pose
    ).spawn(world=scene.world)


@pytest.fixture
def pr2(scene) -> PR2:
    """
    A PR2 far from everything, for what only needs to know its hands.
    """
    pose = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=9.0)
    return RobotSpecification(
        semantic_annotation_type=PR2, localization_pose=pose
    ).spawn(world=scene.world)
