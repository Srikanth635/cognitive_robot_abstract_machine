"""
How far something is lifted before the robot drives off with it. A wall between the two
counts, and nothing behind the thing.
"""

import pytest
import trimesh

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.grasping.lifting_out import HighEnough, WallsAround  # noqa: E402
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional as Placement,
)
from krrood_spatial_math.spatial_types import (  # noqa: E402
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (  # noqa: E402
    Pose2Dimensional,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (  # noqa: E402
    Mug,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (  # noqa: E402
    BodySpecification,
)
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402

from .test_holding import TOP, room  # noqa: E402

THICK = 0.02


@pytest.fixture
def scene():
    """
    A mug on a table at x = 2.35, and a robot at x = 1.1.
    """
    return room(Mug, trimesh.creation.box((0.04, 0.04, 0.1)))


def put_wall(scene, *, x, height, bottom=TOP):
    """
    A board across the way.
    """
    board = BodySpecification.box(name=f"{x}", scale=Scale(x=THICK, y=0.5, z=height))
    board.spawn(
        world=scene.world,
        parent=scene.world.root,
        parent_T_self=Placement.from_xyz_rpy(x=x, z=bottom + height / 2),
    )


def heights(scene, *, x=1.4, next_place=None):
    standing = Pose3Dimensional.from_xyz_rpy(x=x, reference_frame=scene.world.root)
    return HighEnough(
        standing_position=Pose2Dimensional.from_pose(pose=standing),
        walls=WallsAround(body=scene.thing.root, robot=scene.robot),
        usual=0.1,
        next_place=next_place,
    )()


def height(scene, *, x=1.4):
    (found,) = heights(scene, x=x)
    return found


def test_nothing_in_the_way_is_lifted_as_usual(scene):
    assert height(scene) == 0.1


def test_a_wall_towards_the_robot_is_lifted_over(scene):
    put_wall(scene, x=2.15, height=0.25)
    assert 0.25 < height(scene) < 0.32


def test_a_wall_behind_the_thing_does_not_count(scene):
    put_wall(scene, x=2.55, height=0.25)
    assert height(scene) == 0.1
    assert height(scene, x=3.4) > 0.25


def test_nothing_is_lifted_against_what_is_above(scene):
    put_wall(scene, x=2.15, height=0.25)
    board = BodySpecification.box(name="roof", scale=Scale(x=0.3, y=0.3, z=THICK))
    board.spawn(
        world=scene.world,
        parent=scene.world.root,
        parent_T_self=Placement.from_xyz_rpy(x=2.35, z=TOP + 0.2),
    )
    assert height(scene) == 0.1


def test_it_is_lifted_above_the_walls_of_the_next_place(scene):
    place = Pose3Dimensional.from_xyz_rpy(
        x=5.0, z=TOP + 0.3, reference_frame=scene.world.root
    )
    usual = height(scene)
    alone, least = heights(scene, next_place=place)
    put_wall(scene, x=4.75, height=0.2, bottom=TOP + 0.2)
    behind_a_wall, _ = heights(scene, next_place=place)
    assert least == usual < alone < behind_a_wall
