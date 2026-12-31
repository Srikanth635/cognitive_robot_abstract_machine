"""
A way is planned with room for the arms, and for what they hold, if there is one.
"""

import numpy as np
import pytest
import trimesh

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.reaching.ways_for_the_robot import WaysForTheRobot  # noqa: E402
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
    Floor,
    Mug,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (  # noqa: E402
    BodySpecification,
)
from semantic_digital_twin.world_description.geometry import Scale  # noqa: E402

from .test_holding import room, spawn  # noqa: E402


@pytest.fixture
def scene():
    """
    A robot with a long rod across its way, and a wall behind it with two gaps.
    The near one is wide enough for the base, and the other one for the rod too.
    """
    made = room(Mug, trimesh.creation.box((0.04, 0.04, 0.1)))
    spawn(
        made.world,
        Floor,
        BodySpecification.box(name="floor", scale=Scale(x=12, y=12, z=0.02)),
        Placement.from_xyz_rpy(z=-0.012),
    )
    for name, start, end in (("one", -6.0, -0.6), ("other", 0.6, 2.0)):
        size = Scale(x=0.05, y=end - start, z=1.5)
        BodySpecification.box(name=name, scale=size).spawn(
            world=made.world,
            parent=made.world.root,
            parent_T_self=Placement.from_xyz_rpy(x=-0.4, y=(start + end) / 2, z=0.75),
        )
    rod = BodySpecification.box(name="rod", scale=Scale(x=0.04, y=2.0, z=0.04))
    rod.spawn(
        world=made.world,
        parent=made.robot.root,
        parent_T_self=Placement.from_xyz_rpy(z=1.2),
    )
    return made


def behind(scene):
    """
    :return: A place on the other side of the wall.
    """
    pose = Pose3Dimensional.from_xyz_rpy(x=-1.9, reference_frame=scene.world.root)
    return Pose2Dimensional.from_pose(pose=pose)


def test_it_takes_the_gap_that_the_arms_fit_through(scene):
    ways = WaysForTheRobot.now(robot=scene.robot)
    way = ways.to(goal=behind(scene))
    wall = [p for p in way if abs(float(p.x) + 0.4) < 1.0]
    assert wall and all(float(each.y) > 2.0 for each in wall)
    assert way[-1].x == behind(scene).x


def test_it_begins_where_the_robot_gets_on_from(scene):
    """
    An arm over something can leave a few places with room that lead nowhere.
    """
    ways = WaysForTheRobot.now(robot=scene.robot)
    free = ways.free.copy()
    x, y = np.round((np.array(ways._here[:2]) - ways._origin) / ways.cell).astype(int)
    around = 6
    free[:, x - around : x + around + 1, y - around : y + around + 1] = False
    free[:, x, y] = True
    shut_in = WaysForTheRobot(robot=scene.robot)
    vars(shut_in)["free"] = free
    assert shut_in.begins
    far = shut_in._found[0]
    assert (far < float("inf")).sum() > free.sum() / 2
