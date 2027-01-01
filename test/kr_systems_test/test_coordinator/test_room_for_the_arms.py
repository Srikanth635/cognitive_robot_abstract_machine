"""
A way is planned with room for the arms, and for what they hold, if there is one.
"""

import numpy as np
import pytest
import trimesh

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems import NOT_KNOWN  # noqa: E402
from kr_systems.world.world_agent import (  # noqa: E402
    CanStandAt,
    HasWayTo,
    WorldAgent,
)
from kr_systems.world.world_agent.ways_for_the_robot import WaysForTheRobot  # noqa: E402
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


def inside_the_wall(scene) -> Pose2Dimensional:
    """
    :return: A place in the middle of the wall.
    """
    pose = Pose3Dimensional.from_xyz_rpy(
        x=-0.4, y=-3.0, reference_frame=scene.world.root
    )
    return Pose2Dimensional.from_pose(pose=pose)


def test_the_world_agent_tells_where_the_robot_gets_to(scene):
    world = WorldAgent(world=scene.world)
    for place, is_reached in (behind(scene), True), (inside_the_wall(scene), False):
        where = {"position": place, "robot": scene.robot}
        assert world.ask(HasWayTo(**where)).holds is is_reached
        assert world.ask(CanStandAt(**where)).holds is is_reached


def test_only_the_base_counts_if_nobody_can_tell_where_a_way_begins(scene, monkeypatch):
    monkeypatch.setattr(WaysForTheRobot, "begins", False)
    for place, is_free in (behind(scene), True), (inside_the_wall(scene), False):
        where = {"position": place, "robot": scene.robot}
        assert HasWayTo(**where).said is NOT_KNOWN
        assert CanStandAt(**where).said is is_free
