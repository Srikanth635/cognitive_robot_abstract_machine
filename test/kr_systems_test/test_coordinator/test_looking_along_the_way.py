"""
What the arms hold is looked at along the whole way of a drive, and not only where the
base is put in a trial. Coraplex keeps the way free for the base.
"""

import pytest
import trimesh

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.reaching.looking_along_the_way import (  # noqa: E402
    AlongTheWay,
    BasePlacement,
    DrivingStyle,
    LookAlongTheWay,
)
from coraplex.plans.context_extensions import RobotAccess  # noqa: E402
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor  # noqa: E402
from coraplex.plans.failures import PlanFailure  # noqa: E402
from coraplex.robot_plans.actions.core.navigation import (  # noqa: E402
    PathPlanningNavigateAction,
)
from cramph.context import StatechartContext  # noqa: E402
from cramph.statechart import Statechart  # noqa: E402
from krrood.entity_query_language.factories import entity, variable  # noqa: E402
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

from .test_holding import on_a_floor, room  # noqa: E402


@pytest.fixture
def scene():
    """
    A robot with a post beside its way, further from it than the base is wide.
    """
    made = on_a_floor(room(Mug, trimesh.creation.box((0.04, 0.04, 0.1))))
    post = BodySpecification.box(name="post", scale=Scale(x=0.05, y=0.05, z=1.5))
    post.spawn(
        world=made.world,
        parent=made.world.root,
        parent_T_self=Placement.from_xyz_rpy(x=0.9, y=1.1, z=0.75),
    )
    return made


@pytest.fixture
def rod(scene):
    """
    A long rod in the hand of the robot, across its way.
    """
    made = BodySpecification.box(name="rod", scale=Scale(x=0.04, y=3.0, z=0.04))
    hand = scene.robot.right_arm.end_effector.tool_frame
    made.spawn(world=scene.world, parent=hand, parent_T_self=Placement())
    return scene.world.get_body_by_name(name="rod")


def backwards(scene):
    """
    :return: Where the robot ends up a good way behind itself.
    """
    return Pose3Dimensional.from_xyz_rpy(x=-0.4, reference_frame=scene.world.root)


def test_the_base_turns_and_drives_at_the_same_time():
    style = DrivingStyle(speed=0.2, turning_speed=0.2)
    way = style.between(
        start=BasePlacement(x=0, y=0, yaw=0), goal=BasePlacement(x=1, y=0, yaw=0.5)
    )
    assert way[-1] == BasePlacement(x=1, y=0, yaw=0.5)
    half = next(each for each in way if each.x >= 0.5)
    assert half.yaw == pytest.approx(0.5, abs=0.05), "it has turned long before"
    turning = style.between(
        start=BasePlacement(x=0, y=0, yaw=3.0), goal=BasePlacement(x=0, y=0, yaw=-3.0)
    )
    assert len(turning) < 20, "the short way round"


def test_what_is_held_sweeps_along_a_post_that_the_base_gets_past(scene, rod):
    look = AlongTheWay(robot=scene.robot)
    assert look.held == [rod] and look.sticks_out
    touch = look.first_touch(goals=[backwards(scene)])
    assert touch.moving is rod and touch.other.name.name == "post"
    assert -0.4 < touch.placement.x < 1.1, "neither where it starts nor where it ends"
    assert "rod would touch post" in str(touch)


def test_without_it_the_way_is_free(scene):
    assert AlongTheWay(robot=scene.robot).first_touch(goals=[backwards(scene)]) is None


def drive(scene, look):
    """
    :return: The drive, carried out by putting the base from point to point.
    """
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=scene.world, extensions=[RobotAccess(robot=scene.robot)]
        ),
        collision_avoidance=False,
    )
    look.join(executor=executor)
    look.join(executor=executor)
    goal = Pose2Dimensional.from_xy_yaw(x=-0.4, y=0, reference_frame=scene.world.root)
    action = PathPlanningNavigateAction(planar_goal_pose=goal)
    chart = Statechart(context=executor.context)
    chart.add_node(node=action)
    executor.compile(statechart=chart)
    executor.execute()
    return action


def test_a_drive_that_is_only_tried_out_fails_before_it_begins(scene, rod):
    look = LookAlongTheWay()
    with pytest.raises(PlanFailure):
        drive(scene, look)
    assert float(scene.robot.root.global_pose.x) == pytest.approx(1.1, abs=0.01)
    (touch,) = look.report
    seen = variable(type(touch), domain=look.report)
    assert entity(seen).where(seen.moving == rod).tolist() == [touch]


def test_a_drive_with_enough_room_goes_on(scene):
    look = LookAlongTheWay()
    drive(scene, look)
    assert look.report == []
    assert float(scene.robot.root.global_pose.x) == pytest.approx(-0.4, abs=0.01)
