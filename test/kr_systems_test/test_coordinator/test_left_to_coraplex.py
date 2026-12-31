"""
What is left to CRAM: arms, places on a surface and standing positions.

Nothing here moves the robot, and no model is asked.
"""

import numpy as np
import pytest

pytest.importorskip("coraplex")
pytest.importorskip("kr_systems.coordinator.cram")
from kr_systems.coordinator.cram.reaching.keeping_clear import ObstacleClearance, driving  # noqa: E402
from kr_systems.coordinator.cram.action.left_to_coraplex import (  # noqa: E402
    SampledStanding,
    WhereItStood,
    arms_that_hold,
    free_arms,
)
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding  # noqa: E402
from cramph.context import StatechartContext  # noqa: E402
from krrood.entity_query_language.factories import variable  # noqa: E402
from krrood_spatial_math.spatial_types import (  # noqa: E402
    HomogeneousTransformationMatrix3Dimensional as Placement,
)
from krrood_spatial_math.spatial_types import (  # noqa: E402
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (  # noqa: E402
    Pose2Dimensional,
)
from semantic_digital_twin.reasoning.robot_predicates import (  # noqa: E402
    is_pose_free_for_robot,
)


@pytest.fixture(scope="module")
def kitchen():
    from . import small_scene

    made = small_scene.make(with_floor=True)
    small_scene.pull_arms_in(robot=made.robot)
    return made


@pytest.fixture
def context(kitchen):
    return StatechartContext.with_extensions(
        world=kitchen.world,
        extensions=[
            RobotAccess(robot=kitchen.robot),
            StatementGrounding(sampling_seed=0),
        ],
    )


def test_an_arm_that_holds_something_is_not_free(kitchen, context):
    world, body, arm = kitchen.world, kitchen.milk.root, kitchen.robot.left_arm
    assert len(free_arms(context).tolist()) == len(
        kitchen.robot.all_arms
    ) and not arms_that_hold(kitchen.milk, context).tolist()
    parent = body.parent_kinematic_structure_entity
    with world.modify_world():
        world.move_branch(branch_root=body, new_parent=arm.end_effector.tool_frame)
    try:
        assert arms_that_hold(kitchen.milk, context).tolist() == [arm] and arm not in free_arms(
            context
        ).tolist()
    finally:
        with world.modify_world():
            world.move_branch(branch_root=body, new_parent=parent)


def test_where_it_stood_is_what_the_digital_twin_says(kitchen):
    stood = WhereItStood.from_thing(thing=kitchen.milk)
    assert stood.surface.root.name.name == "island_countertop"
    assert np.allclose(
        stood.pose.to_np(), kitchen.milk.root.global_transform.to_np(), atol=1e-6
    )


def test_standing_positions_are_samples_of_coraplex_and_kept(kitchen, context):
    standing = SampledStanding(context=context, amount=5)
    target, arm = (
        Pose3Dimensional(reference_frame=kitchen.milk.root),
        kitchen.robot.right_arm,
    )
    first = standing.samples(target=target, arm=arm, reach_fraction=0.6)
    assert (
        len(first) == 5
        and standing.samples(target=target, arm=arm, reach_fraction=0.6) is first
    )
    there = kitchen.milk.root.global_transform.to_np()[:2, 3]
    assert all(
        np.linalg.norm(each.position.to_np()[:2] - there)
        <= float(arm.approximate_length())
        for each in first
    )
    assert all(
        is_pose_free_for_robot(robot=kitchen.robot, pose=each.pose) for each in first
    )


@pytest.mark.parametrize(
    ("where", "a_way"),
    [((1.3, 2.9), True), ((-0.79, 2.77), False)],
    ids=["before the fridge", "behind the wall of the fridge"],
)
def test_the_robot_drives_only_where_there_is_a_way(kitchen, context, where, a_way):
    """
    The step for driving that all the others use.

    Coraplex passes over a position that raises this, and tries the next.
    """
    from coraplex.robot_plans.actions.core.exceptions import (
        NavigationGoalOutsideFreeSpace,
    )
    from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
    from cramph.statechart import Statechart
    from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional

    drive = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=where[0], y=where[1], reference_frame=kitchen.world.root
        )
    )
    if a_way:
        Statechart(context=context).add_node(node=drive)
        assert drive.nodes
    else:
        with pytest.raises(NavigationGoalOutsideFreeSpace):
            Statechart(context=context).add_node(node=drive)


def test_what_only_houses_a_fridge_is_not_the_fridge():
    """
    In CRAM's kitchen of the lab the digital twin calls the rack around the fridge a
    fridge too, and milk was to be put on top of that.
    """
    from pathlib import Path

    import coraplex
    from kr_systems.world.world_agent import IsHousingOf
    from semantic_digital_twin.reasoning.world_reasoner import WorldReasoner
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Fridge
    from semantic_digital_twin.specifications.worlds import WorldSpecification

    world = WorldSpecification.from_urdf(
        file_path=str(
            Path(coraplex.__file__).parents[2] / "resources" / "worlds" / "kitchen.urdf"
        )
    ).create_world()
    with world.modify_world():
        WorldReasoner(world=world).reason()
    fridges = {
        each.root.name.name: each
        for each in world.get_semantic_annotations_by_type(
            semantic_annotation_type=Fridge
        )
    }
    rack, fridge = fridges["fridge_area"], fridges["iai_fridge_main"]
    assert (
        IsHousingOf(outer=rack, inner=fridge)()
        and not IsHousingOf(outer=fridge, inner=rack)()
        and not IsHousingOf(outer=fridge, inner=fridge)()
    )


# %% how far away from obstacles it drives


@pytest.fixture
def positions(kitchen, context):
    return SampledStanding(context=context, amount=12).samples(
        target=Pose3Dimensional(reference_frame=kitchen.milk.root),
        arm=kitchen.robot.right_arm,
        reach_fraction=0.6,
    )


def test_a_position_has_the_most_clearance_that_there_is_a_way_with(
    kitchen, context, positions
):
    clearance = ObstacleClearance(context=context, decided=0.1)
    found = [clearance.clearance_at(position=each) for each in positions]
    for each, room in zip(positions, found, strict=True):
        possible = [m for m in (0.1, 0.05) if clearance.has_way(to=each, clearance=m)]
        assert room == max(possible, default=0.0)
    assert {*found} & {0.1, 0.05}


def test_positions_with_more_room_come_first_and_none_is_lost(
    kitchen, context, positions
):
    clearance = ObstacleClearance(context=context, decided=0.3)
    found = clearance.sort_by_room(positions=positions)
    room = [clearance.clearance_at(position=each) for each in found]
    assert room == sorted(room, reverse=True)
    assert {*map(id, found)} == {*map(id, positions)}


def test_nothing_changes_if_no_clearance_was_decided(context, positions):
    clearance = ObstacleClearance(context=context)
    assert clearance.sort_by_room(positions=positions) == positions
    assert {clearance.clearance_at(position=each) for each in positions} == {0.0}


def test_behind_a_wall_there_is_no_clearance(kitchen, context):
    behind = Pose2Dimensional.from_xy_yaw(
        x=-0.79, y=2.77, reference_frame=kitchen.world.root
    )
    clearance = ObstacleClearance(context=context, decided=0.1)
    assert clearance.clearance_at(position=behind) == 0.0


def test_the_clearance_stands_in_the_drive_that_coraplex_gets(
    kitchen, context, positions
):
    clearance = ObstacleClearance(context=context, decided=0.1)
    position = variable(Pose2Dimensional, domain=positions)
    grounding = context.require_extension(extension_type=StatementGrounding)
    statement = driving(position, clearance)
    drives = [*grounding.query_backend.evaluate(expression=statement)]
    assert [each.obstacle_clearance for each in drives] == [
        clearance.clearance_at(position=each.planar_goal_pose) for each in drives
    ]
    assert {each.obstacle_clearance for each in drives} & {0.1, 0.05}


# %% only where the robot can drive to


@pytest.fixture
def open_fridge(kitchen):
    from semantic_digital_twin.semantic_annotations.semantic_annotations import Fridge

    (fridge,) = kitchen.world.get_semantic_annotations_by_type(
        semantic_annotation_type=Fridge
    )
    joints = [each.movable_joint for each in fridge.doors]
    before = [float(each.position) for each in joints]
    stood = kitchen.robot.root.global_transform
    # out of the way of the doors
    kitchen.robot.root.parent_connection.origin = Placement.from_xyz_rpy(
        x=1.6, y=2.5, reference_frame=kitchen.world.root
    )
    for each in joints:
        each.position = np.pi / 2
    yield
    kitchen.robot.root.parent_connection.origin = stood
    for each, position in zip(joints, before, strict=True):
        each.position = position


@pytest.mark.parametrize(
    ("x", "has_room"),
    # to reach the back it stands between the open door and the drawers, which the arms
    # of a PR2 touch at every place that is sampled in front
    [(0.2, False), (0.4, True)],
    ids=["at the back", "in the middle"],
)
def test_nowhere_to_stand_behind_the_fridge(
    kitchen, context, open_fridge, x, has_room
):
    """
    Around a place in the fridge, Coraplex also samples behind the wall, where the base
    is free, but where the robot cannot drive to.

    These used to take the place of the others, and the milk ended on the counter.
    """
    place = Pose3Dimensional.from_xyz_rpy(
        x=x, y=2.5, z=1.11, reference_frame=kitchen.world.root
    )
    standing = SampledStanding(context=context, amount=12)
    found = standing.samples(
        target=place, arm=kitchen.robot.right_arm, reach_fraction=0.6
    )
    front_of_the_fridge = 0.55
    assert bool(found) == has_room
    assert all(float(each.position.x) > front_of_the_fridge for each in found)
    assert all(standing.clearance.has_way(to=each) for each in found)
