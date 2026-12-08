"""
Where the PR2 could stand to pick a thing of the apartment up or to put the thing it
holds down, as the belief state offers it after trying each pose on a copy of the world,
and the tool a model asks for it.
"""

from __future__ import annotations

import numpy as np
import pytest
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.executors import KinematicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.robots.pr2 import PR2, PR2LeftArm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Plate

from llm_reasoner.belief_state.standing_poses import (
    StandingPoseMethod,
    StandingPoses,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    ListStandingPoses,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.tools import ToolOutcome
from llm_reasoner.world_source.pr2_apartment import (
    Pr2InApartmentWithTableware,
    WorldBodyName,
)
from llm_reasoner.world_source.seat import Seat


# %% the believed world
def plate_on_the_island(*, belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


def left_arm_of_the_robot(*, belief_state: BeliefState) -> PR2LeftArm:
    """
    :return: The left arm of the PR2.
    """
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    return robot.left_arm


@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with its tableware, the
        plate on the island.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    return plate_on_the_island(belief_state=belief_state)


@pytest.fixture(scope="module")
def left_arm(belief_state: BeliefState) -> PR2LeftArm:
    """
    :return: The left arm of the PR2.
    """
    return left_arm_of_the_robot(belief_state=belief_state)


@pytest.fixture(scope="module")
def holding_the_plate() -> BeliefState:
    """
    :return: The belief state after the PR2 picked the plate on the island up with its
        left arm, from the first standing pose offered for that.
    """
    belief_state = BeliefState(world=Pr2InApartmentWithTableware().create_world())
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    (offered, *_) = belief_state.standing.picking_up(
        graspable=plate_on_the_island(belief_state=belief_state), arm=robot.left_arm
    )
    executor = KinematicallySimulatedPlanExecutor(
        context=StatechartContext.with_extensions(
            world=belief_state.world,
            extensions=[RobotAccess(robot=robot), StatementGrounding(sampling_seed=0)],
        ),
        collision_avoidance=True,
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(
        node=Sequence(
            nodes=[
                NavigateAction(planar_goal_pose=offered.pose),
                PickUpAction(grasp_candidate=offered.grasp, arm=robot.left_arm),
            ]
        )
    )
    executor.compile(statechart=statechart)
    executor.execute()
    return belief_state


def spot_at_the_first_seat(*, belief_state: BeliefState) -> Pose:
    """
    :return: Where the plate on the island would lie 15 cm ahead of the seat towards
        the kitchen, resting on the dining table.
    """
    (seat,) = [
        seat
        for seat in belief_state.world.get_semantic_annotations_by_type(Seat)
        if seat.root.name.name == WorldBodyName.SEAT_TOWARDS_THE_KITCHEN
    ]
    plate = plate_on_the_island(belief_state=belief_state)
    seen_from = seat.root.global_transform.to_np()
    x, y, table_top = seen_from[:3, 3] + 0.15 * seen_from[:3, 0]
    return Pose.from_xyz_rpy(
        x=x,
        y=y,
        z=table_top - plate.root.collision.combined_mesh.bounds[0][2],
        reference_frame=belief_state.world.root,
    )


def asked_for_standing_poses(
    *, belief_state: BeliefState, reached: object, arm: PR2LeftArm
) -> ToolOutcome:
    """
    :return: What the tool answers when asked where to stand to reach that with the
        arm.
    """
    return ListStandingPoses(belief_state=belief_state).run(
        arguments={
            BeliefStateInputKey.HANDLE: belief_state.handles.handle_of(
                individual=reached
            ),
            BeliefStateInputKey.ARM_HANDLE: belief_state.handles.handle_of(
                individual=arm
            ),
        }
    )


def as_stated(*, belief_state: BeliefState, poses: list[Pose2D]) -> list:
    """
    :return: The poses as the belief state states poses to a model.
    """
    return [belief_state.statement_form.state_value(value=pose) for pose in poses]


# %% poses sampled and not tried
def test_as_many_poses_are_sampled_as_asked_for(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    poses = belief_state.standing.sampled(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm, pose_count=4
    )
    assert len(poses) == 4


def test_every_sampled_pose_lies_within_the_arms_length_of_what_is_reached(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    poses = belief_state.standing.sampled(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm, pose_count=4
    )
    reached = plate.root.global_pose.position.to_np()[:2]
    distances = [np.linalg.norm(pose.position.to_np()[:2] - reached) for pose in poses]
    assert max(distances) <= left_arm.approximate_length()


def test_the_same_poses_are_sampled_on_every_asking(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    def sampled() -> list[list[float]]:
        return [
            np.asarray(pose.to_np()).tolist()
            for pose in belief_state.standing.sampled(
                target_pose=Pose(reference_frame=plate.root), arm=left_arm, pose_count=4
            )
        ]

    assert sampled() == sampled()


# %% poses tried for picking a thing up
def test_only_the_poses_whose_trial_worked_are_offered_for_picking_up(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    trying_two = StandingPoses(
        world=belief_state.world,
        grasps=belief_state.grasps,
        trials=belief_state.standing.trials,
        poses_tried=2,
    )
    first, second = trying_two.sampled(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm, pose_count=2
    )

    offered = trying_two.picking_up(graspable=plate, arm=left_arm)

    assert [np.asarray(each.pose.to_np()).tolist() for each in offered] == [
        np.asarray(first.to_np()).tolist()
    ]
    assert not trying_two.pick_up_works(
        graspable=plate, arm=left_arm, standing_pose=second
    )


def test_a_pose_for_picking_up_names_the_grasp_closest_to_it(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    offered = belief_state.standing.picking_up(graspable=plate, arm=left_arm)

    assert len(offered) > 0
    assert all(
        each.grasp
        is belief_state.grasps.closest_grasps(
            graspable=plate, standing_pose=each.pose, grasp_count=1
        )[0]
        for each in offered
    )


def test_no_more_poses_are_offered_for_picking_up_than_the_belief_state_offers(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    offered = belief_state.standing.picking_up(graspable=plate, arm=left_arm)
    assert len(offered) <= belief_state.standing.poses_offered


def test_trying_poses_leaves_the_world_as_it_is(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    before = (
        plate.root.global_transform.to_np().copy(),
        robot.root.global_transform.to_np().copy(),
    )
    resting_under = plate.root.parent_connection.parent

    belief_state.standing.picking_up(graspable=plate, arm=left_arm)

    np.testing.assert_array_equal(plate.root.global_transform.to_np(), before[0])
    np.testing.assert_array_equal(robot.root.global_transform.to_np(), before[1])
    assert plate.root.parent_connection.parent is resting_under


# %% the grasps lying closest to a standing pose
def test_the_grasp_closest_to_a_standing_pose_lies_nearest_to_it_along_the_ground(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    (standing_pose,) = belief_state.standing.sampled(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm, pose_count=1
    )

    (closest,) = belief_state.grasps.closest_grasps(
        graspable=plate, standing_pose=standing_pose, grasp_count=1
    )

    distances = {
        id(grasp): float(
            np.linalg.norm(
                grasp.world_T_grasp.to_np()[:2, 3] - standing_pose.position.to_np()[:2]
            )
        )
        for grasp in belief_state.grasps.grasps_of(graspable=plate)
    }
    assert distances[id(closest)] == min(distances.values())


# %% poses tried for putting the held thing down
def test_every_pose_offered_for_putting_down_works_when_tried_again(
    holding_the_plate: BeliefState,
) -> None:
    plate = plate_on_the_island(belief_state=holding_the_plate)
    arm = left_arm_of_the_robot(belief_state=holding_the_plate)
    spot = spot_at_the_first_seat(belief_state=holding_the_plate)

    offered = holding_the_plate.standing.putting_down(
        graspable=plate, arm=arm, goal_pose=spot
    )

    assert len(offered) > 0
    assert all(
        holding_the_plate.standing.put_down_works(
            graspable=plate, arm=arm, goal_pose=spot, standing_pose=pose
        )
        for pose in offered
    )


def test_trying_to_put_the_thing_down_leaves_it_in_the_gripper(
    holding_the_plate: BeliefState,
) -> None:
    plate = plate_on_the_island(belief_state=holding_the_plate)
    arm = left_arm_of_the_robot(belief_state=holding_the_plate)

    holding_the_plate.standing.putting_down(
        graspable=plate,
        arm=arm,
        goal_pose=spot_at_the_first_seat(belief_state=holding_the_plate),
    )

    assert holding_the_plate.relations.things_held_by_gripper(
        gripper=arm.end_effector
    ) == [plate]


# %% the tool
def test_the_tool_lists_for_a_thing_the_poses_tried_for_picking_it_up(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    offered = belief_state.standing.picking_up(graspable=plate, arm=left_arm)

    listed = asked_for_standing_poses(
        belief_state=belief_state, reached=plate, arm=left_arm
    ).content[BeliefStateResultKey.STANDING_POSES]

    assert [
        (
            each[BeliefStateResultKey.POSE][GradedValueKey.VALUE],
            each[BeliefStateResultKey.POSE][GradedValueKey.GRADE],
            each[BeliefStateResultKey.POSE][GradedValueKey.METHOD],
            each[BeliefStateResultKey.GRASP],
        )
        for each in listed
    ] == [
        (
            stated,
            EvidenceGrade.DERIVED,
            StandingPoseMethod.TRIED_PICKING_THE_THING_UP,
            belief_state.handles.handle_of(individual=each.grasp),
        )
        for each, stated in zip(
            offered,
            as_stated(belief_state=belief_state, poses=[each.pose for each in offered]),
            strict=True,
        )
    ]


def test_the_tool_lists_for_a_place_the_poses_tried_for_putting_the_held_thing_down(
    holding_the_plate: BeliefState,
) -> None:
    plate = plate_on_the_island(belief_state=holding_the_plate)
    arm = left_arm_of_the_robot(belief_state=holding_the_plate)
    spot = spot_at_the_first_seat(belief_state=holding_the_plate)

    listed = asked_for_standing_poses(
        belief_state=holding_the_plate, reached=spot, arm=arm
    ).content[BeliefStateResultKey.STANDING_POSES]

    assert [
        (
            each[BeliefStateResultKey.POSE][GradedValueKey.VALUE],
            each[BeliefStateResultKey.POSE][GradedValueKey.METHOD],
        )
        for each in listed
    ] == [
        (stated, StandingPoseMethod.TRIED_PUTTING_THE_HELD_THING_DOWN)
        for stated in as_stated(
            belief_state=holding_the_plate,
            poses=holding_the_plate.standing.putting_down(
                graspable=plate, arm=arm, goal_pose=spot
            ),
        )
    ]


def test_the_tool_lists_sampled_poses_for_a_place_while_the_arm_holds_nothing(
    belief_state: BeliefState, left_arm: PR2LeftArm
) -> None:
    place = spot_at_the_first_seat(belief_state=belief_state)

    listed = asked_for_standing_poses(
        belief_state=belief_state, reached=place, arm=left_arm
    ).content[BeliefStateResultKey.STANDING_POSES]

    assert [
        (
            each[BeliefStateResultKey.POSE][GradedValueKey.VALUE],
            each[BeliefStateResultKey.POSE][GradedValueKey.METHOD],
        )
        for each in listed
    ] == [
        (stated, StandingPoseMethod.SAMPLED_AT_THE_REACH_OF_THE_ARM)
        for stated in as_stated(
            belief_state=belief_state,
            poses=belief_state.standing.sampled(
                target_pose=place,
                arm=left_arm,
                pose_count=belief_state.standing.poses_offered,
            ),
        )
    ]
