"""
Poses as a model states them, over the PR2 in the apartment: a pose of the world stated
in the model's form and read back from it.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import Pose, Pose2D
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl

from llm_reasoner.belief_state.poses import PoseKey, PoseProblem, StatedPose
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


# %% the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The PR2 in the apartment with a bowl and a cup, as the robot believes it.
    """
    return BeliefState(world=Pr2InApartmentWithBowlAndCup().create_world())


def stated(pose: Pose | Pose2D, belief_state: BeliefState) -> StatedPose:
    """
    :return: The pose as a model states it in the believed world.
    """
    return StatedPose.from_pose(
        pose=pose, handles=belief_state.handles, world_frame=belief_state.world.root
    )


# %% poses stated from poses
def test_a_pose_in_the_worlds_frame_is_stated_without_a_frame(
    belief_state: BeliefState,
) -> None:
    pose = Pose.from_xyz_rpy(
        x=1.0, y=2.0, z=0.5, yaw=0.3, reference_frame=belief_state.world.root
    )

    assert stated(pose, belief_state).statement == pytest.approx(
        {
            PoseKey.X: 1.0,
            PoseKey.Y: 2.0,
            PoseKey.Z: 0.5,
            PoseKey.ROLL: 0.0,
            PoseKey.PITCH: 0.0,
            PoseKey.YAW: 0.3,
        }
    )


def test_a_pose_on_the_floor_is_stated_by_its_position_and_heading(
    belief_state: BeliefState,
) -> None:
    pose = Pose2D.from_xy_yaw(
        x=1.2, y=2.3, yaw=0.5, reference_frame=belief_state.world.root
    )

    assert stated(pose, belief_state).statement == pytest.approx(
        {PoseKey.X: 1.2, PoseKey.Y: 2.3, PoseKey.YAW: 0.5}
    )


def test_a_pose_in_a_bodys_frame_names_the_body_by_its_handle(
    belief_state: BeliefState,
) -> None:
    (bowl,) = belief_state.world.get_semantic_annotations_by_type(Bowl)
    pose = Pose.from_xyz_rpy(x=0.0, y=0.0, z=0.1, reference_frame=bowl.root)

    assert stated(pose, belief_state).statement[
        PoseKey.FRAME
    ] == belief_state.handles.handle_of(individual=bowl.root)


def test_a_pose_stated_is_read_back_as_the_pose_it_was_stated_from(
    belief_state: BeliefState,
) -> None:
    (bowl,) = belief_state.world.get_semantic_annotations_by_type(Bowl)
    pose = Pose.from_xyz_rpy(x=0.1, y=-0.2, z=0.3, yaw=1.0, reference_frame=bowl.root)

    read_back = StatedPose(
        pose_type=Pose,
        statement=stated(pose, belief_state).statement,
        handles=belief_state.handles,
        world_frame=belief_state.world.root,
    ).decode()

    assert (
        [float(read_back.x), float(read_back.y), float(read_back.z)],
        float(read_back.yaw),
        read_back.reference_frame,
    ) == (
        pytest.approx([0.1, -0.2, 0.3]),
        pytest.approx(1.0),
        bowl.root,
    )


# %% the belief state's form of stating poses
def test_the_belief_state_states_poses_in_space_and_on_the_floor(
    belief_state: BeliefState,
) -> None:
    assert belief_state.statement_form.stated_types == (Pose, Pose2D)


def test_the_belief_state_states_a_pose_in_the_models_form(
    belief_state: BeliefState,
) -> None:
    pose = Pose2D.from_xy_yaw(x=1.2, y=2.3, yaw=0.5, reference_frame=None)

    assert (
        belief_state.statement_form.state_value(value=pose)
        == stated(pose, belief_state).statement
    )


def test_the_belief_state_states_no_value_it_has_no_form_for(
    belief_state: BeliefState,
) -> None:
    assert belief_state.statement_form.state_value(value=belief_state) is None


def test_the_belief_state_reads_a_stated_pose_of_the_type_asked_for(
    belief_state: BeliefState,
) -> None:
    pose = Pose2D.from_xy_yaw(
        x=1.2, y=2.3, yaw=0.5, reference_frame=belief_state.world.root
    )

    read_back = belief_state.statement_form.read_statement(
        value_type=Pose2D, statement=stated(pose, belief_state).statement
    )

    assert (type(read_back), float(read_back.x), float(read_back.y)) == (
        Pose2D,
        pytest.approx(1.2),
        pytest.approx(2.3),
    )


def test_the_belief_state_tells_why_a_stated_pose_cannot_be_read(
    belief_state: BeliefState,
) -> None:
    assert (
        belief_state.statement_form.statement_problem(
            value_type=Pose, statement={PoseKey.X: 1.0}
        )
        is PoseProblem.NOT_A_POSE
    )
