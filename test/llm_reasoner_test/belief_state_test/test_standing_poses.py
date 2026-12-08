"""
Where the PR2 could stand to reach a thing of the apartment with one arm, as the belief
state offers it, and the tool a model asks for it.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood_spatial_math.spatial_types import Pose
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


# %% the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The belief state over the PR2 in the apartment with its tableware.
    """
    return BeliefState(world=Pr2InApartmentWithTableware().create_world())


@pytest.fixture(scope="module")
def plate(belief_state: BeliefState) -> Plate:
    """
    :return: The plate on the counter of the kitchen island.
    """
    (plate,) = [
        plate
        for plate in belief_state.world.get_semantic_annotations_by_type(Plate)
        if plate.root.name.name == WorldBodyName.PLATE_ON_THE_ISLAND
    ]
    return plate


@pytest.fixture(scope="module")
def left_arm(belief_state: BeliefState) -> PR2LeftArm:
    """
    :return: The left arm of the PR2.
    """
    (robot,) = belief_state.world.get_semantic_annotations_by_type(PR2)
    return robot.left_arm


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


# %% the poses offered
def test_as_many_standing_poses_are_offered_as_the_belief_state_offers(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    poses = belief_state.standing.reaching(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm
    )
    assert len(poses) == belief_state.standing.poses_offered


def test_every_standing_pose_lies_within_the_arms_length_of_what_is_reached(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    poses = belief_state.standing.reaching(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm
    )
    reached = plate.root.global_pose.position.to_np()[:2]
    distances = [np.linalg.norm(pose.position.to_np()[:2] - reached) for pose in poses]
    assert max(distances) <= left_arm.approximate_length()


def test_the_same_standing_poses_are_offered_on_every_asking(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    def offered() -> list[list[float]]:
        return [
            np.asarray(pose.to_np()).tolist()
            for pose in belief_state.standing.reaching(
                target_pose=Pose(reference_frame=plate.root), arm=left_arm
            )
        ]

    assert offered() == offered()


def test_fewer_standing_poses_are_offered_when_fewer_are_asked_for(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    poses = StandingPoses(world=belief_state.world, poses_offered=2).reaching(
        target_pose=Pose(reference_frame=plate.root), arm=left_arm
    )
    assert len(poses) == 2


# %% the tool
def test_the_tool_states_the_standing_poses_for_reaching_a_thing(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    outcome = asked_for_standing_poses(
        belief_state=belief_state, reached=plate, arm=left_arm
    )

    assert [
        stated[GradedValueKey.VALUE]
        for stated in outcome.content[BeliefStateResultKey.STANDING_POSES]
    ] == [
        belief_state.statement_form.state_value(value=pose)
        for pose in belief_state.standing.reaching(
            target_pose=Pose(reference_frame=plate.root), arm=left_arm
        )
    ]


def test_the_tool_grades_a_standing_pose_as_derived_and_says_how_it_was_taken(
    belief_state: BeliefState, plate: Plate, left_arm: PR2LeftArm
) -> None:
    outcome = asked_for_standing_poses(
        belief_state=belief_state, reached=plate, arm=left_arm
    )

    stated = outcome.content[BeliefStateResultKey.STANDING_POSES]
    assert {each[GradedValueKey.GRADE] for each in stated} == {EvidenceGrade.DERIVED}
    assert {each[GradedValueKey.METHOD] for each in stated} == {
        StandingPoseMethod.SAMPLED_AT_THE_REACH_OF_THE_ARM
    }


def test_the_tool_states_the_standing_poses_for_reaching_a_place(
    belief_state: BeliefState, left_arm: PR2LeftArm
) -> None:
    place = Pose.from_xyz_rpy(
        x=4.75, y=4.0, z=0.735, reference_frame=belief_state.world.root
    )

    outcome = asked_for_standing_poses(
        belief_state=belief_state, reached=place, arm=left_arm
    )

    assert [
        stated[GradedValueKey.VALUE]
        for stated in outcome.content[BeliefStateResultKey.STANDING_POSES]
    ] == [
        belief_state.statement_form.state_value(value=pose)
        for pose in belief_state.standing.reaching(target_pose=place, arm=left_arm)
    ]
