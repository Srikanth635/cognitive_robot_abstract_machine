"""
The belief state's checks of the values of one nested description taken together, over
the PR2 in the apartment.
"""

from __future__ import annotations

import pytest
from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import PouringCup

from llm_reasoner.belief_state.description_checks import (
    GraspField,
    GraspFrameCheck,
    GraspProblem,
)
from llm_reasoner.belief_state.subagent import BeliefStateSubAgent
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from ..scripted_client import ScriptedToolClient


# %% the believed world
@pytest.fixture(scope="module")
def belief_state() -> BeliefState:
    """
    :return: The PR2 in the apartment with a bowl and a cup, as the robot believes it.
    """
    return BeliefState(world=Pr2InApartmentWithBowlAndCup().create_world())


@pytest.fixture(scope="module")
def cup(belief_state: BeliefState) -> PouringCup:
    """
    :return: The cup of the believed world.
    """
    (cup,) = belief_state.world.get_semantic_annotations_by_type(PouringCup)
    return cup


# %% the frame of a grasp pose
def test_a_grasp_pose_in_the_graspables_frame_has_no_problem(cup: PouringCup) -> None:
    assert (
        GraspFrameCheck().description_problem(
            described_type=GraspCandidate,
            field_values={
                GraspField.GRASPABLE: cup,
                GraspField.GRASP_POSE: Pose(reference_frame=cup.root),
            },
        )
        is None
    )


def test_a_grasp_pose_in_another_frame_is_a_problem(
    belief_state: BeliefState, cup: PouringCup
) -> None:
    assert (
        GraspFrameCheck().description_problem(
            described_type=GraspCandidate,
            field_values={
                GraspField.GRASPABLE: cup,
                GraspField.GRASP_POSE: Pose(reference_frame=belief_state.world.root),
            },
        )
        is GraspProblem.POSE_NOT_IN_THE_GRASPABLES_FRAME
    )


def test_another_description_is_not_checked(cup: PouringCup) -> None:
    assert (
        GraspFrameCheck().description_problem(
            described_type=Pose, field_values={GraspField.GRASPABLE: cup}
        )
        is None
    )


def test_the_belief_states_subagent_checks_grasp_frames(
    belief_state: BeliefState,
) -> None:
    subagent = BeliefStateSubAgent(
        belief_state=belief_state, client=ScriptedToolClient()
    )
    assert isinstance(subagent.description_check, GraspFrameCheck)
