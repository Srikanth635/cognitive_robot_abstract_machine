"""
What a pick-up tried by a grasp did to the thing: how far it rose, how it tilted, and
how it sits in the gripper against what the grasp aimed at; and how the belief state
keeps that with the grasp.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk

from llm_reasoner.belief_state.grasp_outcomes import (
    GraspAxis,
    GraspOutcome,
    GraspOutcomeKey,
    GraspOutcomeMethod,
)
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateResultKey,
    ListGraspCandidates,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.graded_values import GradedValue, ValueSetup
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup


# %% poses of a thing and of the grasp a gripper has on it
def moved(
    *,
    translation: list[float] | None = None,
    rotation_vector: list[float] | None = None,
) -> np.ndarray:
    """
    :return: The transform that turns by the rotation vector and then shifts by the
        translation.
    """
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(
        rotation_vector or [0.0, 0.0, 0.0]
    ).as_matrix()
    transform[:3, 3] = translation or [0.0, 0.0, 0.0]
    return transform


@pytest.fixture
def aimed_grasp() -> np.ndarray:
    """
    :return: A grasp aimed at a spot of a thing, in the thing's frame: approaching along
        the thing's x axis and closing along its y axis.
    """
    return moved(translation=[0.05, 0.0, 0.02])


def outcome_of(
    *,
    aimed_grasp: np.ndarray,
    thing_moved_in_gripper: np.ndarray,
    world_T_thing_after: np.ndarray,
) -> GraspOutcome:
    """
    :return: The outcome of a pick-up after which the thing lies where the transform
        says, moved in the gripper by the motion given in the axes of the grasp.
    """
    return GraspOutcome.from_grasp_held(
        motion_completed=True,
        aimed_grasp=aimed_grasp,
        held_grasp=aimed_grasp @ np.linalg.inv(thing_moved_in_gripper),
        world_T_thing_before=np.eye(4),
        world_T_thing_after=world_T_thing_after,
    )


# %% the outcome of a pick-up
def test_a_thing_held_as_the_grasp_aimed_and_lifted_only_rose(
    aimed_grasp: np.ndarray,
) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=np.eye(4),
        world_T_thing_after=moved(translation=[0.0, 0.0, 0.1]),
    )
    assert outcome.raised_by == pytest.approx(0.1)
    assert outcome.tilted_by == pytest.approx(0.0, abs=1e-9)
    assert list(outcome.shift_in_gripper.values()) == pytest.approx([0.0] * 3, abs=1e-9)
    assert list(outcome.turn_in_gripper.values()) == pytest.approx([0.0] * 3, abs=1e-9)


def test_a_thing_that_slid_out_of_the_gripper_is_shifted_along_the_approach(
    aimed_grasp: np.ndarray,
) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=moved(translation=[0.005, 0.0, 0.0]),
        world_T_thing_after=np.eye(4),
    )
    assert outcome.shift_in_gripper == pytest.approx(
        {GraspAxis.APPROACH: 0.005, GraspAxis.CLOSING: 0.0, GraspAxis.LATERAL: 0.0},
        abs=1e-9,
    )


def test_a_thing_that_turned_in_the_gripper_is_turned_about_the_axis_it_turned_about(
    aimed_grasp: np.ndarray,
) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=moved(rotation_vector=[0.0, 0.0, 0.24]),
        world_T_thing_after=np.eye(4),
    )
    assert outcome.turn_in_gripper == pytest.approx(
        {GraspAxis.APPROACH: 0.0, GraspAxis.CLOSING: 0.0, GraspAxis.LATERAL: 0.24},
        abs=1e-9,
    )


def test_a_thing_ending_tipped_over_is_tilted_by_the_angle_it_tipped(
    aimed_grasp: np.ndarray,
) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=np.eye(4),
        world_T_thing_after=moved(rotation_vector=[0.0, 0.3, 0.0]),
    )
    assert outcome.tilted_by == pytest.approx(0.3)


def test_a_thing_turned_about_its_upright_axis_is_not_tilted(
    aimed_grasp: np.ndarray,
) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=np.eye(4),
        world_T_thing_after=moved(rotation_vector=[0.0, 0.0, 1.0]),
    )
    assert outcome.tilted_by == pytest.approx(0.0, abs=1e-9)


def test_an_outcome_is_told_by_its_measures(aimed_grasp: np.ndarray) -> None:
    outcome = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=moved(translation=[0.005, 0.0, 0.0]),
        world_T_thing_after=moved(translation=[0.0, 0.0, 0.1]),
    )
    assert outcome.to_statement() == {
        GraspOutcomeKey.MOTION_COMPLETED: outcome.motion_completed,
        GraspOutcomeKey.RAISED_BY: outcome.raised_by,
        GraspOutcomeKey.TILTED_BY: outcome.tilted_by,
        GraspOutcomeKey.SHIFT_IN_GRIPPER: outcome.shift_in_gripper,
        GraspOutcomeKey.TURN_IN_GRIPPER: outcome.turn_in_gripper,
    }


# %% outcomes kept with a grasp
@pytest.fixture
def belief_state() -> BeliefState:
    """
    :return: A belief state over the PR2 in the apartment with the milk, in which no
        outcome was kept yet.
    """
    return BeliefState(world=Pr2InApartmentWithBowlAndCup().create_world())


@pytest.fixture
def lifted(aimed_grasp: np.ndarray) -> GraspOutcome:
    """
    :return: The outcome of a pick-up that lifted the thing as the grasp aimed.
    """
    return outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=np.eye(4),
        world_T_thing_after=moved(translation=[0.0, 0.0, 0.1]),
    )


def test_the_outcomes_of_a_grasp_are_kept_in_the_order_they_were_tried(
    belief_state: BeliefState, lifted: GraspOutcome, aimed_grasp: np.ndarray
) -> None:
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    (grasp, other, *_) = belief_state.grasps.grasps_of(graspable=milk)
    slid = outcome_of(
        aimed_grasp=aimed_grasp,
        thing_moved_in_gripper=moved(translation=[0.005, 0.0, 0.0]),
        world_T_thing_after=np.eye(4),
    )
    belief_state.grasps.keep_outcome(grasp=grasp, outcome=slid)
    belief_state.grasps.keep_outcome(grasp=grasp, outcome=lifted)
    assert belief_state.grasps.outcomes_tried(grasp=grasp) == [slid, lifted]
    assert belief_state.grasps.outcomes_tried(grasp=other) == []


def test_a_grasp_tried_is_listed_with_what_its_pick_ups_did(
    belief_state: BeliefState, lifted: GraspOutcome
) -> None:
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    (grasp, *_) = belief_state.grasps.grasps_of(graspable=milk)
    belief_state.grasps.keep_outcome(grasp=grasp, outcome=lifted)

    (tried, untried, *_) = (
        ListGraspCandidates(belief_state=belief_state)
        .run(
            arguments={
                BeliefStateInputKey.HANDLE: belief_state.handles.handle_of(
                    individual=milk
                )
            }
        )
        .content[BeliefStateResultKey.GRASPS]
    )

    assert (
        tried[BeliefStateResultKey.OUTCOMES_TRIED]
        == GradedValue(
            value=[lifted.to_statement()],
            grade=EvidenceGrade.MEASURED,
            setup=ValueSetup(method=GraspOutcomeMethod.PICK_UP_TRIED_IN_SIMULATION),
        ).to_statement()
    )
    assert BeliefStateResultKey.OUTCOMES_TRIED not in untried
