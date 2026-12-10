"""
Actions of coraplex built from the values a model states for their fields, in the PR2's
apartment as the robot believes it, without Isaac Sim.
"""

from __future__ import annotations

import dataclasses
import math

import pytest
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.grasp_kinds import GraspParameter
from llm_reasoner.belief_state.poses import PoseProblem
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.action_kinds import (
    ActionKinds,
    FieldValueForm,
)
from llm_reasoner.inner_world.rejections import (
    MissingActionFields,
    UnknownActionFields,
)
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import SlotValueProblem
from llm_reasoner.world_source.pr2_apartment import (
    ApartmentWithBowlAndCup,
    Pr2InApartmentWithBowlAndCup,
)


# %% the believed world
@pytest.fixture(scope="module")
def apartment() -> ApartmentWithBowlAndCup:
    """
    :return: The source of the apartment with its objects, with its defaults.
    """
    return ApartmentWithBowlAndCup()


@pytest.fixture(scope="module")
def belief_state(apartment: ApartmentWithBowlAndCup) -> BeliefState:
    """
    :return: The PR2 in the apartment as the robot believes it, created once.
    """
    return BeliefState(
        world=Pr2InApartmentWithBowlAndCup(apartment=apartment).create_world()
    )


@pytest.fixture(scope="module")
def kinds(belief_state: BeliefState) -> ActionKinds:
    """
    :return: Every kind of action, over the believed world.
    """
    return ActionKinds(belief_state=belief_state)


@pytest.fixture(scope="module")
def cup(belief_state: BeliefState, apartment: ApartmentWithBowlAndCup) -> Body:
    """
    :return: The cup's body.
    """
    return belief_state.world.get_body_by_name(apartment.cup.body_name)


@pytest.fixture(scope="module")
def left_arm_handle(belief_state: BeliefState) -> str:
    """
    :return: The handle of the first arm of the PR2.
    """
    arm = belief_state.world.get_semantic_annotations_by_type(Arm)[0]
    return belief_state.handles.handle_of(individual=arm)


# %% which kinds can be tried
def test_driving_can_be_tried_by_a_pose_on_the_floor(kinds: ActionKinds) -> None:
    drive = kinds.by_name[NavigateAction.__name__]

    forms = {
        field_of_kind.slot.attribute_name: field_of_kind.form
        for field_of_kind in drive.fields
    }
    assert (drive.is_triable, forms["planar_goal_pose"]) == (
        True,
        FieldValueForm.PLANAR_POSE,
    )


def test_picking_up_can_be_tried_by_the_handle_of_a_grasp(kinds: ActionKinds) -> None:
    picking_up = kinds.by_name[PickUpAction.__name__]

    forms = {
        field_of_kind.slot.attribute_name: field_of_kind.form
        for field_of_kind in picking_up.fields
    }
    assert (picking_up.is_triable, forms["grasp_candidate"]) == (
        True,
        FieldValueForm.INDIVIDUAL,
    )


def test_the_grasps_a_pick_up_takes_are_those_the_belief_state_keeps(
    kinds: ActionKinds, belief_state: BeliefState
) -> None:
    (grasp_field,) = [
        field_of_kind
        for field_of_kind in kinds.by_name[PickUpAction.__name__].fields
        if field_of_kind.slot.attribute_name == "grasp_candidate"
    ]

    kept = [
        grasp
        for graspable in belief_state.world.get_semantic_annotations_by_type(
            IsGraspable
        )
        for grasp in belief_state.grasps.grasps_of(graspable=graspable)
    ]
    assert [id(grasp) for grasp in grasp_field.slot.candidates] == [
        id(grasp) for grasp in kept
    ]


# %% building an action
def test_a_drive_stated_in_the_world_frame_is_built_with_its_goal(
    kinds: ActionKinds, belief_state: BeliefState
) -> None:
    drive = kinds.by_name[NavigateAction.__name__].action_from_values(
        stated={"planar_goal_pose": {"x": 2.6, "y": 2.0, "yaw": 0.5}}
    )

    goal = drive.planar_goal_pose
    assert (float(goal.x), float(goal.y), float(goal.yaw)) == pytest.approx(
        (2.6, 2.0, 0.5)
    )
    assert goal.reference_frame is belief_state.world.root


def test_a_pose_is_given_in_the_frame_of_the_body_its_handle_names(
    kinds: ActionKinds, belief_state: BeliefState, cup: Body
) -> None:
    frame = belief_state.handles.handle_of(individual=cup)

    drive = kinds.by_name[NavigateAction.__name__].action_from_values(
        stated={"planar_goal_pose": {"frame": frame, "x": -0.6, "y": 0.0}}
    )

    assert drive.planar_goal_pose.reference_frame is cup


def test_a_field_left_out_keeps_the_default_its_kind_declares(
    kinds: ActionKinds,
) -> None:
    drive = kinds.by_name[NavigateAction.__name__].action_from_values(
        stated={"planar_goal_pose": {"x": 2.6, "y": 2.0}}
    )

    (threshold,) = [
        declared
        for declared in dataclasses.fields(NavigateAction)
        if declared.name == "threshold"
    ]
    assert drive.threshold == threshold.default


def test_a_member_of_an_enumeration_is_given_by_its_name(kinds: ActionKinds) -> None:
    lifting = kinds.by_name[MoveTorsoAction.__name__].action_from_values(
        stated={"torso_state": TorsoState.HIGH.name}
    )

    assert lifting.torso_state is TorsoState.HIGH


def test_an_individual_is_given_by_its_handle(
    kinds: ActionKinds, belief_state: BeliefState, left_arm_handle: str
) -> None:
    moving = kinds.by_name["MoveManipulatorAction"].action_from_values(
        stated={
            "arm": left_arm_handle,
            "goal_pose": {"x": 2.0, "y": 2.0, "z": 1.0},
        }
    )

    assert moving.arm is belief_state.handles.individual_of(handle=left_arm_handle)


def test_a_grasp_is_given_by_its_handle(
    kinds: ActionKinds, belief_state: BeliefState, left_arm_handle: str
) -> None:
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    grasp = belief_state.grasps.grasps_of(graspable=milk)[0]

    picking_up = kinds.by_name[PickUpAction.__name__].action_from_values(
        stated={
            "grasp_candidate": belief_state.handles.handle_of(individual=grasp),
            "arm": left_arm_handle,
        }
    )

    assert picking_up.grasp_candidate is grasp


def test_a_grasp_proposed_after_the_kinds_were_read_is_given_by_its_handle(
    apartment: ApartmentWithBowlAndCup,
) -> None:
    belief_state = BeliefState(
        world=Pr2InApartmentWithBowlAndCup(apartment=apartment).create_world()
    )
    pick_up_kind = ActionKinds(belief_state=belief_state).by_name[PickUpAction.__name__]
    (arm, *_) = belief_state.world.get_semantic_annotations_by_type(Arm)
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    fields_read_before = len(pick_up_kind.fields)

    proposed = belief_state.proposals.propose_grasp(
        graspable=milk,
        parameter_values={
            GraspParameter.YAW: 0.0,
            GraspParameter.HEIGHT: 0.5,
            GraspParameter.DEPTH: 0.01,
            GraspParameter.PITCH: math.pi / 2,
            GraspParameter.ROLL: 0.0,
        },
    )
    picking_up = pick_up_kind.action_from_values(
        stated={
            "grasp_candidate": belief_state.handles.handle_of(individual=proposed),
            "arm": belief_state.handles.handle_of(individual=arm),
        }
    )

    assert len(pick_up_kind.fields) == fields_read_before
    assert picking_up.grasp_candidate is proposed


# %% refusing an action
def test_a_required_field_left_out_is_refused(kinds: ActionKinds) -> None:
    refused = kinds.by_name[NavigateAction.__name__].action_from_values(stated={})

    assert refused == MissingActionFields(
        kind_name=NavigateAction.__name__, field_names=["planar_goal_pose"]
    )


def test_a_value_for_a_field_the_kind_lacks_is_refused(kinds: ActionKinds) -> None:
    refused = kinds.by_name[NavigateAction.__name__].action_from_values(
        stated={"planar_goal_pose": {"x": 2.6, "y": 2.0}, "speed": 1.0}
    )

    assert isinstance(refused, UnknownActionFields)
    assert refused.field_names == ["speed"]


def test_a_pose_without_its_height_is_refused(
    kinds: ActionKinds, left_arm_handle: str
) -> None:
    refused = kinds.by_name["MoveManipulatorAction"].action_from_values(
        stated={"arm": left_arm_handle, "goal_pose": {"x": 2.0, "y": 2.0}}
    )

    assert isinstance(refused, SlotValueRejected)
    assert refused.reason == PoseProblem.NOT_A_POSE


def test_a_pose_in_the_frame_of_something_that_is_no_body_is_refused(
    kinds: ActionKinds, left_arm_handle: str
) -> None:
    refused = kinds.by_name[NavigateAction.__name__].action_from_values(
        stated={"planar_goal_pose": {"frame": left_arm_handle, "x": 2.6, "y": 2.0}}
    )

    assert isinstance(refused, SlotValueRejected)
    assert refused.reason == PoseProblem.FRAME_NAMES_NO_BODY


def test_an_individual_of_another_type_is_refused(
    kinds: ActionKinds, belief_state: BeliefState, cup: Body
) -> None:
    refused = kinds.by_name["MoveManipulatorAction"].action_from_values(
        stated={
            "arm": belief_state.handles.handle_of(individual=cup),
            "goal_pose": {"x": 2.0, "y": 2.0, "z": 1.0},
        }
    )

    assert isinstance(refused, SlotValueRejected)
    assert refused.reason == SlotValueProblem.NOT_A_CANDIDATE
