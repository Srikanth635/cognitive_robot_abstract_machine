"""
Plans a model writes, read into the robot's actions: each action named by its kind and
given values for its fields, individuals named by their handles in the pouring scene.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from coraplex.robot_plans.actions.composite.tool_based import PouringAction
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    ParkArmsAction,
)
from semantic_digital_twin.datastructures.definitions import TorsoState

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.plan_reading import (
    MissingActionField,
    PlanarPoseMalformed,
    PlanKey,
    PlanReader,
    UnknownActionField,
    UnknownActionKind,
)
from llm_reasoner.resolver.rejections import SlotValueRejected
from llm_reasoner.resolver.slot_values import SlotValueProblem

from ..development_world.pouring_scene import PouringScene


# %% the reader
@pytest.fixture
def belief_state(pouring_scene: PouringScene) -> BeliefState:
    """
    :return: The pouring scene as the robot believes it.
    """
    return BeliefState(world=pouring_scene.world)


@pytest.fixture
def plan_reader(belief_state: BeliefState) -> PlanReader:
    """
    :return: A reader of plans made of moving the torso, parking the arms, driving and
        pouring.
    """
    return PlanReader(
        action_kinds=[MoveTorsoAction, ParkArmsAction, NavigateAction, PouringAction],
        belief_state=belief_state,
    )


def stated(action_kind: type, **parameters) -> dict:
    """
    :return: An action of the kind as a model states it in a plan.
    """
    return {PlanKey.ACTION: action_kind.__name__, PlanKey.PARAMETERS: parameters}


def default_of(action_kind: type, field_name: str) -> object:
    """
    :return: The default the action kind declares for the field.
    """
    (declared,) = [
        declared
        for declared in dataclasses.fields(action_kind)
        if declared.name == field_name
    ]
    return declared.default


@pytest.fixture
def pouring_stated(pouring_scene: PouringScene, belief_state: BeliefState) -> dict:
    """
    :return: Pouring the cup into the bowl with the right arm, tilted by 1.2 rad, as a
        model states it.
    """
    handles = belief_state.handles
    return stated(
        PouringAction,
        arm=handles.handle_of(individual=pouring_scene.robot.right_arm),
        target_container=handles.handle_of(individual=pouring_scene.bowl.root),
        source_container=handles.handle_of(individual=pouring_scene.cup),
        tilt_angle=1.2,
    )


# %% plans read
def test_an_action_is_read_with_the_individuals_its_handles_name(
    plan_reader, pouring_stated, pouring_scene
):
    (pouring,) = plan_reader.read_actions(stated_actions=[pouring_stated])

    assert (
        pouring.arm,
        pouring.target_container,
        pouring.source_container,
        pouring.tilt_angle,
    ) == (
        pouring_scene.robot.right_arm,
        pouring_scene.bowl.root,
        pouring_scene.cup,
        1.2,
    )


def test_a_field_not_given_keeps_its_default(plan_reader, pouring_stated):
    (pouring,) = plan_reader.read_actions(stated_actions=[pouring_stated])

    assert pouring.pour_height == default_of(PouringAction, "pour_height")


def test_the_actions_of_a_plan_are_read_in_order(plan_reader, pouring_scene):
    actions = plan_reader.read_actions(
        stated_actions=[
            stated(MoveTorsoAction, torso_state=TorsoState.HIGH.name),
            stated(NavigateAction, planar_goal_pose={"x": 1.7, "y": 2.6, "yaw": 0.5}),
        ]
    )

    torso, navigation = actions
    assert torso.torso_state is TorsoState.HIGH
    assert np.asarray(navigation.planar_goal_pose.to_np()).ravel() == pytest.approx(
        [1.7, 2.6, 0.5]
    )
    assert navigation.planar_goal_pose.reference_frame is pouring_scene.world.root


def test_a_list_of_individuals_is_read_from_their_handles(
    plan_reader, pouring_scene, belief_state
):
    arms = [pouring_scene.robot.left_arm, pouring_scene.robot.right_arm]

    (parking,) = plan_reader.read_actions(
        stated_actions=[
            stated(
                ParkArmsAction,
                arms=[belief_state.handles.handle_of(individual=arm) for arm in arms],
            )
        ]
    )

    assert parking.arms == arms


def test_an_optional_field_may_be_given_nothing(plan_reader, pouring_stated):
    pouring_stated[PlanKey.PARAMETERS]["pour_side"] = None

    (pouring,) = plan_reader.read_actions(stated_actions=[pouring_stated])

    assert pouring.pour_side is None


# %% plans refused
def test_an_action_of_an_unknown_kind_is_refused(plan_reader):
    refused = plan_reader.read_actions(stated_actions=[stated(dict)])

    assert refused == UnknownActionKind(
        action_index=0,
        action=dict.__name__,
        known_actions=[kind.__name__ for kind in plan_reader.action_kinds],
    )


def test_a_field_the_action_does_not_have_is_refused(plan_reader):
    refused = plan_reader.read_actions(
        stated_actions=[
            stated(MoveTorsoAction, torso_state=TorsoState.HIGH.name, speed=1.0)
        ]
    )

    assert isinstance(refused, UnknownActionField)
    assert (refused.action_index, refused.field_name) == (0, "speed")


def test_an_action_missing_a_field_without_default_is_refused(plan_reader):
    refused = plan_reader.read_actions(
        stated_actions=[
            stated(MoveTorsoAction, torso_state=TorsoState.HIGH.name),
            stated(MoveTorsoAction),
        ]
    )

    assert refused == MissingActionField(
        action_index=1, action=MoveTorsoAction.__name__, field_name="torso_state"
    )


def test_a_value_of_another_type_is_refused(plan_reader, pouring_stated):
    pouring_stated[PlanKey.PARAMETERS]["tilt_angle"] = "steep"

    refused = plan_reader.read_actions(stated_actions=[pouring_stated])

    assert isinstance(refused, SlotValueRejected)
    assert refused.reason == SlotValueProblem.NOT_OF_THE_SLOTS_TYPE


def test_a_handle_of_an_individual_of_another_kind_is_refused(
    plan_reader, pouring_stated, pouring_scene, belief_state
):
    pouring_stated[PlanKey.PARAMETERS]["source_container"] = (
        belief_state.handles.handle_of(individual=pouring_scene.counter)
    )

    refused = plan_reader.read_actions(stated_actions=[pouring_stated])

    assert isinstance(refused, SlotValueRejected)
    assert refused.reason == SlotValueProblem.NOT_A_CANDIDATE


def test_a_planar_pose_without_its_yaw_is_refused(plan_reader):
    refused = plan_reader.read_actions(
        stated_actions=[stated(NavigateAction, planar_goal_pose={"x": 1.7, "y": 2.6})]
    )

    assert isinstance(refused, PlanarPoseMalformed)
