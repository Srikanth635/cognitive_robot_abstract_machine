"""
The tools a model tries actions in hypothetical worlds by, over the PR2 in the
apartment.

The tests that run a trial are skipped unless a Python interpreter that runs Isaac Sim
is named.
"""

from __future__ import annotations

import math

import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl, Milk
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactParameters

from llm_reasoner.belief_state.exceptions import HandleNamesOtherKind
from llm_reasoner.belief_state.tools import BeliefStateInputKey, BeliefStateResultKey
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.evidence.graded_values import GradedValueKey
from llm_reasoner.inner_world.action_kinds import ActionKinds, FieldValueForm
from llm_reasoner.inner_world.hypothetical_world_process import (
    HypotheticalWorldProcess,
)
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.rejections import (
    ActionKindNotTriable,
    FillingNotAContainer,
    UnknownActionKind,
    UnknownTrial,
)
from llm_reasoner.inner_world.tools import (
    ContactFrictionKey,
    DescribeActionKind,
    DescribeContactFriction,
    InnerWorldResultKey,
    ListActionKinds,
    ListFieldCandidates,
    ReadTrial,
    TryActions,
)
from llm_reasoner.inner_world.trials import (
    TrialReading,
    TrialResultKey,
    ProcessTrialRunner,
    TrialRunner,
)
from llm_reasoner.inner_world.physics_readiness import PhysicsReadiness
from llm_reasoner.tools import ToolErrorKey

from .isaac_markers import needs_isaac_sim


# %% the believed world and the tools
@pytest.fixture(scope="module")
def belief_state(believed_world: World) -> BeliefState:
    """
    :return: The PR2 in the apartment as the robot believes it.
    """
    return BeliefState(world=believed_world)


@pytest.fixture(scope="module")
def kinds(belief_state: BeliefState) -> ActionKinds:
    """
    :return: Every kind of action, over the believed world.
    """
    return ActionKinds(belief_state=belief_state)


@pytest.fixture(scope="module")
def runner(
    process: HypotheticalWorldProcess, mirror: IsaacMirror, believed_robot: PR2
) -> TrialRunner:
    """
    :return: Runs trials in the process, the PR2 performing the actions.
    """
    return ProcessTrialRunner(processes=[process], mirror=mirror, robot=believed_robot)


@pytest.fixture(scope="module")
def try_actions(
    kinds: ActionKinds, runner: TrialRunner, belief_state: BeliefState
) -> TryActions:
    """
    :return: The tool trying actions.
    """
    return TryActions(
        kinds=kinds, runner=runner, reading=TrialReading(belief_state=belief_state)
    )


@pytest.fixture(scope="module")
def read_trial(runner: TrialRunner, belief_state: BeliefState) -> ReadTrial:
    """
    :return: The tool reading a trial run before.
    """
    return ReadTrial(runner=runner, reading=TrialReading(belief_state=belief_state))


def drive_to(*, x: float, y: float) -> dict:
    """
    :return: A drive to the place in the world's frame, as a model states it.
    """
    return {
        "kind": NavigateAction.__name__,
        "fields": {"planar_goal_pose": {"x": x, "y": y}},
    }


# %% the friction of a contact
def friction_told(belief_state: BeliefState, believed_robot: PR2) -> dict:
    """
    :return: What is told of the contact between the world's bowl and the fingers of
        the robot's left arm.
    """
    (bowl,) = belief_state.world.get_semantic_annotations_by_type(Bowl)
    handles = belief_state.handles
    return (
        DescribeContactFriction(belief_state=belief_state)
        .run(
            arguments={
                BeliefStateInputKey.HANDLE: handles.handle_of(individual=bowl),
                BeliefStateInputKey.ARM_HANDLE: handles.handle_of(
                    individual=believed_robot.left_arm
                ),
            }
        )
        .content[ContactFrictionKey.CONTACT_FRICTION]
    )


def test_surfaces_stating_no_friction_are_told_with_what_a_trial_gives_them(
    belief_state: BeliefState, believed_robot: PR2
) -> None:
    readiness = PhysicsReadiness(world=belief_state.world)

    told = friction_told(belief_state, believed_robot)[GradedValueKey.VALUE]

    assert told[ContactFrictionKey.THING_SURFACES] == [
        {
            ContactFrictionKey.SLIDING_FRICTION: readiness.free_object_sliding_friction,
            ContactFrictionKey.STATED_BY_THE_WORLD: False,
        }
    ]
    assert told[ContactFrictionKey.FINGER_SURFACES] == [
        {
            ContactFrictionKey.SLIDING_FRICTION: readiness.finger_sliding_friction,
            ContactFrictionKey.STATED_BY_THE_WORLD: False,
        }
    ]


def test_a_contact_has_the_larger_friction_and_holds_up_to_the_angle_of_that_tangent(
    belief_state: BeliefState, believed_robot: PR2
) -> None:
    readiness = PhysicsReadiness(world=belief_state.world)
    larger = max(
        readiness.free_object_sliding_friction, readiness.finger_sliding_friction
    )

    told = friction_told(belief_state, believed_robot)[GradedValueKey.VALUE]

    assert told[ContactFrictionKey.SLIDING_FRICTION_OF_CONTACT] == {
        ContactFrictionKey.SMALLEST: larger,
        ContactFrictionKey.LARGEST: larger,
    }
    assert told[ContactFrictionKey.ANGLE_OFF_SQUARE_HELD] == {
        ContactFrictionKey.SMALLEST: math.atan(larger),
        ContactFrictionKey.LARGEST: math.atan(larger),
    }


def test_telling_the_friction_of_a_contact_leaves_the_believed_world_as_it_is(
    belief_state: BeliefState, believed_robot: PR2
) -> None:
    friction_told(belief_state, believed_robot)

    assert not any(
        shape.get_simulator_property_of_type(ContactParameters) is not None
        for body in belief_state.world.bodies_with_collision
        for shape in body.collision.shapes
    )


def test_the_friction_of_a_contact_is_asked_about_a_graspable_thing(
    belief_state: BeliefState, believed_robot: PR2
) -> None:
    handles = belief_state.handles
    arm_handle = handles.handle_of(individual=believed_robot.left_arm)

    outcome = DescribeContactFriction(belief_state=belief_state).run(
        arguments={
            BeliefStateInputKey.HANDLE: arm_handle,
            BeliefStateInputKey.ARM_HANDLE: arm_handle,
        }
    )

    assert outcome.content[ToolErrorKey.ERROR] == HandleNamesOtherKind.__name__


# %% what can be tried
def test_the_kinds_listed_say_whether_they_can_be_tried(kinds: ActionKinds) -> None:
    listed = ListActionKinds(kinds=kinds).run(arguments={}).content

    triable = {
        entry[InnerWorldResultKey.KIND]: entry[InnerWorldResultKey.TRIABLE]
        for entry in listed[InnerWorldResultKey.ACTION_KINDS]
    }
    assert triable == {name: kind.is_triable for name, kind in kinds.by_name.items()}


def test_a_kind_is_described_by_the_form_each_field_is_stated_in(
    kinds: ActionKinds,
) -> None:
    described = (
        DescribeActionKind(kinds=kinds)
        .run(arguments={"kind": NavigateAction.__name__})
        .content
    )

    forms = {
        entry[InnerWorldResultKey.FIELD]: entry[InnerWorldResultKey.FORM]
        for entry in described[InnerWorldResultKey.FIELDS]
    }
    assert forms["planar_goal_pose"] == FieldValueForm.PLANAR_POSE.value


def test_a_kind_that_does_not_exist_is_refused(kinds: ActionKinds) -> None:
    outcome = DescribeActionKind(kinds=kinds).run(arguments={"kind": "FlyAction"})

    assert (outcome.is_error, outcome.content[ToolErrorKey.ERROR]) == (
        True,
        UnknownActionKind.__name__,
    )


def test_the_candidates_of_a_field_are_the_individuals_of_its_type(
    kinds: ActionKinds, belief_state: BeliefState, believed_world: World
) -> None:
    listed = (
        ListFieldCandidates(kinds=kinds, belief_state=belief_state)
        .run(arguments={"kind": MoveManipulatorAction.__name__, "field": "arm"})
        .content
    )

    assert {
        entry[InnerWorldResultKey.HANDLE]
        for entry in listed[InnerWorldResultKey.CANDIDATES]
    } == {
        belief_state.handles.handle_of(individual=arm)
        for arm in believed_world.get_semantic_annotations_by_type(Arm)
    }


def test_a_grasp_is_listed_with_the_thing_it_takes_hold_of(
    kinds: ActionKinds, belief_state: BeliefState, believed_world: World
) -> None:
    listed = (
        ListFieldCandidates(kinds=kinds, belief_state=belief_state)
        .run(arguments={"kind": PickUpAction.__name__, "field": "grasp_candidate"})
        .content
    )

    (milk,) = believed_world.get_semantic_annotations_by_type(Milk)
    milk_grasps = belief_state.grasps.grasps_of(graspable=milk)
    assert [
        entry
        for entry in listed[InnerWorldResultKey.CANDIDATES]
        if entry[BeliefStateResultKey.GRASPABLE]
        == belief_state.handles.handle_of(individual=milk)
    ] == [
        {
            InnerWorldResultKey.HANDLE: belief_state.handles.handle_of(
                individual=grasp
            ),
            InnerWorldResultKey.KIND: GraspCandidate.__name__,
            BeliefStateResultKey.GRASPABLE: belief_state.handles.handle_of(
                individual=milk
            ),
        }
        for grasp in milk_grasps
    ]


# %% trials
@needs_isaac_sim
def test_a_drive_tried_is_reported_as_it_went(try_actions: TryActions) -> None:
    (summary,) = try_actions.run(
        arguments={"trials": [{"actions": [drive_to(x=1.2, y=2.3)]}]}
    ).content[TrialResultKey.TRIALS]

    (driven,) = summary[TrialResultKey.ACTIONS]
    assert (
        driven[TrialResultKey.KIND],
        driven[TrialResultKey.SUCCEEDED],
        summary[TrialResultKey.ACTIONS_NOT_RUN],
    ) == (NavigateAction.__name__, True, [])


@needs_isaac_sim
def test_the_actions_after_one_that_failed_are_not_run(
    try_actions: TryActions,
) -> None:
    (summary,) = try_actions.run(
        arguments={
            "trials": [{"actions": [drive_to(x=2.6, y=2.0), drive_to(x=1.2, y=2.3)]}]
        }
    ).content[TrialResultKey.TRIALS]

    (driven,) = summary[TrialResultKey.ACTIONS]
    assert (
        driven[TrialResultKey.FAILURE][TrialResultKey.KIND],
        summary[TrialResultKey.ACTIONS_NOT_RUN],
    ) == (MotionMadeNoProgress.__name__, [NavigateAction.__name__])


@needs_isaac_sim
def test_trials_asked_for_together_are_reported_in_the_order_asked(
    try_actions: TryActions, runner: TrialRunner
) -> None:
    trials_before = len(runner.trials)

    summaries = try_actions.run(
        arguments={
            "trials": [
                {"actions": [drive_to(x=2.6, y=2.0)]},
                {"actions": [drive_to(x=1.2, y=2.3)]},
            ]
        }
    ).content[TrialResultKey.TRIALS]

    assert [
        (
            summary[TrialResultKey.TRIAL],
            summary[TrialResultKey.ACTIONS][0][TrialResultKey.SUCCEEDED],
        )
        for summary in summaries
    ] == [(trials_before + 1, False), (trials_before + 2, True)]


@needs_isaac_sim
def test_a_trial_read_back_names_the_bodies_of_its_events_by_handle(
    try_actions: TryActions,
    read_trial: ReadTrial,
    runner: TrialRunner,
    belief_state: BeliefState,
) -> None:
    (summary,) = try_actions.run(
        arguments={"trials": [{"actions": [drive_to(x=1.2, y=2.3)]}]}
    ).content[TrialResultKey.TRIALS]
    number = summary[TrialResultKey.TRIAL]

    detail = read_trial.run(arguments={"trial": number}).content

    (driven,) = detail[TrialResultKey.ACTIONS]
    (report,) = runner.trials[number - 1].reports
    assert [
        belief_state.handles.individual_of(handle=event[TrialResultKey.BODY]).id
        for event in driven[TrialResultKey.EVENTS]
    ] == [event.body_id for event in report.detected_events]


@needs_isaac_sim
def test_a_kind_that_cannot_be_tried_is_refused_before_anything_runs(
    try_actions: TryActions, runner: TrialRunner
) -> None:
    trials_before = len(runner.trials)

    outcome = try_actions.run(
        arguments={
            "trials": [{"actions": [{"kind": ParkArmsAction.__name__, "fields": {}}]}]
        }
    )

    assert (outcome.content[ToolErrorKey.ERROR], len(runner.trials)) == (
        ActionKindNotTriable.__name__,
        trials_before,
    )


@needs_isaac_sim
def test_a_filling_of_something_that_is_no_body_is_refused(
    try_actions: TryActions, belief_state: BeliefState, believed_robot: PR2
) -> None:
    outcome = try_actions.run(
        arguments={
            "trials": [
                {
                    "actions": [drive_to(x=1.2, y=2.3)],
                    "filling": {
                        "container": belief_state.handles.handle_of(
                            individual=believed_robot
                        ),
                        "fill_share": 0.5,
                    },
                }
            ]
        }
    )

    assert outcome.content[ToolErrorKey.ERROR] == FillingNotAContainer.__name__


@needs_isaac_sim
def test_a_trial_never_run_is_refused(
    read_trial: ReadTrial, runner: TrialRunner
) -> None:
    outcome = read_trial.run(arguments={"trial": len(runner.trials) + 1})

    assert outcome.content[ToolErrorKey.ERROR] == UnknownTrial.__name__
