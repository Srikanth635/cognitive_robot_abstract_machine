"""
What a pick-up tried in a hypothetical world did to the thing it grasps: recorded while
the action runs, told with the trial and kept with the grasp in the belief state.

No test here starts a process of hypothetical worlds: the trials answer with prepared
reports, and the recording is run on the believed world.
"""

from __future__ import annotations

import numpy as np
import pytest
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.transporting import MoveAndPickUpAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
    NavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
    Pose2D,
)
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.world import World
from typing_extensions import Iterator

from llm_reasoner.belief_state.grasp_outcomes import GraspOutcome, GraspOutcomeKey
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.action_kinds import ActionKinds
from llm_reasoner.inner_world.expectations import (
    Comparison,
    Expectation,
    ExpectationKey,
)
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.rejections import ExpectationOfNoAction
from llm_reasoner.inner_world.run_observations import (
    FreeObjectPlacementRecording,
    GraspOutcomeRecording,
)
from llm_reasoner.inner_world.tools import InnerWorldInputKey, TryActions
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.inner_world.trials import TrialReading, TrialResultKey
from llm_reasoner.tools import ToolOutcome
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from .trial_mimics import PreparedReportsTrialRunner


# %% the believed world, a pick-up of its milk and what trials report
@pytest.fixture
def belief_state(believed_world: World) -> BeliefState:
    """
    :return: The PR2 in the apartment as the robot believes it, with no outcome kept.
    """
    return BeliefState(world=believed_world)


@pytest.fixture
def pick_up(belief_state: BeliefState, believed_robot: PR2) -> PickUpAction:
    """
    :return: A pick-up of the milk by a grasp it offers, with the left arm.
    """
    (milk,) = belief_state.world.get_semantic_annotations_by_type(Milk)
    (grasp, *_) = belief_state.grasps.grasps_of(graspable=milk)
    return PickUpAction(grasp_candidate=grasp, arm=believed_robot.left_arm)


@pytest.fixture
def lifted_and_turned() -> GraspOutcome:
    """
    :return: The outcome of a pick-up that lifted the thing and left it turned in the
        gripper.
    """
    aimed_grasp = np.eye(4)
    held_grasp = np.eye(4)
    held_grasp[:3, 3] = [0.004, 0.0, 0.0]
    world_T_thing_after = np.eye(4)
    world_T_thing_after[2, 3] = 0.1
    return GraspOutcome.from_grasp_held(
        motion_completed=True,
        aimed_grasp=aimed_grasp,
        held_grasp=held_grasp,
        world_T_thing_before=np.eye(4),
        world_T_thing_after=world_T_thing_after,
    )


def report_of_a_run(*, grasp_outcome: GraspOutcome | None) -> ActionRunReport:
    """
    :return: The report of an action that succeeded, with what it did to a thing it
        picked up, if anything.
    """
    return ActionRunReport(
        failure=None,
        duration=4.0,
        trajectory=Trajectory(
            times=np.array([0.0]), degree_of_freedom_ids=[], positions=np.zeros((1, 0))
        ),
        detected_events=[],
        liquid_flow=None,
        grasp_outcome=grasp_outcome,
    )


def tool_answering_with(
    belief_state: BeliefState, report: ActionRunReport
) -> TryActions:
    """
    :return: The tool trying actions, every trial of which answers with the report.
    """
    return TryActions(
        kinds=ActionKinds(belief_state=belief_state),
        runner=PreparedReportsTrialRunner(prepared_reports=[report]),
        reading=TrialReading(belief_state=belief_state),
    )


def stated(belief_state: BeliefState, pick_up: PickUpAction) -> dict:
    """
    :return: One trial of the pick-up, as a model states it.
    """
    handles = belief_state.handles
    return {
        "trials": [
            {
                "actions": [
                    {
                        "kind": PickUpAction.__name__,
                        "fields": {
                            "grasp_candidate": handles.handle_of(
                                individual=pick_up.grasp_candidate
                            ),
                            "arm": handles.handle_of(individual=pick_up.arm),
                        },
                    }
                ]
            }
        ]
    }


# %% the outcome told with a trial and kept with the grasp
def test_a_pick_up_tried_is_told_with_what_it_did_to_the_thing(
    belief_state: BeliefState, pick_up: PickUpAction, lifted_and_turned: GraspOutcome
) -> None:
    tool = tool_answering_with(
        belief_state, report_of_a_run(grasp_outcome=lifted_and_turned)
    )
    (trial,) = tool.run(arguments=stated(belief_state, pick_up)).content[
        TrialResultKey.TRIALS
    ]
    (picked_up,) = trial[TrialResultKey.ACTIONS]
    assert picked_up[TrialResultKey.GRASP_OUTCOME] == lifted_and_turned.to_statement()


def test_what_a_tried_pick_up_did_is_kept_with_its_grasp(
    belief_state: BeliefState, pick_up: PickUpAction, lifted_and_turned: GraspOutcome
) -> None:
    tool = tool_answering_with(
        belief_state, report_of_a_run(grasp_outcome=lifted_and_turned)
    )
    tool.run(arguments=stated(belief_state, pick_up))
    assert belief_state.grasps.outcomes_tried(grasp=pick_up.grasp_candidate) == [
        lifted_and_turned
    ]


def test_a_run_that_picked_nothing_up_is_told_and_kept_without_an_outcome(
    belief_state: BeliefState, pick_up: PickUpAction
) -> None:
    tool = tool_answering_with(belief_state, report_of_a_run(grasp_outcome=None))
    (trial,) = tool.run(arguments=stated(belief_state, pick_up)).content[
        TrialResultKey.TRIALS
    ]
    (picked_up,) = trial[TrialResultKey.ACTIONS]
    assert TrialResultKey.GRASP_OUTCOME not in picked_up
    assert belief_state.grasps.outcomes_tried(grasp=pick_up.grasp_candidate) == []


# %% the pick-up an action holds
def test_a_pick_up_is_the_pick_up_it_holds(pick_up: PickUpAction) -> None:
    assert GraspOutcomeRecording.pick_up_within(action=pick_up) is pick_up


def test_an_action_made_of_a_drive_and_a_pick_up_holds_that_pick_up(
    pick_up: PickUpAction, believed_world: World
) -> None:
    thing_pose = Pose(reference_frame=pick_up.grasp_candidate.graspable.root)
    fetch = MoveAndPickUpAction(
        navigate=NavigateAction(
            planar_goal_pose=Pose2D.from_xy_yaw(
                x=1.0, y=2.0, yaw=0.0, reference_frame=believed_world.root
            )
        ),
        face_and_look_at=FaceAndLookAtAction(
            face_at=FaceAtAction(look_target=thing_pose),
            look_at=LookAtAction(look_target=thing_pose),
        ),
        pick_up=pick_up,
    )
    assert GraspOutcomeRecording.pick_up_within(action=fetch) is pick_up


def test_a_drive_holds_no_pick_up(believed_world: World) -> None:
    drive = NavigateAction(
        planar_goal_pose=Pose2D.from_xy_yaw(
            x=1.0, y=2.0, yaw=0.0, reference_frame=believed_world.root
        )
    )
    assert GraspOutcomeRecording.pick_up_within(action=drive) is None


# %% the outcome recorded while a pick-up runs
@pytest.fixture
def milk_raised_while_recorded(
    pick_up: PickUpAction, believed_world: World
) -> Iterator[GraspOutcomeRecording]:
    """
    :return: A recording of the pick-up during which the milk rose 10 cm and nothing
        else moved; the milk is put back after the test.
    """
    milk = pick_up.grasp_candidate.graspable.root
    standing = milk.parent_connection.origin
    recording = GraspOutcomeRecording(pick_up=pick_up)
    recording.observe_start()
    raised = milk.global_transform.to_np()
    raised[2, 3] += 0.1
    milk.parent_connection.origin = HomogeneousTransformationMatrix(
        raised, reference_frame=believed_world.root
    )
    recording.observe_end(time=4.0)
    yield recording
    milk.parent_connection.origin = standing


def test_a_recorded_pick_up_tells_how_far_the_thing_rose(
    milk_raised_while_recorded: GraspOutcomeRecording,
) -> None:
    outcome = milk_raised_while_recorded.recorded_outcome(motion_completed=True)
    assert outcome.raised_by == pytest.approx(0.1)
    assert outcome.tilted_by == pytest.approx(0.0, abs=1e-9)
    assert outcome.motion_completed is True


def test_a_recorded_pick_up_tells_how_the_thing_sits_in_the_gripper_at_its_end(
    milk_raised_while_recorded: GraspOutcomeRecording, pick_up: PickUpAction
) -> None:
    gripper = pick_up.arm.end_effector
    thing = pick_up.grasp_candidate.graspable.root
    outcome = milk_raised_while_recorded.recorded_outcome(motion_completed=True)
    as_the_gripper_holds_it = GraspOutcome.from_grasp_held(
        motion_completed=True,
        aimed_grasp=pick_up.grasp_candidate.grasp_pose.to_np(),
        held_grasp=gripper.body_T_grasp(
            body=thing, tool_P_grasp=gripper.tool_P_grasp_when_closed
        ).to_np(),
        world_T_thing_before=np.eye(4),
        world_T_thing_after=np.eye(4),
    )
    assert outcome.shift_in_gripper == pytest.approx(
        as_the_gripper_holds_it.shift_in_gripper
    )
    assert outcome.turn_in_gripper == pytest.approx(
        as_the_gripper_holds_it.turn_in_gripper
    )


# %% what was expected of a trial, told with what it reported
def expecting_a_rise(*, action: int, at_least: float) -> dict:
    """
    :return: The expectation that the action of that position raises its thing by at
        least so much, as a model states it.
    """
    return {
        ExpectationKey.ACTION: action,
        ExpectationKey.QUANTITY: Expectation.key_separator.join(
            [TrialResultKey.GRASP_OUTCOME, GraspOutcomeKey.RAISED_BY]
        ),
        ExpectationKey.COMPARISON: Comparison.AT_LEAST,
        ExpectationKey.VALUE: at_least,
    }


def test_a_trial_is_told_with_what_was_expected_of_it_and_whether_it_was_met(
    belief_state: BeliefState, pick_up: PickUpAction, lifted_and_turned: GraspOutcome
) -> None:
    tool = tool_answering_with(
        belief_state, report_of_a_run(grasp_outcome=lifted_and_turned)
    )
    (stated_trial,) = stated(belief_state, pick_up)["trials"]
    expected = [
        expecting_a_rise(action=1, at_least=lifted_and_turned.raised_by / 2),
        expecting_a_rise(action=1, at_least=lifted_and_turned.raised_by * 2),
    ]

    (trial,) = tool.run(
        arguments={"trials": [{**stated_trial, InnerWorldInputKey.EXPECTS: expected}]}
    ).content[TrialResultKey.TRIALS]

    assert trial[TrialResultKey.EXPECTATIONS] == [
        {
            **expectation,
            ExpectationKey.REPORTED: True,
            ExpectationKey.REPORTED_VALUE: lifted_and_turned.raised_by,
            ExpectationKey.MET: met,
        }
        for expectation, met in zip(expected, (True, False))
    ]


def test_an_expectation_of_what_no_action_reported_is_told_as_not_reported(
    belief_state: BeliefState, pick_up: PickUpAction
) -> None:
    tool = tool_answering_with(belief_state, report_of_a_run(grasp_outcome=None))
    (stated_trial,) = stated(belief_state, pick_up)["trials"]
    expected = expecting_a_rise(action=1, at_least=0.05)

    (trial,) = tool.run(
        arguments={"trials": [{**stated_trial, InnerWorldInputKey.EXPECTS: [expected]}]}
    ).content[TrialResultKey.TRIALS]

    assert trial[TrialResultKey.EXPECTATIONS] == [
        {**expected, ExpectationKey.REPORTED: False}
    ]


def test_an_expectation_of_an_action_the_trial_does_not_have_is_refused_before_it_runs(
    belief_state: BeliefState, pick_up: PickUpAction, lifted_and_turned: GraspOutcome
) -> None:
    tool = tool_answering_with(
        belief_state, report_of_a_run(grasp_outcome=lifted_and_turned)
    )
    (stated_trial,) = stated(belief_state, pick_up)["trials"]

    outcome = tool.run(
        arguments={
            "trials": [
                {
                    **stated_trial,
                    InnerWorldInputKey.EXPECTS: [
                        expecting_a_rise(action=2, at_least=0.05)
                    ],
                }
            ]
        }
    )

    assert outcome == ToolOutcome.from_rejection(
        rejection=ExpectationOfNoAction(action_position=2, action_count=1)
    )
    assert tool.runner.trials == []


def test_a_trial_nothing_was_expected_of_is_told_without_expectations(
    belief_state: BeliefState, pick_up: PickUpAction, lifted_and_turned: GraspOutcome
) -> None:
    tool = tool_answering_with(
        belief_state, report_of_a_run(grasp_outcome=lifted_and_turned)
    )

    (trial,) = tool.run(arguments=stated(belief_state, pick_up)).content[
        TrialResultKey.TRIALS
    ]

    assert TrialResultKey.EXPECTATIONS not in trial


# %% where the objects lying free went
def test_an_object_lying_free_is_recorded_where_it_started_and_where_it_ended() -> None:
    world = Pr2InApartmentWithBowlAndCup().create_world()
    (milk,) = world.get_semantic_annotations_by_type(Milk)
    recording = FreeObjectPlacementRecording(bodies=[milk.root])
    world_T_milk = milk.root.global_transform.to_np()
    shifted = world_T_milk.copy()
    shifted[1, 3] += 0.05

    recording.observe_start()
    connection = milk.root.parent_connection
    connection.origin = HomogeneousTransformationMatrix(
        data=shifted, reference_frame=world.root
    )
    recording.observe_end(time=1.0)

    (move,) = recording.recorded_moves()
    assert move.body_id == milk.root.id
    assert move.world_T_body_at_start == pytest.approx(world_T_milk)
    assert move.distance_moved == pytest.approx(0.05)
