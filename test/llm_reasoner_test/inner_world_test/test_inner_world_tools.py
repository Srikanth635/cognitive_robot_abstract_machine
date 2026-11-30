"""
The inner world's tools: the actions a plan may use described, and plans tried round by
round, the PR2 moving its torso below a slab in its way.
"""

from __future__ import annotations

from dataclasses import asdict

import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction
from krrood_compute_resources.memory import BudgetedMemory, HostMemory
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.phase_reading import ProfiledPhaseReader
from llm_reasoner.inner_world.plan_batches import PlanBatch
from llm_reasoner.inner_world.plan_reading import PlanKey, PlanReader
from llm_reasoner.inner_world.tilt_watches import FlowOnsetWatch, UprightWatch
from llm_reasoner.inner_world.tools import (
    DescribeActions,
    InnerWorldInputKey,
    InnerWorldResultKey,
    PlanCannotBeRead,
    ReadPlan,
    ReadRound,
    TooManyPlans,
    TrialRoundsUsedUp,
    TryPlans,
)
from llm_reasoner.resolver.slot_values import SlotValueProblem
from llm_reasoner.tools import ToolErrorKey

from ..development_world.pouring_scene import PouringScene


# %% the tools over the PR2 below the slab
@pytest.fixture
def torso_plan_reader(pr2_world_copy: World) -> PlanReader:
    """
    :return: A reader of plans moving the PR2's torso, in its world of its own.
    """
    return PlanReader(
        action_kinds=[MoveTorsoAction], belief_state=BeliefState(world=pr2_world_copy)
    )


@pytest.fixture
def try_plans(
    torso_plan_reader: PlanReader,
    lone_robot: PR2,
    lone_robot_mirror: PhysicsMirror,
    slab_above_the_lone_robot: Body,
    profiled_phase_reader: ProfiledPhaseReader,
) -> TryPlans:
    """
    :return: The tool trying plans of the PR2 below the slab, two rounds of two plans
        at most.
    """
    return TryPlans(
        plan_reader=torso_plan_reader,
        trial_simulation=PlanBatch(
            mirror=lone_robot_mirror,
            max_workers=2,
            memory=BudgetedMemory(
                memory=HostMemory(), budget_bytes=10 * HostMemory().in_use_bytes()
            ),
        ),
        robot=lone_robot,
        phase_reader=profiled_phase_reader,
        max_rounds=2,
        max_plans_per_round=2,
    )


def torso_plan(*, reason: str, torso_state: TorsoState) -> dict:
    """
    :return: A plan moving the torso to the state, as a model states it.
    """
    return {
        InnerWorldInputKey.REASON: reason,
        InnerWorldInputKey.ACTIONS: [
            {
                PlanKey.ACTION: MoveTorsoAction.__name__,
                PlanKey.PARAMETERS: {"torso_state": torso_state.name},
            }
        ],
    }


@pytest.fixture
def raising_and_lowering() -> list[dict]:
    """
    :return: Raising the torso into the slab and lowering it away, as two plans.
    """
    return [
        torso_plan(reason="reach higher", torso_state=TorsoState.HIGH),
        torso_plan(reason="keep clear of the slab", torso_state=TorsoState.LOW),
    ]


@pytest.fixture
def first_round(try_plans: TryPlans, raising_and_lowering: list[dict]) -> dict:
    """
    :return: What the first round of raising and lowering the torso answers.
    """
    outcome = try_plans.run(arguments={InnerWorldInputKey.PLANS: raising_and_lowering})
    assert not outcome.is_error
    return outcome.content


# %% a round tried
def test_each_plan_of_a_round_is_told_whether_it_succeeded(first_round):
    assert [
        (plan["succeeded"], plan["failed_action_index"], plan["tried_action_count"])
        for plan in first_round["plans"]
    ] == [(False, 0, 1), (True, None, 1)]


def test_a_failed_plan_is_told_with_its_evidence(first_round):
    failed, succeeded = first_round["plans"]

    assert (failed["evidence"]["failure_kind"], succeeded["evidence"]) == (
        MotionMadeNoProgress.__name__,
        None,
    )


def test_a_round_is_told_with_the_plans_as_stated(first_round, raising_and_lowering):
    assert [
        {
            InnerWorldInputKey.REASON: plan["reason"],
            InnerWorldInputKey.ACTIONS: plan["actions"],
        }
        for plan in first_round["plans"]
    ] == raising_and_lowering


def test_a_round_is_told_with_the_rounds_left(first_round, try_plans):
    assert (first_round["trial_round"], first_round["rounds_left"]) == (
        1,
        try_plans.max_rounds - 1,
    )


def test_the_neem_of_every_plan_tried_is_kept(
    first_round, try_plans, raising_and_lowering
):
    assert [
        (trial.trial_round, trial.reason, trial.tried_plan.evidence is None)
        for trial in try_plans.trials
    ] == [
        (1, plan[InnerWorldInputKey.REASON], succeeded)
        for plan, succeeded in zip(raising_and_lowering, [False, True])
    ]


def test_an_action_without_phases_has_none_told(first_round):
    assert [plan["phases"] for plan in first_round["plans"]] == [[], []]


# %% calls refused
def test_a_round_of_more_plans_than_allowed_is_refused(try_plans):
    plans = [
        torso_plan(reason="try", torso_state=state)
        for state in [TorsoState.LOW, TorsoState.MID, TorsoState.HIGH]
    ]

    outcome = try_plans.run(arguments={InnerWorldInputKey.PLANS: plans})

    assert outcome.content == {
        ToolErrorKey.ERROR: TooManyPlans.__name__,
        **TooManyPlans(
            plan_count=len(plans), max_plans_per_round=try_plans.max_plans_per_round
        ).details(),
    }
    assert try_plans.trials == []


def test_a_round_past_the_last_is_refused(
    torso_plan_reader, lone_robot, lone_robot_mirror, profiled_phase_reader
):
    tool = TryPlans(
        plan_reader=torso_plan_reader,
        trial_simulation=PlanBatch(mirror=lone_robot_mirror),
        robot=lone_robot,
        phase_reader=profiled_phase_reader,
        max_rounds=0,
    )

    outcome = tool.run(
        arguments={
            InnerWorldInputKey.PLANS: [
                torso_plan(reason="try", torso_state=TorsoState.LOW)
            ]
        }
    )

    assert outcome.content[ToolErrorKey.ERROR] == TrialRoundsUsedUp.__name__


def test_a_round_with_a_plan_that_cannot_be_read_is_refused(try_plans):
    unreadable = {
        InnerWorldInputKey.REASON: "try",
        InnerWorldInputKey.ACTIONS: [
            {PlanKey.ACTION: "FlyAction", PlanKey.PARAMETERS: {}}
        ],
    }

    outcome = try_plans.run(
        arguments={
            InnerWorldInputKey.PLANS: [
                torso_plan(reason="try", torso_state=TorsoState.LOW),
                unreadable,
            ]
        }
    )

    assert outcome.content[ToolErrorKey.ERROR] == PlanCannotBeRead.__name__
    assert outcome.content["plan_index"] == 1
    assert try_plans.trials == []


def test_a_flow_onset_tilt_of_a_robot_body_is_refused(try_plans, lone_robot):
    handle = try_plans.plan_reader.belief_state.handles.handle_of(
        individual=lone_robot.root
    )

    outcome = try_plans.run(
        arguments={
            InnerWorldInputKey.PLANS: [
                torso_plan(reason="try", torso_state=TorsoState.LOW)
            ],
            InnerWorldInputKey.FLOW_ONSET_TILTS: [
                {InnerWorldInputKey.HANDLE: handle, InnerWorldInputKey.TILT: 0.5}
            ],
        }
    )

    assert outcome.content["reason"] == SlotValueProblem.NOT_A_CANDIDATE


# %% what is watched
def test_every_body_named_is_watched_once_for_leaning(pouring_scene: PouringScene):
    cup, bowl = pouring_scene.cup.root, pouring_scene.bowl.root
    flow_onset = FlowOnsetWatch(body=cup, flow_onset_tilt=0.5)
    read = ReadRound(
        plans=[
            ReadPlan(
                reason="pour",
                stated_actions=[],
                actions=[],
                named_bodies=[[bowl, cup], [cup]],
            )
        ],
        flow_onset_watches=[flow_onset],
    )

    watched = read.watched_bodies()

    assert watched.bodies == [bowl, cup]
    assert watched.tilt_watches == [
        UprightWatch(body=bowl),
        UprightWatch(body=cup),
        flow_onset,
    ]


# %% the actions described
def test_the_actions_are_described_as_the_plan_reader_describes_them(
    pouring_scene: PouringScene,
):
    plan_reader = PlanReader(
        action_kinds=[MoveTorsoAction],
        belief_state=BeliefState(world=pouring_scene.world),
    )

    outcome = DescribeActions(plan_reader=plan_reader).run(arguments={})

    assert outcome.content == {
        InnerWorldResultKey.ACTIONS: [
            asdict(description) for description in plan_reader.describe_actions()
        ]
    }
