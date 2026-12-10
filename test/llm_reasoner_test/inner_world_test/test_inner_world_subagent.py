"""
The inner world's sub-agent, over the PR2 in the apartment: the agent it is, the tool an
orchestrator asks it by, and a question answered by a trial, without Isaac Sim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from cramph.data_types import LifeCycleValue
from krrood.patterns.path_enumeration import PathEnumeration
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Bowl
from semantic_digital_twin.world import World

from llm_reasoner.agent import AgentPromptSection, AgentRuleName, ToolResultKey
from llm_reasoner.belief_state.tools import (
    BeliefStateInputKey,
    BeliefStateTool,
    BeliefStateToolFile,
)
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.inner_world.expectations import Comparison, ExpectationKey
from llm_reasoner.inner_world.failure_details import (
    FailureDetail,
    NodeEnding,
    StalledTasks,
)
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.rejections import (
    FixedBeyondTheRequest,
    JudgedTrialsNotRun,
    TrialOfWhatWasNotMeasured,
    TrialRestsOnNoCall,
    TrialsBeyondWorth,
    TrialsLeftUnjudged,
)
from llm_reasoner.inner_world.subagent import (
    InnerWorldAnswerKey,
    InnerWorldQuestionKey,
    InnerWorldQuestionSection,
    InnerWorldRuleName,
    InnerWorldSubAgent,
    InnerWorldSubAgentFile,
)
from llm_reasoner.inner_world.tools import InnerWorldInputKey, InnerWorldToolFile
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.inner_world.trials import TrialResultKey
from llm_reasoner.exceptions import AnswerRepairsExhausted
from llm_reasoner.subagents import SubAgentInputKey, SubAgentName, TriedValues
from llm_reasoner.rejection import Rejection
from llm_reasoner.tools import ToolOutcome, ToolRequest
from llm_reasoner.trial_policy import TrialPolicySection
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from ..prompt_sections import RenderedPrompt
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering as answering_without_judging
from ..test_agent import finding
from .trial_mimics import PreparedReportsTrialRunner


# %% the believed world and a failed drive
@pytest.fixture(scope="module")
def believed_world() -> World:
    """
    :return: The PR2 in the apartment with its objects, created once.
    """
    return Pr2InApartmentWithBowlAndCup().create_world()


@pytest.fixture(scope="module")
def failed_drive() -> ActionRunReport:
    """
    :return: The report of a drive into the counter that made no progress.
    """
    return ActionRunReport(
        failure=FailureDetail(
            failure_type=MotionMadeNoProgress,
            failure_message="the base stopped approaching its goal",
            unfinished_actions=[
                NodeEnding(
                    node_name="NavigateAction_0",
                    life_cycle_state=LifeCycleValue.RUNNING,
                )
            ],
            cause=StalledTasks(task_names=["base_goal_0"]),
        ),
        duration=2.5,
        trajectory=Trajectory(
            times=np.array([0.0]),
            degree_of_freedom_ids=[],
            positions=np.zeros((1, 0)),
        ),
        detected_events=[],
        liquid_flow=None,
    )


def answering(
    *findings: dict, working: tuple[int, ...] = (), failing: tuple[int, ...] = ()
) -> ModelTurn:
    """
    :return: A turn in which the model gives an answer resting on those findings that
        judges those trials to have done what was asked and those not to have.
    """
    turn = answering_without_judging(*findings)
    (request,) = turn.tool_requests
    request.arguments[InnerWorldAnswerKey.TRIALS_JUDGED] = [
        {
            InnerWorldAnswerKey.TRIAL: number,
            InnerWorldAnswerKey.DID_WHAT_WAS_ASKED: number in working,
            InnerWorldAnswerKey.WHY: "what the trial reported",
        }
        for number in (*working, *failing)
    ]
    return turn


def expecting_success() -> dict:
    """
    :return: The expectation that the first action of a trial succeeds, as a model
        states it.
    """
    return {
        ExpectationKey.ACTION: 1,
        ExpectationKey.QUANTITY: TrialResultKey.SUCCEEDED,
        ExpectationKey.COMPARISON: Comparison.EQUALS,
        ExpectationKey.VALUE: True,
    }


def subagent_whose_model_takes(
    believed_world: World, failed_drive: ActionRunReport, *turns: ModelTurn, **settings
) -> InnerWorldSubAgent:
    """
    :return: The sub-agent over the believed world, every trial of which is the failed
        drive, whose model takes those turns.
    """
    return InnerWorldSubAgent(
        belief_state=BeliefState(world=believed_world),
        runner=PreparedReportsTrialRunner(prepared_reports=[failed_drive]),
        client=ScriptedToolClient(turns=list(turns)),
        **settings,
    )


@pytest.fixture
def subagent(
    believed_world: World, failed_drive: ActionRunReport
) -> InnerWorldSubAgent:
    return subagent_whose_model_takes(believed_world, failed_drive)


# %% the agent the sub-agent is
def test_its_tools_are_its_own_then_the_belief_states_it_reads_by(
    subagent: InnerWorldSubAgent,
) -> None:
    assert [tool.definition_file for tool in subagent.tools] == [
        *InnerWorldToolFile,
        BeliefStateToolFile.LIST_KINDS,
        BeliefStateToolFile.LIST_INDIVIDUALS,
        BeliefStateToolFile.DESCRIBE_INDIVIDUAL,
        BeliefStateToolFile.LIST_THINGS_HELD_BY_GRIPPER,
        BeliefStateToolFile.LIST_GRASP_CANDIDATES,
        BeliefStateToolFile.DESCRIBE_GRASP_STRATEGY,
        BeliefStateToolFile.PROPOSE_GRASP,
        BeliefStateToolFile.MEASURE_GRASP,
        BeliefStateToolFile.DESCRIBE_SUPPORT_EDGE,
    ]


def test_the_belief_states_tools_read_the_belief_state_it_holds(
    subagent: InnerWorldSubAgent,
) -> None:
    belief_tools = [
        tool for tool in subagent.tools if isinstance(tool, BeliefStateTool)
    ]
    assert [tool.belief_state for tool in belief_tools] == [
        subagent.belief_state
    ] * len(belief_tools)


def test_its_role_is_the_one_its_file_states(subagent: InnerWorldSubAgent) -> None:
    prompt = RenderedPrompt(text=subagent.conversation.system_prompt)

    assert prompt.bodies(section=AgentPromptSection.ROLE) == [
        InnerWorldSubAgentFile.ROLE.read_text().strip()
    ]


def test_it_answers_by_every_agents_rules_and_then_its_own(
    subagent: InnerWorldSubAgent,
) -> None:
    assert [rule.name for rule in subagent.rules()] == [
        *AgentRuleName,
        *InnerWorldRuleName,
    ]


def test_it_is_told_the_trial_policy(subagent: InnerWorldSubAgent) -> None:
    prompt = RenderedPrompt(text=subagent.conversation.system_prompt)
    assert prompt.bodies(section=TrialPolicySection.TRIAL_POLICY) == [
        subagent.trial_policy.prompt_block().body
    ]


def test_its_role_and_tools_are_not_the_callers_to_give(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    with pytest.raises(TypeError):
        subagent_whose_model_takes(believed_world, failed_drive, role="You guess.")


# %% the tool an orchestrator asks it by
def test_the_subagent_speaks_for_the_inner_world_and_takes_a_question(
    subagent: InnerWorldSubAgent,
) -> None:
    assert (
        subagent.name,
        subagent.definition.name,
        subagent.definition.input_schema["required"],
    ) == (
        SubAgentName.INNER_WORLD,
        InnerWorldSubAgentFile.DEFINITION.stem,
        [SubAgentInputKey.QUESTION, *InnerWorldQuestionKey],
    )


def asked_as_a_tool(subagent: InnerWorldSubAgent, *, fixed: list[str]) -> ToolOutcome:
    """
    :return: What the sub-agent answers when an orchestrator asks it with those
        individuals fixed, for one answer that works.
    """
    return subagent.run(
        arguments={
            SubAgentInputKey.QUESTION: "Can the robot drive to the counter?",
            InnerWorldQuestionKey.FIXED: fixed,
            InnerWorldQuestionKey.ANSWERS_WANTED: 1,
        }
    )


def test_its_model_is_told_what_a_question_fixes_and_wants(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive, answering())
    root_handle = subagent.handles.handle_of(individual=believed_world.root)

    asked_as_a_tool(subagent, fixed=[root_handle])

    (asked, *_) = subagent.conversation.messages
    assert RenderedPrompt(text=asked.text).data(
        section=InnerWorldQuestionSection.ASKED_FOR
    ) == {
        InnerWorldQuestionKey.FIXED: [root_handle],
        InnerWorldQuestionKey.ANSWERS_WANTED: 1,
    }


def test_its_model_is_told_the_trials_a_request_given_a_worth_has_left(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive, answering())
    root_handle = subagent.handles.handle_of(individual=believed_world.root)
    subagent.trials_worth_of_request = 3

    asked_as_a_tool(subagent, fixed=[root_handle])

    (asked, *_) = subagent.conversation.messages
    told = RenderedPrompt(text=asked.text)
    assert told.bodies(section=InnerWorldQuestionSection.QUESTION) == [
        "Can the robot drive to the counter?"
    ]
    assert told.data(section=InnerWorldQuestionSection.ASKED_FOR) == {
        InnerWorldQuestionKey.FIXED: [root_handle],
        InnerWorldQuestionKey.ANSWERS_WANTED: 1,
        InnerWorldAnswerKey.TRIALS_LEFT: 3,
    }


def test_a_question_fixing_a_handle_that_names_nothing_is_refused_unasked(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)

    outcome = asked_as_a_tool(subagent, fixed=["Nothing#1"])

    assert outcome == ToolOutcome.from_exception(
        error=subagent.handles.naming_error(handle="Nothing#1")
    )
    assert subagent.conversation.messages == []


def test_it_names_individuals_as_its_belief_state_does(
    subagent: InnerWorldSubAgent,
) -> None:
    assert subagent.handles is subagent.belief_state.handles


def test_it_answers_about_the_individuals_of_the_believed_world_only(
    subagent: InnerWorldSubAgent, believed_world: World
) -> None:
    other_world = Pr2InApartmentWithBowlAndCup().create_world()

    assert (
        subagent.answers_about(individual=believed_world.root),
        subagent.answers_about(individual=other_world.root),
    ) == (True, False)


# %% a question answered by a trial
def test_a_question_is_answered_from_what_a_trial_reported(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    trying = ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=InnerWorldToolFile.TRY_ACTIONS.stem,
                tool_name=InnerWorldToolFile.TRY_ACTIONS.stem,
                arguments={
                    InnerWorldInputKey.TRIALS: [
                        {
                            InnerWorldInputKey.ACTIONS: [
                                {
                                    InnerWorldInputKey.KIND: NavigateAction.__name__,
                                    InnerWorldInputKey.FIELDS: {
                                        "planar_goal_pose": {"x": 2.6, "y": 2.0}
                                    },
                                }
                            ],
                            InnerWorldInputKey.RESTS_ON: [],
                            InnerWorldInputKey.EXPECTS: [expecting_success()],
                        }
                    ]
                },
            )
        ]
    )
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying,
        answering(finding(MotionMadeNoProgress.__name__, call=1), failing=(1,)),
        max_repairs=0,
    )

    answer = subagent.ask(question="Can the robot drive to x 2.6, y 2.0?")

    (failure,) = answer.findings
    assert failure.value == MotionMadeNoProgress.__name__


def test_the_values_a_trial_tried_can_be_cited(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    goal = {"x": 2.6, "y": 2.0}
    threshold = 0.05
    trying = ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=InnerWorldToolFile.TRY_ACTIONS.stem,
                tool_name=InnerWorldToolFile.TRY_ACTIONS.stem,
                arguments={
                    InnerWorldInputKey.TRIALS: [
                        {
                            InnerWorldInputKey.ACTIONS: [
                                {
                                    InnerWorldInputKey.KIND: NavigateAction.__name__,
                                    InnerWorldInputKey.FIELDS: {
                                        "planar_goal_pose": goal,
                                        "threshold": threshold,
                                    },
                                }
                            ],
                            InnerWorldInputKey.RESTS_ON: [],
                            InnerWorldInputKey.EXPECTS: [expecting_success()],
                        }
                    ]
                },
            )
        ]
    )
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying,
        answering(finding(goal, call=1), finding(threshold, call=1), failing=(1,)),
        max_repairs=0,
    )

    answer = subagent.ask(question="Does a drive to x 2.6, y 2.0 work?")

    assert [cited.value for cited in answer.findings] == [goal, threshold]


def test_a_question_fixing_what_the_request_does_not_fix_is_refused_unasked(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)
    root_handle = subagent.handles.handle_of(individual=believed_world.root)
    subagent.handles_request_fixes = []

    outcome = asked_as_a_tool(subagent, fixed=[root_handle])

    assert outcome == ToolOutcome.from_rejection(
        rejection=FixedBeyondTheRequest(handles=[root_handle], request_fixes=[])
    )
    assert subagent.conversation.messages == []


def test_a_question_fixing_what_the_request_fixes_is_asked(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive, answering())
    root_handle = subagent.handles.handle_of(individual=believed_world.root)
    subagent.handles_request_fixes = [root_handle]

    outcome = asked_as_a_tool(subagent, fixed=[root_handle])

    assert not outcome.is_error


# %% trials checked against the policy before they run
def trying_drives(*, count: int, rests_on: list[int]) -> ModelTurn:
    """
    :return: A turn in which the model asks for that many trials of one drive, each
        resting on those calls.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=InnerWorldToolFile.TRY_ACTIONS.stem,
                tool_name=InnerWorldToolFile.TRY_ACTIONS.stem,
                arguments={
                    InnerWorldInputKey.TRIALS: [
                        {
                            InnerWorldInputKey.ACTIONS: [
                                {
                                    InnerWorldInputKey.KIND: NavigateAction.__name__,
                                    InnerWorldInputKey.FIELDS: {
                                        "planar_goal_pose": {"x": 2.6, "y": 2.0}
                                    },
                                }
                            ],
                            InnerWorldInputKey.RESTS_ON: rests_on,
                            InnerWorldInputKey.EXPECTS: [expecting_success()],
                        }
                    ]
                    * count
                },
            )
        ]
    )


def result_of_the_first_call(subagent: InnerWorldSubAgent) -> dict:
    """
    :return: What the first tool call of the sub-agent's conversation returned.
    """
    (first, *_) = subagent.conversation.tool_calls()
    return first.outcome.content[ToolResultKey.RESULT]


def test_a_trial_resting_on_a_call_never_made_is_refused_before_it_runs(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=1, rests_on=[4]),
        answering(),
    )

    subagent.ask(question="Can the robot drive to x 2.6, y 2.0?")

    assert result_of_the_first_call(subagent) == (
        ToolOutcome.from_rejection(
            rejection=TrialRestsOnNoCall(cited_call=4, calls_made=0)
        ).content
    )
    assert subagent.runner.trials == []


def test_trials_beyond_what_the_request_is_worth_are_refused_before_they_run(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=2, rests_on=[]),
        answering(),
    )
    subagent.trials_worth_of_request = 1

    asked_as_a_tool(subagent, fixed=[])

    assert result_of_the_first_call(subagent) == (
        ToolOutcome.from_rejection(
            rejection=TrialsBeyondWorth(trials_worth=1, trials_run=0, trials_asked=2)
        ).content
    )
    assert subagent.runner.trials == []


def test_trials_within_what_the_request_is_worth_run_and_the_answer_tells_what_is_left(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=2, rests_on=[]),
        answering(failing=(1, 2)),
    )
    subagent.trials_worth_of_request = 3

    outcome = asked_as_a_tool(subagent, fixed=[])

    assert len(subagent.runner.trials) == 2
    assert outcome.content[InnerWorldAnswerKey.TRIALS_LEFT] == 1


def test_the_worth_of_a_request_holds_over_its_questions(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=1, rests_on=[]),
        answering(failing=(1,)),
        trying_drives(count=1, rests_on=[]),
        answering(),
    )
    subagent.trials_worth_of_request = 1

    asked_as_a_tool(subagent, fixed=[])
    asked_as_a_tool(subagent, fixed=[])

    assert len(subagent.runner.trials) == 1


def test_a_request_given_no_worth_has_no_limit_and_tells_none(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=3, rests_on=[]),
        answering(failing=(1, 2, 3)),
    )

    outcome = asked_as_a_tool(subagent, fixed=[])

    assert len(subagent.runner.trials) == 3
    assert InnerWorldAnswerKey.TRIALS_LEFT not in outcome.content


# %% a trial of what can be measured rests on its measure
def call_of(tool_file: PathEnumeration, arguments: dict) -> ModelTurn:
    """
    :return: A turn in which the model calls the tool that file defines.
    """
    return ModelTurn(
        tool_requests=[
            ToolRequest(
                call_id=tool_file.stem, tool_name=tool_file.stem, arguments=arguments
            )
        ]
    )


def trying_a_pick_up(*, grasp: str, arm: str, rests_on: list[int]) -> ModelTurn:
    """
    :return: A turn in which the model asks for one trial of a pick-up by that grasp
        with that arm, resting on those calls.
    """
    return call_of(
        InnerWorldToolFile.TRY_ACTIONS,
        {
            InnerWorldInputKey.TRIALS: [
                {
                    InnerWorldInputKey.ACTIONS: [
                        {
                            InnerWorldInputKey.KIND: PickUpAction.__name__,
                            InnerWorldInputKey.FIELDS: {
                                "grasp_candidate": grasp,
                                "arm": arm,
                            },
                        }
                    ],
                    InnerWorldInputKey.RESTS_ON: rests_on,
                    InnerWorldInputKey.EXPECTS: [expecting_success()],
                }
            ]
        },
    )


@dataclass(kw_only=True)
class GraspOfTheBowl:
    """
    A grasp the belief state keeps of the bowl and an arm of the robot, by the handles a
    sub-agent names them by.
    """

    grasp: str
    """
    The handle of the grasp.
    """

    arm: str
    """
    The handle of the arm.
    """

    @classmethod
    def from_belief_state(cls, *, belief_state: BeliefState) -> GraspOfTheBowl:
        """
        :return: The first grasp of the world's bowl and the world's first arm.
        """
        world = belief_state.world
        (bowl,) = world.get_semantic_annotations_by_type(Bowl)
        (grasp, *_) = belief_state.grasps.grasps_of(graspable=bowl)
        (arm, *_) = world.get_semantic_annotations_by_type(Arm)
        return cls(
            grasp=belief_state.handles.handle_of(individual=grasp),
            arm=belief_state.handles.handle_of(individual=arm),
        )

    def measuring(self) -> ModelTurn:
        """
        :return: A turn in which the model measures the grasp for the arm's gripper.
        """
        return call_of(
            BeliefStateToolFile.MEASURE_GRASP,
            {
                BeliefStateInputKey.HANDLE: self.grasp,
                BeliefStateInputKey.ARM_HANDLE: self.arm,
            },
        )

    def trying(self, *, rests_on: list[int]) -> ModelTurn:
        """
        :return: A turn in which the model tries a pick-up by the grasp with the arm.
        """
        return trying_a_pick_up(grasp=self.grasp, arm=self.arm, rests_on=rests_on)


def test_a_trial_of_a_grasp_never_measured_is_refused_before_it_runs(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)
    tried = GraspOfTheBowl.from_belief_state(belief_state=subagent.belief_state)
    subagent.client.turns.extend([tried.trying(rests_on=[]), answering()])

    subagent.ask(question="Does the pick-up lift the bowl?")

    assert result_of_the_first_call(subagent) == (
        ToolOutcome.from_rejection(
            rejection=TrialOfWhatWasNotMeasured(
                handle=tried.grasp,
                measuring_tool=BeliefStateToolFile.MEASURE_GRASP.stem,
            )
        ).content
    )
    assert subagent.runner.trials == []


def test_a_trial_of_a_grasp_resting_on_its_measure_runs(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)
    tried = GraspOfTheBowl.from_belief_state(belief_state=subagent.belief_state)
    subagent.client.turns.extend(
        [tried.measuring(), tried.trying(rests_on=[1]), answering(failing=(1,))]
    )

    subagent.ask(question="Does the pick-up lift the bowl?")

    assert len(subagent.runner.trials) == 1


def test_a_trial_of_a_grasp_resting_on_an_earlier_trial_of_it_runs(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)
    tried = GraspOfTheBowl.from_belief_state(belief_state=subagent.belief_state)
    subagent.client.turns.extend(
        [
            tried.measuring(),
            tried.trying(rests_on=[1]),
            tried.trying(rests_on=[2]),
            answering(failing=(1, 2)),
        ]
    )

    subagent.ask(question="Does the pick-up lift the bowl?")

    assert len(subagent.runner.trials) == 2


# %% an answer judges the trials run for its question
def refused_answer_after_one_drive(
    believed_world: World, failed_drive: ActionRunReport, answer: ModelTurn
) -> Rejection:
    """
    :return: Why the answer the model gives after trying one drive is refused.
    """
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=1, rests_on=[]),
        answer,
        max_repairs=0,
    )
    with pytest.raises(AnswerRepairsExhausted) as raised:
        subagent.ask(question="Can the robot drive to x 2.6, y 2.0?")
    return raised.value.last_rejection


def test_an_answer_leaving_a_trial_unjudged_is_refused(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    refused = refused_answer_after_one_drive(believed_world, failed_drive, answering())

    assert refused == TrialsLeftUnjudged(trial_numbers=[1])


def test_an_answer_judging_a_trial_never_run_is_refused(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    refused = refused_answer_after_one_drive(
        believed_world, failed_drive, answering(failing=(1, 2))
    )

    assert refused == JudgedTrialsNotRun(trial_numbers=[2])


def test_the_judgements_are_part_of_the_answer_an_orchestrator_reads(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=1, rests_on=[]),
        answering(failing=(1,)),
    )

    answer = subagent.ask(question="Can the robot drive to x 2.6, y 2.0?")

    assert answer.to_statement()[InnerWorldAnswerKey.TRIALS_JUDGED] == [
        {
            InnerWorldAnswerKey.TRIAL: 1,
            InnerWorldAnswerKey.DID_WHAT_WAS_ASKED: False,
            InnerWorldAnswerKey.WHY: "what the trial reported",
        }
    ]


def test_the_values_of_a_judged_trial_are_kept_with_its_judgement(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive)
    tried = GraspOfTheBowl.from_belief_state(belief_state=subagent.belief_state)
    subagent.client.turns.extend(
        [tried.measuring(), tried.trying(rests_on=[1]), answering(failing=(1,))]
    )

    subagent.ask(question="Does the pick-up lift the bowl?")

    handles = subagent.handles
    assert subagent.tried_values() == [
        TriedValues(
            described_type=PickUpAction,
            values_by_attribute={
                "grasp_candidate": handles.individual_of(handle=tried.grasp),
                "arm": handles.individual_of(handle=tried.arm),
            },
            trial_number=1,
            did_what_was_asked=False,
        )
    ]
