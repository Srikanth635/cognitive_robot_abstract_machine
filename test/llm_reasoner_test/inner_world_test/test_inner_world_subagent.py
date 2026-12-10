"""
The inner world's sub-agent, over the PR2 in the apartment: the agent it is, the tool an
orchestrator asks it by, and a question answered by a trial, without Isaac Sim.
"""

from __future__ import annotations

import numpy as np
import pytest
from coraplex.plans.failures import MotionMadeNoProgress
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from cramph.data_types import LifeCycleValue
from semantic_digital_twin.world import World

from llm_reasoner.agent import AgentPromptSection, AgentRuleName, ToolResultKey
from llm_reasoner.belief_state.tools import BeliefStateTool, BeliefStateToolFile
from llm_reasoner.belief_state.world import BeliefState
from llm_reasoner.clients.conversation import ModelTurn
from llm_reasoner.inner_world.failure_details import (
    FailureDetail,
    NodeEnding,
    StalledTasks,
)
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.rejections import (
    FixedBeyondTheRequest,
    TrialRestsOnNoCall,
    TrialsBeyondWorth,
)
from llm_reasoner.inner_world.subagent import (
    InnerWorldQuestionKey,
    InnerWorldQuestionSection,
    InnerWorldRuleName,
    InnerWorldSubAgent,
    InnerWorldSubAgentFile,
)
from llm_reasoner.inner_world.tools import InnerWorldInputKey, InnerWorldToolFile
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.subagents import SubAgentInputKey, SubAgentName
from llm_reasoner.tools import ToolOutcome, ToolRequest
from llm_reasoner.trial_policy import TrialPolicySection
from llm_reasoner.world_source.pr2_apartment import Pr2InApartmentWithBowlAndCup

from ..prompt_sections import RenderedPrompt
from ..scripted_client import ScriptedToolClient
from ..test_agent import answering, finding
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
        individuals fixed, for one answer that works and as worth three trials.
    """
    return subagent.run(
        arguments={
            SubAgentInputKey.QUESTION: "Can the robot drive to the counter?",
            InnerWorldQuestionKey.FIXED: fixed,
            InnerWorldQuestionKey.ANSWERS_WANTED: 1,
            InnerWorldQuestionKey.TRIALS_WORTH: 3,
        }
    )


def test_its_model_is_told_what_a_question_fixes_wants_and_is_worth(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(believed_world, failed_drive, answering())
    root_handle = subagent.handles.handle_of(individual=believed_world.root)

    asked_as_a_tool(subagent, fixed=[root_handle])

    (asked, *_) = subagent.conversation.messages
    told = RenderedPrompt(text=asked.text)
    assert told.bodies(section=InnerWorldQuestionSection.QUESTION) == [
        "Can the robot drive to the counter?"
    ]
    assert told.data(section=InnerWorldQuestionSection.ASKED_FOR) == {
        InnerWorldQuestionKey.FIXED: [root_handle],
        InnerWorldQuestionKey.ANSWERS_WANTED: 1,
        InnerWorldQuestionKey.TRIALS_WORTH: 3,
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
                            InnerWorldInputKey.EXPECTS: "the drive arrives",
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
        answering(finding(MotionMadeNoProgress.__name__, call=1)),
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
                            InnerWorldInputKey.EXPECTS: "the drive arrives",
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
        answering(finding(goal, call=1), finding(threshold, call=1)),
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
                            InnerWorldInputKey.EXPECTS: "the drive arrives",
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


def test_trials_beyond_what_the_question_is_worth_are_refused_before_they_run(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=2, rests_on=[]),
        answering(),
    )

    subagent.run(
        arguments={
            SubAgentInputKey.QUESTION: "Can the robot drive to x 2.6, y 2.0?",
            InnerWorldQuestionKey.FIXED: [],
            InnerWorldQuestionKey.ANSWERS_WANTED: 1,
            InnerWorldQuestionKey.TRIALS_WORTH: 1,
        }
    )

    assert result_of_the_first_call(subagent) == (
        ToolOutcome.from_rejection(
            rejection=TrialsBeyondWorth(trials_worth=1, trials_run=0, trials_asked=2)
        ).content
    )
    assert subagent.runner.trials == []


def test_trials_within_what_the_question_is_worth_run(
    believed_world: World, failed_drive: ActionRunReport
) -> None:
    subagent = subagent_whose_model_takes(
        believed_world,
        failed_drive,
        trying_drives(count=2, rests_on=[]),
        answering(),
    )

    subagent.run(
        arguments={
            SubAgentInputKey.QUESTION: "Can the robot drive to x 2.6, y 2.0?",
            InnerWorldQuestionKey.FIXED: [],
            InnerWorldQuestionKey.ANSWERS_WANTED: 1,
            InnerWorldQuestionKey.TRIALS_WORTH: 2,
        }
    )

    assert len(subagent.runner.trials) == 2
