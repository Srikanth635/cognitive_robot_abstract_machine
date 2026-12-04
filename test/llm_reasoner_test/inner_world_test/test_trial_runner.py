"""
Trials asked for together are spread over the processes of hypothetical worlds a runner
has, and come back in the order they were asked.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from krrood_spatial_math.spatial_types import Pose2D
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.world import World

from llm_reasoner.inner_world.exceptions import HypotheticalWorldProcessExited
from llm_reasoner.inner_world.isaac_mirror import IsaacMirror
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.trajectories import Trajectory
from llm_reasoner.inner_world.trials import (
    ProcessTrialRunner,
    TrialRequest,
    TriedAction,
)

from .trial_mimics import ProcessAnsweringOnceAllRun, ProcessEndingWhenAskedToAct


# %% what the tests ask for
@pytest.fixture(scope="module")
def succeeded_drive() -> ActionRunReport:
    """
    :return: The report of a drive that succeeded.
    """
    return ActionRunReport(
        failure=None,
        duration=1.0,
        trajectory=Trajectory(
            times=np.array([0.0]),
            degree_of_freedom_ids=[],
            positions=np.zeros((1, 0)),
        ),
        detected_events=[],
        liquid_flow=None,
    )


def drives(*, believed_world: World, count: int) -> list[TrialRequest]:
    """
    :return: As many trials as asked, each a drive to a place of its own.
    """
    return [
        TrialRequest(
            tried_actions=[
                TriedAction(
                    action=NavigateAction(
                        planar_goal_pose=Pose2D.from_xy_yaw(
                            x=1.0 + number,
                            y=2.0,
                            yaw=0.0,
                            reference_frame=believed_world.root,
                        )
                    ),
                    stated_fields={},
                )
            ],
            filling=None,
        )
        for number in range(count)
    ]


def processes_waiting_for_each_other(
    *, count: int, report: ActionRunReport
) -> list[ProcessAnsweringOnceAllRun]:
    """
    :return: As many processes as asked, whose actions end only once all of them run
        one.
    """
    all_running = threading.Barrier(count)
    return [
        ProcessAnsweringOnceAllRun(all_running=all_running, prepared_report=report)
        for _ in range(count)
    ]


# %% spreading trials over processes
def test_trials_asked_for_together_run_at_the_same_time_in_a_process_each(
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
    succeeded_drive: ActionRunReport,
) -> None:
    processes = processes_waiting_for_each_other(count=2, report=succeeded_drive)
    runner = ProcessTrialRunner(
        processes=processes, mirror=mirror, robot=believed_robot
    )

    runner.run_trials(requests=drives(believed_world=believed_world, count=2))

    assert [len(process.spawn_requests) for process in processes] == [1, 1]


def test_trials_come_back_in_the_order_they_were_asked(
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
    succeeded_drive: ActionRunReport,
) -> None:
    requests = drives(believed_world=believed_world, count=2)
    runner = ProcessTrialRunner(
        processes=processes_waiting_for_each_other(count=2, report=succeeded_drive),
        mirror=mirror,
        robot=believed_robot,
    )

    trials = runner.run_trials(requests=requests)

    assert [(trial.number, trial.tried_actions) for trial in trials] == [
        (1, requests[0].tried_actions),
        (2, requests[1].tried_actions),
    ]


def test_a_runner_with_one_process_runs_every_trial_in_it(
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
    succeeded_drive: ActionRunReport,
) -> None:
    (process,) = processes_waiting_for_each_other(count=1, report=succeeded_drive)
    runner = ProcessTrialRunner(
        processes=[process], mirror=mirror, robot=believed_robot
    )

    trials = runner.run_trials(requests=drives(believed_world=believed_world, count=3))

    assert (len(process.spawn_requests), [trial.number for trial in trials]) == (
        3,
        [1, 2, 3],
    )


# %% a process that ends during a trial
def test_a_process_ending_during_a_trial_is_reported_with_other_trials_waiting(
    mirror: IsaacMirror,
    believed_world: World,
    believed_robot: PR2,
    tmp_path: Path,
) -> None:
    runner = ProcessTrialRunner(
        processes=[
            ProcessEndingWhenAskedToAct(
                seconds_until_it_ends=0.2, exit_code=1, log_path=tmp_path
            )
        ],
        mirror=mirror,
        robot=believed_robot,
    )

    with pytest.raises(HypotheticalWorldProcessExited):
        runner.run_trials(requests=drives(believed_world=believed_world, count=2))
