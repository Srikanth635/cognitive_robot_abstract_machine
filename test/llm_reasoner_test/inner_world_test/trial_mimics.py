"""
A runner of trials and processes of hypothetical worlds that answer with reports
prepared beforehand, for tests that run no hypothetical world.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from coraplex.robot_plans.actions.base import Action
from semantic_digital_twin.robots.robot_parts import AbstractRobot

from llm_reasoner.inner_world.process_messages import (
    ActionRunReport,
    SpawnHypotheticalWorld,
)
from llm_reasoner.inner_world.trials import TrialRequest, TrialRunner


# %% prepared reports
@dataclass(kw_only=True)
class PreparedReportsTrialRunner(TrialRunner):
    """
    Answers every trial with the same reports, whatever its actions.
    """

    prepared_reports: list[ActionRunReport]
    """
    The reports every trial answers with.
    """

    def run_requests(
        self, *, requests: list[TrialRequest]
    ) -> list[list[ActionRunReport]]:
        return [self.prepared_reports for _ in requests]


# %% processes that wait for each other
@dataclass(kw_only=True)
class ProcessAnsweringOnceAllRun:
    """
    A process of hypothetical worlds whose action ends only once every process sharing
    its barrier is running one, so that actions run one after another never end.
    """

    all_running: threading.Barrier
    """
    Where the processes that are to run at the same time wait for each other.
    """

    prepared_report: ActionRunReport
    """
    The report every action answers with.
    """

    spawn_requests: list[SpawnHypotheticalWorld] = field(default_factory=list)
    """
    The hypothetical worlds asked of the process, in the order asked.
    """

    def spawn_requested_world(self, *, request: SpawnHypotheticalWorld) -> None:
        """
        :param request: The hypothetical world asked for.
        """
        self.spawn_requests.append(request)

    def run_action(self, *, robot: AbstractRobot, action: Action) -> ActionRunReport:
        """
        :return: :attr:`prepared_report`, once every process of the barrier runs.
        """
        self.all_running.wait(timeout=10)
        return self.prepared_report
