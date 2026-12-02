"""
A runner of trials that answers every trial with reports prepared beforehand, for tests
that run no hypothetical world.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.robot_plans.actions.base import Action

from llm_reasoner.inner_world.liquid import LiquidFilling
from llm_reasoner.inner_world.process_messages import ActionRunReport
from llm_reasoner.inner_world.trials import TrialRunner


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

    def run_actions(
        self, *, actions: list[Action], filling: LiquidFilling | None
    ) -> list[ActionRunReport]:
        return self.prepared_reports
