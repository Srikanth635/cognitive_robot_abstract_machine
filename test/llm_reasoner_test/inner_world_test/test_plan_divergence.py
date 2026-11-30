"""
Two tries of one plan compared action by action.
"""

from __future__ import annotations

import numpy as np

from llm_reasoner.inner_world.action_trials import (
    PlanDivergence,
    TriedAction,
    TriedPlan,
)
from llm_reasoner.inner_world.situations import SimulatedRun
from llm_reasoner.neems.trajectories import Trajectory


# %% tries of a plan of two actions
def tried_action(*, end: float) -> TriedAction:
    """
    :return: An action that moved one degree of freedom from zero to the end in two
        ticks.
    """
    return TriedAction(
        run=SimulatedRun(held_situations=[], detected_events=[], duration=0.01),
        evidence=None,
        trajectory=Trajectory(
            times=np.array([0.0, 0.01]),
            degree_of_freedom_names=["torso"],
            positions=np.array([[0.0], [end]]),
        ),
    )


# %% comparing
def test_two_like_tries_of_a_plan_never_part():
    tried = TriedPlan(tried_actions=[tried_action(end=0.1), tried_action(end=0.2)])

    assert tried.first_divergence(other=tried) is None


def test_two_tries_of_a_plan_part_in_the_first_action_whose_trajectories_part():
    tried = TriedPlan(tried_actions=[tried_action(end=0.1), tried_action(end=0.2)])
    other = TriedPlan(tried_actions=[tried_action(end=0.1), tried_action(end=0.3)])

    divergence = tried.first_divergence(other=other)

    assert divergence == PlanDivergence(
        action_index=1,
        divergence=tried.tried_actions[1].trajectory.first_divergence(
            other=other.tried_actions[1].trajectory
        ),
    )
