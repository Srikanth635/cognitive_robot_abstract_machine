"""
The modules a worker process trying plans runs, named without importing them, since a
worker under Isaac Sim may import nothing of a simulator before Isaac Sim runs.
"""

from __future__ import annotations

from enum import StrEnum


# %% the workers
class TrialWorkerModule(StrEnum):
    """
    The modules run as a worker process trying plans, by their import paths.
    """

    MUJOCO = "llm_reasoner.inner_world.trial_worker"
    """
    A worker trying plans in MuJoCo.
    """

    ISAAC = "llm_reasoner.inner_world.isaac_trial_worker_launch"
    """
    A worker trying plans under Isaac Sim, started once Isaac Sim runs.
    """

    ISAAC_ONCE_STARTED = "llm_reasoner.inner_world.isaac_trial_worker"
    """
    The worker trying plans under Isaac Sim, run where Isaac Sim already runs.
    """
