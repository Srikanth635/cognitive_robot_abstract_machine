"""
Starts Isaac Sim, headless, and then the worker of
:mod:`llm_reasoner.inner_world.isaac_trial_worker`, with this module's command line.
"""

from __future__ import annotations

import runpy

from physics_simulators.isaac_application import IsaacApplication

from llm_reasoner.inner_world.trial_worker_modules import TrialWorkerModule

if __name__ == "__main__":
    IsaacApplication(headless=True).start()
    runpy.run_module(TrialWorkerModule.ISAAC_ONCE_STARTED, run_name="__main__")
