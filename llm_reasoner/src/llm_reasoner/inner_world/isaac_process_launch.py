"""
Starts Isaac Sim, headless, and then the server of
:mod:`llm_reasoner.inner_world.hypothetical_world_server`, with this module's command
line.
"""

from __future__ import annotations

import runpy

from physics_simulators.isaac_application import IsaacApplication

from llm_reasoner.inner_world.process_modules import HypotheticalWorldProcessModule

if __name__ == "__main__":
    IsaacApplication(headless=True).start()
    runpy.run_module(HypotheticalWorldProcessModule.SERVER, run_name="__main__")
