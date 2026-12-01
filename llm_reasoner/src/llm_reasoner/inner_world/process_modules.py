"""
The modules the process of hypothetical worlds runs, named without importing them, since
nothing of Isaac Sim may be imported before Isaac Sim runs.
"""

from __future__ import annotations

from enum import StrEnum


# %% the modules
class HypotheticalWorldProcessModule(StrEnum):
    """
    The modules run as the process of hypothetical worlds, by their import paths.
    """

    LAUNCH = "llm_reasoner.inner_world.isaac_process_launch"
    """
    Starts Isaac Sim and then the server.
    """

    SERVER = "llm_reasoner.inner_world.hypothetical_world_server"
    """
    Serves the reasoner's requests, where Isaac Sim already runs.
    """
