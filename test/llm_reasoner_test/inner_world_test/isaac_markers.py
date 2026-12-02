"""
Marks for the tests that start a process of hypothetical worlds.
"""

from __future__ import annotations

import os

import pytest

from llm_reasoner.inner_world.hypothetical_world_process import (
    ProcessEnvironmentVariable,
)

# %% marks
needs_isaac_sim = pytest.mark.skipif(
    not os.environ.get(ProcessEnvironmentVariable.ISAAC_INTERPRETER),
    reason="no Python interpreter that runs Isaac Sim is named",
)
