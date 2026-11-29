"""
The small worlds and the mirrors the inner world is tested on.
"""

from __future__ import annotations

import pytest
from typing_extensions import Iterator

from llm_reasoner.inner_world.mirror import PhysicsMirror
from llm_reasoner.inner_world.monitors import SituationMonitor

from .box_worlds import BoxOnATable


# %% a box on a table
@pytest.fixture
def box_on_a_table() -> BoxOnATable:
    """
    :return: A box standing on a table, in a world of its own for each test.
    """
    return BoxOnATable.build()


@pytest.fixture
def mirror(box_on_a_table: BoxOnATable) -> Iterator[PhysicsMirror]:
    """
    :return: The mirror of the box on the table, stopped after the test.
    """
    mirror = PhysicsMirror(believed_world=box_on_a_table.world)
    yield mirror
    mirror.stop()


@pytest.fixture
def monitor(box_on_a_table: BoxOnATable) -> SituationMonitor:
    """
    :return: A monitor of the box, in the believed world itself.
    """
    return SituationMonitor(world=box_on_a_table.world, bodies=[box_on_a_table.box])
