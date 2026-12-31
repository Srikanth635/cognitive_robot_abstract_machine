"""
What the digital twin measures of the contents of a vessel.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from semantic_digital_twin.semantic_annotations.mixins import HasFillLevel
from semantic_digital_twin.semantic_annotations.semantic_annotations import Mug
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import Scale

from kr_systems.cram_interface.filling import MeasuredFilling


@dataclass(eq=False, kw_only=True)
class VesselWithLevel(Mug, HasFillLevel):
    """
    A mug that can have a level.
    """


@pytest.fixture
def vessel() -> VesselWithLevel:
    """
    A vessel of which nobody measures the level yet.
    """
    world = World.create_with_root_body(root_body_name="root")
    return VesselWithLevel.create_with_new_body_in_world(
        name="mug", world=world, scale=Scale(x=0.08, y=0.08, z=0.1)
    )


def test_a_measured_level_is_found(vessel):
    vessel.initialize_fill_level(initial_fill=0.5)
    filling = MeasuredFilling.from_thing(thing=vessel)
    assert filling.level == pytest.approx(0.5)
    assert filling.contents.parent_kinematic_structure_entity is vessel.root


def test_there_is_no_filling_without_a_level(vessel):
    assert MeasuredFilling.from_thing(thing=vessel) is None
    assert MeasuredFilling.from_thing(thing="mug") is None
