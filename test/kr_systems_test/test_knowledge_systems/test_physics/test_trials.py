"""
The laws, held against MuJoCo.
"""

import pytest
from kr_systems.knowledge_systems.physics.mujoco import GripTrial, PushTrial
from kr_systems.knowledge_systems.physics import (
    Case,
    GripForecast,
    PhysicalThing,
    PushForecast,
    Trait,
    TraitName,
)


def thing_with(**measured) -> PhysicalThing:
    traits = {
        name: Trait.from_measurement(trait_name=TraitName(name), measured=value)
        for name, value in measured.items()
    }
    return PhysicalThing(thing_name="block", sort="block", **traits)


@pytest.mark.parametrize("margin", [0.7, 0.95, 1.05, 1.5])
@pytest.mark.parametrize("sideways_force", [0.0, 5.0])
def test_a_block_slips_below_a_margin_of_one(margin, sideways_force):
    thing = thing_with(friction_in_hand=0.4, measured_mass=0.6)
    grip = GripForecast(thing=thing, setting=1.0, sideways_force=sideways_force)
    press = grip.careful_setting(wanted_margin=margin)
    grip = GripForecast(thing=thing, setting=press, sideways_force=sideways_force)
    assert GripTrial(forecast=grip, case=Case.WORST).try_out().agrees
    assert grip.evidence[0].source == "MuJoCo"


@pytest.mark.parametrize("margin", [0.7, 0.95, 1.05, 1.5])
def test_a_block_tips_below_a_margin_of_one(margin):
    thing = thing_with(friction_on_surface=0.4, base_radius=0.04)
    push = PushForecast(thing=thing, setting=0.04 / (0.4 * margin))
    assert PushTrial(forecast=push, case=Case.WORST).try_out().agrees
