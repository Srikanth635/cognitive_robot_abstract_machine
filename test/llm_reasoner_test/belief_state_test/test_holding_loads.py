"""
Tests of the loads of holding a filled container: the grip force and the wrist torque
its weight asks for.
"""

from __future__ import annotations

import pytest

from llm_reasoner.belief_state.holding_loads import (
    HeldContainer,
    HoldingConvention,
    HoldingLoads,
)
from llm_reasoner.evidence.evidence_grade import EvidenceGrade
from llm_reasoner.evidence.units import Unit


# %% fixtures
@pytest.fixture
def held() -> HeldContainer:
    """
    :return: A quarter-kilogram cup holding a tenth of a litre of water.
    """
    return HeldContainer(empty_mass=0.25, fill_volume=1e-4, material_density=1000.0)


@pytest.fixture
def loads() -> HoldingLoads:
    """
    :return: The loads of holding with two contacts a tenth of a metre from the wrist.
    """
    return HoldingLoads(
        holding=HoldingConvention(contact_count=2, wrist_distance=0.1),
        gravitational_acceleration=9.81,
    )


# %% the weight held
def test_a_held_container_weighs_its_own_mass_and_what_it_holds(held, loads):
    assert held.mass == held.empty_mass + held.fill_volume * held.material_density
    assert loads.weight(held=held) == held.mass * loads.gravitational_acceleration


# %% the loads
def test_the_grip_force_carries_the_weight_by_the_friction_of_every_contact(
    held, loads
):
    friction = 0.5
    grip_force = loads.grip_force(held=held, friction=friction)
    assert grip_force.value == loads.weight(held=held) / (
        loads.holding.contact_count * friction
    )
    assert (grip_force.unit, grip_force.grade) == (Unit.NEWTON, EvidenceGrade.DERIVED)


def test_the_grip_force_falls_as_the_friction_rises(held, loads):
    forces = [
        loads.grip_force(held=held, friction=friction).value
        for friction in (0.2, 0.5, 0.9)
    ]
    assert forces == sorted(forces, reverse=True)


def test_the_wrist_torque_is_the_weight_at_the_full_distance_from_the_wrist(
    held, loads
):
    wrist_torque = loads.wrist_torque(held=held)
    assert wrist_torque.value == loads.weight(held=held) * loads.holding.wrist_distance
    assert (wrist_torque.unit, wrist_torque.grade) == (
        Unit.NEWTON_METRE,
        EvidenceGrade.DERIVED,
    )


def test_each_load_states_what_it_was_computed_from(held, loads):
    for load in (
        loads.grip_force(held=held, friction=0.5),
        loads.wrist_torque(held=held),
    ):
        assert held.weight_terms in load.setup.method
