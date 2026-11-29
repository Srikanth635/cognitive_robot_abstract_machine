"""
Stepping a world forward with the physics read back once per step of whoever reads the
world between two steps.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.exceptions import SimulationNotStartedError

from llm_reasoner.inner_world.forward_simulation import ForwardSimulation

from .box_worlds import BoxOnATable


# %% stepping
def heights_while_falling(*, simulation_class: type[MujocoSim]) -> list[float]:
    """
    :return: How high the box is after each of 20 steps of 20 milliseconds, in which it
        falls from 0.3 m onto the table.
    """
    world = BoxOnATable.build()
    world.put_box(z=0.3)
    simulation = simulation_class(world=world.world, headless=True)
    simulation.start_stepped_simulation()
    heights = []
    for _ in range(20):
        simulation.step_simulation(timedelta(milliseconds=20))
        heights.append(float(world.box.global_pose.z))
    simulation.stop_simulation()
    return heights


def test_the_physics_is_the_same_as_read_back_at_every_physics_step():
    """
    The box is at exactly the same height after each step.
    """
    assert heights_while_falling(
        simulation_class=ForwardSimulation
    ) == heights_while_falling(simulation_class=MujocoSim)


@pytest.mark.parametrize("physics_steps", [1, 2, 10])
def test_the_world_changes_once_per_step(physics_steps: int):
    """
    However many physics steps a step takes, the world is told of one change.
    """
    world = BoxOnATable.build()
    simulation = ForwardSimulation(world=world.world, headless=True)
    simulation.start_stepped_simulation()
    before = world.world.state.version

    simulation.step_simulation(
        timedelta(seconds=physics_steps * simulation.simulator.step_size)
    )

    assert world.world.state.version == before + 1
    assert simulation.simulator.current_number_of_steps == physics_steps
    simulation.stop_simulation()


def test_no_time_stepped_changes_nothing():
    """
    A step of no duration makes no physics step.
    """
    world = BoxOnATable.build()
    simulation = ForwardSimulation(world=world.world, headless=True)
    simulation.start_stepped_simulation()

    simulation.step_simulation(timedelta())

    assert simulation.simulator.current_number_of_steps == 0
    simulation.stop_simulation()


def test_a_simulation_not_started_is_not_stepped():
    """
    As with every stepped simulation.
    """
    simulation = ForwardSimulation(world=BoxOnATable.build().world, headless=True)

    with pytest.raises(SimulationNotStartedError):
        simulation.step_simulation(timedelta(milliseconds=20))
    simulation.stop_simulation()
