"""
The inner world inside of CRAM's own plans.
"""

from copy import deepcopy
from datetime import timedelta

import numpy as np
import pytest
from kr_systems.world.inner_world import ActionTrialWithForces, CarriedOver, put_outcome_into
from .table_scene import GlassOnTheTable, GlassWithForces, prepare


def place_the_glass(*, inner_world, counts):
    """
    :return: How far beside the usual goal the glass ends, and what was found.
    """
    run = GlassOnTheTable(vase_beside_goal=(0.12, 0.06), goals_to_the_side=(0.0, -0.2))
    world = run.build_simulated_world()
    executor = run.create_executor(world=world)
    trial = ActionTrialWithForces.join(
        executor=executor, inner_world=inner_world, counts=counts
    )
    executor.compile(statechart=run.build_statechart(context=executor.context))
    executor.execute()
    glass = run.glass(world=world).root.global_transform.to_np()
    return glass[1, 3], trial.verdicts


def test_at_first_it_only_listens(inner_world):
    side, verdicts = place_the_glass(inner_world=inner_world, counts=False)
    assert side == pytest.approx(0.0, abs=0.01)
    assert [each.goes_well for each in verdicts] == [False]


def test_a_place_where_the_vase_falls_is_given_up_once_it_counts(inner_world):
    side, verdicts = place_the_glass(inner_world=inner_world, counts=True)
    assert side == pytest.approx(-0.2, abs=0.01)
    assert [each.goes_well for each in verdicts] == [False, True]


def test_the_next_action_can_start_from_the_outcome(
    motion, table_with_vase, inner_world
):
    table = table_with_vase(beside_goal=(0, 0.08))
    before = table.world.get_body_by_name(name="vase").global_transform.to_np()
    trial = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion
    ).trials[0]
    after = deepcopy(table.world)
    put_outcome_into(world=after, trial=trial)
    there = after.get_body_by_name(name="vase").global_transform.to_np()
    assert there == pytest.approx(
        np.array(trial.thing(name="vase").final_pose), abs=1e-6
    )
    still = table.world.get_body_by_name(name="vase").global_transform.to_np()
    assert still == pytest.approx(before)


def test_the_hand_holds_on_only_if_its_pull_is_carried_over():
    """
    The whole robot takes the glass in one copy and holds it in the next.
    """
    run = GlassWithForces(only_pick_up=True, headless=True)
    twin = run.build_simulated_world()
    run.start_simulation(world=twin)
    executor = run.create_executor(world=twin)
    executor.compile(statechart=run.build_statechart(context=executor.context))
    executor.execute()
    carried = CarriedOver()
    carried.take(simulation=run.simulation, twin=twin)
    run.tear_down()
    held_at = run.glass(world=twin).root.global_transform.to_np()[2, 3]
    fallen = {}
    for name, given in {"carried": carried, "poses alone": None}.items():
        copy = deepcopy(twin)
        simulation = GlassOnTheTable(headless=True).build_simulation(world=copy)
        prepare(simulation=simulation)
        simulation.start_stepped_simulation()
        if given is not None:
            given.give(simulation=simulation)
        simulation.step_simulation(duration=timedelta(seconds=1.0))
        now = run.glass(world=copy).root.global_transform.to_np()[2, 3]
        fallen[name] = held_at - now
        simulation.stop_simulation()
    assert fallen["carried"] < 0.005
    assert fallen["poses alone"] > 0.03
