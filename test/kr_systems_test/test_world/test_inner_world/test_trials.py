"""
What is copied, what happens in it, and when a trial is made at all.
"""

import numpy as np
import pytest
import trimesh
from kr_systems.world.inner_world import Purpose, Role, Setting
from kr_systems.world.inner_world.scene import convex_parts


def names_with(*, trial, role):
    return {each.name for each in trial.scene.bodies if each.role is role}


def test_only_what_is_near_is_copied(motion, table_with_vase, inner_world):
    table = table_with_vase(beside_goal=(0, 0.3))
    verdict = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion
    )
    [trial] = verdict.trials
    assert "vase" not in names_with(trial=trial, role=Role.LOOSE)
    assert "table" in names_with(trial=trial, role=Role.FIXED)
    assert "counter" not in names_with(trial=trial, role=Role.FIXED)
    assert verdict.goes_well


@pytest.mark.parametrize(
    "beside_goal, moved, falls",
    [
        ((0, 0.08), 0.0369, False),
        ((0, 0.10), 0.0140, False),
        ((0, 0.12), 0.0, False),
        ((0, 0.14), 0.0, False),
        ((0.12, 0.06), None, True),
        ((0.14, 0), None, True),
    ],
)
def test_it_agrees_with_runs_of_the_whole_robot(
    motion, table_with_vase, inner_world, usual_vase, beside_goal, moved, falls
):
    """
    The expected outcomes are from robot-runs.csv in mujoco-plan-influence.
    """
    table = table_with_vase(beside_goal=beside_goal)
    verdict = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion, setting=usual_vase
    )
    vase = verdict.trials[0].thing(name="vase")
    assert vase.is_harmed is falls
    if moved is not None:
        assert vase.moved == pytest.approx(moved, abs=0.01)


def test_a_second_trial_only_if_something_is_touched(
    motion, table_with_vase, inner_world
):
    near = table_with_vase(beside_goal=(0, 0.10))
    verdict = inner_world.try_put_down(
        world=near.world, robot=near.robot, motion=motion
    )
    first, careful = verdict.trials
    assert careful.purpose is Purpose.CAREFUL_CHECK
    assert careful.compared_with == first.trial_name
    vase = first.scene.named(name="vase")
    assert careful.setting.friction_of(body=vase) == vase.friction_on_surface.high

    far = table_with_vase(beside_goal=(0, 0.14))
    verdict = inner_world.try_put_down(world=far.world, robot=far.robot, motion=motion)
    assert len(verdict.trials) == 1


def test_known_friction_needs_no_second_trial(
    motion, table_with_vase, inner_world, usual_vase
):
    table = table_with_vase(beside_goal=(0, 0.10))
    verdict = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion, setting=usual_vase
    )
    assert verdict.trials[0].touched and len(verdict.trials) == 1


def test_one_change_can_be_compared(motion, table_with_vase, inner_world):
    table = table_with_vase(beside_goal=(0.12, 0.06))
    [trial] = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion
    ).trials
    without = inner_world.repeat(trial=trial, setting=Setting(without=("vase",)))
    assert not trial.goes_well and without.goes_well
    assert without.purpose is Purpose.COMPARISON
    assert without.compared_with == trial.trial_name
    assert without.setting.changes_from(other=trial.setting) == {
        "without": ((), ("vase",))
    }


def test_the_glass_ends_where_it_was_put(motion, table_with_vase, inner_world):
    table = table_with_vase(beside_goal=(0, 0.14))
    [trial] = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion
    ).trials
    glass = trial.thing(name="glass")
    assert glass.moved < 0.002 and not glass.is_harmed


def test_a_hollow_cupboard_is_taken_apart_into_its_boards():
    boards = [
        trimesh.creation.box(extents=(0.02, 0.5, 1.0)).apply_translation((x, 0, 0))
        for x in (-0.3, 0.3)
    ]
    parts, is_filled = convex_parts(mesh=trimesh.util.concatenate(boards))
    assert len(parts) == 2 and not is_filled
    parts, is_filled = convex_parts(
        mesh=trimesh.creation.annulus(r_min=0.03, r_max=0.035, height=0.1)
    )
    assert len(parts) == 1 and is_filled


def test_weight_and_friction_say_where_they_are_from(
    motion, table_with_vase, inner_world
):
    table = table_with_vase(beside_goal=(0, 0.14))
    [trial] = inner_world.try_put_down(
        world=table.world, robot=table.robot, motion=motion
    ).trials
    known = trial.usual_values["vase"]
    for each in (known["weight"], known["friction_on_surface"]):
        assert each.low < each.value < each.high
        assert each.is_hypothesis and each.said_by
    assert np.isclose(known["friction_on_surface"].high, 0.5)
