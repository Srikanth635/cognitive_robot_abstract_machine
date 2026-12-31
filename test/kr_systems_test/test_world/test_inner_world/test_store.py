"""
When a trial is used again, and what is kept of it.
"""

from dataclasses import replace

import pytest
from kr_systems.world.inner_world import (
    InnerWorld,
    MovedBy,
    PutDownTrial,
    Setting,
    TippedOver,
    WasTouched,
    WentWell,
)
from krrood.entity_query_language.factories import entity, not_, variable


@pytest.fixture
def tried(motion, table_with_vase, inner_world):
    """
    :return: Tries the action with the vase somewhere.
    """

    def try_it(*, beside_goal, setting=None, by=inner_world):
        table = table_with_vase(beside_goal=beside_goal)
        return by.try_put_down(
            world=table.world, robot=table.robot, motion=motion, setting=setting
        )

    return try_it


def test_the_same_again_is_known(tried, inner_world):
    first = tried(beside_goal=(0, 0.10))
    again = tried(beside_goal=(0, 0.101))
    assert not first.was_known and again.was_known
    assert again.trials == first.trials
    assert len(inner_world.trials) == 2


def test_another_place_is_not_the_same(tried):
    tried(beside_goal=(0, 0.14))
    assert not tried(beside_goal=(0, 0.13)).was_known


def test_only_the_safer_side_is_taken_over(tried):
    tried(beside_goal=(0, 0.14))
    place = {"beside_goal": (0, 0.14)}
    assert tried(**place, setting=Setting(pace=0.5)).was_known
    assert tried(**place, setting=Setting(friction_share=0.0)).was_known
    assert not tried(**place, setting=Setting(pace=1.5)).was_known
    assert not tried(**place, setting=Setting(friction_share=1.0)).was_known


def test_a_touched_thing_is_tried_again_even_if_slower(tried):
    tried(beside_goal=(0, 0.10))
    assert not tried(beside_goal=(0, 0.10), setting=Setting(pace=0.5)).was_known


def test_trials_outlive_the_program_and_can_be_repeated(tried, inner_world):
    [first] = tried(beside_goal=(0, 0.14)).trials
    later = InnerWorld(folder=inner_world.folder, facts=inner_world.facts)
    [kept] = later.trials
    assert kept.trial_name == first.trial_name
    assert kept.things == first.things
    assert kept.usual_values == first.usual_values
    assert later.repeat(trial=kept, setting=Setting()).things == first.things
    assert tried(beside_goal=(0, 0.14), by=later).was_known


def test_an_unfinished_trial_says_nothing(tried, inner_world, monkeypatch):
    [first] = tried(beside_goal=(0, 0.14)).trials
    broken = PutDownTrial(scene=first.scene, motion=first.motion, robot=first.robot)

    def fail(self):
        raise RuntimeError

    with monkeypatch.context() as patched, pytest.raises(RuntimeError):
        patched.setattr(PutDownTrial, "run", fail)
        inner_world._run(trial=broken)
    assert not broken.is_finished and not broken.goes_well
    assert broken in inner_world.trials
    later = InnerWorld(folder=inner_world.folder, facts=inner_world.facts)
    assert [each.is_finished for each in later.trials].count(False) == 1
    trial = variable(PutDownTrial, domain=inner_world.trials)
    unknown = entity(trial).where(WentWell(trial=trial) == None)  # noqa: E711
    assert unknown.tolist() == [broken]


def test_trials_can_be_queried_like_facts_in_cram(tried, inner_world):
    tried(beside_goal=(0.12, 0.06))
    tried(beside_goal=(0, 0.10))
    trial = variable(PutDownTrial, domain=inner_world.trials)
    fallen = entity(trial).where(
        trial.placed == "glass", TippedOver(trial=trial, name="vase")
    )
    assert len(fallen.tolist()) == 1
    pushed = entity(trial).where(
        WasTouched(trial=trial, name="vase"),
        not_(TippedOver(trial=trial, name="vase")),
        MovedBy(trial=trial, name="vase") > 0.005,
    )
    assert len(pushed.tolist()) == 2


def test_a_longer_way_is_another_one(motion, table_with_vase, inner_world, tried):
    tried(beside_goal=(0, 0.14))
    shifted = motion.placed_poses.copy()
    shifted[:, 1, 3] += 0.01
    table = table_with_vase(beside_goal=(0, 0.14))
    verdict = inner_world.try_put_down(
        world=table.world,
        robot=table.robot,
        motion=replace(motion, placed_poses=shifted),
    )
    assert not verdict.was_known
