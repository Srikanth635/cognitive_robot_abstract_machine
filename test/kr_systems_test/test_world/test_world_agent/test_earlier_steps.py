"""What was so at the beginning of a step."""

import numpy as np
import pytest
from krrood.entity_query_language.factories import entity, set_of, variable
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable

from kr_systems import DOES_NOT_APPLY
from kr_systems.world.world_agent import (
    CarrierBefore,
    ChangedDuring,
    KeptStep,
    PositionBefore,
    PositionOf,
    WorldAgent,
)

from .kitchen import lift, make, turn


@pytest.fixture
def kitchen():
    return make()


@pytest.fixture
def world(kitchen):
    agent = WorldAgent(world=kitchen.world)
    agent.prepare()
    return agent


def test_what_was_so_before_a_step_can_be_asked_after_it(world, kitchen):
    start = PositionOf(thing=kitchen.mug)()
    step = world.begin_step(step="lift the mug")
    lift(kitchen.world, kitchen.mug, 0.3)
    kept = world.ask(PositionBefore(thing=kitchen.mug, step=step)).holds
    np.testing.assert_allclose(kept, start)
    assert world.ask(CarrierBefore(thing=kitchen.mug, step=step)).holds is kitchen.table
    assert world.ask(CarrierBefore(thing=kitchen.table, step=step)).holds is DOES_NOT_APPLY


def test_each_step_is_held_against_the_one_after_it(world, kitchen):
    world.begin_step(step="lift the mug")
    lift(kitchen.world, kitchen.mug, 0.3)
    world.begin_step(step="open the door")
    turn(kitchen.left_door, 1.0)
    step, thing = variable(KeptStep, domain=world.steps), variable(HasRootBody, domain=[kitchen.mug, kitchen.left_door])
    lifted, opened = [
        entity(step).where(step.belongs_to == each).tolist()[0] for each in ("lift the mug", "open the door")
    ]
    assert world.ask(ChangedDuring(step=lifted)).holds == [kitchen.mug]
    changed = world.ask(ChangedDuring(step=opened)).holds
    assert kitchen.left_door in changed and kitchen.mug not in changed


def test_what_was_on_a_surface_before_a_step_can_be_queried(world, kitchen):
    world.begin_step(step="lift the mug")
    lift(kitchen.world, kitchen.mug, 0.3)
    step, thing = variable(KeptStep, domain=world.steps), variable(IsGraspable, domain=kitchen.world.semantic_annotations)
    query = entity(thing).where(CarrierBefore(thing=thing, step=step) == kitchen.table)
    assert {each.root for each in world.ask(query).holds} == {each.root for each in (kitchen.mug, kitchen.vase, kitchen.fallen)}


def test_another_try_is_the_same_step_and_only_the_latest_steps_are_kept(kitchen):
    world = WorldAgent(world=kitchen.world, most_steps=2)
    first = world.begin_step(step="first")
    assert world.begin_step(step="first") is first
    for each in ("second", "third"):
        world.begin_step(step=each)
    assert [each.belongs_to for each in world.steps] == ["second", "third"]
