"""
The language model backend fills what the planner leaves open.

What it finds out by asking Claude Haiku is in the folder ``recorded_with_backend``, so
that no model is needed here.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from kr_systems.coordinator import Coordinator
from kr_systems.coordinator.cram import all_five
from coraplex.robot_plans.actions.composite.transporting import MoveAndPlaceAction
from krrood.entity_query_language.factories import entity, variable
from kr_systems.language_model_backend import Basis, LanguageModelBackend, ResolvedValue
from semantic_digital_twin.robots.pr2 import PR2

from kr_systems.planner.execution.backend_carrying import BackendCarrier, DoneErrand
from kr_systems.planner.plans.planning import Planner
from kr_systems.world.world_agent import CarrierBefore, ChangedDuring

from .carriers import put_in_hand
from .test_advised_carrying import Silent


def backend_carrier(*, robot: PR2, memory: Path) -> BackendCarrier:
    """
    :param memory: What the coordinator and the five systems remember.
    """
    coordinator = Coordinator(
        experts=all_five(robot._world, "kitchen", keep=memory),
        memory=memory / "coordinator.json",
    )
    return BackendCarrier(
        robot=robot,
        backend=LanguageModelBackend(
            robot=robot, coordinator=coordinator, model=Silent()
        ),
    )


@pytest.fixture
def remembering(robot, tmp_path) -> BackendCarrier:
    """
    Remembers what was found out for this scene.
    """
    recorded = Path(__file__).with_name("recorded_with_backend")
    memory = tmp_path / "memory"
    shutil.copytree(recorded, memory)
    return backend_carrier(robot=robot, memory=memory)


def test_knife_is_brought_as_the_backend_says(remembering, breakfast):
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    remembering.carry_out(action=step.action, goal=comparison)
    errand = variable(DoneErrand, domain=remembering.errands)
    (done,) = entity(errand).where(errand.succeeded).tolist()
    assert done.errand.thing is step.action.thing
    assert comparison.is_in_spot(thing=step.action.thing, spot=step.action.spot)
    assert done.stops == ()
    value = variable(ResolvedValue, domain=remembering.backend.memory.values)
    grasps = entity(value).where(value.field_name == "grasp_candidate").tolist()
    assert grasps and all(each.basis is not Basis.GIVEN for each in grasps)
    steps = remembering.backend.shared.world_agent.steps
    thing = step.action.thing
    assert any(thing in ChangedDuring(step=each)() for each in steps)
    assert CarrierBefore(thing=thing, step=steps[0])() is not None


def test_nothing_is_picked_up_that_is_held_already(robot, tmp_path, breakfast):
    carrier = backend_carrier(robot=robot, memory=tmp_path)
    comparison = breakfast(1)
    action = Planner(comparison=comparison).plan().steps[0].action
    errand = carrier.errand(action=action, goal=comparison)
    put_in_hand(thing=action.thing, arm=robot.all_arms[0])
    (statement,) = carrier._statements(errand=errand, executor=carrier._executor())
    assert statement._type_ is MoveAndPlaceAction


def test_it_says_why_a_thing_was_not_brought(robot, tmp_path, breakfast):
    carrier = backend_carrier(robot=robot, memory=tmp_path)
    comparison = breakfast(1)
    step = Planner(comparison=comparison).plan().steps[0]
    carrier.carry_out(action=step.action, goal=comparison)
    done, *_ = carrier.errands
    if not done.succeeded:
        assert done.stops and all(each.because for each in done.stops)
